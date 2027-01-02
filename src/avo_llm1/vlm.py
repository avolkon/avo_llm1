"""Vision-language модель для атрибутов по фото и тексту."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from avo_llm1.images import print_image_fetch_summary
from avo_llm1.config import (
    configure_hf_progress_bars,
    CARD_DESCRIPTION_MAX_CHARS,
    CARD_TITLE_MAX_CHARS,
    SLOTS,
    VLM_IMAGE_MAX_EDGE,
    VLM_MAX_NEW_TOKENS,
    VLM_MAX_PIXELS,
    VLM_MIN_PIXELS,
    VLM_MODEL,
    VLM_OOM_SCALES,
    VLM_PROGRESS_EVERY,
    VLM_REVISION,
    VOCAB_PROMPT_TOP_N,
)
from avo_llm1.devices import (
    cuda_mem_mib,
    pick_vlm_device,
    release_cuda_memory,
)
from avo_llm1.images import (
    load_rgb_image,
    prefetch_images,
    reset_image_fetch_stats,
    resize_for_vlm,
)
from avo_llm1.labeling import label_gazetteer
from avo_llm1.prompts import labeling_vocab_hint, vocab_ranks_from_train
from avo_llm1.vocab import Vocabs, normalize_prediction

Labels = dict[str, dict[str, list[str]]]


@dataclass
class VLMRuntimeStats:
    """Счётчики OOM-повторов за прогон."""

    oom_retries: int = 0
    oom_smaller_image: int = 0
    oom_text_only: int = 0


class LocalVLM:
    """Qwen2-VL-2B: фото + текст, кэш по (card_id, prompt_id, режим)."""

    def __init__(
        self,
        model_name: str = VLM_MODEL,
        revision: str = VLM_REVISION,
        device: str | None = None,
    ) -> None:
        """Модель Qwen2-VL, ревизия и целевое CUDA-устройство."""
        self.model_name = model_name
        self.revision = revision
        self.device = device
        self._model = None
        self._processor = None
        self._cache: dict[tuple[str, str, bool], str] = {}
        self.stats = VLMRuntimeStats()
        self._smoke_done = False

    def unload(self) -> None:
        """Выгружает веса VLM и освобождает память GPU."""
        self._model = None
        self._processor = None
        release_cuda_memory()

    def _resolve_device(self) -> str:
        """Возвращает устройство VLM (второй GPU при двух картах)."""
        if self.device is not None:
            return self.device
        return pick_vlm_device()

    def _ensure_loaded(self) -> None:
        """Загружает Qwen2-VL и процессор с лимитами пикселей из конфига."""
        if self._model is not None:
            return
        configure_hf_progress_bars()
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        device = self._resolve_device()
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self._processor = AutoProcessor.from_pretrained(
            self.model_name,
            revision=self.revision,
        )
        image_proc = self._processor.image_processor
        if image_proc is not None:
            image_proc.min_pixels = VLM_MIN_PIXELS
            image_proc.max_pixels = VLM_MAX_PIXELS
        if device.startswith("cuda"):
            self._model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_name,
                revision=self.revision,
                torch_dtype=dtype,
                device_map={"": device},
            )
        else:
            self._model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_name,
                revision=self.revision,
                torch_dtype=dtype,
            )
            self._model.to(device)
        print(
            f"vlm_loaded device={device} {cuda_mem_mib(device)}",
            flush=True,
        )

    def run_smoke_test(
        self,
        cards: pd.DataFrame,
        vocabs: Vocabs,
        cache_dir: Path,
    ) -> None:
        """Одна генерация в начале прогона — ранняя проверка памяти."""
        _vlm_run_smoke_test(self, cards, vocabs, cache_dir)

    def _generate_one(
        self,
        image: Image.Image | None,
        prompt: str,
        *,
        max_new_tokens: int,
        scales: tuple[float, ...] = VLM_OOM_SCALES,
    ) -> str:
        """Один ответ VLM с повторами при OOM (см. _vlm_generate_one)."""
        return _vlm_generate_one(
            self,
            image,
            prompt,
            max_new_tokens=max_new_tokens,
            scales=scales,
        )

    def _forward_generate(
        self,
        image: Image.Image | None,
        prompt: str,
        max_new_tokens: int,
    ) -> str:
        """Прямой вызов generate без обработки OOM."""
        return _vlm_forward_generate(self, image, prompt, max_new_tokens)

    def label_cards(
        self,
        cards: pd.DataFrame,
        vocabs: Vocabs,
        cache_dir: Path,
        *,
        reference_mode: bool = False,
        purpose: str = "vlm",
        prompt_id: str = "default",
    ) -> Labels:
        """Разметка cards VLM; кэш по id, prompt_id и reference_mode."""
        return _vlm_label_cards(
            self,
            cards,
            vocabs,
            cache_dir,
            reference_mode=reference_mode,
            purpose=purpose,
            prompt_id=prompt_id,
        )


def _vlm_run_smoke_test(
    vlm: LocalVLM,
    cards: pd.DataFrame,
    vocabs: Vocabs,
    cache_dir: Path,
) -> None:
    """Smoke-тест VLM на одной карточке."""
    if vlm._smoke_done or cards.empty:
        return
    vlm._ensure_loaded()
    row = cards.iloc[0]
    paths = prefetch_images(cards.head(1), cache_dir)
    cid = str(row["id"])
    image = load_rgb_image(paths.get(cid))
    if image is not None:
        image = resize_for_vlm(
            image, max_edge=VLM_IMAGE_MAX_EDGE, scale=1.0
        )
    ranks = vocab_ranks_from_train(cards, vocabs)
    prompt = _build_prompt(
        row,
        vocabs,
        ranks,
        reference_mode=True,
        has_image=image is not None,
    )
    try:
        _ = vlm._generate_one(image, prompt, max_new_tokens=32)
        print(
            "vlm_smoke_test ok",
            cuda_mem_mib(vlm._resolve_device()),
            flush=True,
        )
    finally:
        release_cuda_memory()
    vlm._smoke_done = True


def _vlm_generate_one(vlm: LocalVLM,
                      image:
                      Image.Image | None,
                      prompt: str,
                      *,
                      max_new_tokens: int,
                      scales: tuple[float, ...] = VLM_OOM_SCALES,
                      ) -> str:
    """Один проход VLM с уменьшением фото и fallback на текст при OOM."""
    vlm._ensure_loaded()
    assert vlm._processor is not None and vlm._model is not None
    last_err: Exception | None = None
    attempts: list[tuple[Image.Image | None, float]] = []
    if image is None:
        attempts.append((None, 0.0))
    else:
        for scale in scales:
            attempts.append((image, scale))
        attempts.append((None, 0.0))

    tried_text_only = False
    for idx, (base_img, scale) in enumerate(attempts):
        use_image = base_img
        if base_img is not None:
            use_image = resize_for_vlm(
                base_img,
                max_edge=VLM_IMAGE_MAX_EDGE,
                scale=scale,
            )
        if base_img is None and tried_text_only:
            continue
        if base_img is None:
            tried_text_only = True
        try:
            return vlm._forward_generate(use_image, prompt, max_new_tokens)
        except torch.cuda.OutOfMemoryError as exc:
            last_err = exc
            vlm.stats.oom_retries += 1
            if base_img is None:
                vlm.stats.oom_text_only += 1
            else:
                vlm.stats.oom_smaller_image += 1
            print(
                f"vlm_oom_retry scale={scale} attempt={idx + 1}",
                flush=True,
            )
            release_cuda_memory()
            continue

    if last_err is not None:
        raise RuntimeError(
            "VLM OOM после всех повторов; см. vlm_oom_retry в логе"
        ) from last_err
    raise RuntimeError("VLM generate: пустой список попыток")


def _vlm_forward_generate(vlm: LocalVLM,
                          image:
                          Image.Image | None,
                          prompt: str,
                          max_new_tokens: int,
                          ) -> str:
    """Собирает chat-шаблон Qwen2-VL и возвращает декодированный ответ."""
    assert vlm._processor is not None and vlm._model is not None
    content: list[dict[str, object]] = []
    if image is not None:
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content}]
    text = vlm._processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = vlm._processor(
        text=[text],
        images=[image] if image is not None else None,
        padding=True,
        return_tensors="pt",
    )
    device = vlm._model.device
    inputs = inputs.to(device)
    try:
        with torch.inference_mode():
            ids = vlm._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        trimmed = ids[:, inputs.input_ids.shape[1]:]
        out = vlm._processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return str(out[0])
    finally:
        del inputs
        release_cuda_memory()


def _vlm_label_cards(vlm: LocalVLM,
                     cards:
                     pd.DataFrame,
                     vocabs: Vocabs,
                     cache_dir: Path,
                     *,
                     reference_mode: bool = False,
                     purpose: str = "vlm",
                     prompt_id: str = "default",
                     ) -> Labels:
    """Итерирует карточки: prefetch фото, generate, parse JSON по слотам."""
    if not cards.empty:
        vlm.run_smoke_test(cards, vocabs, cache_dir)
    reset_image_fetch_stats()
    ranks = vocab_ranks_from_train(cards, vocabs)
    paths = prefetch_images(cards, cache_dir)
    fallback_all = label_gazetteer(cards, vocabs)
    result: Labels = {}
    total = len(cards)
    for idx, (_, row) in enumerate(cards.iterrows()):
        cid = str(row["id"])
        key = (cid, prompt_id, reference_mode)
        if key in vlm._cache:
            raw = vlm._cache[key]
        else:
            path = paths.get(cid)
            base_image = load_rgb_image(path)
            prompt = _build_prompt(
                row,
                vocabs,
                ranks,
                reference_mode=reference_mode,
                has_image=base_image is not None,
            )
            raw = vlm._generate_one(
                base_image,
                prompt,
                max_new_tokens=VLM_MAX_NEW_TOKENS,
            )
            vlm._cache[key] = raw
        result[cid] = _parse_json_slots(
            raw,
            vocabs,
            fallback_all.get(cid, {s: [] for s in SLOTS}),
        )
        if (idx + 1) % VLM_PROGRESS_EVERY == 0 or idx + 1 == total:
            print(
                f"vlm {purpose} progress {idx + 1}/{total}",
                flush=True,
            )
    print(
        "vlm_stats",
        f"oom_retries={vlm.stats.oom_retries}",
        f"oom_smaller_image={vlm.stats.oom_smaller_image}",
        f"oom_text_only={vlm.stats.oom_text_only}",
        flush=True,
    )
    print_image_fetch_summary(f"vlm_{purpose}", vlm_text_only_note=True)
    return result


def _parse_json_slots(
    raw: str,
    vocabs: Vocabs,
    fallback: dict[str, list[str]],
) -> dict[str, list[str]]:
    """Парсит JSON из ответа VLM; при ошибке — fallback газетира."""
    try:
        start = raw.find("{")
        end = raw.rfind("}")
        payload = json.loads(raw[start:end + 1])
        slots = {slot: [] for slot in SLOTS}
        for slot in SLOTS:
            vals = payload.get(slot, [])
            if isinstance(vals, list):
                slots[slot] = [str(v) for v in vals]
        return normalize_prediction(slots, vocabs)
    except (json.JSONDecodeError, ValueError, TypeError):
        return dict(fallback)


def _build_prompt(
    row: pd.Series,
    vocabs: Vocabs,
    vocab_ranks: dict[str, list[str]],
    *,
    reference_mode: bool,
    has_image: bool,
) -> str:
    """Промпт VLM: словарь, title/description и правила пустых слотов."""
    hint = labeling_vocab_hint(vocabs, vocab_ranks, top_n=VOCAB_PROMPT_TOP_N)
    media = (
        "Используй фото, название и описание. Значения только из словаря.\n"
        if has_image
        else "Фото недоступно — опирайся на название и описание.\n"
    )
    strict = (
        "Если признак не виден на фото и не следует из текста — [].\n"
        if reference_mode
        else "Не выдумывай: пустой слот = [].\n"
    )
    title = str(row.get("title", ""))[:CARD_TITLE_MAX_CHARS]
    description = str(row.get("description", ""))[:CARD_DESCRIPTION_MAX_CHARS]
    return (
        f"{media}{strict}"
        "Верни один JSON-объект со всеми слотами "
        f"{list(SLOTS)}. Словарь: {json.dumps(hint, ensure_ascii=False)}\n"
        f"title: {title}\ndescription: {description}\n"
    )


class StubVLM:
    """Заглушка без GPU: текстовый газетир (FAST_MODE)."""

    name = "stub_vlm"
    stats = VLMRuntimeStats()

    def unload(self) -> None:
        """Заглушка: выгрузки нет."""
        pass

    def run_smoke_test(self, cards: pd.DataFrame,
                       vocabs: Vocabs, cache_dir: Path) -> None:
        del cards, vocabs, cache_dir

    def label_cards(
        self,
        cards: pd.DataFrame,
        vocabs: Vocabs,
        cache_dir: Path,
        *,
        reference_mode: bool = False,
        purpose: str = "vlm",
        prompt_id: str = "default",
    ) -> Labels:
        """Заглушка: те же метки, что у text-only газетира."""
        del reference_mode, purpose, prompt_id, cache_dir
        return label_gazetteer(cards, vocabs)


def make_vlm(
    *,
    use_gpu: bool,
    vocabs: Vocabs,
    cards_by_id: dict,
    device: str | None = None,
) -> StubVLM | LocalVLM:
    """Фабрика: GPU — LocalVLM, иначе заглушка."""
    del vocabs, cards_by_id
    if use_gpu and torch.cuda.is_available():
        return LocalVLM(device=device or pick_vlm_device())
    return StubVLM()
