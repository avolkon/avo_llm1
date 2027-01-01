"""Vision-language модель для атрибутов по фото и тексту."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import torch

from avo_llm1.config import (
    SLOTS,
    VLM_BATCH_SIZE,
    VLM_MAX_NEW_TOKENS,
    VLM_MODEL,
    VLM_PROGRESS_EVERY,
    VLM_REVISION,
    VOCAB_PROMPT_TOP_N,
)
from avo_llm1.images import load_rgb_image, prefetch_images
from avo_llm1.labeling import label_gazetteer
from avo_llm1.prompts import labeling_vocab_hint, vocab_ranks_from_train
from avo_llm1.vocab import Vocabs, normalize_prediction

Labels = dict[str, dict[str, list[str]]]


def _parse_json_slots(raw: str, vocabs: Vocabs, fallback: dict[str, list[str]]) -> dict[str, list[str]]:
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
    return (
        f"{media}{strict}"
        "Верни один JSON-объект со всеми слотами "
        f"{list(SLOTS)}. Словарь: {json.dumps(hint, ensure_ascii=False)}\n"
        f"title: {row['title']}\ndescription: {row['description']}\n"
    )


class StubVLM:
    """Заглушка без GPU: текстовый газетир (FAST_MODE)."""

    name = "stub_vlm"

    def unload(self) -> None:
        pass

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
        del reference_mode, purpose, prompt_id, cache_dir
        return label_gazetteer(cards, vocabs)


class LocalVLM:
    """Qwen2-VL-2B: фото + текст, кэш по (card_id, prompt_id, режим)."""

    def __init__(
        self,
        model_name: str = VLM_MODEL,
        revision: str = VLM_REVISION,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        self._model = None
        self._processor = None
        self._device = device
        self._cache: dict[tuple[str, str, bool], str] = {}

    def unload(self) -> None:
        self._model = None
        self._processor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        device = self._device
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self._processor = AutoProcessor.from_pretrained(
            self.model_name,
            revision=self.revision,
        )
        self._model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.model_name,
            revision=self.revision,
            torch_dtype=dtype,
            device_map="auto" if device.startswith("cuda") else None,
        )
        if not device.startswith("cuda"):
            self._model.to(device)

    def _generate_one(
        self,
        image,
        prompt: str,
        max_new_tokens: int,
    ) -> str:
        self._ensure_loaded()
        assert self._processor is not None and self._model is not None
        content = []
        if image is not None:
            content.append({"type": "image", "image": image})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self._processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._processor(
            text=[text],
            images=[image] if image is not None else None,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self._model.device)
        with torch.no_grad():
            ids = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        trimmed = ids[:, inputs.input_ids.shape[1]:]
        out = self._processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return str(out[0])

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
        ranks = vocab_ranks_from_train(cards, vocabs)
        paths = prefetch_images(cards, cache_dir)
        fallback_all = label_gazetteer(cards, vocabs)
        result: Labels = {}
        card_ids = [str(row["id"]) for _, row in cards.iterrows()]
        total = len(card_ids)
        for idx, (_, row) in enumerate(cards.iterrows()):
            cid = str(row["id"])
            key = (cid, prompt_id, reference_mode)
            if key in self._cache:
                raw = self._cache[key]
            else:
                path = paths.get(cid)
                image = load_rgb_image(path)
                prompt = _build_prompt(
                    row,
                    vocabs,
                    ranks,
                    reference_mode=reference_mode,
                    has_image=image is not None,
                )
                raw = self._generate_one(
                    image,
                    prompt,
                    VLM_MAX_NEW_TOKENS,
                )
                self._cache[key] = raw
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
        return result


def make_vlm(*, use_gpu: bool, vocabs: Vocabs, cards_by_id: dict) -> StubVLM | LocalVLM:
    """Фабрика: GPU — LocalVLM, иначе заглушка."""
    del vocabs, cards_by_id
    if use_gpu and torch.cuda.is_available():
        return LocalVLM()
    return StubVLM()