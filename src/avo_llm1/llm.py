"""Локальная текстовая LLM (Qwen2.5-1.5B) для разметки и извлечения."""

from __future__ import annotations

import json
from dataclasses import dataclass

from avo_llm1.config import (
    EXTRACT_MAX_NEW_TOKENS,
    LABELING_MAX_NEW_TOKENS,
    LLM_BATCH_SIZE,
    LLM_PROGRESS_EVERY,
)
from avo_llm1.config import configure_hf_progress_bars
from avo_llm1.devices import pick_llm_device, release_cuda_memory
from avo_llm1.labeling import label_gazetteer
from avo_llm1.vocab import Vocabs

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_REVISION = "main"


@dataclass
class GenerationConfig:
    """Настройки генерации LLM."""

    max_new_tokens: int = EXTRACT_MAX_NEW_TOKENS
    do_sample: bool = False
    temperature: float = 0.0
    top_p: float = 1.0


class LocalLLM:
    """Загружает открытую модель и генерирует ответы пакетно."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        revision: str = DEFAULT_REVISION,
        gen_config: GenerationConfig | None = None,
        device: str | None = None,
    ) -> None:
        """Модель, ревизия, параметры генерации и устройство."""
        self.model_name = model_name
        self.revision = revision
        self.gen_config = gen_config or GenerationConfig()
        self._pipeline = None
        self._device = device
        self._tokenizer = None
        self._cache: dict[tuple[str, str, tuple], str] = {}
        self._pending_ids: list[str] | None = None

    def set_card_ids(self, card_ids: list[str]) -> None:
        """Связывает следующий вызов generate с id карточек (для кэша)."""
        self._pending_ids = card_ids

    def unload(self) -> None:
        """Выгружает модель из памяти."""
        self._pipeline = None
        self._tokenizer = None
        release_cuda_memory()

    def _ensure_loaded(self) -> None:
        """Ленивая загрузка pipeline text-generation на GPU или CPU."""
        if self._pipeline is not None:
            return
        configure_hf_progress_bars()
        import torch
        from transformers import pipeline

        device = self._device or pick_llm_device()
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        if device.startswith("cuda:"):
            device_arg = int(device.split(":")[-1])
        elif device == "cuda":
            device_arg = 0
        else:
            device_arg = -1
        self._pipeline = pipeline(
            "text-generation",
            model=self.model_name,
            revision=self.revision,
            torch_dtype=dtype,
            device=device_arg,
        )
        tokenizer = self._pipeline.tokenizer
        self._tokenizer = tokenizer
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

    def _settings_tuple(
        self,
        purpose: str,
        new_tokens: int,
    ) -> tuple:
        """Ключ кэша: назначение, лимит токенов и параметры сэмплирования."""
        return (
            purpose,
            new_tokens,
            self.gen_config.do_sample,
            self.gen_config.temperature,
            self.gen_config.top_p,
        )

    def _run_batch(self, batch: list[str], new_tokens: int) -> list[str]:
        """Генерирует продолжения для списка промптов одним вызовом модели."""
        self._ensure_loaded()
        assert self._pipeline is not None
        gen_kw: dict = {
            "max_new_tokens": new_tokens,
            "do_sample": self.gen_config.do_sample,
            "temperature": self.gen_config.temperature,
            "return_full_text": False,
            "padding": True,
        }
        if self.gen_config.do_sample:
            gen_kw["top_p"] = self.gen_config.top_p
        outputs = self._pipeline(
            batch,
            batch_size=len(batch),
            **gen_kw,
        )
        texts: list[str] = []
        for item in outputs:
            if isinstance(item, list):
                texts.append(str(item[0].get("generated_text", "")))
            else:
                texts.append(str(item.get("generated_text", "")))
        return texts

    def generate(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int | None = None,
        purpose: str = "extract",
        prompt_id: str = "default",
    ) -> list[str]:
        """Генерирует ответы батчами с кэшем и прогрессом."""
        return _llm_generate(
            self,
            prompts,
            max_new_tokens=max_new_tokens,
            purpose=purpose,
            prompt_id=prompt_id,
        )


def _llm_generate(
    llm: LocalLLM,
    prompts: list[str],
    *,
    max_new_tokens: int | None = None,
    purpose: str = "extract",
    prompt_id: str = "default",
) -> list[str]:
    """Пакетная генерация с кэшем (вынесено из LocalLLM для компактности)."""
    if not prompts:
        return []
    new_tokens = max_new_tokens
    if new_tokens is None:
        if purpose == "labeling":
            new_tokens = LABELING_MAX_NEW_TOKENS
        else:
            new_tokens = llm.gen_config.max_new_tokens

    settings = llm._settings_tuple(purpose, new_tokens)
    card_ids = llm._pending_ids or [str(i) for i in range(len(prompts))]
    llm._pending_ids = None

    out: list[str | None] = [None] * len(prompts)
    pending: list[tuple[int, tuple[str, str, tuple], str]] = []
    for idx, (prompt, cid) in enumerate(zip(prompts, card_ids)):
        key = (cid, prompt_id, settings)
        if key in llm._cache:
            out[idx] = llm._cache[key]
        else:
            pending.append((idx, key, prompt))

    total = len(prompts)
    done_cached = total - len(pending)
    if done_cached and done_cached % LLM_PROGRESS_EVERY == 0:
        print(
            f"llm {purpose} progress {done_cached}/{total} (cache)",
            flush=True,
        )

    batch_size = LLM_BATCH_SIZE
    for start in range(0, len(pending), batch_size):
        chunk = pending[start:start + batch_size]
        batch_prompts = [p for _, _, p in chunk]
        texts = llm._run_batch(batch_prompts, new_tokens)
        for (idx, key, _), text in zip(chunk, texts):
            llm._cache[key] = text
            out[idx] = text
        done = done_cached + min(start + len(chunk), len(pending))
        if done % LLM_PROGRESS_EVERY == 0 or done == total:
            print(
                f"llm {purpose} progress {done}/{total}",
                flush=True,
            )

    return [text if text is not None else "" for text in out]


class GazetteerLLM:
    """Заглушка LLM для тестов и запуска без GPU: JSON из газетира."""

    def __init__(self, vocabs: Vocabs, cards_by_id: dict[str, dict]) -> None:
        """Словарь и таблица карточек для имитации ответов LLM."""
        self.vocabs = vocabs
        self.cards_by_id = cards_by_id
        self._pending_ids: list[str] | None = None
        self._cache: dict[tuple[str, str, tuple], str] = {}

    def set_card_ids(self, card_ids: list[str]) -> None:
        """Задаёт порядок карточек для следующего вызова generate."""
        self._pending_ids = card_ids

    def generate(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int | None = None,
        purpose: str = "extract",
        prompt_id: str = "default",
    ) -> list[str]:
        """JSON-метки газетира вместо генерации (для тестов без GPU)."""
        del max_new_tokens
        import pandas as pd

        settings = (purpose, 0, False, 0.0)
        card_ids = self._pending_ids or [str(i) for i in range(len(prompts))]
        self._pending_ids = None
        out: list[str | None] = [None] * len(card_ids)
        need_rows: list[dict] = []
        need_idx: list[int] = []
        for i, cid in enumerate(card_ids):
            key = (cid, prompt_id, settings)
            if key in self._cache:
                out[i] = self._cache[key]
            elif cid in self.cards_by_id:
                need_rows.append(self.cards_by_id[cid])
                need_idx.append(i)

        if need_rows:
            frame = pd.DataFrame(need_rows)
            labels = label_gazetteer(frame, self.vocabs)
            for row_i, (_, row) in enumerate(frame.iterrows()):
                cid = str(row["id"])
                payload = json.dumps(labels[cid], ensure_ascii=False)
                key = (cid, prompt_id, settings)
                self._cache[key] = payload
                out[need_idx[row_i]] = payload

        return [x if x is not None else "{}" for x in out]
