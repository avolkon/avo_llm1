"""Обёртка локальной языковой модели."""

from __future__ import annotations

import json
from dataclasses import dataclass

from avo_llm1.config import (
    EXTRACT_MAX_NEW_TOKENS,
    LABELING_MAX_NEW_TOKENS,
    LLM_BATCH_SIZE,
    LLM_PROGRESS_EVERY,
)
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


class LocalLLM:
    """Загружает открытую модель и генерирует ответы пакетно."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        revision: str = DEFAULT_REVISION,
        gen_config: GenerationConfig | None = None,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        self.gen_config = gen_config or GenerationConfig()
        self._pipeline = None
        self._device = device
        self._tokenizer = None

    def _ensure_loaded(self) -> None:
        if self._pipeline is not None:
            return
        import torch
        from transformers import pipeline

        device = self._device
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        device_arg = 0 if device == "cuda" else -1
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

    def generate(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int | None = None,
        purpose: str = "extract",
    ) -> list[str]:
        """Генерирует ответы батчами с прогрессом."""
        if not prompts:
            return []
        self._ensure_loaded()
        assert self._pipeline is not None
        new_tokens = max_new_tokens
        if new_tokens is None:
            if purpose == "labeling":
                new_tokens = LABELING_MAX_NEW_TOKENS
            else:
                new_tokens = self.gen_config.max_new_tokens

        texts: list[str] = []
        total = len(prompts)
        batch_size = LLM_BATCH_SIZE
        for start in range(0, total, batch_size):
            batch = prompts[start:start + batch_size]
            outputs = self._pipeline(
                batch,
                batch_size=len(batch),
                max_new_tokens=new_tokens,
                do_sample=self.gen_config.do_sample,
                temperature=self.gen_config.temperature,
                return_full_text=False,
                padding=True,
            )
            for item in outputs:
                if isinstance(item, list):
                    texts.append(str(item[0].get("generated_text", "")))
                else:
                    texts.append(str(item.get("generated_text", "")))
            done = min(start + len(batch), total)
            if done % LLM_PROGRESS_EVERY == 0 or done == total:
                print(
                    f"llm {purpose} progress {done}/{total}",
                    flush=True,
                )
        return texts


class GazetteerLLM:
    """Заглушка LLM для тестов и запуска без GPU: JSON из газетира."""

    def __init__(self, vocabs: Vocabs, cards_by_id: dict[str, dict]) -> None:
        self.vocabs = vocabs
        self.cards_by_id = cards_by_id
        self._pending_ids: list[str] | None = None

    def set_card_ids(self, card_ids: list[str]) -> None:
        """Задаёт порядок карточек для следующего вызова generate."""
        self._pending_ids = card_ids

    def generate(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int | None = None,
        purpose: str = "extract",
    ) -> list[str]:
        del prompts, max_new_tokens, purpose
        import pandas as pd

        card_ids = self._pending_ids or list(self.cards_by_id.keys())
        self._pending_ids = None
        rows = [
            self.cards_by_id[cid]
            for cid in card_ids
            if cid in self.cards_by_id
        ]
        frame = pd.DataFrame(rows)
        labels = label_gazetteer(frame, self.vocabs)
        return [
            json.dumps(labels[str(row["id"])], ensure_ascii=False)
            for _, row in frame.iterrows()
        ]