"""Прокси-эталон для локальной оценки (близко к vision-LLM + vocabs)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from avo_llm1.config import SLOTS
from avo_llm1.grounding import GROUNDING_RULE_NOTE, ground_labels
from avo_llm1.labeling import label_llm, label_regex
from avo_llm1.vocab import Vocabs, normalize_prediction

Labels = dict[str, dict[str, list[str]]]

HIGH_PRECISION_RULE_SLOTS = ("size", "length", "heel")

REFERENCE_VLM_NOTE = (
    "Эталон: VLM по photo_url (при сбое фото — только текст), значения из "
    "vocabs.json. Прокси скрытой разметки test. Эталон dev/holdout строит "
    "та же Qwen2-VL-2B-Instruct, что и извлекатель vlm_photo_text "
    "(другой prompt_id и reference_mode) — его dev/holdout F1 завышены."
)

REFERENCE_TEXT_NOTE = (
    "Текстовый эталон: LLM по title/description + grounding по тексту, "
    "опционально ∪ regex на слотах size/length/heel."
)


def print_reference_info(kind: str) -> None:
    """Печатает факты об эталоне (без интерпретации метрик)."""
    if kind == "vlm":
        print(REFERENCE_VLM_NOTE, flush=True)
    elif kind == "text":
        print(REFERENCE_TEXT_NOTE, flush=True)
        print(GROUNDING_RULE_NOTE, flush=True)
    else:
        print(f"reference_kind={kind}", flush=True)


REFERENCE_LIMITATION = REFERENCE_VLM_NOTE


def build_vlm_proxy_reference(
    cards: pd.DataFrame,
    vlm,
    vocabs: Vocabs,
    cache_dir: Path,
) -> Labels:
    """Прокси-эталон: VLM по фото и тексту, значения из vocabs."""
    return vlm.label_cards(
        cards,
        vocabs,
        cache_dir,
        reference_mode=True,
        purpose="reference",
        prompt_id="vlm_reference",
    )


def build_llm_proxy_reference(
    cards: pd.DataFrame,
    llm,
    vocabs: Vocabs,
    vocab_ranks: dict[str, list[str]] | None = None,
    *,
    merge_regex: bool = True,
) -> Labels:
    """Эталон: LLM по всем слотам; опционально ∪ regex на формальных слотах."""
    ref = label_llm(
        cards,
        llm,
        vocabs,
        max_cards=len(cards),
        vocab_ranks=vocab_ranks,
        reference_mode=True,
    )
    ref = ground_labels(ref, cards, vocabs)
    if not merge_regex:
        return ref
    regex = label_regex(cards, vocabs)
    for card_id in ref:
        slots = {s: list(ref[card_id].get(s, [])) for s in SLOTS}
        for slot in HIGH_PRECISION_RULE_SLOTS:
            merged = set(slots[slot]) | set(
                regex.get(card_id, {}).get(slot, [])
            )
            slots[slot] = sorted(merged)
        ref[card_id] = normalize_prediction(slots, vocabs)
    return ground_labels(ref, cards, vocabs)