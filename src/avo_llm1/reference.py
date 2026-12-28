"""Прокси-эталон для локальной оценки (близко к vision-LLM + vocabs)."""

from __future__ import annotations

import pandas as pd

from avo_llm1.config import SLOTS
from avo_llm1.labeling import label_llm, label_regex
from avo_llm1.vocab import Vocabs, normalize_prediction

Labels = dict[str, dict[str, list[str]]]

# Узкие regex-слоты с высокой точностью; не используются для выбора baseline.
HIGH_PRECISION_RULE_SLOTS = ("size", "length", "heel")

REFERENCE_LIMITATION = (
    "Эталон dev/holdout — разметка локальной LLM (один промпт, нормализация "
    "по vocabs.json) с дополнением regex для слотов size/length/heel. "
    "Он не совпадает с газетиром и TF-IDF, но совпадает с семейством "
    "LLM-извлекателей; к скрытому тесту (vision-LLM) это лишь приближение."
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
    )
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
    return ref