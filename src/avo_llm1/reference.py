"""Прокси-эталон для локальной оценки (близко к vision-LLM + vocabs)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from avo_llm1.config import SLOTS
from avo_llm1.grounding import GROUNDING_RULE_NOTE, ground_labels
from avo_llm1.labeling import label_llm, label_regex
from avo_llm1.vocab import Vocabs, normalize_prediction

Labels = dict[str, dict[str, list[str]]]

# Узкие regex-слоты с высокой точностью; не используются для выбора baseline.
HIGH_PRECISION_RULE_SLOTS = ("size", "length", "heel")

REFERENCE_LIMITATION = (
    "Эталон dev/holdout — VLM (фото+текст) с клиппингом по vocabs.json. "
    "Это прокси разметки скрытого test (vision-LLM), не золото. "
    "Текстовый прокси (LLM+grounding) остаётся для сравнения в §6."
)

TEXT_REFERENCE_LIMITATION = (
    "Текстовый эталон: LLM+grounding только по title/description. "
    "Завышает газетир относительно LB; см. VLM-эталон."
)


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
