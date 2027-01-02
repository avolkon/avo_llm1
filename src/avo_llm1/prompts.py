"""Промпты LLM: группы слотов и усечение словаря для промпта."""

from __future__ import annotations

import re
from collections import Counter

import pandas as pd

from avo_llm1.config import SLOTS, VOCAB_PROMPT_TOP_N
from avo_llm1.vocab import Vocabs

# Проектное разбиение слотов для коротких промптов извлечения.
EXTRACT_SLOT_GROUPS: list[tuple[str, tuple[str, ...]]] = [
    ("appearance", ("colors", "materials", "pattern")),
    ("shape", ("length", "size", "fit", "heel")),
    ("meta", ("category", "occasion", "season", "brand")),
]


def vocab_ranks_from_train(
        train: pd.DataFrame, vocabs: Vocabs) -> dict[str, list[str]]:
    """Ранжирует значения слота по упоминаниям в train, затем остальные."""
    text_series = (
        train["title"].astype(str) + " " + train["description"].astype(str)
    ).str.lower()
    ranked: dict[str, list[str]] = {slot: [] for slot in SLOTS}
    for slot in SLOTS:
        counts: Counter[str] = Counter()
        for token in vocabs.get(slot, []):
            pattern = rf"(?<!\w){re.escape(token.lower())}(?!\w)"
            counts[token] = int(
                text_series.str.contains(pattern, regex=True).sum()
            )
        ordered = [t for t, _ in counts.most_common()]
        for token in vocabs.get(slot, []):
            if token not in ordered:
                ordered.append(token)
        ranked[slot] = ordered
    return ranked


def compact_vocab_slice(
    vocabs: Vocabs,
    ranks: dict[str, list[str]],
    slots: tuple[str, ...] | list[str],
    top_n: int = VOCAB_PROMPT_TOP_N,
) -> dict[str, list[str]]:
    """Top-N канонических значений на слот для промпта."""
    result: dict[str, list[str]] = {}
    for slot in slots:
        source = ranks.get(slot, vocabs.get(slot, []))
        result[slot] = list(source[:top_n])
    return result


def labeling_vocab_hint(
    vocabs: Vocabs,
    ranks: dict[str, list[str]],
    top_n: int = 20,
) -> dict[str, list[str]]:
    """Словарь для разметки LLM (все слоты, усечённо)."""
    return compact_vocab_slice(vocabs, ranks, SLOTS, top_n=top_n)
