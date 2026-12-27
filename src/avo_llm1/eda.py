"""Исследовательский анализ карточек товаров и словаря."""

from __future__ import annotations

import re
from collections import Counter

import pandas as pd

from avo_llm1.config import SLOTS
from avo_llm1.vocab import Vocabs


def describe_cards(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Сводная таблица структуры карточек train и test."""
    rows = []
    for name, frame in ("train", train), ("test", test):
        rows.append(
            {
                "split": name,
                "rows": len(frame),
                "id_unique": frame["id"].nunique(),
                "title_empty": int(
                    (frame["title"].astype(str).str.strip() == "").sum()
                ),
                "description_empty": int(
                    (frame["description"].astype(str).str.strip() == "").sum()
                ),
                "photo_empty": int(
                    (frame["photo_url"].astype(str).str.strip() == "").sum()
                ),
                "title_len_mean": frame["title"].astype(str).str.len().mean(),
                "description_len_mean": frame["description"]
                .astype(str)
                .str.len()
                .mean(),
            }
        )
    return pd.DataFrame(rows)


def describe_vocabs(vocabs: Vocabs) -> pd.DataFrame:
    """Число значений в каждом слоте и пересечения между слотами."""
    rows = []
    values_per_slot = {slot: set(vocabs.get(slot, [])) for slot in SLOTS}
    for slot in SLOTS:
        values = values_per_slot[slot]
        overlap = 0
        for other in SLOTS:
            if other == slot:
                continue
            overlap += len(values & values_per_slot[other])
        rows.append(
            {
                "slot": slot,
                "n_values": len(values),
                "overlap_other_slots": overlap,
            }
        )
    return pd.DataFrame(rows)


def vocab_mention_counts(train: pd.DataFrame, vocabs: Vocabs) -> pd.DataFrame:
    """Частота упоминаний словарных значений в тексте train."""
    text_series = (
        train["title"].astype(str) + " " + train["description"].astype(str)
    ).str.lower()
    rows = []
    for slot in SLOTS:
        counter: Counter[str] = Counter()
        for token in vocabs.get(slot, []):
            pattern = rf"(?<!\w){re.escape(token.lower())}(?!\w)"
            count = int(text_series.str.contains(pattern, regex=True).sum())
            counter[token] = count
        for token, count in counter.most_common(10):
            rows.append({"slot": slot, "value": token,
                        "mentions_in_train": count})
    return pd.DataFrame(rows)
