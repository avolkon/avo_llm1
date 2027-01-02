"""Исследовательский анализ карточек товаров и словаря."""

from __future__ import annotations

import re
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd

from avo_llm1.config import SLOTS
from avo_llm1.vocab import Vocabs


def describe_cards(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Сводная таблица структуры карточек train и test."""
    rows = []
    for name, frame in ("train", train), ("test", test):
        desc = frame["description"].astype(str).str.strip()
        rows.append(
            {
                "выборка": name,
                "строк": len(frame),
                "уникальных_id": frame["id"].nunique(),
                "пустых_title": int(
                    (frame["title"].astype(str).str.strip() == "").sum()
                ),
                "пустых_description": int((desc == "").sum()),
                "доля_пустого_description": round(
                    (desc == "").mean(), 4
                ),
                "пустых_photo_url": int(
                    (frame["photo_url"].astype(str).str.strip() == "").sum()
                ),
                "средняя_длина_title": round(
                    frame["title"].astype(str).str.len().mean(), 1
                ),
                "средняя_длина_description": round(
                    frame["description"].astype(str).str.len().mean(), 1
                ),
            }
        )
    return pd.DataFrame(rows)


def plot_text_length_distribution(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    bins: int = 40,
) -> plt.Figure:
    """Гистограммы длин title и description для train и test."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, col, title in (
        (axes[0], "title", "Длина title"),
        (axes[1], "description", "Длина description"),
    ):
        train_len = train[col].astype(str).str.len()
        test_len = test[col].astype(str).str.len()
        ax.hist(
            train_len,
            bins=bins,
            alpha=0.6,
            label=f"train (n={len(train)})",
            density=True,
        )
        ax.hist(
            test_len,
            bins=bins,
            alpha=0.6,
            label=f"test (n={len(test)})",
            density=True,
        )
        ax.set_title(title)
        ax.set_xlabel("символов")
        ax.legend()
    fig.tight_layout()
    return fig


def slot_mention_coverage(train: pd.DataFrame, vocabs: Vocabs) -> pd.DataFrame:
    """Доля карточек train с хотя бы одним упоминанием слота в тексте."""
    text_series = (
        train["title"].astype(str) + " " + train["description"].astype(str)
    ).str.lower()
    rows = []
    n = len(train)
    for slot in SLOTS:
        hit = 0
        for token in vocabs.get(slot, []):
            pattern = rf"(?<!\w){re.escape(token.lower())}(?!\w)"
            hit |= text_series.str.contains(pattern, regex=True)
        rows.append(
            {
                "слот": slot,
                "карточек_с_упоминанием": int(hit.sum()),
                "доля": round(hit.mean(), 4) if n else 0.0,
            }
        )
    return pd.DataFrame(rows)


def plot_slot_mention_coverage(
    train: pd.DataFrame,
    vocabs: Vocabs,
) -> plt.Figure:
    """Столбчатая диаграмма покрытия слотов упоминаниями в тексте."""
    frame = slot_mention_coverage(train, vocabs)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(frame["слот"], frame["доля"])
    ax.set_ylabel("доля карточек")
    ax.set_title("Упоминания словаря в тексте train (не разметка)")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    return fig


def sample_cards_table(frame: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Случайные примеры карточек для ручного просмотра."""
    sample = frame.sample(n=min(n, len(frame)), random_state=42)
    return sample[
        ["id", "title", "description", "photo_url"]
    ].reset_index(drop=True)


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
            rows.append(
                {
                    "slot": slot,
                    "value": token,
                    "mentions_in_train": count,
                }
            )
    return pd.DataFrame(rows)
