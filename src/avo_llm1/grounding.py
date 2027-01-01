"""Отсев значений без текстового основания и неприменимых слотов."""

from __future__ import annotations

import re

import pandas as pd

from avo_llm1.config import SLOTS
from avo_llm1.vocab import PROJECT_SYNONYMS, Vocabs, normalize_prediction

Labels = dict[str, dict[str, list[str]]]

FOOTWEAR_KEYWORDS = (
    "туфл",
    "ботин",
    "сапог",
    "кроссов",
    "кед",
    "балетк",
    "босонож",
    "обув",
    "сланц",
    "шлеп",
    "лофер",
    "мокасин",
    "угг",
)

CLOTHING_KEYWORDS = (
    "плать",
    "юбк",
    "свитер",
    "куртк",
    "пальто",
    "рубаш",
    "блуз",
    "пиджак",
    "жакет",
    "кардиган",
    "топ",
    "брюк",
    "джинс",
    "шорт",
    "комбинезон",
    "кофт",
    "худи",
    "тренч",
    "бомбер",
)

JEWELRY_KEYWORDS = (
    "кольц",
    "серьг",
    "браслет",
    "подвес",
    "цеп",
    "кулон",
    "аксессуар",
    "бижутер",
)

GROUNDING_RULE_NOTE = (
    "После LLM значение остаётся только если оно встречается в "
    "title/description (границы слов или синоним из словаря). Слот heel — "
    "только при признаках обуви в тексте; length и fit — не для ювелирных "
    "формулировок и только при признаках одежды. Иначе []."
)


def _ground_text(title: str, description: str) -> str:
    """Ограничивает ответ словарём и текстом карточки."""
    return f"{title} {description}".lower().replace("ё", "е")


def _keyword_hit(text: str, keywords: tuple[str, ...]) -> bool:
    """Ищет ключевое слово в тексте."""
    return any(kw in text for kw in keywords)


def slot_applicable(slot: str, title: str, description: str) -> bool:
    """Слот допустим для карточки по типу товара в тексте."""
    text = _ground_text(title, description)
    if slot == "heel":
        return _keyword_hit(text, FOOTWEAR_KEYWORDS)
    if slot in ("length", "fit"):
        if _keyword_hit(text, JEWELRY_KEYWORDS):
            return False
        return _keyword_hit(text, CLOTHING_KEYWORDS)
    return True


def _ground_word_hits(text: str, token: str) -> bool:
    """Сопоставляет слова со словарём."""
    pattern = rf"(?<!\w){re.escape(token.lower())}(?!\w)"
    return re.search(pattern, text, re.I) is not None


def value_has_text_evidence(
    slot: str,
    value: str,
    title: str,
    description: str,
    vocabs: Vocabs,
) -> bool:
    """Проверяет, что каноническое значение опирается на текст."""
    raw_text = _ground_text(title, description)
    if _ground_word_hits(raw_text, value):
        return True
    for alias, canonical in PROJECT_SYNONYMS.get(slot, {}).items():
        if canonical == value and _ground_word_hits(raw_text, alias):
            return True
    for other in vocabs.get(slot, []):
        if other != value:
            continue
        if _normalize_token(other) == _normalize_token(value):
            if _ground_word_hits(raw_text, other):
                return True
    return False


def _normalize_token(token: str) -> str:
    """Нормализует токен."""
    return token.strip().lower().replace("ё", "е")


def ground_card_slots(
    card_id: str,
    slots: dict[str, list[str]],
    row: pd.Series,
    vocabs: Vocabs,
) -> dict[str, list[str]]:
    """Grounding по всем слотам карточки."""
    title = str(row.get("title", ""))
    description = str(row.get("description", ""))
    grounded: dict[str, list[str]] = {s: [] for s in SLOTS}
    for slot in SLOTS:
        if not slot_applicable(slot, title, description):
            continue
        for val in slots.get(slot, []):
            if value_has_text_evidence(slot, val, title, description, vocabs):
                grounded[slot].append(val)
    return normalize_prediction(grounded, vocabs)


def ground_labels(
    labels: Labels,
    cards: pd.DataFrame,
    vocabs: Vocabs,
) -> Labels:
    """Фильтрует разметку по текстовому основанию и применимости слота."""
    index = cards.set_index(cards["id"].astype(str))
    out: Labels = {}
    for card_id, slots in labels.items():
        if card_id not in index.index:
            out[card_id] = normalize_prediction(
                {s: [] for s in SLOTS}, vocabs
            )
            continue
        out[card_id] = ground_card_slots(
            card_id, slots, index.loc[card_id], vocabs
        )
    return out
