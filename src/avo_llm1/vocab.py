"""Приведение атрибутов к закрытому словарю."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from avo_llm1.config import SLOTS

Vocabs = dict[str, list[str]]


@dataclass
class NormalizationLog:
    """Журнал отброшенных и исправленных значений."""

    dropped: list[tuple[str, str, str]] = field(default_factory=list)
    remapped: list[tuple[str, str, str, str]] = field(default_factory=list)


def _normalize_text(value: str) -> str:
    """Нижний регистр, ё→е и схлопывание пробелов для сравнения со словарём."""
    text = value.strip().lower().replace("ё", "е")
    text = re.sub(r"\s+", " ", text)
    return text


def build_lookup(vocabs: Vocabs) -> dict[str, dict[str, str]]:
    """Строит карту нормализованного текста -> канон для каждого слота."""
    lookup: dict[str, dict[str, str]] = {slot: {} for slot in SLOTS}
    for slot in SLOTS:
        for canonical in vocabs.get(slot, []):
            key = _normalize_text(canonical)
            bucket = lookup[slot]
            if key in bucket and bucket[key] != canonical:
                bucket[key] = ""
            else:
                bucket[key] = canonical
    return lookup


# Проектные синонимы: расширяем после просмотра реального vocabs.json.
PROJECT_SYNONYMS: dict[str, dict[str, str]] = {
    "colors": {"чёрный": "черный", "белая": "белый"},
    "materials": {"хлопок 100%": "хлопок"},
    "length": {"миди": "midi"},
    "heel": {"без каблука": "плоский"},
    "occasion": {
        "повседневное": "Повседнев",
        "повседневный": "Повседнев",
        "повседневная": "Повседнев",
    },
}


def normalize_value(
    slot: str,
    raw: str,
    vocabs: Vocabs,
    lookup: dict[str, dict[str, str]] | None = None,
    log: NormalizationLog | None = None,
) -> str | None:
    """Возвращает каноническое значение или None, если сопоставить нельзя."""
    if slot not in vocabs:
        if log is not None:
            log.dropped.append((slot, raw, "неизвестный слот"))
        return None

    allowed = set(vocabs[slot])
    if raw in allowed:
        return raw

    if lookup is None:
        lookup = build_lookup(vocabs)

    synonym = PROJECT_SYNONYMS.get(slot, {}).get(_normalize_text(raw))
    if synonym and synonym in allowed:
        if log is not None:
            log.remapped.append((slot, raw, synonym, "синоним"))
        return synonym

    key = _normalize_text(raw)
    mapped = lookup[slot].get(key)
    if mapped and mapped in allowed:
        if mapped != raw and log is not None:
            log.remapped.append((slot, raw, mapped, "нормализация"))
        return mapped

    if log is not None:
        log.dropped.append((slot, raw, "вне словаря"))
    return None


def normalize_prediction(
    raw: dict[str, list[str]],
    vocabs: Vocabs,
    log: NormalizationLog | None = None,
) -> dict[str, list[str]]:
    """Приводит предсказание по всем слотам к закрытому словарю."""
    lookup = build_lookup(vocabs)
    result: dict[str, list[str]] = {slot: [] for slot in SLOTS}
    order_index = {slot: {v: i for i, v in enumerate(vocabs.get(slot, []))}
                   for slot in SLOTS}

    for key, values in raw.items():
        if key not in result:
            if log is not None:
                for val in values:
                    log.dropped.append((key, val, "неизвестный ключ"))
            continue
        seen: set[str] = set()
        for val in values:
            canon = normalize_value(key, str(val), vocabs, lookup, log)
            if canon and canon not in seen:
                seen.add(canon)
                result[key].append(canon)

    for slot in SLOTS:
        idx = order_index[slot]
        result[slot].sort(key=lambda x: idx.get(x, 10**9))

    return result


def validate_prediction(pred: dict[str, list[str]], vocabs: Vocabs) -> None:
    """Проверяет, что все значения допустимы."""
    for slot in SLOTS:
        allowed = set(vocabs.get(slot, []))
        for val in pred.get(slot, []):
            if val not in allowed:
                raise ValueError(
                    f"значение {val!r} не входит в словарь слота {slot}"
                )
