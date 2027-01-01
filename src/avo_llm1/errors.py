"""Анализ ошибок по каждому слоту."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from avo_llm1.evaluation import per_slot_f1
from avo_llm1.grounding import value_has_text_evidence
from avo_llm1.vocab import Vocabs, PROJECT_SYNONYMS

Labels = dict[str, dict[str, list[str]]]


@dataclass
class ErrorExample:
    """Пример ошибки для разбора."""

    card_id: str
    title: str
    missed: list[str]
    extra: list[str]
    reason: str


def analyze_errors(
    cards: pd.DataFrame,
    reference: Labels,
    prediction: Labels,
    max_examples_per_slot: int = 2,
    max_examples_total: int = 15,
    vocabs: Vocabs | None = None,
) -> dict[str, dict]:
    """Возвращает метрики и примеры ошибок по каждому из 11 слотов."""
    slot_scores, _ = per_slot_f1(reference, prediction)
    card_index = cards.set_index(cards["id"].astype(str))

    report: dict[str, dict] = {}
    shown_total = 0
    for scores in slot_scores:
        slot = scores.slot
        examples: list[ErrorExample] = []
        if scores.fp == 0 and scores.fn == 0:
            report[slot] = {
                "metrics": scores,
                "examples": [],
                "note": "ошибок нет",
            }
            continue

        for card_id in sorted(reference.keys()):
            if shown_total >= max_examples_total:
                break
            if len(examples) >= max_examples_per_slot:
                break
            ref_set = set(reference.get(card_id, {}).get(slot, []))
            pred_set = set(prediction.get(card_id, {}).get(slot, []))
            missed = sorted(ref_set - pred_set)
            extra = sorted(pred_set - ref_set)
            if not missed and not extra:
                continue
            title = ""
            row = None
            if card_id in card_index.index:
                row = card_index.loc[card_id]
                title = str(row["title"])
            reason = _guess_reason(
                slot,
                missed,
                extra,
                row,
                vocabs,
            )
            examples.append(
                ErrorExample(card_id, title, missed, extra, reason)
            )
            shown_total += 1

        report[slot] = {"metrics": scores, "examples": examples, "note": ""}
    return report


def _value_in_text(
    slot: str,
    value: str,
    title: str,
    description: str,
    vocabs: Vocabs | None,
) -> bool:
    """Проверяет, что значение (или синоним) есть в тексте карточки."""
    if vocabs is not None:
        if value_has_text_evidence(slot, value, title, description, vocabs):
            return True
    text = f"{title} {description}".lower().replace("ё", "е")
    token = value.lower().replace("ё", "е")
    if token and token in text:
        return True
    for alias, canonical in PROJECT_SYNONYMS.get(slot, {}).items():
        if canonical != value:
            continue
        if alias.lower().replace("ё", "е") in text:
            return True
    return False


def _guess_reason(
    slot: str,
    missed: list[str],
    extra: list[str],
    row: pd.Series | None,
    vocabs: Vocabs | None,
) -> str:
    """Краткая причина ошибки извлечения."""
    if row is not None and missed:
        title = str(row.get("title", ""))
        description = str(row.get("description", ""))
        for val in missed:
            if _value_in_text(slot, val, title, description, vocabs):
                return (
                    "значение есть в тексте, извлекатель пропустил"
                )
    if row is not None and str(row.get("photo_url", "")).strip() and missed:
        return "возможно атрибут на фото (в тексте значения нет)"
    if missed and extra:
        return "неоднозначная формулировка или ошибка словаря (не установлено)"
    if missed:
        return "пропуск извлечения или редкое значение"
    if extra:
        return "лишнее срабатывание эвристики/модели"
    return "причина не установлена"


def slot_metrics_dataframe(error_report: dict[str, dict]) -> pd.DataFrame:
    """Таблица F1 по всем слотам для отчёта."""
    rows = []
    for slot, payload in error_report.items():
        m = payload["metrics"]
        if hasattr(m, "__dict__"):
            d = m.__dict__
        else:
            d = m
        rows.append(
            {
                "slot": slot,
                "f1": d.get("f1", 0.0),
                "precision": d.get("precision", 0.0),
                "recall": d.get("recall", 0.0),
                "tp": d.get("tp", 0),
                "fp": d.get("fp", 0),
                "fn": d.get("fn", 0),
                "support": d.get("support", 0),
            }
        )
    return pd.DataFrame(rows).sort_values("slot")