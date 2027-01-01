"""Анализ ошибок по каждому слоту."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from avo_llm1.evaluation import per_slot_f1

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
    max_examples: int = 5,
) -> dict[str, dict]:
    """Возвращает метрики и примеры ошибок по каждому из 11 слотов."""
    slot_scores, _ = per_slot_f1(reference, prediction)
    card_index = cards.set_index(cards["id"].astype(str))

    report: dict[str, dict] = {}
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
            ref_set = set(reference.get(card_id, {}).get(slot, []))
            pred_set = set(prediction.get(card_id, {}).get(slot, []))
            missed = sorted(ref_set - pred_set)
            extra = sorted(pred_set - ref_set)
            if not missed and not extra:
                continue
            title = ""
            if card_id in card_index.index:
                title = str(card_index.loc[card_id]["title"])
            reason = _guess_reason(missed, extra, card_index.loc[card_id]
                                   if card_id in card_index.index else None)
            examples.append(
                ErrorExample(card_id, title, missed, extra, reason)
            )
            if len(examples) >= max_examples:
                break

        report[slot] = {"metrics": scores, "examples": examples, "note": ""}
    return report


def _guess_reason(
    missed: list[str],
    extra: list[str],
    row: pd.Series | None,
) -> str:
    """Краткая причина ошибки извлечения."""
    if row is not None and str(row.get("photo_url", "")).strip() and missed:
        return "возможно атрибут на фото (не проверено по изображению)"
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
