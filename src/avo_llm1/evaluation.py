"""Оценка качества извлечения атрибутов."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from avo_llm1.config import SLOTS

CardId = str
Labels = dict[str, dict[str, list[str]]]


@dataclass(frozen=True)
class SlotScores:
    """Показатели одного слота."""

    slot: str
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    support: int


def _safe_f1(tp: int, fp: int, fn: int) -> float:
    """F1 для micro-счётчиков; пустой случай — 0 (проектное допущение)."""
    denom = 2 * tp + fp + fn
    if denom == 0:
        return 0.0
    return 2.0 * tp / denom


def per_slot_f1(
    reference: Labels,
    prediction: Labels,
    slots: Iterable[str] = SLOTS,
) -> tuple[list[SlotScores], float]:
    """Считает micro-F1 по каждому слоту и среднее по слотам."""
    ids = sorted(set(reference) | set(prediction))
    slot_rows: list[SlotScores] = []
    f1_values: list[float] = []

    for slot in slots:
        tp = fp = fn = 0
        support = 0
        for card_id in ids:
            ref_vals = set(reference.get(card_id, {}).get(slot, []))
            pred_vals = set(prediction.get(card_id, {}).get(slot, []))
            support += len(ref_vals)
            tp += len(ref_vals & pred_vals)
            fp += len(pred_vals - ref_vals)
            fn += len(ref_vals - pred_vals)

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = _safe_f1(tp, fp, fn)
        f1_values.append(f1)
        slot_rows.append(
            SlotScores(
                slot=slot,
                tp=tp,
                fp=fp,
                fn=fn,
                precision=precision,
                recall=recall,
                f1=f1,
                support=support,
            )
        )

    mean_f1 = sum(f1_values) / len(f1_values) if f1_values else 0.0
    return slot_rows, mean_f1


def parse_slot_cell(raw: str) -> list[str]:
    """Разбирает ячейку сабмита как JSON-список строк."""
    if raw is None or (isinstance(raw, float) and str(raw) == "nan"):
        return []
    text = str(raw).strip()
    if not text:
        return []
    data = json.loads(text)
    if not isinstance(data, list):
        raise ValueError("ожидался JSON-список")
    return [str(x) for x in data]


def labels_to_submission_frame(
        labels: Labels, slots: Iterable[str] = SLOTS) -> pd.DataFrame:
    """Собирает DataFrame в формате sample_submission из словаря меток."""
    rows = []
    for card_id in sorted(labels):
        entry: dict[str, str] = {"id": str(card_id)}
        for slot in slots:
            values = labels[card_id].get(slot, [])
            entry[slot] = json.dumps(values, ensure_ascii=False)
        rows.append(entry)
    return pd.DataFrame(rows, columns=["id", *slots])


def kaggle_style_score(
    solution_rows: list[dict[str, str]],
    submission_rows: list[dict[str, str]],
    slots: Iterable[str] = SLOTS,
) -> float:
    """Прокси метрики в стиле kaggle_metric.score (на CSV-строках)."""
    ref: Labels = {}
    pred: Labels = {}
    for sol in solution_rows:
        card_id = str(sol["id"])
        ref[card_id] = {}
        for slot in slots:
            ref[card_id][slot] = parse_slot_cell(sol.get(slot, "[]"))
    for sub in submission_rows:
        card_id = str(sub["id"])
        pred[card_id] = {}
        for slot in slots:
            pred[card_id][slot] = parse_slot_cell(sub.get(slot, "[]"))

    _, mean_f1 = per_slot_f1(ref, pred, slots=slots)
    return mean_f1


def official_metric_score(
    solution: pd.DataFrame,
    submission: pd.DataFrame,
) -> float:
    """Считает метрику через kaggle_metric.score по id (как на платформе)."""
    from avo_llm1.kaggle_metric import score

    return float(score(solution, submission, row_id_column_name="id"))


def slot_fill_rates(
        labels: Labels, slots: Iterable[str] = SLOTS) -> dict[str, float]:
    """Доля карточек с хотя бы одним значением в слоте."""
    n = len(labels) or 1
    rates: dict[str, float] = {}
    for slot in slots:
        filled = sum(1 for cid in labels if labels[cid].get(slot))
        rates[slot] = filled / n
    return rates
