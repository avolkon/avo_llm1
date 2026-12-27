"""Эталонная метрика соревнования (копия для тестов до загрузки данных)."""

from __future__ import annotations

import json


SLOTS = [
    "colors",
    "materials",
    "length",
    "size",
    "category",
    "pattern",
    "occasion",
    "season",
    "brand",
    "heel",
    "fit",
]


def _parse_cell(value: str) -> set[str]:
    if value is None:
        return set()
    text = str(value).strip()
    if not text:
        return set()
    data = json.loads(text)
    return set(str(x) for x in data)


def score(solution, submission, row_id_column_name: str = "id") -> float:
    """Mean per-slot set micro-F1 (как в описании соревнования)."""
    slot_scores: list[float] = []
    for slot in SLOTS:
        tp = fp = fn = 0
        for idx in range(len(solution)):
            gold = _parse_cell(solution.iloc[idx][slot])
            pred = _parse_cell(submission.iloc[idx][slot])
            tp += len(gold & pred)
            fp += len(pred - gold)
            fn += len(gold - pred)
        denom = 2 * tp + fp + fn
        f1 = (2 * tp / denom) if denom else 0.0
        slot_scores.append(f1)
    return sum(slot_scores) / len(slot_scores)
