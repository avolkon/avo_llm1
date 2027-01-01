"""Метрика kaggle_metric.score (сверка с data/kaggle_metric.py)."""

from __future__ import annotations

import json

import pandas as pd

from avo_llm1.config import SLOTS


def _parse_cell(value: object) -> set[str]:
    """Разбирает JSON-ячейку сабмита."""
    if value is None:
        return set()
    text = str(value).strip()
    if not text:
        return set()
    data = json.loads(text)
    return set(str(x) for x in data)


def score(
    solution: pd.DataFrame,
    submission: pd.DataFrame,
    row_id_column_name: str = "id",
) -> float:
    """Mean per-slot set micro-F1; строки сопоставляются по id."""
    if row_id_column_name:
        sol = solution.set_index(row_id_column_name, drop=False)
        sub = submission.set_index(row_id_column_name, drop=False)
        if len(sol) != len(sub):
            raise ValueError("число строк solution и submission не совпадает")
        missing = sol.index.difference(sub.index)
        if len(missing):
            raise ValueError(f"в submission нет id: {list(missing)[:3]}")
        sub = sub.reindex(sol.index)
    else:
        sol = solution.reset_index(drop=True)
        sub = submission.reset_index(drop=True)
        if len(sol) != len(sub):
            raise ValueError("число строк solution и submission не совпадает")

    slot_scores: list[float] = []
    for slot in SLOTS:
        tp = fp = fn = 0
        for cid in sol.index:
            gold = _parse_cell(sol.loc[cid, slot])
            pred = _parse_cell(sub.loc[cid, slot])
            tp += len(gold & pred)
            fp += len(pred - gold)
            fn += len(gold - pred)
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom else 0.0
        slot_scores.append(f1)
    return sum(slot_scores) / len(slot_scores)
