"""Реэкспорт метрики соревнования для тестов."""

from avo_llm1.kaggle_metric import score, _parse_cell  # noqa: F401
from avo_llm1.config import SLOTS

import pandas as pd


def score_row_aligned_iloc(solution: pd.DataFrame, submission: pd.DataFrame) -> float:
    """Сравнение по номеру строки без id (для регрессионных тестов)."""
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
        f1 = (2.0 * tp / denom) if denom else 0.0
        slot_scores.append(f1)
    return sum(slot_scores) / len(slot_scores)