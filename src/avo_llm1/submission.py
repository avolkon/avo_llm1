"""Формирование и проверка файла сабмита."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from avo_llm1.config import SLOTS
from avo_llm1.evaluation import parse_slot_cell
from avo_llm1.vocab import Vocabs, validate_prediction

Labels = dict[str, dict[str, list[str]]]
SUBMISSION_COLUMNS = ["id", *SLOTS]


def build_submission(
    test: pd.DataFrame,
    labels: Labels,
) -> pd.DataFrame:
    """Собирает DataFrame сабмита в формате sample_submission."""
    rows = []
    for _, row in test.iterrows():
        card_id = str(row["id"])
        slots = labels.get(card_id, {s: [] for s in SLOTS})
        entry = {"id": card_id}
        for slot in SLOTS:
            values = slots.get(slot, [])
            entry[slot] = json.dumps(values, ensure_ascii=False)
        rows.append(entry)
    frame = pd.DataFrame(rows, columns=SUBMISSION_COLUMNS)
    return frame


def write_submission(frame: pd.DataFrame, path: Path) -> None:
    """Записывает CSV (полная проверка — через check_submission)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def check_submission(
    path: Path,
    frame: pd.DataFrame | None,
    test: pd.DataFrame | None = None,
    vocabs: Vocabs | None = None,
    sample: pd.DataFrame | None = None,
) -> None:
    """Повторно читает CSV и проверяет схему, id и значения."""
    if frame is None:
        frame = pd.read_csv(path, dtype={"id": str})

    if list(frame.columns) != SUBMISSION_COLUMNS:
        if sample is not None and list(frame.columns) != list(sample.columns):
            raise ValueError(
                "порядок столбцов не совпадает с sample_submission")
        raise ValueError("неверный набор столбцов сабмита")

    if test is not None:
        if len(frame) != len(test):
            raise ValueError("число строк сабмита не совпадает с test.csv")
        if set(frame["id"]) != set(test["id"].astype(str)):
            raise ValueError("множество id не совпадает с test.csv")
    if frame["id"].duplicated().any():
        raise ValueError("в сабмите есть дубликаты id")

    reread = pd.read_csv(path, dtype={"id": str})
    for _, row in reread.iterrows():
        pred = {slot: parse_slot_cell(row[slot]) for slot in SLOTS}
        if vocabs is not None:
            validate_prediction(pred, vocabs)
