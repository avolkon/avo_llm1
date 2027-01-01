"""Формирование и проверка файла сабмита."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from avo_llm1.config import SLOTS
from avo_llm1.evaluation import official_metric_score, parse_slot_cell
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
    frame.to_csv(path, index=False)  # submission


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
        expected_ids = test["id"].astype(str).tolist()
        if len(frame) != len(test):
            raise ValueError("число строк сабмита не совпадает с test.csv")
        got_ids = frame["id"].astype(str).tolist()
        if got_ids != expected_ids:
            raise ValueError(
                "порядок id не совпадает с test.csv (сабмит нужно строить "
                "в порядке строк test без перестановки)"
            )
        if set(got_ids) != set(expected_ids):
            raise ValueError("множество id не совпадает с test.csv")
    if frame["id"].duplicated().any():
        raise ValueError("в сабмите есть дубликаты id")

    reread = pd.read_csv(path, dtype={"id": str})
    for _, row in reread.iterrows():
        pred = {slot: parse_slot_cell(row[slot]) for slot in SLOTS}
        if vocabs is not None:
            validate_prediction(pred, vocabs)


def print_submission_check_report(
    path: Path,
    frame: pd.DataFrame,
    test: pd.DataFrame,
    vocabs: Vocabs,
) -> None:
    """Печатает факты успешной проверки сабмита."""
    n_rows = len(frame)
    n_test = len(test)
    ids_match = frame["id"].astype(str).tolist() == test["id"].astype(
        str
    ).tolist()
    json_ok = True
    vocab_ok = True
    for _, row in frame.iterrows():
        pred = {slot: parse_slot_cell(row[slot]) for slot in SLOTS}
        try:
            validate_prediction(pred, vocabs)
        except ValueError:
            vocab_ok = False
            break
        for slot in SLOTS:
            raw = row[slot]
            if not isinstance(raw, str):
                json_ok = False
                break
            try:
                json.loads(raw)
            except json.JSONDecodeError:
                json_ok = False
                break
    print(
        f"check_submission {path.name}: rows={n_rows}, test_rows={n_test}, "
        f"id_order_match={ids_match}, "
        f"all_values_in_vocab={vocab_ok}, json_cells_parseable={json_ok}",
        flush=True,
    )


def score_against_reference_csv(
    reference_csv: Path,
    submission_csv: Path,
) -> float:
    """Официальная метрика на двух CSV в формате сабмита."""
    ref = pd.read_csv(reference_csv, dtype={"id": str})
    sub = pd.read_csv(submission_csv, dtype={"id": str})
    return official_metric_score(ref, sub)
