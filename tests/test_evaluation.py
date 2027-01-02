"""Тесты метрики mean per-slot set micro-F1."""

import pandas as pd

from avo_llm1.evaluation import kaggle_style_score, per_slot_f1
from tests.fixtures import kaggle_metric  # noqa: E402


def test_exact_match_f1_one():
    ref = {"1": {"colors": ["черный"], "materials": [], "length": [],
                 "size": [], "category": [], "pattern": [], "occasion": [],
                 "season": [], "brand": [], "heel": [], "fit": []}}
    pred = {"1": {**ref["1"]}}
    _, mean = per_slot_f1(ref, pred, slots=["colors"])
    assert mean == 1.0


def test_partial_match():
    ref = {"1": {s: [] for s in pred_slots()}}
    ref["1"]["colors"] = ["черный", "белый"]
    pred = {"1": {s: [] for s in pred_slots()}}
    pred["1"]["colors"] = ["черный"]
    rows, mean = per_slot_f1(ref, pred, slots=["colors"])
    assert rows[0].tp == 1
    assert rows[0].fn == 1
    assert 0 < mean < 1


def test_order_invariant():
    ref = {"1": {s: [] for s in pred_slots()}}
    ref["1"]["materials"] = ["хлопок", "шерсть"]
    pred = {"1": {s: [] for s in pred_slots()}}
    pred["1"]["materials"] = ["шерсть", "хлопок"]
    _, mean = per_slot_f1(ref, pred, slots=["materials"])
    assert mean == 1.0


def test_empty_lists():
    empty = {s: [] for s in pred_slots()}
    ref = {"1": empty.copy()}
    pred = {"1": empty.copy()}
    _, mean = per_slot_f1(ref, pred, slots=["colors"])
    assert mean == 0.0


def test_matches_kaggle_metric_fixture():
    solution = pd.DataFrame(
        [
            {
                "id": "a",
                "colors": '["черный"]',
                "materials": "[]",
                "length": "[]",
                "size": "[]",
                "category": "[]",
                "pattern": "[]",
                "occasion": "[]",
                "season": "[]",
                "brand": "[]",
                "heel": "[]",
                "fit": "[]",
            }
        ]
    )
    submission = solution.copy()
    ours = kaggle_style_score(
        solution.to_dict("records"),
        submission.to_dict("records"),
    )
    theirs = kaggle_metric.score(solution, submission)
    assert abs(ours - theirs) < 1e-9


def pred_slots():
    return [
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
