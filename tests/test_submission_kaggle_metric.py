"""Формат сабмита и сверка с official kaggle_metric."""

from pathlib import Path

import pandas as pd
import pytest

from avo_llm1.data import load_data
from avo_llm1.evaluation import (
    kaggle_style_score,
    labels_to_submission_frame,
    official_metric_score,
)
from avo_llm1.kaggle_metric import score as official_score
from avo_llm1.labeling import label_gazetteer
from avo_llm1.submission import (
    SUBMISSION_COLUMNS,
    build_submission,
    check_submission,
    write_submission,
)
from tests.fixtures import kaggle_metric

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "synthetic"


def test_submission_columns_match_sample():
    bundle = load_data(FIXTURE_DIR, allow_download=False, expect_full_size=False)
    assert list(bundle.sample_submission.columns) == SUBMISSION_COLUMNS


def test_roundtrip_json_cells_parseable():
    bundle = load_data(FIXTURE_DIR, allow_download=False, expect_full_size=False)
    labels = label_gazetteer(bundle.test, bundle.vocabs)
    frame = build_submission(bundle.test, labels)
    path = Path("/tmp/test_sub_roundtrip.csv")
    write_submission(frame, path)
    checked = pd.read_csv(path, dtype={"id": str})
    check_submission(
        path,
        checked,
        test=bundle.test,
        vocabs=bundle.vocabs,
        sample=bundle.sample_submission,
    )


def test_official_metric_matches_per_slot_by_id():
    bundle = load_data(FIXTURE_DIR, allow_download=False, expect_full_size=False)
    labels = label_gazetteer(bundle.test, bundle.vocabs)
    sol = labels_to_submission_frame(labels)
    sub = build_submission(bundle.test, labels)
    cols = kaggle_style_score(sol.to_dict("records"), sub.to_dict("records"))
    off = official_metric_score(sol, sub)
    assert abs(cols - off) < 1e-9


def test_shuffled_rows_same_score_with_id_alignment():
    bundle = load_data(FIXTURE_DIR, allow_download=False, expect_full_size=False)
    labels = label_gazetteer(bundle.test, bundle.vocabs)
    sol = build_submission(bundle.test, labels)
    sub = build_submission(bundle.test, labels)
    shuf = sub.sample(frac=1, random_state=7).reset_index(drop=True)
    aligned = official_score(sol, shuf, row_id_column_name="id")
    ili = kaggle_metric.score_row_aligned_iloc(sol, shuf)
    assert aligned > 0.5
    assert ili < aligned - 0.1


def test_check_submission_rejects_wrong_id_order(tmp_path):
    bundle = load_data(FIXTURE_DIR, allow_download=False, expect_full_size=False)
    labels = label_gazetteer(bundle.test, bundle.vocabs)
    frame = build_submission(bundle.test, labels)
    wrong = frame.sample(frac=1, random_state=2).reset_index(drop=True)
    path = tmp_path / "bad.csv"
    wrong.to_csv(path, index=False)
    with pytest.raises(ValueError, match="порядок id"):
        check_submission(
            path,
            wrong,
            test=bundle.test,
            vocabs=bundle.vocabs,
        )