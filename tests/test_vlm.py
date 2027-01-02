"""VLM и загрузка фото (заглушка без GPU)."""

from pathlib import Path

import pandas as pd

from avo_llm1.images import photo_coverage_frame
from avo_llm1.reference import build_vlm_proxy_reference
from avo_llm1.vlm import StubVLM

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic"


def test_photo_coverage():
    frame = pd.read_csv(FIXTURE / "train.csv", dtype={"id": str})
    stats = photo_coverage_frame(frame)
    assert stats["rows"] == len(frame)
    assert 0 <= stats["share"] <= 1


def test_stub_vlm_labels():
    frame = pd.read_csv(FIXTURE / "train.csv", nrows=5, dtype={"id": str})
    import json

    vocabs = json.loads((FIXTURE / "vocabs.json").read_text(encoding="utf-8"))
    vlm = StubVLM()
    labels = build_vlm_proxy_reference(
        frame,
        vlm,
        vocabs,
        Path("/tmp/vlm_cache_test"),
    )
    assert set(labels) == set(frame["id"].astype(str))