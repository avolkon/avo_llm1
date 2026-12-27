"""Общие фикстуры pytest."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

FIXTURES = Path(__file__).parent / "fixtures" / "synthetic"


@pytest.fixture(scope="session")
def synthetic_dir(tmp_path_factory) -> Path:
    """Каталог с синтетическими файлами соревнования."""
    target = FIXTURES
    return target


@pytest.fixture(scope="session")
def vocabs(synthetic_dir) -> dict[str, list[str]]:
    with (synthetic_dir / "vocabs.json").open(encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture(scope="session")
def synthetic_train(synthetic_dir) -> pd.DataFrame:
    return pd.read_csv(synthetic_dir / "train.csv", dtype={"id": str})


@pytest.fixture(scope="session")
def synthetic_test(synthetic_dir) -> pd.DataFrame:
    return pd.read_csv(synthetic_dir / "test.csv", dtype={"id": str})
