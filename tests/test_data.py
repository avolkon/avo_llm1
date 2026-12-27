"""Тесты загрузки и разбиения данных."""

from pathlib import Path

import pytest

from avo_llm1.data import load_data, make_splits, resolve_data_dir


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "synthetic"


def test_load_synthetic_bundle():
    bundle = load_data(
        data_dir=FIXTURE_DIR,
        allow_download=False,
        expect_full_size=False,
    )
    assert len(bundle.train) == 160
    assert len(bundle.test) == 12
    assert bundle.source == "local"


def test_splits_disjoint(synthetic_train):
    fit, dev, holdout = make_splits(
        synthetic_train, dev_size=40, holdout_size=40, seed=42
    )
    assert not set(dev["id"]) & set(holdout["id"])
    assert not set(dev["id"]) & set(fit["id"])


def test_no_download_without_token(monkeypatch):
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    with pytest.raises(
        RuntimeError,
        match="KAGGLE_API_TOKEN|не найдены данные",
    ):
        resolve_data_dir(data_dir=None, allow_download=True)


def test_kaggle_input_skips_api(monkeypatch, tmp_path):
    data_dir = FIXTURE_DIR
    path, source = resolve_data_dir(data_dir=data_dir, allow_download=False)
    assert source == "local"

    def fail_api(*_args, **_kwargs):
        raise AssertionError("kaggle api must not be called")

    monkeypatch.setattr("avo_llm1.data._download_via_kaggle_api", fail_api)
    bundle = load_data(data_dir=path, allow_download=False,
                       expect_full_size=False)
    assert bundle.source == "local"
