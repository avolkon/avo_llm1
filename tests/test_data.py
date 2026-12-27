"""Тесты загрузки и разбиения данных."""

import shutil
from pathlib import Path

import pytest

from avo_llm1.config import COMPETITION
import avo_llm1.data as data_mod
from avo_llm1.data import (
    REQUIRED_FILES,
    _find_kaggle_data_dir,
    load_data,
    make_splits,
    resolve_data_dir,
)


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "synthetic"


def _install_kaggle_input_tree(tmp_path: Path, source: Path) -> Path:
    """Имитация Kaggle: два пути, второй — симлинк на первый."""
    base = tmp_path / "kaggle" / "input"
    canonical = base / COMPETITION
    canonical.mkdir(parents=True)
    for name in REQUIRED_FILES:
        shutil.copy(source / name, canonical / name)
    alt = base / "competitions" / COMPETITION
    alt.parent.mkdir(parents=True, exist_ok=True)
    alt.symlink_to(canonical, target_is_directory=True)
    return base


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
    monkeypatch.setattr(
        "avo_llm1.data.KAGGLE_INPUT_DIR",
        Path("/nonexistent/kaggle/input"),
    )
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
    bundle = load_data(
        data_dir=path,
        allow_download=False,
        expect_full_size=False,
    )
    assert bundle.source == "local"


def test_kaggle_duplicate_paths_symlink(monkeypatch, tmp_path, capsys):
    """Два пути Kaggle с одним realpath — без ошибки."""
    base = _install_kaggle_input_tree(tmp_path, FIXTURE_DIR)
    monkeypatch.setattr("avo_llm1.data.KAGGLE_INPUT_DIR", base)

    chosen = _find_kaggle_data_dir()
    assert chosen is not None
    assert chosen.is_dir()

    discovery = data_mod.LAST_KAGGLE_DATA_DISCOVERY
    assert len(discovery["candidates_raw"]) >= 2
    assert len(discovery["candidates_unique"]) == 1
    assert discovery["chosen"] == str(chosen)

    out = capsys.readouterr().out
    assert "kaggle_data_chosen:" in out

    path, source = resolve_data_dir(data_dir=None, allow_download=False)
    assert source == "kaggle_input"
    bundle = load_data(
        data_dir=path,
        allow_download=False,
        expect_full_size=False,
    )
    assert len(bundle.train) == 160
