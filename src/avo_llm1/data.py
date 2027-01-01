"""Загрузка и проверка данных соревнования."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from avo_llm1.config import (
    COMPETITION,
    DATA_MANIFEST,
    KAGGLE_INPUT_DIR,
    KAGGLE_TOKEN_ENV,
    SEED,
)


REQUIRED_FILES = (
    "train.csv",
    "test.csv",
    "vocabs.json",
    "sample_submission.csv",
)

TRAIN_ROWS = 12_000
TEST_ROWS = 400

LAST_KAGGLE_DATA_DISCOVERY: dict[str, object] = {}


@dataclass(frozen=True)
class DataBundle:
    """Набор таблиц и словаря."""

    train: pd.DataFrame
    test: pd.DataFrame
    vocabs: dict[str, list[str]]
    sample_submission: pd.DataFrame
    manifest: list[dict[str, str]]
    source: str


def _sha256(path: Path) -> str:
    """Считает SHA-256 файла."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _directory_has_required_files(directory: Path) -> bool:
    """Проверяет обязательные файлы в каталоге."""
    return directory.is_dir() and all(
        (directory / name).is_file() for name in REQUIRED_FILES
    )


def _kaggle_candidate_rank(path: Path) -> tuple[int, str]:
    """Меньше — выше приоритет при детерминированном выборе."""
    if path.name == COMPETITION:
        if path.parent == KAGGLE_INPUT_DIR:
            tier = 0
        elif (
            path.parent.name == "competitions"
            and path.parent.parent == KAGGLE_INPUT_DIR
        ):
            tier = 1
        else:
            tier = 2
    elif COMPETITION in str(path):
        tier = 3
    else:
        tier = 4
    return tier, str(path)


def _dedupe_paths_by_realpath(paths: list[Path]) -> list[Path]:
    """Убирает дубликаты путей по realpath."""
    unique: dict[str, Path] = {}
    for path in paths:
        key = os.path.realpath(path)
        if key not in unique:
            unique[key] = path
    return list(unique.values())


def _find_kaggle_data_dir() -> Path | None:
    """Ищет данные под Kaggle input; дубликаты (симлинки) — не ошибка."""
    global LAST_KAGGLE_DATA_DISCOVERY

    candidates: list[Path] = [
        KAGGLE_INPUT_DIR / COMPETITION,
        KAGGLE_INPUT_DIR / "competitions" / COMPETITION,
    ]
    if KAGGLE_INPUT_DIR.is_dir():
        for root, _dirs, files in os.walk(KAGGLE_INPUT_DIR):
            if set(REQUIRED_FILES).issubset(set(files)):
                candidates.append(Path(root))

    matched = [p for p in candidates if _directory_has_required_files(p)]
    raw_paths = [str(p) for p in matched]
    if not matched:
        LAST_KAGGLE_DATA_DISCOVERY = {
            "candidates_raw": raw_paths,
            "candidates_unique": [],
            "chosen": None,
        }
        print("kaggle_data_candidates_raw:", raw_paths)
        print("kaggle_data_candidates_unique:", [])
        print("kaggle_data_chosen:", None)
        return None

    unique = _dedupe_paths_by_realpath(matched)
    unique.sort(key=_kaggle_candidate_rank)
    unique_paths = [str(p) for p in unique]
    chosen = unique[0]
    LAST_KAGGLE_DATA_DISCOVERY = {
        "candidates_raw": raw_paths,
        "candidates_unique": unique_paths,
        "chosen": str(chosen),
    }
    print("kaggle_data_candidates_raw:", raw_paths)
    print("kaggle_data_candidates_unique:", unique_paths)
    print("kaggle_data_chosen:", str(chosen))
    return chosen


def _download_via_kaggle_api(target: Path) -> None:
    """Скачивает данные через Kaggle API."""
    token = os.environ.get(KAGGLE_TOKEN_ENV, "").strip()
    if not token:
        raise RuntimeError(
            f"данные не подключены и нет токена в {KAGGLE_TOKEN_ENV}. "
            "Задайте секрет Kaggle или подключите соревнование "
            "в /kaggle/input."
        )

    target.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "kaggle",
        "competitions",
        "download",
        "-c",
        COMPETITION,
        "-p",
        str(target),
    ]
    env = os.environ.copy()
    env[KAGGLE_TOKEN_ENV] = token
    subprocess.run(cmd, check=True, env=env)

    for archive in target.glob("*.zip"):
        shutil.unpack_archive(str(archive), str(target))
        archive.unlink(missing_ok=True)


def resolve_data_dir(
    data_dir: Path | None = None,
    allow_download: bool = True,
) -> tuple[Path, str]:
    """Возвращает каталог с файлами и метку источника."""
    if data_dir is not None:
        data_dir = Path(data_dir)
        if not all((data_dir / f).is_file() for f in REQUIRED_FILES):
            missing = [f for f in REQUIRED_FILES if not (
                data_dir / f).is_file()]
            raise FileNotFoundError(
                f"в {data_dir} нет файлов: {', '.join(missing)}"
            )
        return data_dir, "local"

    kaggle_dir = _find_kaggle_data_dir()
    if kaggle_dir is not None:
        return kaggle_dir, "kaggle_input"

    local = Path("data")
    if all((local / f).is_file() for f in REQUIRED_FILES):
        return local, "local_data"

    if allow_download:
        _download_via_kaggle_api(local)
        if all((local / f).is_file() for f in REQUIRED_FILES):
            return local, "kaggle_api"

    raise RuntimeError(
        "не найдены данные соревнования: подключите /kaggle/input "
        f"или положите файлы в data/, либо задайте {KAGGLE_TOKEN_ENV}."
    )


def _read_csv(path: Path) -> pd.DataFrame:
    """Читает CSV карточек."""
    frame = pd.read_csv(path, dtype={"id": str})
    for col in ("description", "photo_url"):
        if col in frame.columns:
            frame[col] = frame[col].fillna("").astype(str)
    if "title" in frame.columns:
        frame["title"] = frame["title"].fillna("").astype(str)
    return frame


def _check_schema(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Проверяет схему таблицы."""
    expected = ["id", "title", "description", "photo_url"]
    for name, frame in ("train", train), ("test", test):
        missing = [c for c in expected if c not in frame.columns]
        if missing:
            raise ValueError(f"{name}: нет столбцов {missing}")
    if not train["id"].is_unique:
        raise ValueError("train: id не уникальны")
    if not test["id"].is_unique:
        raise ValueError("test: id не уникальны")
    overlap = set(train["id"]) & set(test["id"])
    if overlap:
        raise ValueError("id пересекаются между train и test")


def _check_manifest(manifest_rows: list[dict[str, str]]) -> None:
    """Формирует строки манифеста файлов."""
    if not DATA_MANIFEST:
        return
    for row in manifest_rows:
        name = row["file"]
        if name in DATA_MANIFEST and row["sha256"] != DATA_MANIFEST[name]:
            raise ValueError(
                f"SHA-256 {name} не совпал: ожидался {DATA_MANIFEST[name]}, "
                f"получен {row['sha256']}"
            )


def load_data(
    data_dir: Path | None = None,
    allow_download: bool = True,
    expect_full_size: bool = True,
) -> DataBundle:
    """Загружает train, test, vocabs и sample_submission."""
    directory, source = resolve_data_dir(data_dir, allow_download)

    train = _read_csv(directory / "train.csv")
    test = _read_csv(directory / "test.csv")
    sample = _read_csv(directory / "sample_submission.csv")
    with (directory / "vocabs.json").open(encoding="utf-8") as handle:
        vocabs = json.load(handle)

    _check_schema(train, test)
    if expect_full_size:
        if len(train) != TRAIN_ROWS:
            raise ValueError(f"train: ожидалось {TRAIN_ROWS} строк")
        if len(test) != TEST_ROWS:
            raise ValueError(f"test: ожидалось {TEST_ROWS} строк")

    manifest: list[dict[str, str]] = []
    for fname in REQUIRED_FILES + ("kaggle_metric.py",):
        fpath = directory / fname
        if fpath.is_file():
            manifest.append(
                {
                    "file": fname,
                    "source": source,
                    "rows": str(len(pd.read_csv(fpath)))
                    if fname.endswith(".csv")
                    else "",
                    "sha256": _sha256(fpath),
                }
            )

    _check_manifest(manifest)

    return DataBundle(
        train=train,
        test=test,
        vocabs=vocabs,
        sample_submission=sample,
        manifest=manifest,
        source=source,
    )


def normalized_text_key(row: pd.Series) -> str:
    """Ключ для группировки дубликатов карточек."""
    title = str(row.get("title", "")).strip().lower()
    desc = str(row.get("description", "")).strip().lower()
    return f"{title}\n{desc}"


def make_splits(
    train: pd.DataFrame,
    dev_size: int = 40,
    holdout_size: int = 40,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Разбивает train на fit, dev и holdout без утечек по тексту."""
    keys = train.apply(normalized_text_key, axis=1)
    groups = train.groupby(keys, sort=False)
    group_ids = list(groups.groups.keys())
    rng = pd.Series(range(len(group_ids))).sample(
        frac=1.0, random_state=seed
    ).tolist()
    ordered_groups = [group_ids[i] for i in rng]

    dev_keys: set[str] = set()
    holdout_keys: set[str] = set()
    dev_rows = 0
    hold_rows = 0
    for key in ordered_groups:
        group_len = len(groups.groups[key])
        if hold_rows < holdout_size:
            holdout_keys.add(key)
            hold_rows += group_len
        elif dev_rows < dev_size:
            dev_keys.add(key)
            dev_rows += group_len
        else:
            break

    if dev_rows < dev_size or hold_rows < holdout_size:
        raise ValueError(
            "недостаточно карточек для dev/holdout; "
            "уменьшите dev_size/holdout_size на малой выборке"
        )

    mask_dev = keys.isin(dev_keys)
    mask_hold = keys.isin(holdout_keys)
    dev = train.loc[mask_dev].reset_index(drop=True)
    holdout = train.loc[mask_hold].reset_index(drop=True)
    fit = train.loc[~(mask_dev | mask_hold)].reset_index(drop=True)

    assert not (set(dev["id"]) & set(holdout["id"]))
    assert not (set(dev["id"]) & set(fit["id"]))
    assert not (set(holdout["id"]) & set(fit["id"]))
    return fit, dev, holdout


def print_split_report(
    fit: pd.DataFrame,
    dev: pd.DataFrame,
    holdout: pd.DataFrame,
    *,
    seed: int,
    dev_target: int,
    holdout_target: int,
) -> None:
    """Печатает происхождение выборок fit/dev/holdout."""
    print(
        "split_report: ключ normalized_text_key, "
        f"seed={seed}, цели dev>={dev_target} holdout>={holdout_target}",
        flush=True,
    )
    print(
        f"split_sizes: fit={len(fit)} dev={len(dev)} holdout={len(holdout)}",
        flush=True,
    )
    overlap = set(dev["id"]) & set(holdout["id"])
    print(f"split_disjoint_ids: {len(overlap) == 0}", flush=True)


def print_manifest_sha_checks(manifest: list[dict[str, str]]) -> None:
    """Печатает сверку SHA-256, только если задан DATA_MANIFEST."""
    if not DATA_MANIFEST:
        print(
            "sha256_check: DATA_MANIFEST пуст — сверка не выполняется",
            flush=True,
        )
        return
    for row in manifest:
        name = row["file"]
        if name not in DATA_MANIFEST:
            continue
        expected = DATA_MANIFEST[name]
        got = row["sha256"]
        status = "совпал" if got == expected else "не совпал"
        print(f"sha256_check {name}: {status}", flush=True)
