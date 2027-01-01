"""Синтаксис и выполнение notebooks/avo_llm1.ipynb."""

from __future__ import annotations

import ast
import json
import os
import shutil
import time
from io import StringIO
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

from avo_llm1.config import COMPETITION
from avo_llm1.data import REQUIRED_FILES

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "avo_llm1.ipynb"
SYNTHETIC = Path(__file__).resolve().parent / "fixtures" / "synthetic"


def _cell_source(cell: dict) -> str:
    src = cell.get("source", "")
    if isinstance(src, list):
        return "".join(src)
    return str(src)


def _python_for_ast(source: str) -> str:
    lines: list[str] = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("%") or stripped.startswith("!"):
            continue
        lines.append(line)
    return "\n".join(lines)


def _kaggle_input_tree(tmp_path: Path) -> Path:
    base = tmp_path / "kaggle" / "input"
    canonical = base / COMPETITION
    canonical.mkdir(parents=True)
    for name in REQUIRED_FILES:
        shutil.copy(SYNTHETIC / name, canonical / name)
    alt = base / "competitions" / COMPETITION
    alt.parent.mkdir(parents=True, exist_ok=True)
    alt.symlink_to(canonical, target_is_directory=True)
    return base


def _concatenated_notebook_code() -> str:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    parts: list[str] = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src = _python_for_ast(_cell_source(cell))
        if src.strip():
            parts.append(src)
    return "\n\n".join(parts)


def test_notebook_concatenated_pyflakes():
    """Склейка кодовых ячеек: pyflakes ловит неопределённые имена."""
    if not NOTEBOOK.is_file():
        pytest.skip("ноутбук не собран")
    source = _concatenated_notebook_code()
    from pyflakes.api import check
    from pyflakes.reporter import Reporter

    out = StringIO()
    reporter = Reporter(out, out)
    check(source, "avo_llm1.ipynb", reporter)
    report = out.getvalue().strip()
    assert not report, f"pyflakes:\\n{report}"


def test_notebook_code_cells_parseable():
    """Все кодовые ячейки ноутбука разбираются через ast."""
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for idx, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        src = _python_for_ast(_cell_source(cell))
        if not src.strip():
            continue
        try:
            ast.parse(src)
        except SyntaxError as exc:
            raise AssertionError(
                f"ячейка {idx}: {exc.msg} (line {exc.lineno})"
            ) from exc


def test_notebook_executes_fast_mode(tmp_path: Path):
    """FAST_MODE + два пути Kaggle input (симлинк)."""
    if not NOTEBOOK.is_file():
        pytest.skip("ноутбук не собран")

    work = tmp_path / "work"
    kaggle_root = _kaggle_input_tree(tmp_path)
    env_keys = (
        "AVO_LLM1_FAST",
        "AVO_LLM1_DATA",
        "AVO_LLM1_WORK",
        "KAGGLE_INPUT_DIR",
    )
    prev = {k: os.environ.get(k) for k in env_keys}
    os.environ["AVO_LLM1_FAST"] = "1"
    os.environ.pop("AVO_LLM1_DATA", None)
    os.environ["AVO_LLM1_WORK"] = str(work)
    os.environ["KAGGLE_INPUT_DIR"] = str(kaggle_root)

    nb = nbformat.read(NOTEBOOK, as_version=4)
    started = time.perf_counter()
    try:
        NotebookClient(nb, timeout=600, kernel_name="python3").execute()
    finally:
        for key, val in prev.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val

    elapsed = time.perf_counter() - started
    assert (work / "artifacts" / "submission.csv").is_file()
    assert (work / "artifacts" / "submission_baseline.csv").is_file()
    assert elapsed < 600
    print(f"notebook_fast_execute_seconds={elapsed:.2f}")
