"""Синтаксис и выполнение notebooks/avo_llm1.ipynb."""

from __future__ import annotations

import ast
import json
import os
import time
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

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
    """Полный прогон ноутбука на CPU с синтетическими данными."""
    if not NOTEBOOK.is_file():
        pytest.skip("ноутбук не собран")

    work = tmp_path / "work"
    prev = {
        k: os.environ.get(k)
        for k in ("AVO_LLM1_FAST", "AVO_LLM1_DATA", "AVO_LLM1_WORK")
    }
    os.environ["AVO_LLM1_FAST"] = "1"
    os.environ["AVO_LLM1_DATA"] = str(SYNTHETIC)
    os.environ["AVO_LLM1_WORK"] = str(work)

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
    assert (work / "submission_baseline.csv").is_file()
    assert elapsed < 600
    print(f"notebook_fast_execute_seconds={elapsed:.2f}")
