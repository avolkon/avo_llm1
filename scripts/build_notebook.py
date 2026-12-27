#!/usr/bin/env python3
"""Сборка монолитного notebooks/avo_llm1.ipynb из модулей src/."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "avo_llm1"
OUT = ROOT / "notebooks" / "avo_llm1.ipynb"

MODULES_ORDER = [
    "config.py",
    "evaluation.py",
    "vocab.py",
    "data.py",
    "eda.py",
    "prompts.py",
    "labeling.py",
    "llm.py",
    "extractors.py",
    "timing.py",
    "errors.py",
    "submission.py",
    "pipeline.py",
]

_AVO_IMPORT = re.compile(
    r"^\s*(from\s+avo_llm1(?:\.\w+)*\s+import|import\s+avo_llm1\b)"
)
_FUTURE_IMPORT = re.compile(r"^\s*from\s+__future__\s+import")


def strip_module_header(text: str) -> str:
    """Удаляет только модульный docstring в начале файла."""
    lines = text.splitlines()
    if not lines:
        return text
    first = lines[0].strip()
    if first.startswith('"""') and first.endswith('"""') and len(first) >= 6:
        lines = lines[1:]
        if lines and not lines[0].strip():
            lines = lines[1:]
        return "\n".join(lines)
    if first.startswith('"""'):
        end = 1
        while end < len(lines):
            if lines[end].strip().endswith('"""'):
                lines = lines[end + 1:]
                break
            end += 1
        if lines and not lines[0].strip():
            lines = lines[1:]
    return "\n".join(lines)


def clean_inlined_body(body: str) -> str:
    """Убирает пакетные импорты и повторы __future__ (он в ячейке §2.1)."""
    cleaned: list[str] = []
    skip_import_continuation = False
    for line in body.splitlines():
        if skip_import_continuation:
            if ")" in line:
                skip_import_continuation = False
            continue
        if _FUTURE_IMPORT.match(line):
            continue
        if _AVO_IMPORT.match(line):
            if "(" in line and ")" not in line:
                skip_import_continuation = True
            continue
        cleaned.append(line)
    return "\n".join(cleaned)


def inline_sources() -> str:
    chunks: list[str] = []
    for name in MODULES_ORDER:
        raw = (SRC / name).read_text(encoding="utf-8")
        body = clean_inlined_body(strip_module_header(raw))
        chunks.append(f"# --- {name} ---\n{body}")
    return "\n\n".join(chunks)


def validate_ast(source: str, label: str) -> None:
    try:
        ast.parse(source)
    except SyntaxError as exc:
        raise SyntaxError(f"{label}: {exc}") from exc


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}


def code(title: str, body: str) -> dict:
    src = f"# @title {title}\n{body}"
    validate_ast(src, title)
    return {
        "cell_type": "code",
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in src.splitlines()],
    }


def note_after(text: str) -> dict:
    return md(
        f"{text}\n\n> **Решение:** продолжаем по плану техдизайна; "
        "числа берём только из вывода ячейки выше."
    )


def build() -> None:
    lib = inline_sources()
    validate_ast(lib, "inlined library")

    cells = [
        md(
            "# Извлечение атрибутов товара (avo_llm1)\n\n"
            "Учебное задание: 11 слотов, закрытый словарь, соревнование "
            "`mephi-llm-ner-product-attributes`."
        ),
        md("## §2. Импорты и конфигурация"),
        code(
            "§2.1: импорты",
            """from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("python", sys.version.split()[0])
print("torch", torch.__version__)
print(
    "gpu",
    torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
)
# Пусто: секрет Kaggle (запасной путь загрузки данных)
KAGGLE_API_TOKEN = os.environ.get("KAGGLE_API_TOKEN", "")

# Быстрый CPU-режим для CI: AVO_LLM1_FAST=1 (на Kaggle по умолчанию выкл.)
FAST_MODE = os.environ.get("AVO_LLM1_FAST", "0") == "1"
if Path("/kaggle/working").exists():
    WORK_DIR = Path("/kaggle/working")
else:
    WORK_DIR = Path(os.environ.get("AVO_LLM1_WORK", "artifacts/notebook_run"))
WORK_DIR.mkdir(parents=True, exist_ok=True)
print("fast_mode", FAST_MODE, "work_dir", WORK_DIR)
""",
        ),
        note_after(
            "Зафиксированы версии среды и тип устройства; seed задаёт "
            "воспроизводимость."
        ),
        code("§2.2: библиотека решения (инлайн)", lib),
        note_after(
            "Весь код решения находится в ноутбуке; импортов из репозитория "
            "нет."
        ),
        md("## §3. Загрузка и проверка данных"),
        code(
            "§3.1: load_data",
            """DATA_DIR = None
if FAST_MODE:
    fast_data = os.environ.get("AVO_LLM1_DATA", "").strip()
    if fast_data:
        DATA_DIR = Path(fast_data)
bundle = load_data(
    data_dir=DATA_DIR,
    allow_download=not FAST_MODE,
    expect_full_size=not FAST_MODE,
)
print("source:", bundle.source)
pd.DataFrame(bundle.manifest)
""",
        ),
        note_after(
            "Таблица манифеста показывает источник файлов и SHA-256; "
            "при расхождении с config.DATA_MANIFEST прогон останавливается."
        ),
        md("## §4. EDA"),
        code(
            "§4.1: структура карточек и словаря",
            """display(describe_cards(bundle.train, bundle.test))
display(describe_vocabs(bundle.vocabs))
mention = vocab_mention_counts(bundle.train, bundle.vocabs)
display(mention.head(20))
""",
        ),
        note_after(
            "Сравнили train и test по пропускам и длинам текстов; "
            "частоты упоминаний словаря в тексте — не золотые метки."
        ),
        md("## §5–7. Разметка, метрика, baseline"),
        code(
            "§5.1: разбиение и способы разметки",
            """dev_n = 20 if FAST_MODE else 40
hold_n = 20 if FAST_MODE else 40
fit, dev, holdout = make_splits(bundle.train, dev_n, hold_n, SEED)
cards_by_id = {str(r['id']): r for r in fit.to_dict('records')}
use_gpu_llm = torch.cuda.is_available() and not FAST_MODE
if use_gpu_llm:
    llm = LocalLLM()
else:
    llm = GazetteerLLM(bundle.vocabs, cards_by_id)
mark_n = 200 if FAST_MODE else 2000
label_sets, labeling_stats = compare_labeling_methods(
    fit.head(mark_n), bundle.vocabs, llm
)
pd.DataFrame([s.__dict__ for s in labeling_stats])
""",
        ),
        note_after(
            "Сравнили regex, газетир, LLM и объединение; без GPU LLM "
            "заменён газетиром (проектное решение до прогона на Kaggle)."
        ),
        code(
            "§6.1: ограничения разметки",
            """label_df = pd.DataFrame([s.__dict__ for s in labeling_stats])
label_df
""",
        ),
        note_after(
            "По покрытию и времени видно, что regex узкий, газетир быстрый, "
            "LLM дороже; прокси-оценка разметки — отдельный шаг ниже."
        ),
        code(
            "§7.1: прокси mean per-slot F1",
            """proxy_ref = build_proxy_reference(
    label_gazetteer(dev, bundle.vocabs),
    label_regex(dev, bundle.vocabs),
)
pred_key = 'combined' if 'combined' in label_sets else 'gazetteer'
pred = label_sets[pred_key]
subset = {k: pred[k] for k in proxy_ref if k in pred}
rows, mean_proxy = per_slot_f1(proxy_ref, subset)
pd.DataFrame([r.__dict__ for r in rows]), mean_proxy
""",
        ),
        note_after(
            "Локальная метрика — прокси: эталон = газетир ∪ regex на dev, "
            "не путать с лидербордом Kaggle."
        ),
        md("## §8. Baseline и сабмит"),
        code(
            "§8.1: baseline-сабмит",
            """baseline = GazetteerExtractor()
base_labels = baseline.predict(bundle.test, bundle.vocabs).labels
base_sub = build_submission(bundle.test, base_labels)
WRITE_SUBMISSION = True
if WRITE_SUBMISSION:
    write_submission(base_sub, WORK_DIR / "submission_baseline.csv")
base_sub.head()
""",
        ),
        note_after(
            "Baseline по газетиру записан в submission_baseline.csv и "
            "проходит проверку схемы."
        ),
        md("## §9. Извлекатели и сравнение на dev"),
        code(
            "§9.1: полный конвейер",
            """result = run(
    data_dir=DATA_DIR,
    output_dir=WORK_DIR / "artifacts",
    use_llm=use_gpu_llm,
    expect_full_size=not FAST_MODE,
    dev_size=dev_n,
    holdout_size=hold_n,
    label_sets=label_sets,
    labeling_stats=labeling_stats,
    shared_llm=llm,
    fit_sample_rows=mark_n,
)
result.dev_scores, result.chosen_extractor, result.holdout_mean_f1
""",
        ),
        note_after(
            "Итоговый извлекатель выбран по прокси mean per-slot F1 на dev; "
            "holdout использован один раз."
        ),
        code(
            "§10.1: holdout и выбор модели",
            """scores = pd.Series(result.dev_scores)
scores = scores.sort_values(ascending=False)
scores, result.holdout_mean_f1
""",
        ),
        note_after(
            "Таблица dev_scores объясняет выбор; holdout_mean_f1 — "
            "однократная проверка без подбора."
        ),
        code(
            "§11.1: ошибки по слотам",
            """slots = list(result.error_report.keys())
slots, result.error_report['colors']['metrics']
""",
        ),
        note_after(
            "Для каждого из 11 слотов в отчёте есть метрики; примеры "
            "ошибок лежат в error_report (см. JSON в artifacts на Kaggle)."
        ),
        md("## §12. Test и финальный сабмит"),
        code(
            "§12.1: финальный сабмит",
            """final_path = WORK_DIR / "artifacts" / "submission.csv"
frame = pd.read_csv(final_path, dtype={'id': str})
check_submission(
    final_path,
    frame,
    test=bundle.test,
    vocabs=bundle.vocabs,
    sample=bundle.sample_submission,
)
frame.head()
""",
        ),
        note_after(
            "Финальный CSV совпадает по id с test и содержит только "
            "значения из vocabs.json."
        ),
        md(
            "## §13. Итоги и скриншот лидерборда\n\n"
            "После отправки сабмита вставьте скриншот публичного "
            "лидерборда в ячейку ниже (не меняет вычисления)."
        ),
        md(
            "![место для скриншота лидерборда после сабмита An]"
            "(leaderboard.png)"
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            }
        },
        "cells": cells,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(nb, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print("wrote", OUT)


if __name__ == "__main__":
    build()
