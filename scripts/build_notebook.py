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
    "devices.py",
    "evaluation.py",
    "kaggle_metric.py",
    "vocab.py",
    "data.py",
    "images.py",
    "eda.py",
    "prompts.py",
    "labeling.py",
    "llm.py",
    "vlm.py",
    "extractors.py",
    "timing.py",
    "errors.py",
    "submission.py",
    "grounding.py",
    "reference.py",
    "pipeline.py",
]

_AVO_IMPORT = re.compile(
    r"^\s*(from\s+avo_llm1(?:\.\w+)*\s+import|import\s+avo_llm1\b)"
)
_FUTURE_IMPORT = re.compile(r"^\s*from\s+__future__\s+import")
_TOP_LEVEL_IMPORT = re.compile(
    r"^\s*(import\s+\w|from\s+(?!avo_llm1)\w)"
)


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
        if _AVO_IMPORT.match(line) or _TOP_LEVEL_IMPORT.match(line):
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


def build() -> None:
    lib = inline_sources()
    validate_ast(lib, "inlined library")

    cells = [
        md(
            "# Извлечение атрибутов товара (NER, закрытый словарь)\n\n"
            "**Анастасия Волконская, М25-555** | Kaggle: avolkon\n\n"
            "Соревнование Kaggle "
            "`mephi-llm-ner-product-attributes`: 11 слотов атрибутов "
            "одежды и аксессуаров по title, description и фото.\n\n"
            "В этом ноутбуке решаем задачу извлечения канонических "
            "атрибутов в формат сабмита соревнования: сравниваем газетир, "
            "текстовый LLM, VLM по фото и гибрид; эталон dev/holdout строим "
            "той же семьей VLM, чтобы приблизиться к разметке скрытого test.\n\n"
            "**Исследовательский вопрос:** что сильнее приближает к разметке "
            "vision-LLM на test — текстовые правила и LLM по тексту или "
            "чтение фото открытой VLM?\n\n"
            "Перед запуском в Kaggle просьба проверить, что включены "
            "**Accelerator: GPU T4 x2**, **Internet: On**, а к ноутбуку "
            "подключены данные соревнования "
            "`mephi-llm-ner-product-attributes`. Работа рассчитана на "
            "запуск в Kaggle; другие среды Jupyter не предусмотрены."
        ),
        md("## §2. Импорты и конфигурация"),
        code(
            "§2.1: импорты",
            """from __future__ import annotations

import gc
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from transformers import (
    AutoProcessor,
    Qwen2VLForConditionalGeneration,
    pipeline,
)
import requests
from PIL import Image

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
KAGGLE_API_TOKEN = os.environ.get("KAGGLE_API_TOKEN", "")

FAST_MODE = os.environ.get("AVO_LLM1_FAST", "0") == "1"
if Path("/kaggle/working").exists():
    WORK_DIR = Path("/kaggle/working")
else:
    WORK_DIR = Path(os.environ.get("AVO_LLM1_WORK", "artifacts/notebook_run"))
WORK_DIR.mkdir(parents=True, exist_ok=True)
print("fast_mode", FAST_MODE, "work_dir", WORK_DIR)
""",
        ),
        md(
            "*Заметка §2.1 (после прогона):* зафиксировать версии Python/torch, "
            "тип GPU, `FAST_MODE`, путь рабочего каталога; токен Kaggle API "
            "оставить пустым — данные из `/kaggle/input`.\n\n"
            "**Решение:** подключить инлайн-библиотеку и загрузить таблицы."
        ),
        code("§2.2: библиотека решения (инлайн)", lib),
        md(
            "**§2.2.** В монолите: загрузка фото, текстовый LLM, VLM, "
            "извлекатели, метрика `kaggle_metric`, конвейер с таймингами.\n\n"
            "**Решение:** проверить данные и покрытие фото."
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
        md(
            "*Заметка §3.1:* источник `kaggle_input`, размеры train/test и "
            "SHA-256 из вывода манифеста.\n\n**Решение:** перейти к EDA."
        ),
        md("## §4. EDA"),
        code(
            "§4.1: структура train/test",
            """cards_summary = describe_cards(bundle.train, bundle.test)
display(cards_summary)
""",
        ),
        md(
            "*Заметка §4.1:* таблица `describe_cards` — пустые поля и средние "
            "длины title/description для train и test.\n\n"
            "**Решение:** смотреть гистограммы длин и фото."
        ),
        code(
            "§4.2: длины текстов",
            """fig_len = plot_text_length_distribution(bundle.train, bundle.test)
display(fig_len)
plt.close(fig_len)
""",
        ),
        md(
            "*Заметка §4.2:* сравнить формы распределений длин текстов train "
            "и test по графику.\n\n**Решение:** словарь и покрытие слотов."
        ),
        code(
            "§4.3: словарь и упоминания",
            """display(describe_vocabs(bundle.vocabs))
coverage = slot_mention_coverage(bundle.train, bundle.vocabs)
display(coverage)
fig_cov = plot_slot_mention_coverage(bundle.train, bundle.vocabs)
display(fig_cov)
plt.close(fig_cov)
mention = vocab_mention_counts(bundle.train, bundle.vocabs)
display(mention.head(15))
""",
        ),
        md(
            "*Заметка §4.3:* размеры слотов в `vocabs.json` и доли карточек "
            "с явными словарными упоминаниями в тексте (не разметка).\n\n"
            "**Решение:** примеры карточек и разбиение."
        ),
        code(
            "§4.4: примеры карточек",
            """display(sample_cards_table(bundle.train, n=5))
""",
        ),
        md(
            "*Заметка §4.4:* качественно — типы товаров и смешение атрибутов "
            "в тексте.\n\n**Решение:** разбиение и фото."
        ),
        code(
            "§4.5: покрытие photo_url",
            """photo_stats = pd.DataFrame(
    [
        {"split": "train", **photo_coverage_frame(bundle.train)},
        {"split": "test", **photo_coverage_frame(bundle.test)},
    ]
)
display(photo_stats)
""",
        ),
        md(
            "*Заметка §4.5:* в данных фото задаётся полем **photo_url** "
            "(HTTP-ссылка), не локальные файлы в input; доля непустых URL "
            "видна в таблице. При отсутствии фото VLM опирается на текст.\n\n"
            "**Решение:** слабая разметка fit и VLM-эталон dev."
        ),
        md("## §5–7. Разметка, метрика, baseline"),
        code(
            "§5.1: разбиение и разметка fit",
            """dev_n = DEV_SIZE_FAST if FAST_MODE else DEV_SIZE
hold_n = HOLDOUT_SIZE_FAST if FAST_MODE else HOLDOUT_SIZE
fit, dev, holdout = make_splits(bundle.train, dev_n, hold_n, SEED)
vocab_ranks = vocab_ranks_from_train(bundle.train, bundle.vocabs)
cards_by_id = {str(r['id']): r for r in bundle.train.to_dict('records')}
use_gpu_llm = torch.cuda.is_available() and not FAST_MODE
if use_gpu_llm:
    llm = LocalLLM(device=pick_llm_device())
    print("llm_device", pick_llm_device(), "vlm_device", pick_vlm_device(), flush=True)
else:
    llm = GazetteerLLM(bundle.vocabs, cards_by_id)
mark_n = 200 if FAST_MODE else LABELING_FIT_SAMPLE_ROWS
label_sets, labeling_stats = compare_labeling_methods(
    fit.head(mark_n), bundle.vocabs, llm
)
pd.DataFrame([s.__dict__ for s in labeling_stats])
""",
        ),
        md(
            "*Заметка §5.1:* таблица способов разметки на подвыборке fit — "
            "coverage, среднее число значений на карточку, время.\n\n"
            "**Решение:** эталоны dev."
        ),
        code(
            "§5.2: текстовый эталон (сравнение)",
            """text_dev_reference = build_llm_proxy_reference(
    dev, llm, bundle.vocabs, vocab_ranks
)
print(TEXT_REFERENCE_LIMITATION)
print(GROUNDING_RULE_NOTE)
print("text_dev_reference cards:", len(text_dev_reference))
""",
        ),
        md(
            "*Заметка §5.2:* текстовый прокси (LLM+grounding) — для сравнения "
            "с VLM-эталоном; на LB ранее давал завышенные оценки газетиру.\n\n"
            "**Решение:** основной эталон — VLM."
        ),
        code(
            "§5.3: VLM-эталон dev (фото + текст)",
            """use_vlm = not FAST_MODE
IMAGE_CACHE = WORK_DIR / "artifacts" / "image_cache"
vlm = make_vlm(
    use_gpu=use_gpu_llm,
    vocabs=bundle.vocabs,
    cards_by_id=cards_by_id,
)
if use_vlm:
    dev_reference = build_vlm_proxy_reference(
        dev, vlm, bundle.vocabs, IMAGE_CACHE
    )
else:
    dev_reference = text_dev_reference
print(REFERENCE_LIMITATION)
print("dev_reference cards:", len(dev_reference))
""",
        ),
        md(
            "*Заметка §5.3:* **прокси-эталон** — локальная VLM по `photo_url` "
            "(кэш на диске, таймауты, fallback на текст при сбое картинки), "
            "значения только из `vocabs.json`. Это приближение разметки "
            "скрытого test, не золотые метки.\n\n"
            "**Решение:** сравнить способы разметки на dev против `dev_reference`."
        ),
        code(
            "§6.1: способы разметки на dev",
            """dev_llm_only = label_llm(
    dev,
    llm,
    bundle.vocabs,
    max_cards=len(dev),
    vocab_ranks=vocab_ranks,
    reference_mode=True,
)
label_sets_dev = {
    "regex": label_regex(dev, bundle.vocabs),
    "gazetteer": label_gazetteer(dev, bundle.vocabs),
    "llm": dev_llm_only,
    "combined": combine_labels(
        [
            label_regex(dev, bundle.vocabs),
            label_gazetteer(dev, bundle.vocabs),
            dev_llm_only,
        ],
        bundle.vocabs,
        strategy="union",
    ),
}
label_method_scores = score_labeling_methods(
    dev_reference, label_sets_dev, skip_methods=("llm",)
)
display(pd.DataFrame(label_method_scores))
""",
        ),
        md(
            "*Заметка §6.1:* mean F1 способов разметки относительно **VLM-эталона** "
            "(таблица выше). Отдельно можно сравнить с `text_dev_reference`.\n\n"
            "**Решение:** извлекатели и сабмиты."
        ),
        code(
            "§7.1: прокси-F1 разметки на dev (те же id)",
            """rows, mean_proxy = per_slot_f1(
    dev_reference,
    label_sets_dev["combined"],
)
label_eval_df = pd.DataFrame([r.__dict__ for r in rows])
display(label_eval_df)
print("mean per-slot F1 combined vs LLM-ref:", round(mean_proxy, 4))
""",
        ),
        md(
            "*Заметка §7.1:* per-slot F1 combined-разметки vs `dev_reference`.\n\n"
            "**Решение:** сверка формата CSV."
        ),
        code(
            "§7.2: сверка с kaggle_metric.py (CSV-формат)",
            """ref_csv = build_submission(dev, dev_reference)
gaz_csv = build_submission(dev, label_gazetteer(dev, bundle.vocabs))
official_gaz = official_metric_score(ref_csv, gaz_csv)
print("kaggle_metric score (proxy ref vs gazetteer):", round(official_gaz, 4))
""",
        ),
        md(
            "*Заметка §7.2:* `official_metric_score` на JSON-ячейках должен "
            "совпасть с `per_slot_f1` при том же эталоне.\n\n"
            "**Решение:** baseline-газетир и полный конвейер."
        ),
        md("## §8. Baseline и сабмит"),
        code(
            "§8.1: baseline-сабмит",
            """ARTIFACTS_DIR = WORK_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
baseline = GazetteerExtractor()
base_labels = baseline.predict(bundle.test, bundle.vocabs).labels
base_sub = build_submission(bundle.test, base_labels)
WRITE_SUBMISSION = True
if WRITE_SUBMISSION:
    write_submission(base_sub, ARTIFACTS_DIR / "submission_baseline.csv")
base_sub.head()
""",
        ),
        md(
            "*Заметка §8.1:* **бейзлайн — газетир** (не TF-IDF), файл "
            "`artifacts/submission_baseline.csv`, порядок `id` как в test.\n\n"
            "**Решение:** полный конвейер §9."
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
    dev_reference=dev_reference,
    fast_mode=FAST_MODE,
    use_vlm=use_vlm,
    shared_vlm=vlm,
)
(
    result.dev_scores,
    result.chosen_extractor,
    result.holdout_mean_f1,
    result.baseline_dev_f1,
)
""",
        ),
        md(
            "*Заметка §9.1:* таблица `dev_scores` по **VLM-эталону** — газетир, "
            "текстовый LLM (лучший промпт), **vlm_photo_text**, tfidf, hybrid; "
            "выбранный извлекатель и holdout F1. В `stage_timings_sec` — время "
            "этапов. Ошибки по фото смотрим в §11 (пропуски при непустом "
            "`photo_url`).\n\n**Решение:** сабмит лучшего на test + лидерборд."
        ),
        code(
            "§9.2: сравнение настроек генерации (ТЗ п.21)",
            """gen_df = pd.DataFrame(result.generation_compare_log)
display(gen_df)
""",
        ),
        md(
            "*Заметка §9.2:* сравнение greedy/few-shot для текстового LLM на "
            "том же dev и `dev_reference`; колонки `n_cards`, `reference`.\n\n"
            "**Решение:** зафиксировать настройки генерации."
        ),
        code(
            "§10.1: кандидаты и подбор классификатора",
            """scores = pd.Series(result.dev_scores).sort_values(ascending=False)
display(scores.to_frame("dev_proxy_f1"))
display(pd.DataFrame(result.tuning_log))
""",
        ),
        md(
            "*Заметка §10.1:* ранжирование кандидатов и сетка TF-IDF "
            "(секунды в `tuning_log`).\n\n**Решение:** ошибки holdout."
        ),
        code(
            "§11.1: ошибки по всем слотам",
            """err_df = slot_metrics_dataframe(result.error_report)
display(err_df)
shown = 0
for slot in SLOTS:
    for row in result.error_report[slot]["examples"]:
        if shown >= 5:
            break
        print(
            f"[{slot}] id={row['card_id']} | title={row['title'][:60]} | "
            f"пропуск={row['missed']} | лишнее={row['extra']} | "
            f"разбор: {row['reason']}"
        )
        shown += 1
    if shown >= 5:
        break
""",
        ),
        md(
            "*Заметка §11.1:* F1 по 11 слотам на holdout против VLM-эталона; "
            "в примерах — пропуски/лишние значения, в т.ч. когда атрибут "
            "есть на фото (`photo_url` непустой), а модель не извлекла.\n\n"
            "**Решение:** финальный сабмит и лидерборд."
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
        md(
            "*Заметка §12.1:* `artifacts/submission.csv` прошёл "
            "`check_submission` (400 id, JSON-ячейки, vocabs).\n\n"
            "**Решение:** загрузить сабмиты на Kaggle и вставить скриншот LB."
        ),
        md("## Скриншот лидерборда Kaggle"),
        md("![](leaderboard.png)"),
        md(
            "## §13. Итоги проекта\n\n"
            "| Извлекатель | dev F1 (VLM-эталон) |\n"
            "|---|---:|\n"
            "| *(заполнить из `result.dev_scores`)* | |\n\n"
            "**Выбор:** указать победителя `result.chosen_extractor`, holdout "
            "F1, сравнение с газетиром на dev и на лидерборде.\n\n"
            "**Ограничения:** VLM-эталон локальный прокси; скрытый test — "
            "vision-LLM организаторов. Формат сабмита проверен "
            "`kaggle_metric.score` и порядком `id`. **Главная оценка** — "
            "публичный/приватный скор Kaggle (скриншот ниже)."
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
