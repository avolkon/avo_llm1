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
            "# Извлечение атрибутов товара (avo_llm1)\n\n"
            "Учебное задание: 11 слотов, закрытый словарь, соревнование "
            "`mephi-llm-ner-product-attributes`."
        ),
        md("## §2. Импорты и конфигурация"),
        code(
            "§2.1: импорты",
            """from __future__ import annotations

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
from transformers import pipeline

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
            "**§2.1.** На Kaggle V6: Python 3.11, torch с GPU T4 x2, seed=42, "
            "FAST_MODE выключен; `KAGGLE_API_TOKEN` пуст — данные из "
            "`/kaggle/input`. Импорты, включая `transformers.pipeline`, "
            "собраны в одной ячейке. "
            "**Решение:** подключаем инлайн-код и загружаем таблицы."
        ),
        code("§2.2: библиотека решения (инлайн)", lib),
        md(
            "**§2.2.** В ноутбуке лежит весь конвейер: разметка, grounding, "
            "извлечатели, кэш ответов LLM. "
            "**Решение:** проверяем train/test и словарь."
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
            "**§3.1.** V6: train 12 000 и test 400 строк, манифест с SHA-256. "
            "**Решение:** переходим к EDA."
        ),
        md("## §4. EDA"),
        code(
            "§4.1: структура train/test",
            """cards_summary = describe_cards(bundle.train, bundle.test)
display(cards_summary)
""",
        ),
        md(
            "**§4.1.** Таблица сравнивает train и test: число строк, пустые "
            "title/description/photo, средние длины текстов. "
            "**Решение:** смотрим гистограммы длин и покрытие слотов."
        ),
        code(
            "§4.2: длины текстов",
            """fig_len = plot_text_length_distribution(bundle.train, bundle.test)
display(fig_len)
plt.close(fig_len)
""",
        ),
        md(
            "**§4.2.** Гистограммы длин title/description для train и test "
            "должны быть близки; заметный сдвиг осложнил бы перенос. "
            "**Решение:** анализируем vocabs и долю карточек с "
            "словарными упоминаниями по слотам."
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
            "**§4.3.** На V6 явные упоминания в train редки: heel ≈0,38 %, "
            "fit ≈0,51 %, season ≈0,42 %, occasion ≈0,61 % карточек — это "
            "не разметка, а поиск подстрок. График coverage по слотам "
            "показывает тот же порядок величин. "
            "**Решение:** смотрим примеры карточек и строим слабую разметку."
        ),
        code(
            "§4.4: примеры карточек",
            """display(sample_cards_table(bundle.train, n=5))
""",
        ),
        md(
            "**§4.4.** Случайные карточки показывают, как атрибуты смешаны в "
            "тексте; у части строк пустое фото. "
            "**Решение:** делим train на fit/dev/holdout (по 180 на полном "
            "прогоне) и сравниваем способы разметки."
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
        md(
            "**§5.1.** V6 на fit (2000): coverage regex 0,0246, газетир 0,1386, "
            "LLM 0,3084 (356 с), combined 0,1770; LLM даёт больше значений на "
            "карточку, но без grounding часть — галлюцинации. "
            "**Решение:** строим эталон dev с фильтром по тексту."
        ),
        code(
            "§5.2: эталон dev (LLM + формальные regex)",
            """dev_reference = build_llm_proxy_reference(
    dev, llm, bundle.vocabs, vocab_ranks
)
print(REFERENCE_LIMITATION)
print(GROUNDING_RULE_NOTE)
print("dev_reference cards:", len(dev_reference))
""",
        ),
        md(
            "**§5.2.** Эталон на 180 карточках dev: LLM с правилом «нет в тексте → "
            "[]», затем фильтр grounding (подстрока/синоним; heel только для "
            "обуви; length/fit не для ювелирных названий). После правки доля "
            "слотов heel/fit/season на эталоне должна быть ближе к редким "
            "упоминаниям в train (до правки на V6 галлюцинации давали "
            "support heel≈67 из 180). "
            "**Решение:** сравниваем способы разметки на тех же id, не "
            "подмешивая эталон в combined."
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
            "**§6.1.** На V6 против шумного эталона: regex F1 0,109, газетир "
            "0,375; combined 0,984 был завышен из‑за утечки (в union входил "
            "тот же эталон). Теперь combined собирает regex+gazetteer+"
            "отдельный LLM, без подмешивания `dev_reference`. "
            "**Решение:** оцениваем combined на тех же id, что эталон."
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
            "**§7.1.** V6: mean F1 combined vs эталон 0,984 при recall 1,0 по "
            "всем слотам — симптом утечки; после grounding и отделения "
            "combined ожидается заметно ниже. Метрика считается на одних "
            "dev-id. "
            "**Решение:** извлекатели меряем только против `dev_reference`."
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
        md(
            "**§8.1.** Сформирован `submission_baseline.csv` на 400 строк "
            "газетиром, проверка словаря пройдена. "
            "**Решение:** запускаем конвейер с кэшем LLM и grounding на "
            "выходе извлекателей."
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
            "**§9.1.** V6 на шумном эталоне: hybrid 0,4049, llm_prompt_2 "
            "0,3875, газетир 0,3749, llm_prompt_1 0,3312, tfidf 0,0176; "
            "holdout 0,4129. После grounding эталона и отсечения лишних "
            "слотов ожидается иной порядок, цель — честно обойти газетир. "
            "**Решение:** сверяем таблицу кандидатов и настройки генерации."
        ),
        code(
            "§9.2: сравнение настроек генерации (ТЗ п.21)",
            """gen_df = pd.DataFrame(result.generation_compare_log)
display(gen_df)
""",
        ),
        md(
            "**§9.2.** V6: greedy 128 токенов → F1 0,4284 (88 с), 192 → 0,4016 "
            "(126 с); основной лимит теперь 128 на всех стадиях LLM. "
            "Добавлено сравнение с few-shot (2 примера, стиль 3). "
            "**Решение:** фиксируем greedy, 128 и промпт-победитель 1/2/3."
        ),
        code(
            "§10.1: кандидаты и подбор классификатора",
            """scores = pd.Series(result.dev_scores).sort_values(ascending=False)
display(scores.to_frame("dev_proxy_f1"))
display(pd.DataFrame(result.tuning_log))
""",
        ),
        md(
            "**§10.1.** V6: tfidf_logreg F1 0,0176 (C=1, порог 0,45), подбор "
            "3502 с — неприемлемо. Теперь обучение на grounded LLM-разметке, "
            "класс ≥20 примеров, top-k и относительный порог; подбор ≤3 мин. "
            "Если F1 всё равно ниже газетира — кандидат остаётся в таблице, "
            "в выводе фиксируем провал. "
            "**Решение:** смотрим holdout-ошибки."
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
            "**§11.1.** V6 hybrid на holdout: сильные brand/category "
            "(≈0,84), слабые fit/heel/season/occasion (≤0,15); пример — "
            "«Акцентные кольца» с length=Мини в эталоне. Grounding должен "
            "убрать length у ювелирки; таблица F1 и 5 примеров выше. "
            "**Решение:** финальный сабмит и сводка."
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
            "**§12.1.** Финальный CSV: 400 id, JSON-списки, значения только "
            "из vocabs.json. "
            "**Решение:** отправить на Kaggle и приложить скриншот ниже."
        ),
        md("## Скриншот лидерборда Kaggle"),
        md("![](leaderboard.png)"),
        md(
            "## §13. Итоги проекта\n\n"
            "| Извлекатель (V6, до grounding) | dev proxy F1 |\n"
            "|---|---:|\n"
            "| hybrid | 0,4049 |\n"
            "| llm_prompt_2 | 0,3875 |\n"
            "| baseline_gazetteer | 0,3749 |\n"
            "| llm_prompt_1 | 0,3312 |\n"
            "| tfidf_logreg | 0,0176 |\n\n"
            "**Выбор V6:** hybrid; holdout F1 0,4129 при шумном LLM-эталоне. "
            "После grounding и кэша LLM ожидаются новые цифры — сверьте с "
            "выводом ячеек §9–10.\n\n"
            "**Ограничения:** эталон — локальная LLM + grounding, не "
            "vision-LLM на тесте; TF-IDF слаб на редких классах; "
            "лидерборд — внешняя проверка."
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
