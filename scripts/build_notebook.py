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


def insight(title: str, body: str) -> dict:
    """Ячейка с выводами: формирует Markdown из переменных в коде."""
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
from IPython.display import Markdown, display
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from transformers import pipeline


def show_insight(text: str) -> None:
    display(Markdown(text))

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
        insight(
            "§2.1 выводы",
            """gpu_name = (
    torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
)
show_insight(
    f"Зафиксированы Python {sys.version.split()[0]}, torch "
    f"{torch.__version__}, устройство **{gpu_name}**, seed={SEED}. "
    f"FAST_MODE={FAST_MODE} — на Kaggle должно быть False. "
    "**Решение:** дальше загружаем данные и инлайн-код решения ниже."
)
""",
        ),
        code("§2.2: библиотека решения (инлайн)", lib),
        insight(
            "§2.2 выводы",
            """show_insight(
    "Подключена вся логика конвейера одним блоком; внешних импортов пакета "
    "нет. **Решение:** переходим к загрузке train/test и словаря."
)
""",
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
        insight(
            "§3.1 выводы",
            """manifest_df = pd.DataFrame(bundle.manifest)
show_insight(
    f"Источник данных: **{bundle.source}**, train="
    f"{len(bundle.train)} строк, test={len(bundle.test)}. "
    f"SHA-256 в таблице выше — контроль целостности. "
    "**Решение:** переходим к EDA структуры карточек и словаря."
)
""",
        ),
        md("## §4. EDA"),
        code(
            "§4.1: структура train/test",
            """cards_summary = describe_cards(bundle.train, bundle.test)
display(cards_summary)
""",
        ),
        insight(
            "§4.1 выводы",
            """row_t = cards_summary[cards_summary.split == "train"].iloc[0]
row_e = cards_summary[cards_summary.split == "test"].iloc[0]
show_insight(
    f"Train: title_len≈{row_t['title_len_mean']:.0f}, "
    f"описание пусто у {row_t['description_empty']} карточек "
    f"({row_t['description_empty_share']:.1%}). Test: "
    f"title_len≈{row_e['title_len_mean']:.0f}, пустых описаний "
    f"{row_e['description_empty']}. **Решение:** смотрим распределения "
    "длин и покрытие слотов упоминаниями в тексте."
)
""",
        ),
        code(
            "§4.2: длины текстов",
            """fig_len = plot_text_length_distribution(bundle.train, bundle.test)
display(fig_len)
plt.close(fig_len)
""",
        ),
        insight(
            "§4.2 выводы",
            """show_insight(
    "Графики показывают, совпадают ли хвосты длин title/description у "
    "train и test. Сильный сдвиг ухудшил бы перенос модели. "
    "**Решение:** переходим к словарю и доле карточек с хотя бы одним "
    "упоминанием значений по слотам."
)
""",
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
        insight(
            "§4.3 выводы",
            """top_slot = coverage.sort_values("share", ascending=False).iloc[0]
low_slot = coverage.sort_values("share").iloc[0]
show_insight(
    f"Максимальное текстовое покрытие у слота **{top_slot['slot']}** "
    f"({top_slot['share']:.1%} карточек), минимальное у "
    f"**{low_slot['slot']}** ({low_slot['share']:.1%}) — это частоты "
    "упоминаний, не эталонная разметка. **Решение:** смотрим примеры "
    "карточек и переходим к построению слабой разметки."
)
""",
        ),
        code(
            "§4.4: примеры карточек",
            """display(sample_cards_table(bundle.train, n=5))
""",
        ),
        insight(
            "§4.4 выводы",
            """show_insight(
    "Примеры иллюстрируют смешение атрибутов в title/description и долю "
    "пустых photo_url. **Решение:** делим train на fit/dev/holdout и "
    "строим разметку несколькими способами."
)
""",
        ),
        md("## §5–7. Разметка, метрика, baseline"),
        code(
            "§5.1: разбиение и разметка fit",
            """dev_n = DEV_SIZE_FAST if FAST_MODE else DEV_SIZE
hold_n = HOLDOUT_SIZE_FAST if FAST_MODE else HOLDOUT_SIZE
fit, dev, holdout = make_splits(bundle.train, dev_n, hold_n, SEED)
vocab_ranks = vocab_ranks_from_train(bundle.train, bundle.vocabs)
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
        insight(
            "§5.1 выводы",
            """label_df = pd.DataFrame([s.__dict__ for s in labeling_stats])
best_cov = label_df.sort_values("coverage", ascending=False).iloc[0]
show_insight(
    f"Fit/dev/holdout: {len(fit)}/{dev_n}/{hold_n}. Покрытие разметки "
    f"лидирует **{best_cov['method']}** ({best_cov['coverage']:.3f}). "
    f"Без GPU LLM в FAST_MODE заменена газетиром. **Решение:** строим "
    "эталон dev локальной LLM для честной прокси-оценки извлекателей."
)
""",
        ),
        code(
            "§5.2: эталон dev (LLM + формальные regex)",
            """dev_reference = build_llm_proxy_reference(
    dev, llm, bundle.vocabs, vocab_ranks
)
print(REFERENCE_LIMITATION)
print("dev_reference cards:", len(dev_reference))
""",
        ),
        insight(
            "§5.2 выводы",
            """show_insight(
    f"Эталон dev: {len(dev_reference)} карточек, LLM с нормализацией по "
    "словарю и ∪ regex для size/length/heel. Он независим от газетира "
    "и TF-IDF, но близок к LLM-извлекателям — см. текст ограничения выше. "
    "**Решение:** сравниваем способы разметки на тех же id dev."
)
""",
        ),
        code(
            "§6.1: способы разметки на dev",
            """label_sets_dev = {
    "regex": label_regex(dev, bundle.vocabs),
    "gazetteer": label_gazetteer(dev, bundle.vocabs),
    "llm": dev_reference,
    "combined": combine_labels(
        [
            label_regex(dev, bundle.vocabs),
            label_gazetteer(dev, bundle.vocabs),
            dev_reference,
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
        insight(
            "§6.1 выводы",
            """lm = pd.DataFrame(label_method_scores)
best_m = lm.sort_values("mean_proxy_f1", ascending=False).iloc[0]
show_insight(
    f"На dev против LLM-эталона лучший способ (кроме самой LLM): "
    f"**{best_m['method']}** F1={best_m['mean_proxy_f1']:.3f}. "
    "**Решение:** для обучения классификатора используем LLM-разметку "
    "fit, извлекатели сравниваем на dev_reference в конвейере."
)
""",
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
        insight(
            "§7.1 выводы",
            """nonzero = label_eval_df[label_eval_df["support"] > 0]
nz_slots = len(nonzero)
show_insight(
    f"Combined на **тех же** dev-id: mean F1={mean_proxy:.3f}, слотов с "
    f"support>0: {nz_slots}/11). "
    "**Решение:** baseline и модели оцениваем только против "
    "dev_reference, не газетир∪regex."
)
""",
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
        insight(
            "§8.1 выводы",
            """show_insight(
    f"Baseline-сабмит: {len(base_sub)} строк, проверка схемы пройдена. "
    "**Решение:** запускаем конвейер с эталоном dev_reference и "
    "сравнением извлекателей на независимом LLM-прокси."
)
""",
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
        insight(
            "§9.1 выводы",
            """scores_s = pd.Series(result.dev_scores).sort_values(ascending=False)
show_insight(
    f"Выбран **{result.chosen_extractor}** (dev F1="
    f"{scores_s.iloc[0]:.3f}). Baseline газетир на том же эталоне: "
    f"{result.baseline_dev_f1:.3f}. Holdout F1 (LLM-эталон): "
    f"{result.holdout_mean_f1:.3f}. **Решение:** сверяем таблицу "
    "кандидатов и настройки генерации ниже."
)
""",
        ),
        code(
            "§9.2: сравнение настроек генерации (ТЗ п.21)",
            """gen_df = pd.DataFrame(result.generation_compare_log)
display(gen_df)
""",
        ),
        insight(
            "§9.2 выводы",
            """if gen_df.empty:
    gen_note = "В FAST_MODE сравнение max_new_tokens на GPU не выполнялось."
else:
    best_g = gen_df.sort_values("dev_proxy_f1", ascending=False).iloc[0]
    gen_note = (
        f"Лучший вариант на подвыборке dev: max_new_tokens="
        f"{best_g['max_new_tokens']}, F1={best_g['dev_proxy_f1']:.3f}."
    )
show_insight(
    gen_note + " Основной режим — greedy (do_sample=False). "
    "**Решение:** зафиксированы промпт-победитель и лимиты 128/192."
)
""",
        ),
        code(
            "§10.1: кандидаты и подбор классификатора",
            """scores = pd.Series(result.dev_scores).sort_values(ascending=False)
display(scores.to_frame("dev_proxy_f1"))
display(pd.DataFrame(result.tuning_log))
""",
        ),
        insight(
            "§10.1 выводы",
            """clf_best = pd.DataFrame(result.tuning_log).sort_values(
    "dev_proxy_f1", ascending=False
).iloc[0]
show_insight(
    f"Таблица dev_scores — выбор по LLM-эталону. TF-IDF: C={clf_best['C']}, "
    f"порог={clf_best['threshold']}, F1={clf_best['dev_proxy_f1']:.3f}, "
    f"подбор {clf_best['elapsed_sec']:.1f} с. **Решение:** holdout уже "
    "оценён в конвейере однократно; переходим к разбору ошибок."
)
""",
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
        insight(
            "§11.1 выводы",
            """worst = err_df.sort_values("f1").iloc[0]
best = err_df.sort_values("f1", ascending=False).iloc[0]
show_insight(
    f"На holdout (LLM-эталон) слабее всего **{worst['slot']}** "
    f"F1={worst['f1']:.3f}, лучше **{best['slot']}** F1={best['f1']:.3f}. "
    "Примеры ошибок напечатаны выше (пропуски/лишние значения). "
    "**Решение:** формируем финальный сабмит и сводные выводы."
)
""",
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
        insight(
            "§12.1 выводы",
            """show_insight(
    f"Финальный файл проверен: {len(frame)} строк test, значения из "
    "vocabs.json. **Решение:** отправить сабмит на Kaggle и вставить "
    "скриншот лидерборда ниже."
)
""",
        ),
        md("## Скриншот лидерборда Kaggle"),
        md("![](leaderboard.png)"),
        md("## §13. Итоги проекта"),
        insight(
            "§13: итоговые выводы",
            """cand = pd.Series(result.dev_scores).sort_values(ascending=False)
lines = [
    "| Извлекатель | dev proxy F1 |",
    "|---|---:|",
]
for name, val in cand.items():
    lines.append(f"| {name} | {val:.4f} |")
table = "\\n".join(lines)
show_insight(
    f"**Кандидаты (эталон dev — LLM):**\\n\\n{table}\\n\\n"
    f"**Выбрано:** {result.chosen_extractor}. "
    f"**Holdout F1:** {result.holdout_mean_f1:.4f}. "
    f"**Baseline на dev:** {result.baseline_dev_f1:.4f}.\\n\\n"
    f"**Ограничения:** {result.reference_note}"
)
""",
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
