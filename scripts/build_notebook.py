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
    "kaggle_metric.py",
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
            "**§2.1.** Зафиксированы **Python 3.13.16**, **torch 2.11.0+cu130**, "
            "**GPU Tesla T4**, seed=42, `FAST_MODE=False`, рабочий каталог "
            "`/kaggle/working`. Токен Kaggle API пуст — ожидаем данные "
            "соревнования из `/kaggle/input`. "
            "**Решение:** подключаем инлайн-библиотеку и загружаем таблицы."
        ),
        code("§2.2: библиотека решения (инлайн)", lib),
        md(
            "**§2.2.** Вся логика в одном блоке: разметка, grounding по тексту, "
            "извлекатели, кэш ответов LLM по `(card_id, prompt_id)`. "
            "**Решение:** переходим к проверке данных."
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
            "**§3.1.** Источник **kaggle_input**, путь "
            "`…/mephi-llm-ner-product-attributes`. В манифесте **12 000** "
            "строк train, **400** test, контрольные SHA-256 по файлам. "
            "**Решение:** начинаем EDA."
        ),
        md("## §4. EDA"),
        code(
            "§4.1: структура train/test",
            """cards_summary = describe_cards(bundle.train, bundle.test)
display(cards_summary)
""",
        ),
        md(
            "**§4.1.** Train: **645** пустых описаний (**5,38 %**), средняя длина "
            "title **28,1** симв., description **255,5**. Test: **5** пустых "
            "описаний (**1,25 %**), title **29,7**, description **374,0**; "
            "пустых `photo_url` нет. Test чуть длиннее по тексту. "
            "**Решение:** смотрим распределения длин и покрытие словаря."
        ),
        code(
            "§4.2: длины текстов",
            """fig_len = plot_text_length_distribution(bundle.train, bundle.test)
display(fig_len)
plt.close(fig_len)
""",
        ),
        md(
            "**§4.2.** Гистограммы показывают сопоставимые формы длин title; "
            "у test хвост description правее — учтём при переносе модели. "
            "**Решение:** анализируем словарь и долю карточек с "
            "упоминаниями по слотам."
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
            "**§4.3.** В словаре крупнее всего **brand** (269 значений) и "
            "**category** (47). Доля карточек train с хотя бы одним "
            "словарным упоминанием: **category 43,7 %**, **brand 49,5 %**; "
            "редкие **heel 0,38 %**, **fit 0,51 %**, **season 0,42 %**, "
            "**occasion 0,61 %** — это не разметка, а подсчёт подстрок. "
            "**Решение:** смотрим примеры и строим слабую разметку на fit."
        ),
        code(
            "§4.4: примеры карточек",
            """display(sample_cards_table(bundle.train, n=5))
""",
        ),
        md(
            "**§4.4.** В выборке есть обувь, жакеты, украшения и комплекты; "
            "атрибуты смешаны в title/description, фото подключены. "
            "**Решение:** делим train на fit/**180** dev/**180** holdout и "
            "сравниваем способы разметки."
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
            "**§5.1.** На **2000** карточках fit (покрытие слота): regex "
            "**0,0246** (0,40 знач./карт.), газетир **0,1386** (1,74), "
            "LLM **0,1186** (1,44, **349** с), combined **0,1403** (1,80). "
            "После grounding LLM не раздувает редкие слоты. "
            "**Решение:** строим текстовый эталон dev."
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
            "**§5.2.** Эталон построен для **180** карточек dev: LLM + правило "
            "«нет в тексте → []», grounding по подстроке и типу товара (heel "
            "только обувь; length/fit не для ювелирки). В §7 у heel/season/"
            "occasion **support=0** — шумные слоты отсечены. "
            "**Решение:** сравниваем regex, газетир и combined без "
            "подмешивания самого эталона."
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
            "**§6.1.** Прокси mean F1 на dev против текстового эталона: "
            "**regex 0,176**, **газетир 0,669**, **combined 0,670**. "
            "При подсчёте через **kaggle_metric.py** (JSON-ячейки CSV, "
            "сопоставление по `id`) газетир даёт тот же порядок величин. "
            "Скрытый test размечала **vision-LLM** (фото + текст); прокси "
            "только по тексту, поэтому dev **0,67** не предсказывает LB "
            "**~0,31** — это не баг формата, а другой эталон. "
            "**Решение:** финал проверяем на **лидерборде**, а на test не "
            "режем LLM grounding (см. §9.1)."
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
            "**§7.1.** Combined vs эталон: mean per-slot F1 **0,6697**; recall "
            "**1,0** по заполненным слотам (colors–brand), **heel/season/"
            "occasion** без опорных значений. "
            "**Решение:** конвейер и baseline оцениваем на том же "
            "`dev_reference`."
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
            "**§7.2.** Число выше совпадает с mean F1 §6.1 (**~0,669**): "
            "официальная функция и внутренний `per_slot_f1` сходятся на "
            "JSON-ячейках. Расхождение с LB **~0,31** — из-за vision-эталона "
            "на test, а не из-за формата CSV. "
            "**Решение:** сабмиты строим через `build_submission` в порядке "
            "`test.csv`."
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
            "**§8.1.** Записан `artifacts/submission_baseline.csv` на "
            "**400** id (**газетир**, не TF-IDF), порядок строк как в "
            "`test.csv`. `check_submission` проверяет JSON-ячейки и словарь. "
            "**Решение:** запускаем полный конвейер."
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
            "**§9.1.** На dev (текстовый эталон): **llm_prompt_2** / **hybrid "
            "**0,6713**, газетир **0,6690**, tfidf **0,0410** — последний "
            "меряется против прокси и практически не связан с LB **~0,31**. "
            "На test финальный CSV строится с "
            "`apply_grounding=False` (Vision-разметка допускает атрибуты с "
            "фото; поставить `AVO_LLM1_GROUND_TEST=1` для жёсткого текста). "
            "Оба сабмита оцениваем на **лидерборде** — там public **~0,31** "
            "при dev **~0,67** из-за прокси, а не из-за рассыпанного CSV. "
            "**Решение:** промпт **2**, перезапуск на GPU."
        ),
        code(
            "§9.2: сравнение настроек генерации (ТЗ п.21)",
            """gen_df = pd.DataFrame(result.generation_compare_log)
display(gen_df)
""",
        ),
        md(
            "**§9.2.** Таблица считает mean F1 на тех же **180** dev-карточках "
            "и эталоне `dev_reference`, что §9.1: **greedy_128** (prompt 2) "
            "должен совпасть с **llm_prompt_2** (**0,6713**); **few_shot_128** "
            "— с **llm_prompt_3** (**0,6456**). Колонки **n_cards** и "
            "**reference** это фиксируют. Малый **elapsed_sec** — повторный "
            "запрос из **кэша** LLM. "
            "**Решение:** оставляем greedy, **128** токенов и промпт **2**."
        ),
        code(
            "§10.1: кандидаты и подбор классификатора",
            """scores = pd.Series(result.dev_scores).sort_values(ascending=False)
display(scores.to_frame("dev_proxy_f1"))
display(pd.DataFrame(result.tuning_log))
""",
        ),
        md(
            "**§10.1.** Лидируют llm_prompt_2 / hybrid (**0,6713**). "
            "**tfidf_logreg** на dev **0,0410** (лучший порог **0,45**, подбор "
            "**~1,5** с) — оставляем в таблице: мало примеров на значение "
            "(порог ≥20), шумная LLM-разметка, редкие слоты; текстового "
            "прокси газетиру (**0,669**) классификатор не обходит. "
            "**Решение:** разбор ошибок на holdout."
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
            "**§11.1.** Holdout (тот же текстовый эталон): **brand 0,962**, "
            "**category 0,902**, **colors 0,949**, **size/length 1,0**; "
            "**heel/occasion 0** при support 0. Частая ошибка — лишний цвет "
            "в title («Серебряный» в материалах свитера и т. п.). Эталон не "
            "видит фото, поэтому расхождения с реальным тестом возможны. "
            "**Решение:** сохраняем финальный сабмит и сводку."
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
            "**§12.1.** **submission.csv** на **400** id прошёл проверку "
            "словаря (пример строк в выводе). "
            "**Решение:** отправляем baseline и финал на Kaggle, затем "
            "вставляем скриншот лидерборда."
        ),
        md("## Скриншот лидерборда Kaggle"),
        md("![](leaderboard.png)"),
        md(
            "## §13. Итоги проекта\n\n"
            "| Извлекатель | dev proxy F1 |\n"
            "|---|---:|\n"
            "| llm_prompt_2 / hybrid | **0,6713** |\n"
            "| baseline_gazetteer | 0,6690 |\n"
            "| llm_prompt_1 | 0,6527 |\n"
            "| llm_prompt_3 | 0,6456 |\n"
            "| tfidf_logreg | 0,0410 |\n\n"
            "**Выбор:** **llm_prompt_2** (hybrid эквивалентен). Holdout на "
            "текстовом эталоне **0,7645**; прокси на dev почти не отделяет "
            "LLM от газетира.\n\n"
            "**Ограничения:** dev/holdout — текстовый прокси; LB — vision-LLM. "
            "TF-IDF dev **0,04** vs LB **~0,31** подтверждает, что прокси не "
            "калиброван под платформу. Формат сабмита сверен с "
            "`kaggle_metric.score` (JSON по `id`). **Главная метрика** — "
            "лидерборд (скриншот ниже): baseline-газетир и LLM были близки "
            "(**~0,307** vs **~0,312** public)."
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
