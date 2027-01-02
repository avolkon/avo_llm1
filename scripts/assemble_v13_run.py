#!/usr/bin/env python3
"""Сборка ноутбука для прогона V13 на Kaggle (без выводов и аналитических заметок)."""

from __future__ import annotations

import json
import uuid
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import assemble_final_v12 as a12  # noqa: E402

HANDOFF = Path("/cursor/stores/bot/handoff/avo-llm1_v13_run.ipynb")
HANDOFF_ALT = (
    Path(
        "/cursor/stores/store-31d09400-fe3e-4758-b573-7357d1fcae1e/handoff"
    )
    / "avo-llm1_v13_run.ipynb"
)
OUT_REPO = ROOT / "notebooks" / "avo_llm1.ipynb"

IMPORTS = '''from __future__ import annotations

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

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
try:
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()
except ImportError:
    pass

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("python", sys.version.split()[0])
print("torch", torch.__version__)
gpu_n = torch.cuda.device_count()
print("gpu_count", gpu_n)
for gi in range(gpu_n):
    print(f"gpu[{gi}]", torch.cuda.get_device_name(gi))
KAGGLE_API_TOKEN = os.environ.get("KAGGLE_API_TOKEN", "")
token_set = "задан" if KAGGLE_API_TOKEN.strip() else "не задан"
print("KAGGLE_API_TOKEN", token_set)

FAST_MODE = os.environ.get("AVO_LLM1_FAST", "0") == "1"
if Path("/kaggle/working").exists():
    WORK_DIR = Path("/kaggle/working")
else:
    WORK_DIR = Path(os.environ.get("AVO_LLM1_WORK", "artifacts/notebook_run"))
WORK_DIR.mkdir(parents=True, exist_ok=True)
print("fast_mode", FAST_MODE, "work_dir", WORK_DIR)
'''


def sm(text: str) -> dict:
    """Markdown: только структура раздела."""
    return a12.md(text)


def build_cells() -> list[dict]:
    return [
        sm(
            "# Извлечение атрибутов товара (NER, закрытый словарь)\n\n"
            "**Анастасия Волконская, М25-555** | Kaggle: avolkon\n\n"
            "Извлечение атрибутов одежды и аксессуаров по тексту и фото "
            "на Kaggle (mephi-llm-ner-product-attributes).\n\n"
            "В этом ноутбуке решаем задачу извлечения канонических "
            "атрибутов в формат сабмита: 11 слотов из `vocabs.json` для "
            "каждой карточки test.\n\n"
            "**Исследовательский вопрос:** что ближе к скрытой vision-разметке "
            "теста — правила и текстовый LLM по title/description или открытая "
            "VLM по фотографиям?\n\n"
            "Перед запуском в Kaggle: **Accelerator GPU T4 x2**, "
            "**Internet On**, данные соревнования подключены к ноутбуку."
        ),
        sm(
            "## §2. Импорты и конфигурация\n\n"
            "Зависимости, сиды, отключение прогресс-баров HF и инлайн-библиотека."
        ),
        a12.code("§2.1: импорты", IMPORTS),
        *a12.library_cells(),
        sm(
            "## §3. Загрузка и проверка данных\n\n"
            "Поиск файлов в `/kaggle/input`, манифест и сверка SHA-256 (если задана)."
        ),
        a12.code(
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
print_manifest_sha_checks(bundle.manifest)
""",
        ),
        sm("## §4. EDA\n\nСтруктура таблиц, тексты, словарь и `photo_url`."),
        a12.code(
            "§4.1: структура train/test",
            """cards_summary = describe_cards(bundle.train, bundle.test)
display(cards_summary)
""",
        ),
        a12.code(
            "§4.2: длины текстов",
            """fig_len = plot_text_length_distribution(bundle.train, bundle.test)
display(fig_len)
plt.close(fig_len)
""",
        ),
        a12.code(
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
        a12.code(
            "§4.4: примеры карточек",
            """display(sample_cards_table(bundle.train, n=5))
""",
        ),
        a12.code(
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
        sm(
            "## §5–7. Разметка, метрика, baseline\n\n"
            "Слабая разметка fit, VLM-эталон dev, сравнение способов разметки."
        ),
        a12.code(
            "§5.1: разбиение и разметка fit",
            """dev_n = DEV_SIZE_FAST if FAST_MODE else DEV_SIZE
hold_n = HOLDOUT_SIZE_FAST if FAST_MODE else HOLDOUT_SIZE
fit, dev, holdout = make_splits(bundle.train, dev_n, hold_n, SEED)
print_split_report(
    fit,
    dev,
    holdout,
    seed=SEED,
    dev_target=dev_n,
    holdout_target=hold_n,
)
vocab_ranks = vocab_ranks_from_train(bundle.train, bundle.vocabs)
cards_by_id = {str(r['id']): r for r in bundle.train.to_dict('records')}
use_gpu_llm = torch.cuda.is_available() and not FAST_MODE
if use_gpu_llm:
    llm = LocalLLM(device=pick_llm_device())
    print(
        "llm_device",
        pick_llm_device(),
        "vlm_device",
        pick_vlm_device(),
        flush=True,
    )
else:
    llm = GazetteerLLM(bundle.vocabs, cards_by_id)
mark_n = 200 if FAST_MODE else LABELING_FIT_SAMPLE_ROWS
label_sets, labeling_stats = compare_labeling_methods(
    fit.head(mark_n), bundle.vocabs, llm
)
pd.DataFrame([s.__dict__ for s in labeling_stats])
""",
        ),
        a12.code(
            "§5.2: текстовый эталон (сравнение)",
            """text_dev_reference = build_llm_proxy_reference(
    dev, llm, bundle.vocabs, vocab_ranks
)
print_reference_info("text")
print("text_dev_reference cards:", len(text_dev_reference))
""",
        ),
        a12.code(
            "§5.3: VLM-эталон dev (фото + текст)",
            """use_vlm = not FAST_MODE
IMAGE_CACHE = WORK_DIR / "artifacts" / "image_cache"
reset_image_fetch_stats()
vlm = make_vlm(
    use_gpu=use_gpu_llm,
    vocabs=bundle.vocabs,
    cards_by_id=cards_by_id,
)
if use_vlm:
    dev_reference = build_vlm_proxy_reference(
        dev, vlm, bundle.vocabs, IMAGE_CACHE
    )
    print_reference_info("vlm")
else:
    dev_reference = text_dev_reference
    print_reference_info("text")
print("dev_reference cards:", len(dev_reference))
""",
        ),
        a12.code(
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
label_method_scores = score_labeling_methods(dev_reference, label_sets_dev)
display(pd.DataFrame(label_method_scores))
""",
        ),
        a12.code(
            "§7.1: прокси-F1 разметки на dev (те же id)",
            """rows, mean_proxy = per_slot_f1(
    dev_reference,
    label_sets_dev["combined"],
)
label_eval_df = pd.DataFrame([r.__dict__ for r in rows])
display(label_eval_df)
print("mean per-slot F1 combined vs VLM-ref:", round(mean_proxy, 4))
""",
        ),
        a12.code(
            "§7.2: сверка с kaggle_metric.py (CSV-формат)",
            """ref_csv = build_submission(dev, dev_reference)
gaz_csv = build_submission(dev, label_gazetteer(dev, bundle.vocabs))
official_gaz = official_metric_score(ref_csv, gaz_csv)
print("kaggle_metric score (proxy ref vs gazetteer):", round(official_gaz, 4))
""",
        ),
        sm("## §8. Baseline и сабмит\n\nГазетирный CSV для test."),
        a12.code(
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
        sm(
            "## §9. Извлекатели и сравнение на dev\n\n"
            "Конвейер извлекателей на VLM-эталоне и подбор настроек генерации LLM."
        ),
        a12.code(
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
        a12.code(
            "§9.2: сравнение настроек генерации (ТЗ п.21)",
            """gen_df = pd.DataFrame(result.generation_compare_log)
display(gen_df)
""",
        ),
        a12.code(
            "§10.1: кандидаты и подбор классификатора",
            """scores = pd.Series(result.dev_scores).sort_values(ascending=False)
display(scores.to_frame("dev_proxy_f1"))
display(pd.DataFrame(result.tuning_log))
""",
        ),
        a12.code(
            "§11.1: ошибки по всем слотам",
            """err_df = slot_metrics_dataframe(result.error_report)
display(err_df)
for slot in SLOTS:
    for row in result.error_report[slot]["examples"]:
        print(
            f"[{slot}] id={row['card_id']} | title={row['title'][:60]} | "
            f"пропуск={row['missed']} | лишнее={row['extra']} | "
            f"разбор: {row['reason']}"
        )
""",
        ),
        sm("## §12. Test и финальный сабмит\n\nПроверка финального CSV."),
        a12.code(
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
print_submission_check_report(
    final_path, frame, bundle.test, bundle.vocabs
)
frame.head()
""",
        ),
        sm(
            "## §13. Итоги проекта\n\n"
            "Сводка dev-скоров, holdout и ответ на исследовательский вопрос — "
            "по фактическим выводам ячеек выше."
        ),
    ]


def assign_cell_ids(cells: list[dict]) -> None:
    for cell in cells:
        cell.setdefault("id", uuid.uuid4().hex[:8])


def write_notebook(path: Path, cells: list[dict]) -> None:
    a12.fix_long_lines_in_cells(cells)
    assign_cell_ids(cells)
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(nb, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )


def main() -> None:
    cells = build_cells()
    write_notebook(OUT_REPO, cells)
    print("wrote", OUT_REPO, "cells", len(cells))
    handoff = HANDOFF if HANDOFF.parent.exists() else HANDOFF_ALT
    write_notebook(handoff, cells)
    print("wrote", handoff, "cells", len(cells))


if __name__ == "__main__":
    main()