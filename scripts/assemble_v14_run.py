#!/usr/bin/env python3
"""Сборка ноутбука V14: заметки V13, код у секций, без fast-путей."""

from __future__ import annotations

import base64
import json
import re
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import assemble_final_v12 as a12  # noqa: E402

NOTES_NB = Path("/cursor/stores/bot/handoff/avo-llm1_v13_notes.ipynb")
LB_PNG = Path("/cursor/stores/bot/handoff/llm1_leaderboard_v12.png")
HANDOFF = Path("/cursor/stores/bot/handoff/avo-llm1_v14_run.ipynb")
OUT_REPO = ROOT / "notebooks" / "avo_llm1.ipynb"

PLACEHOLDER_MD = {3, 66, 96, 98, 105, 107}

PLACEHOLDER_PREFIX = "ПЕРЕПИСАТЬ ПО ФАКТИЧЕСКИМ ВЫВОДАМ:\n\n"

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
import warnings
from abc import ABC, abstractmethod
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator
from urllib.parse import urlparse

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

warnings.filterwarnings("ignore", category=FutureWarning)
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

print("версия Python", sys.version.split()[0])
print("версия torch", torch.__version__)
gpu_n = torch.cuda.device_count()
print("число GPU", gpu_n)
for gi in range(gpu_n):
    print(f"GPU[{gi}]", torch.cuda.get_device_name(gi))

WORK_DIR = Path("/kaggle/working")
WORK_DIR.mkdir(parents=True, exist_ok=True)
print("рабочий каталог", WORK_DIR)
'''


def _drop_class(body: str, class_name: str) -> str:
    pattern = rf"^class {class_name}\b.*?(?=^class |\Z)"
    return re.sub(pattern, "", body, flags=re.MULTILINE | re.DOTALL).strip()


def _drop_function(body: str, func_name: str) -> str:
    pattern = rf"^def {func_name}\b.*?(?=^def |\Z)"
    return re.sub(pattern, "", body, flags=re.MULTILINE | re.DOTALL).strip()


def notebook_filter(name: str, body: str) -> str:
    """Убирает из инлайна заглушки, не нужные на Kaggle."""
    if name == "llm.py":
        body = _drop_class(body, "GazetteerLLM")
    if name == "vlm.py":
        body = _drop_class(body, "StubVLM")
        m = re.search(r"^def make_vlm\(", body, re.MULTILINE)
        if m:
            tail = body[m.start() :]
            end = re.search(r"^def (?!make_vlm)", tail[1:], re.MULTILINE)
            if end:
                body = body[: m.start()] + tail[: end.start() + 1]
        body += (
            "\n\n"
            "def make_vlm(\n"
            "    *,\n"
            "    use_gpu: bool,\n"
            "    vocabs: Vocabs,\n"
            "    cards_by_id: dict,\n"
            "    device: str | None = None,\n"
            ") -> LocalVLM:\n"
            '    """Создаёт LocalVLM на GPU для ноутбука Kaggle."""\n'
            "    del use_gpu, vocabs, cards_by_id\n"
            "    return LocalVLM(device=device or pick_vlm_device())\n"
        )
    if name == "pipeline.py":
        body = re.sub(
            r"\n    else:\n        llm = GazetteerLLM\([^\n]+\)\n",
            "\n    else:\n        llm = LocalLLM()\n",
            body,
        )
        body = body.replace(
            "GazetteerLLM, GenerationConfig, LocalLLM",
            "GenerationConfig, LocalLLM",
        )
    if name == "evaluation.py":
        for fn in ("labels_to_submission_frame", "kaggle_style_score"):
            body = _drop_function(body, fn)
    body = re.sub(r"^# --- .+ ---\n", "", body, flags=re.MULTILINE)
    return body.strip()


def module_body_nb(name: str) -> str:
    return notebook_filter(name, a12.module_body(name))


def module_chunks_nb(name: str) -> list[str]:
    body = module_body_nb(name)
    if name == "vlm.py":
        pos = body.find("\ndef _vlm_generate_one")
        if pos > 0:
            return a12._split_lines(body[:pos], a12.MAX_CELL_LINES) + a12._split_lines(
                body[pos + 1 :], a12.MAX_CELL_LINES
            )
    if name == "pipeline.py":
        chunks: list[str] = []
        rest = body
        for marker in (
            "def _pipeline_load_context",
            "def _pipeline_dev_phase",
            "def run",
        ):
            pos = rest.find(marker)
            if pos > 0:
                chunks.extend(a12._split_lines(rest[:pos], a12.MAX_CELL_LINES))
                rest = rest[pos:]
        chunks.extend(a12._split_lines(rest, a12.MAX_CELL_LINES))
        return chunks
    if name == "extractors.py":
        chunks = []
        rest = body
        for marker in (
            "class GazetteerExtractor",
            "class LLMExtractor",
            "class TfidfLogRegExtractor",
        ):
            pos = rest.find(marker)
            if pos > 0:
                chunks.extend(a12._split_lines(rest[:pos], a12.MAX_CELL_LINES))
                rest = rest[pos:]
        chunks.extend(a12._split_lines(rest, a12.MAX_CELL_LINES))
        return chunks
    return a12._split_lines(body, a12.MAX_CELL_LINES)


def chunk_title(section: str, module: str, part: str, idx: int) -> str:
    short = module.replace(".py", "")
    m = re.search(r"^(?:class|def) (\w+)", part, re.MULTILINE)
    anchor = m.group(1) if m else f"блок{idx + 1}"
    return f"{section}: {short} — {anchor}"


def code_section(section: str, modules: list[str]) -> list[dict]:
    cells: list[dict] = []
    for mod in modules:
        parts = module_chunks_nb(mod)
        for idx, part in enumerate(parts):
            if not part.strip():
                continue
            cells.append(a12.code(chunk_title(section, mod, part, idx), part))
    return cells


def load_notes() -> dict[int, str]:
    nb = json.loads(NOTES_NB.read_text(encoding="utf-8"))
    out: dict[int, str] = {}
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "markdown":
            continue
        src = cell.get("source", "")
        if isinstance(src, list):
            src = "".join(src)
        out[i] = src
    return out


def note_md(notes: dict[int, str], idx: int) -> dict:
    text = notes.get(idx, "")
    if idx in PLACEHOLDER_MD:
        text = PLACEHOLDER_PREFIX + text
    return a12.md(text)


def leaderboard_scores_cell() -> dict:
    body = """# Константы скопированы со страницы Submissions соревнования (прогон V13).
LB_FROM_KAGGLE_UI = pd.DataFrame(
    [
        {
            "файл": "submission.csv",
            "решение": "VLM фото+текст",
            "public": 0.31692,
            "private": 0.34126,
        },
        {
            "файл": "submission_baseline.csv",
            "решение": "газетир",
            "public": 0.30775,
            "private": 0.36245,
        },
    ]
)
display(LB_FROM_KAGGLE_UI)
"""
    return a12.code(
        "§12.2: таблица оценок с страницы сабмитов Kaggle",
        body,
    )


def build_cells(notes: dict[int, str]) -> list[dict]:
    img_md = notes.get(106, "## §12.2. Скриншот лидерборда")
    lb_image = {
        "cell_type": "markdown",
        "metadata": {},
        "source": [img_md],
        "attachments": {
            "leaderboard.png": {
                "image/png": base64.b64encode(LB_PNG.read_bytes()).decode(
                    "ascii"
                ),
            }
        },
    }

    cells: list[dict] = [
        note_md(notes, 0),
        note_md(notes, 1),
        a12.code("§2.1: импорты", IMPORTS),
        note_md(notes, 3),
        note_md(notes, 64),
        *code_section("§3", ["config.py", "devices.py", "data.py"]),
        a12.code(
            "§3.1: загрузка данных",
            """bundle = load_data(expect_full_size=True)
print("источник_данных:", bundle.source)
display(pd.DataFrame(bundle.manifest))
print_manifest_sha_checks(bundle.manifest)
""",
        ),
        note_md(notes, 66),
        note_md(notes, 67),
        *code_section(
            "§4",
            ["reporting.py", "vocab.py", "eda.py", "images.py"],
        ),
        a12.code(
            "§4.1: структура train/test",
            """cards_summary = describe_cards(bundle.train, bundle.test)
display(cards_summary)
""",
        ),
        note_md(notes, 69),
        a12.code(
            "§4.2: длины текстов",
            """fig_len = plot_text_length_distribution(bundle.train, bundle.test)
display(fig_len)
plt.close(fig_len)
""",
        ),
        note_md(notes, 71),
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
        note_md(notes, 73),
        a12.code(
            "§4.4: примеры карточек",
            """display(sample_cards_table(bundle.train, n=5))
""",
        ),
        note_md(notes, 75),
        a12.code(
            "§4.5: покрытие photo_url",
            """photo_stats = pd.DataFrame(
    [
        {"split": "train", **photo_coverage_frame(bundle.train)},
        {"split": "test", **photo_coverage_frame(bundle.test)},
    ]
)
display(photo_stats.rename(columns={
    "rows": "строк",
    "with_photo": "с_фото",
    "share": "доля",
}))
""",
        ),
        note_md(notes, 77),
        note_md(notes, 78),
        *code_section(
            "§5",
            [
                "prompts.py",
                "labeling.py",
                "reference.py",
                "evaluation.py",
                "kaggle_metric.py",
                "grounding.py",
                "submission.py",
                "llm.py",
                "vlm.py",
            ],
        ),
        a12.code(
            "§5.1: разбиение и разметка fit",
            """fit, dev, holdout = make_splits(
    bundle.train, DEV_SIZE, HOLDOUT_SIZE, SEED
)
print_split_report(
    fit,
    dev,
    holdout,
    seed=SEED,
    dev_target=DEV_SIZE,
    holdout_target=HOLDOUT_SIZE,
)
vocab_ranks = vocab_ranks_from_train(bundle.train, bundle.vocabs)
cards_by_id = {str(r['id']): r for r in bundle.train.to_dict('records')}
llm = LocalLLM(device=pick_llm_device())
print(
    "llm_device",
    pick_llm_device(),
    "vlm_device",
    pick_vlm_device(),
    flush=True,
)
label_sets, labeling_stats = compare_labeling_methods(
    fit.head(LABELING_FIT_SAMPLE_ROWS), bundle.vocabs, llm
)
stats_df = pd.DataFrame([s.__dict__ for s in labeling_stats])
for col in ("coverage", "avg_values_per_card"):
    if col in stats_df.columns:
        stats_df[col] = stats_df[col].astype(float).round(4)
if "elapsed_sec" in stats_df.columns:
    stats_df["elapsed_sec"] = stats_df["elapsed_sec"].astype(float).round(1)
display(stats_df.rename(columns={
    "method": "способ",
    "coverage": "покрытие",
    "avg_values_per_card": "среднее_значений",
    "elapsed_sec": "секунд",
}))
""",
        ),
        note_md(notes, 80),
        a12.code(
            "§5.2: текстовый эталон (сравнение)",
            """text_dev_reference = build_llm_proxy_reference(
    dev, llm, bundle.vocabs, vocab_ranks
)
print_reference_info("text")
print("text_dev_reference cards:", len(text_dev_reference))
""",
        ),
        note_md(notes, 82),
        a12.code(
            "§5.3: VLM-эталон dev (фото + текст)",
            """IMAGE_CACHE = WORK_DIR / "artifacts" / "image_cache"
reset_image_fetch_stats()
vlm = make_vlm(
    use_gpu=True,
    vocabs=bundle.vocabs,
    cards_by_id=cards_by_id,
)
dev_reference = build_vlm_proxy_reference(
    dev, vlm, bundle.vocabs, IMAGE_CACHE
)
print_reference_info("vlm")
print("dev_reference cards:", len(dev_reference))
""",
        ),
        note_md(notes, 84),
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
lm_df = pd.DataFrame(label_method_scores)
if "mean_proxy_f1" in lm_df.columns:
    lm_df["mean_proxy_f1"] = lm_df["mean_proxy_f1"].astype(float).round(4)
display(lm_df.rename(columns={
    "method": "способ",
    "mean_proxy_f1": "mean_proxy_f1",
}))
""",
        ),
        note_md(notes, 86),
        a12.code(
            "§7.1: прокси-F1 разметки на dev (те же id)",
            """rows, mean_proxy = per_slot_f1(
    dev_reference,
    label_sets_dev["combined"],
)
label_eval_df = pd.DataFrame([r.__dict__ for r in rows])
for col in ("precision", "recall", "f1"):
    if col in label_eval_df.columns:
        label_eval_df[col] = label_eval_df[col].astype(float).round(4)
display(label_eval_df.rename(columns={
    "slot": "слот",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "support": "support",
}))
print("mean per-slot F1 combined vs VLM-ref:", round(mean_proxy, 4))
""",
        ),
        note_md(notes, 88),
        a12.code(
            "§7.2: сверка с kaggle_metric.py (CSV-формат)",
            """ref_csv = build_submission(dev, dev_reference)
gaz_csv = build_submission(dev, label_sets_dev["gazetteer"])
official_gaz = official_metric_score(ref_csv, gaz_csv)
print(
    "kaggle_metric (proxy ref vs gazetteer):",
    round(official_gaz, 4),
)
""",
        ),
        note_md(notes, 90),
        note_md(notes, 91),
        *code_section("§8", ["extractors.py", "timing.py", "errors.py"]),
        a12.code(
            "§8.1: baseline-сабмит",
            """ARTIFACTS_DIR = WORK_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
baseline = GazetteerExtractor()
base_labels = baseline.predict(bundle.test, bundle.vocabs).labels
base_sub = build_submission(bundle.test, base_labels)
write_submission(base_sub, ARTIFACTS_DIR / "submission_baseline.csv")
base_sub[["id", "colors", "category", "occasion"]].head()
""",
        ),
        note_md(notes, 93),
        note_md(notes, 94),
        *code_section("§9", ["pipeline.py"]),
        a12.code(
            "§9.1: полный конвейер",
            """result = run(
    output_dir=WORK_DIR / "artifacts",
    use_llm=True,
    expect_full_size=True,
    dev_size=DEV_SIZE,
    holdout_size=HOLDOUT_SIZE,
    label_sets=label_sets,
    labeling_stats=labeling_stats,
    shared_llm=llm,
    fit_sample_rows=LABELING_FIT_SAMPLE_ROWS,
    dev_reference=dev_reference,
    use_vlm=True,
    shared_vlm=vlm,
)
scores_rounded = {
    k: round(v, 4) for k, v in result.dev_scores.items()
}
print("dev_scores:", scores_rounded)
print("chosen:", result.chosen_extractor)
print("holdout_mean_f1:", round(result.holdout_mean_f1, 4))
print("baseline_dev_f1:", round(result.baseline_dev_f1, 4))
""",
        ),
        note_md(notes, 96),
        a12.code(
            "§9.2: сравнение настроек генерации",
            """gen_df = pd.DataFrame(result.generation_compare_log)
if "dev_proxy_f1" in gen_df.columns:
    gen_df["dev_proxy_f1"] = gen_df["dev_proxy_f1"].astype(float).round(4)
if "elapsed_sec" in gen_df.columns:
    gen_df["elapsed_sec"] = gen_df["elapsed_sec"].astype(float).round(1)
display(gen_df)
""",
        ),
        note_md(notes, 98),
        a12.code(
            "§10.1: кандидаты и подбор классификатора",
            """scores = pd.Series(result.dev_scores).sort_values(ascending=False)
display(scores.round(4).to_frame("dev_proxy_f1"))
tuning = pd.DataFrame(result.tuning_log)
if "dev_proxy_f1" in tuning.columns:
    tuning["dev_proxy_f1"] = tuning["dev_proxy_f1"].astype(float).round(4)
display(tuning)
""",
        ),
        note_md(notes, 100),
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
        note_md(notes, 102),
        note_md(notes, 103),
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
frame[["id", "colors", "category", "occasion"]].head()
""",
        ),
        note_md(notes, 105),
        leaderboard_scores_cell(),
        lb_image,
        note_md(notes, 107),
        note_md(notes, 108),
    ]
    return cells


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
    if not NOTES_NB.is_file():
        raise SystemExit(f"нет заметок: {NOTES_NB}")
    if not LB_PNG.is_file():
        raise SystemExit(f"нет скрина LB: {LB_PNG}")
    notes = load_notes()
    cells = build_cells(notes)
    write_notebook(OUT_REPO, cells)
    write_notebook(HANDOFF, cells)
    print("wrote", OUT_REPO, "cells", len(cells))
    print("wrote", HANDOFF)


if __name__ == "__main__":
    main()