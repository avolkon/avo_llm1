#!/usr/bin/env python3
"""Сборка монолитного notebooks/avo_llm1.ipynb из модулей src/."""

from __future__ import annotations

import json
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
    "labeling.py",
    "llm.py",
    "extractors.py",
    "errors.py",
    "submission.py",
    "pipeline.py",
]


def strip_module_header(text: str) -> str:
    lines = text.splitlines()
    if lines and lines[0].startswith('"""'):
        idx = 1
        while idx < len(lines) and not lines[idx].strip().endswith('"""'):
            idx += 1
        lines = lines[idx + 1 :]
    return "\n".join(lines)


def inline_sources() -> str:
    chunks: list[str] = []
    for name in MODULES_ORDER:
        raw = (SRC / name).read_text(encoding="utf-8")
        body = strip_module_header(raw)
        cleaned = []
        for line in body.splitlines():
            if "avo_llm1" in line and ("import" in line):
                continue
            cleaned.append(line)
        body = "\n".join(cleaned)
        chunks.append(f"# --- {name} ---\n{body}")
    return "\n\n".join(chunks)


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}


def code(title: str, body: str) -> dict:
    src = f"# @title {title}\n{body}"
    return {"cell_type": "code", "metadata": {}, "outputs": [],
            "source": [line + "\n" for line in src.splitlines()]}


def note_after(text: str) -> dict:
    return md(
        f"{text}\n\n> **Решение:** продолжаем по плану техдизайна; "
        "числа берём только из вывода ячейки выше."
    )


def build() -> None:
    lib = inline_sources()
    cells = [
        md(
            "# Извлечение атрибутов товара (avo_llm1)\n\n"
            "Учебное задание: 11 слотов, закрытый словарь, соревнование "
            "`mephi-llm-ner-product-attributes`."
        ),
        md("## §2. Импорты и конфигурация"),
        code(
            "§2.1: импорты",
            """import json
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
KAGGLE_API_TOKEN = os.environ.get("KAGGLE_API_TOKEN", "")  # пусто: секрет Kaggle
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
            """from pathlib import Path

DATA_DIR = None  # на Kaggle данные в /kaggle/input/...
bundle = load_data(data_dir=DATA_DIR, allow_download=True, expect_full_size=True)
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
            """fit, dev, holdout = make_splits(bundle.train, 40, 40, SEED)
cards_by_id = {str(r['id']): r for r in fit.to_dict('records')}
llm = LocalLLM() if torch.cuda.is_available() else GazetteerLLM(bundle.vocabs, cards_by_id)
label_sets, labeling_stats = compare_labeling_methods(fit.head(2000), bundle.vocabs, llm)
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
pred = label_sets['combined'] if 'combined' in label_sets else label_sets['gazetteer']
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
    write_submission(base_sub, Path('/kaggle/working/submission_baseline.csv'))
base_sub.head()
""",
        ),
        note_after(
            "Baseline по газетиру записан в submission_baseline.csv и "
            "проходит проверку схемы."
        ),
        md("## §9–12. Извлекатели, holdout, ошибки, финальный сабмит"),
        code(
            "§9.1: полный конвейер",
            """result = run(
    data_dir=DATA_DIR,
    output_dir=Path('/kaggle/working/artifacts'),
    use_llm=torch.cuda.is_available(),
    expect_full_size=True,
)
result.dev_scores, result.chosen_extractor, result.holdout_mean_f1
""",
        ),
        note_after(
            "Итоговый извлекатель выбран по прокси mean per-slot F1 на dev; "
            "holdout использован один раз."
        ),
        code(
            "§12.1: финальный сабмит",
            """final_path = Path('/kaggle/working/submission.csv')
frame = pd.read_csv(final_path, dtype={'id': str})
check_submission(frame, frame, test=bundle.test, vocabs=bundle.vocabs,
                 sample=bundle.sample_submission)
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
        md("![место для скриншота лидерборда после сабмита An](leaderboard.png)"),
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
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    build()