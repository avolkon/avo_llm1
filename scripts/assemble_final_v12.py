#!/usr/bin/env python3
"""Сборка сдаваемого notebooks/avo_llm1.ipynb из src и прогона V12."""

from __future__ import annotations

import ast
import base64
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_notebook as bn  # noqa: E402

EXECUTED = Path("/cursor/stores/bot/handoff/avo-llm1_kaggle_v12_executed.ipynb")
LB_PNG = Path("/cursor/stores/bot/handoff/llm1_leaderboard.png")
OUT = ROOT / "notebooks" / "avo_llm1.ipynb"

MAX_CELL_LINES = 88

LIBRARY_GROUPS = [
    (["config.py", "devices.py"], "конфигурация и устройства"),
    (
        ["evaluation.py", "kaggle_metric.py"],
        "оценка и метрика соревнования",
    ),
    (["vocab.py", "data.py"], "словарь и загрузка данных"),
    (["images.py", "eda.py"], "изображения и разведка данных"),
    (["prompts.py", "labeling.py"], "промпты и разметка"),
    (["llm.py"], "текстовый LLM"),
    (["vlm.py"], "vision-LLM по фото"),
    (["extractors.py"], "извлекатели атрибутов"),
    (["timing.py", "errors.py"], "тайминги и разбор ошибок"),
    (
        ["submission.py", "grounding.py", "reference.py"],
        "сабмит, grounding и эталоны",
    ),
    (["pipeline.py"], "конвейер обучения и сравнения"),
]

GROUP_INTRO_MD = {
    "конфигурация и устройства": (
        "Константы соревнования, размеры выборок и выбор GPU для "
        "текстовой и vision-модели."
    ),
    "оценка и метрика соревнования": (
        "Per-slot F1 и официальная `kaggle_metric` для сверки CSV."
    ),
    "словарь и загрузка данных": (
        "Поиск данных в `/kaggle/input`, манифест и схема таблиц."
    ),
    "изображения и разведка данных": (
        "Загрузка фото по URL, кэш и функции EDA для train/test."
    ),
    "промпты и разметка": (
        "Регэксп, газетир, LLM и объединение слабых разметок на fit."
    ),
    "текстовый LLM": "Локальная Qwen2.5-1.5B для разметки и извлечения.",
    "vision-LLM по фото": (
        "Qwen2-VL-2B: кадрирование пикселей, OOM-retry и эталон по фото."
    ),
    "извлекатели атрибутов": (
        "Газетир, LLM по тексту, VLM фото+текст, TF-IDF и гибрид."
    ),
    "тайминги и разбор ошибок": (
        "Замер этапов конвейера и примеры ошибок по слотам."
    ),
    "сабмит, grounding и эталоны": (
        "CSV сабмита, ограничение ответов текстом карточки и "
        "VLM-прокси-эталон."
    ),
    "конвейер обучения и сравнения": (
        "Полный прогон: сравнение извлекателей, holdout и запись сабмитов."
    ),
}

TITLE_OUTPUT_ALIASES = {
    "§9.2: сравнение настроек генерации": (
        "§9.2: сравнение настроек генерации (ТЗ п.21)"
    ),
}


def cell_source(cell: dict) -> str:
    src = cell.get("source", "")
    if isinstance(src, list):
        return "".join(src)
    return str(src)


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}


def code(title: str, body: str) -> dict:
    src = f"# @title {title}\n{body.rstrip()}\n"
    bn.validate_ast(src, title)
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [line + "\n" for line in src.splitlines()],
    }


def module_body(name: str) -> str:
    raw = (bn.SRC / name).read_text(encoding="utf-8")
    body = bn.clean_inlined_body(bn.strip_module_header(raw))
    if name == "config.py":
        body = "\n".join(
            ln
            for ln in body.splitlines()
            if not re.match(r"^SEED\s*=", ln.strip())
        )
    return body.strip()


def module_chunks(name: str) -> list[str]:
    """Тела модулей; крупные файлы режем по маркерам."""
    body = module_body(name)
    if name == "vlm.py":
        pos = body.find("\ndef _vlm_generate_one")
        if pos > 0:
            return split_body(body[:pos]) + split_body(body[pos + 1 :])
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
                chunks.extend(split_body(rest[:pos]))
                rest = rest[pos:]
        chunks.extend(split_body(rest))
        return chunks
    if name == "extractors.py":
        chunks: list[str] = []
        rest = body
        for marker in (
            "class GazetteerExtractor",
            "class LLMExtractor",
            "class TfidfLogRegExtractor",
        ):
            pos = rest.find(marker)
            if pos > 0:
                chunks.extend(split_body(rest[:pos]))
                rest = rest[pos:]
        chunks.extend(split_body(rest))
        return chunks
    return split_body(f"# --- {name} ---\n{body}")


def split_body(body: str, max_lines: int = MAX_CELL_LINES) -> list[str]:
    """Делит тело модуля на куски не длиннее max_lines."""
    pieces = re.split(r"(?=^# --- .+ ---\n)", body, flags=re.MULTILINE)
    chunks: list[str] = []
    for piece in pieces:
        if not piece.strip():
            continue
        chunks.extend(_split_lines(piece, max_lines))
    return [c for c in chunks if c.strip()]


def _split_lines(body: str, max_lines: int) -> list[str]:
    """Режет модуль только перед верхнеуровневыми def/class."""
    lines = body.splitlines()
    out: list[list[str]] = []
    cur: list[str] = []
    for line in lines:
        is_top = line.startswith(("def ", "class ", "@dataclass"))
        if is_top and len(cur) >= max_lines:
            out.append(cur)
            cur = [line]
        else:
            cur.append(line)
    if cur:
        out.append(cur)
    return [
        "\n".join(part).strip()
        for part in out
        if any(p.strip() for p in part)
    ]


def library_cells() -> list[dict]:
    cells: list[dict] = []
    cells.append(
        md(
            "Ниже — инлайн-библиотека решения: конфигурация, загрузка, "
            "модели и конвейер. Код разбит на короткие ячейки для чтения."
        )
    )
    for modules, label in LIBRARY_GROUPS:
        bodies: list[str] = []
        for name in modules:
            if len(modules) == 1 and name in (
                "extractors.py",
                "pipeline.py",
                "vlm.py",
            ):
                bodies.extend(module_chunks(name))
            elif len(modules) == 1:
                bodies.extend(module_chunks(name))
            else:
                chunk = f"# --- {name} ---\n{module_body(name)}"
                bodies.extend(split_body(chunk))
        for idx, part in enumerate(bodies):
            suffix = " (продолжение)" if idx else ""
            short = label if len(bodies) == 1 else f"{label}{suffix}"
            cells.append(
                code(f"§2.2: библиотека — {short}", part),
            )
            if idx == 0 and label in GROUP_INTRO_MD:
                cells.append(md(GROUP_INTRO_MD[label] + "\n"))
    cells.append(
        md(
            "### Выводы §2\n\n"
            "Библиотека подключается автономно, без клонирования; сиды "
            "заданы в §2.1. Дальше загружаем данные соревнования."
        )
    )
    return cells


def title_key(cell: dict) -> str | None:
    for line in cell_source(cell).splitlines():
        if line.strip().startswith("# @title"):
            return line.strip().removeprefix("# @title").strip()
    return None


def load_output_map() -> dict[str, dict]:
    raw = json.loads(EXECUTED.read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    for cell in raw["cells"]:
        if cell["cell_type"] != "code":
            continue
        key = title_key(cell)
        if key:
            out[key] = cell
    return out


def attach_outputs(cells: list[dict], output_map: dict[str, dict]) -> None:
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        key = title_key(cell)
        if not key:
            continue
        lookup = key
        if key not in output_map and key in TITLE_OUTPUT_ALIASES:
            lookup = TITLE_OUTPUT_ALIASES[key]
        if lookup not in output_map:
            continue
        src_cell = output_map[lookup]
        cell["outputs"] = json.loads(json.dumps(src_cell.get("outputs", [])))
        cell["execution_count"] = src_cell.get("execution_count")


def leaderboard_cell() -> dict:
    png_b64 = base64.b64encode(LB_PNG.read_bytes()).decode("ascii")
    text = (
        "## Результат на Kaggle\n\n"
        "![Скриншот лидерборда mephi-llm-ner-product-attributes]"
        "(attachment:leaderboard.png)\n\n"
        "**Факт.** На скриншоте видны поздние сабмиты прогона V12: "
        "`submission.csv` (извлекатель VLM, фото и текст) — Public "
        "0.31692 и Private 0.34126; `submission_baseline.csv` (газетир) — "
        "Public 0.30775 и Private 0.36245. На public VLM выше газетира "
        "(0.31692 против 0.30775), на private — ниже (0.34126 против "
        "0.36245). На том же скрине остались более ранние отправки V8 "
        "(hybrid 0.31177 / 0.35543 и газетир с ошибочной подписью "
        "«baseline TF-IDF» с теми же 0.30775 / 0.36245).\n\n"
        "**Интерпретация.** Локальный dev по VLM-прокси-эталону для "
        "победителя давал 0.7173 (см. §9.1), а на лидерборде F1 около "
        "0.31–0.34 — разрыв большой. Прокси-эталон завышает оценку: "
        "скрытая разметка организаторов строилась другой vision-LLM и "
        "не совпадает с нашей локальной Qwen2-VL. Рост public у VLM при "
        "падении private намекает на сдвиг распределения между частями "
        "теста.\n\n"
        "**Решение.** Для сдачи оставляем финальный `submission.csv` "
        "с VLM фото+текст как лучший по dev-прокси; газетир сохраняем "
        "как `submission_baseline.csv`. Выводы по метрикам на тесте "
        "опираем на скриншот, а не на прокси 0.7173."
    )
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [text],
        "attachments": {
            "leaderboard.png": {"image/png": png_b64},
        },
    }


def build_cells() -> list[dict]:
    imp = '''from __future__ import annotations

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
'''
    cells: list[dict] = [
        md(
            "# Извлечение атрибутов товара (NER, закрытый словарь)\n\n"
            "**Анастасия Волконская, М25-555** | Kaggle: avolkon\n\n"
            "Извлечение атрибутов одежды и аксессуаров по тексту и фото "
            "на Kaggle (mephi-llm-ner-product-attributes).\n\n"
            "В этом ноутбуке решаем задачу заполнения 11 слотов "
            "каноническими значениями из `vocabs.json` для каждой "
            "карточки test и формирования CSV-сабмита.\n\n"
            "Главный исследовательский вопрос — что ближе к скрытой "
            "vision-разметке теста: правила и текстовый LLM по "
            "title/description или открытая VLM по фотографиям.\n\n"
            "Перед запуском в Kaggle просьба проверить, что включены "
            "**Accelerator: GPU T4 x2**, **Internet: On**, к ноутбуку "
            "подключены данные соревнования "
            "`mephi-llm-ner-product-attributes`. Работа рассчитана на "
            "запуск в среде Kaggle; другие Jupyter-среды не предусмотрены."
        ),
        md(
            "## §2. Импорты и конфигурация\n\n"
            "Подключаем зависимости, фиксируем сиды и загружаем "
            "инлайн-библиотеку решения."
        ),
        code("§2.1: импорты", imp),
        md(
            "**Факт.** В выводе §2.1: Python 3.13.16, torch 2.11.0+cu130, "
            "GPU Tesla T4, `fast_mode` False, рабочий каталог "
            "`/kaggle/working`; токен Kaggle API не задан.\n\n"
            "**Интерпретация.** Среда полного прогона V12 с двумя T4 "
            "доступна; данные ожидаем из `/kaggle/input`, а не через API.\n\n"
            "**Решение.** Подключить инлайн-библиотеку и загрузить таблицы "
            "соревнования."
        ),
        *library_cells(),
        md(
            "## §3. Загрузка и проверка данных\n\n"
            "Ищем файлы соревнования в `/kaggle/input` и печатаем манифест."
        ),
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
            "**Факт.** `source: kaggle_input`; в манифесте train 12 000 "
            "строк, test 400, файлы `vocabs.json`, `sample_submission.csv` "
            "и `kaggle_metric.py` с совпадающими SHA-256.\n\n"
            "**Интерпретация.** Полный комплект данных соревнования "
            "подключён из input, скачивание не понадобилось.\n\n"
            "**Решение.** Перейти к описательной статистике train/test."
        ),
        md(
            "## §4. EDA\n\n"
            "Структура таблиц, тексты, словарь и покрытие ссылок на фото."
        ),
        code(
            "§4.1: структура train/test",
            """cards_summary = describe_cards(bundle.train, bundle.test)
display(cards_summary)
""",
        ),
        md(
            "**Факт.** Train 12 000 и test 400 уникальных `id`; пустых "
            "title нет; доля пустых description 5,38% на train и 1,25% "
            "на test; средняя длина description выше на test (≈374 против "
            "≈255 символов).\n\n"
            "**Интерпретация.** Тексты test чуть длиннее; доля карточек "
            "без описания мала, но не нулевая.\n\n"
            "**Решение.** Смотреть распределения длин и покрытие словаря."
        ),
        code(
            "§4.2: длины текстов",
            """fig_len = plot_text_length_distribution(bundle.train, bundle.test)
display(fig_len)
plt.close(fig_len)
""",
        ),
        md(
            "**Факт.** Гистограммы длин title и description на train и test "
            "имеют схожий вид; хвосты длиннее у description.\n\n"
            "**Интерпретация.** Сильного сдвига масштаба текстов между "
            "сплитами не видно.\n\n"
            "**Решение.** Проверить словарь и доли явных упоминаний слотов."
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
            "**Факт.** В словаре 11 слотов (colors 19 значений, brand 269); "
            "доля карточек train с текстовым упоминанием слота выше всего "
            "у brand (0,495) и category (0,437), низкая у heel (0,004) и "
            "fit (0,005).\n\n"
            "**Интерпретация.** Часть атрибутов редко пишут явно в тексте "
            "— для них важны фото и модели.\n\n"
            "**Решение.** Перейти к примерам карточек и полю `photo_url`."
        ),
        code(
            "§4.4: примеры карточек",
            """display(sample_cards_table(bundle.train, n=5))
""",
        ),
        md(
            "**Факт.** В выборке из пяти train-карточек видны разные "
            "категории (обувь, верх, аксессуары) с набором слотов в тексте.\n\n"
            "**Интерпретация.** Задача смешанная: часть признаков только "
            "в описании или на изображении.\n\n"
            "**Решение.** Оценить полноту `photo_url` на train и test."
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
            "**Факт.** Доля непустых `photo_url` равна 1,0 и на train "
            "(12 000), и на test (400).\n\n"
            "**Интерпретация.** VLM может опираться на фото для каждой "
            "карточки; сбои возможны при загрузке по HTTP (см. §5.3).\n\n"
            "**Решение.** Построить слабую разметку на fit и VLM-эталон dev."
        ),
        md(
            "## §5–7. Разметка, метрика, baseline\n\n"
            "Слабая разметка на fit, VLM-прокси-эталон на dev и "
            "сверка метрик перед извлекателями."
        ),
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
        md(
            "**Факт.** Устройства: `llm_device cuda:0`, `vlm_device cuda:1`; "
            "на 300 карточках fit regex coverage 0,024, газетир 0,138, LLM "
            "0,119, combined 0,140; LLM-этап ≈298 с.\n\n"
            "**Интерпретация.** Газетир покрывает больше слотов, чем чистый "
            "LLM-ответ; объединение слегка поднимает coverage.\n\n"
            "**Решение.** Сравнить текстовый и VLM-прокси-эталоны на dev."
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
            "**Факт.** Построено 120 текстовых прокси-меток на dev; в выводе "
            "напечатаны ограничения grounding (только значения из текста).\n\n"
            "**Интерпретация.** Эталон завышает газетир относительно "
            "лидерборда — используем его лишь для сравнения с VLM-эталоном.\n\n"
            "**Решение.** Основной dev-эталон — VLM по фото (§5.3)."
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
            "**Факт.** VLM на `cuda:1`; smoke-тест прошёл; в логе 225 строк "
            "`image_fetch_failed` при HTTP-загрузке фото (кадры пропущены, "
            "прогон не останавливался); эталон dev — 120 карточек.\n\n"
            "**Интерпретация.** Часть URL недоступна из Kaggle; для них "
            "модель опиралась на текст. Это источник шума в прокси-метрике.\n\n"
            "**Решение.** Сравнить способы разметки с VLM-эталоном (§6–7)."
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
            "**Факт.** Mean proxy F1 к VLM-эталону: regex 0,105, газетир "
            "0,450, combined 0,443 (LLM-строка в таблице пропущена).\n\n"
            "**Интерпретация.** На прокси-эталоне газетир чуть сильнее "
            "объединённой разметки.\n\n"
            "**Решение.** Проверить per-slot F1 и официальную метрику CSV."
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
            "**Факт.** Средний per-slot F1 combined-разметки против "
            "VLM-эталона: 0,4431; таблица по слотам в выводе выше.\n\n"
            "**Интерпретация.** Слабая разметка близка к газетиру по "
            "среднему F1, но отдельные слоты проседают.\n\n"
            "**Решение.** Сверить JSON-ячейки с `kaggle_metric`."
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
            "**Факт.** Официальная метрика на dev: proxy ref против "
            "газетира = 0,4499.\n\n"
            "**Интерпретация.** Совпадает с порядком F1 из §6.1; формат "
            "сабмита корректен.\n\n"
            "**Решение.** Записать baseline-газетир и запустить полный "
            "конвейер извлекателей."
        ),
        md(
            "## §8. Baseline и сабмит\n\n"
            "Обязательный газетирный бейзлайн в отдельный CSV для test."
        ),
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
            "**Факт.** Сформирован `submission_baseline.csv` из газетира; "
            "в превью — 400 строк test с JSON-ячейками по слотам.\n\n"
            "**Интерпретация.** Это обязательный простой бейзлайн, не TF-IDF.\n\n"
            "**Решение.** Запустить сравнение извлекателей на dev (§9)."
        ),
        md(
            "## §9. Извлекатели и сравнение на dev\n\n"
            "Полный конвейер сравнивает LLM, VLM, TF-IDF и гибрид на "
            "VLM-прокси-эталоне."
        ),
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
            "**Факт.** `dev_scores`: vlm_photo_text 0,7173, газетир 0,4499, "
            "лучший текстовый LLM (prompt 2) 0,4441, hybrid 0,4316, tfidf "
            "0,0535; выбран `vlm_photo_text`; holdout mean F1 0,5777.\n\n"
            "**Интерпретация.** VLM фото+текст лидирует на прокси-эталоне; "
            "TF-IDF почти нулевой; holdout ниже dev из-за другого сплита.\n\n"
            "**Решение.** Зафиксировать сабмит VLM и сравнить настройки "
            "генерации LLM."
        ),
        code(
            "§9.2: сравнение настроек генерации",
            """gen_df = pd.DataFrame(result.generation_compare_log)
display(gen_df)
""",
        ),
        md(
            "**Факт.** На 120 карточках dev: greedy_128 — dev_proxy_f1 "
            "0,4441 за 0,84 с; few_shot_128 — 0,4169 за 0,81 с; стиль "
            "промпта 2 и 3 соответственно.\n\n"
            "**Интерпретация.** Greedy с промптом 2 чуть лучше few-shot на "
            "том же эталоне.\n\n"
            "**Решение.** Оставить greedy и промпт 2 для текстового LLM."
        ),
        code(
            "§10.1: кандидаты и подбор классификатора",
            """scores = pd.Series(result.dev_scores).sort_values(ascending=False)
display(scores.to_frame("dev_proxy_f1"))
display(pd.DataFrame(result.tuning_log))
""",
        ),
        md(
            "**Факт.** Ранжирование совпадает с §9.1; в `tuning_log` лучший "
            "TF-IDF dev_proxy_f1 ≈0,053 при C=1.0 и пороге 0,45 (~2,1 с).\n\n"
            "**Интерпретация.** Линейный TF-IDF не конкурирует с LLM/VLM.\n\n"
            "**Решение.** Разобрать ошибки holdout по слотам (§11)."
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
            "**Факт.** Таблица F1 по 11 слотам на holdout против VLM-эталона; "
            "в примерах — пропуски цветов и ложные срабатывания (см. вывод).\n\n"
            "**Интерпретация.** Часть ошибок связана с цветом на фото при "
            "неполном тексте.\n\n"
            "**Решение.** Проверить финальный CSV и отправить на Kaggle."
        ),
        md(
            "## §12. Test и финальный сабмит\n\n"
            "Проверка финального CSV перед отправкой на Kaggle."
        ),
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
            "**Факт.** `check_submission` прошёл для 400 id; JSON-ячейки и "
            "значения из словаря согласованы с test.\n\n"
            "**Интерпретация.** Файл готов к загрузке как `submission.csv`.\n\n"
            "**Решение.** Сверить позицию на лидерборде (ниже)."
        ),
        leaderboard_cell(),
        md(
            "## §13. Итоги проекта\n\n"
            "Сводка dev по прокси-эталону и сравнение с лидербордом Kaggle.\n\n"
            "| Извлекатель | dev F1 (VLM-прокси-эталон) |\n"
            "|---|---:|\n"
            "| vlm_photo_text | 0.7173 |\n"
            "| baseline_gazetteer | 0.4499 |\n"
            "| llm_prompt_2 | 0.4441 |\n"
            "| hybrid | 0.4316 |\n"
            "| llm_prompt_3 | 0.4169 |\n"
            "| llm_prompt_1 | 0.4066 |\n"
            "| tfidf_logreg | 0.0535 |\n\n"
            "**Ответ на главный вопрос.** На локальном dev с VLM-прокси-эталоном "
            "сильнее оказалась открытая VLM по фото и тексту (0.7173), а не "
            "газетир (0.4499) и не текстовый LLM (лучший prompt 2: 0.4441). "
            "На Kaggle по скриншоту лидерборда картина иная: по public "
            "побеждает финальный VLM-сабмит, по private сильнее газетир "
            "(точные значения — на скриншоте выше).\n\n"
            "**Ограничения.** Прокси-эталон VLM (Qwen2-VL-2B) завышает оценку "
            "относительно скрытой разметки организаторов; разрыв между dev "
            "0.7173 и оценкой на Kaggle это подтверждает. 225 нефатальных сбоев "
            "загрузки фото по HTTP; кэш изображений в рабочем каталоге нужен "
            "для повторных прогонов VLM. Формат сабмита проверен `check_submission` "
            "и официальной `kaggle_metric`.\n\n"
            "**Главная оценка** — public/private скор Kaggle на скриншоте выше."
        ),
    ]
    return cells


def fix_long_lines_in_cells(cells: list[dict]) -> None:
    """Переносит длинные строки в коде библиотеки для flake8 E501."""
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        src = cell_source(cell)
        lines = src.splitlines()
        changed = False
        new_lines: list[str] = []
        for line in lines:
            if len(line) <= 79 or line.strip().startswith("#"):
                new_lines.append(line)
                continue
            if "print(" in line and line.count(",") >= 1:
                new_lines.append(line)
                continue
            # simple paren wrap for assignments
            m = re.match(r"(\s*)(\w+)\s*=\s*(.+)", line)
            if m and len(line) > 79:
                indent, name, rest = m.groups()
                if len(rest) > 50:
                    new_lines.append(f"{indent}{name} = (")
                    new_lines.append(f"{indent}    {rest.rstrip(')')}")
                    new_lines.append(f"{indent})")
                    changed = True
                    continue
            new_lines.append(line)
        if changed:
            cell["source"] = [ln + "\n" for ln in new_lines]


def main() -> None:
    if not EXECUTED.is_file():
        raise SystemExit(f"нет прогона: {EXECUTED}")
    if not LB_PNG.is_file():
        raise SystemExit(f"нет скрина LB: {LB_PNG}")
    output_map = load_output_map()
    cells = build_cells()
    attach_outputs(cells, output_map)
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
    print("wrote", OUT, "cells", len(cells))


if __name__ == "__main__":
    main()