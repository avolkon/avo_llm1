"""Единая конфигурация проекта."""

import os
from pathlib import Path

SEED = 42
COMPETITION = "mephi-llm-ner-product-attributes"
KAGGLE_INPUT_DIR = Path(
    os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"),
)

KAGGLE_API_TOKEN_PLACEHOLDER = ""
KAGGLE_TOKEN_ENV = "KAGGLE_API_TOKEN"

DATA_MANIFEST: dict[str, str] = {}

LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LLM_REVISION = "main"

# Проектные лимиты скорости (согласованы с техдизайном §3.3, §4.6).
LABELING_FIT_SAMPLE_ROWS = 2000
LABELING_LLM_MAX_CARDS = 400
LABELING_MAX_NEW_TOKENS = 128
EXTRACT_MAX_NEW_TOKENS = 192
LLM_BATCH_SIZE = 8
VOCAB_PROMPT_TOP_N = 40
LLM_PROGRESS_EVERY = 50

SLOTS = (
    "colors",
    "materials",
    "length",
    "size",
    "category",
    "pattern",
    "occasion",
    "season",
    "brand",
    "heel",
    "fit",
)