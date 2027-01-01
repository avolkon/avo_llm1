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

LABELING_FIT_SAMPLE_ROWS = 2000
LABELING_LLM_MAX_CARDS = 400
LABELING_MAX_NEW_TOKENS = 128
EXTRACT_MAX_NEW_TOKENS = 128
LLM_BATCH_SIZE = 8
VOCAB_PROMPT_TOP_N = 40
LLM_PROGRESS_EVERY = 50

DEV_SIZE = 180
HOLDOUT_SIZE = 180
DEV_SIZE_FAST = 25
HOLDOUT_SIZE_FAST = 25
CLASSIFIER_FIT_MAX_ROWS = 2500
CLASSIFIER_GRID_C = (1.0,)
CLASSIFIER_GRID_THRESHOLD = (0.45, 0.55)
CLASSIFIER_MIN_CLASS_EXAMPLES = 20
CLASSIFIER_TOP_K = 2
CLASSIFIER_RELATIVE_TO_MAX = 0.5

# Тест: grounding отключаем — эталон Kaggle с vision-LLM допускает атрибуты с фото.
GROUND_TEST_PREDICTIONS = (
    os.environ.get("AVO_LLM1_GROUND_TEST", "0") == "1"
)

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