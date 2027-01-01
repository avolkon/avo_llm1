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


def configure_hf_progress_bars() -> None:
    """Отключает прогресс-бары Hugging Face в сохранённых логах."""
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    try:
        from transformers.utils import logging as hf_logging

        hf_logging.disable_progress_bar()
    except ImportError:
        pass
    try:
        _ds = __import__("datasets")
        _ds.logging.disable_progress_bar()
    except ImportError:
        pass


DATA_MANIFEST: dict[str, str] = {}

LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LLM_REVISION = "main"

LABELING_FIT_SAMPLE_ROWS = 1500
LABELING_LLM_MAX_CARDS = 300
LABELING_MAX_NEW_TOKENS = 128
EXTRACT_MAX_NEW_TOKENS = 128
LLM_BATCH_SIZE = 8
VOCAB_PROMPT_TOP_N = 40
LLM_PROGRESS_EVERY = 50

VLM_MODEL = "Qwen/Qwen2-VL-2B-Instruct"
VLM_REVISION = "main"
VLM_MAX_NEW_TOKENS = 220
VLM_BATCH_SIZE = 1
VLM_PROGRESS_EVERY = 25
# Ограничение визуальных токенов Qwen2-VL (кратно 28*28).
VLM_PIXEL_FACTOR = 28 * 28
VLM_MIN_PIXELS = 512 * VLM_PIXEL_FACTOR
VLM_MAX_PIXELS = 640 * VLM_PIXEL_FACTOR
VLM_IMAGE_MAX_EDGE = 768
VLM_OOM_SCALES = (1.0, 0.75, 0.5, 0.35)
CARD_TITLE_MAX_CHARS = 220
CARD_DESCRIPTION_MAX_CHARS = 480

DEV_SIZE = 120
HOLDOUT_SIZE = 120
DEV_SIZE_FAST = 25
HOLDOUT_SIZE_FAST = 25
CLASSIFIER_FIT_MAX_ROWS = 2500
CLASSIFIER_GRID_C = (1.0,)
CLASSIFIER_GRID_THRESHOLD = (0.45, 0.55)
CLASSIFIER_MIN_CLASS_EXAMPLES = 20
CLASSIFIER_TOP_K = 2
CLASSIFIER_RELATIVE_TO_MAX = 0.5

# Тест: grounding отключаем — эталон Kaggle с vision-LLM допускает
# атрибуты с фото.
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
