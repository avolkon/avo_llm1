"""Единая конфигурация проекта.

Здесь будут заданы seed, пути к данным, контрольные суммы файлов,
идентификаторы и ревизии моделей, а также настройки генерации.

Основной запуск ноутбука выполняется на Kaggle: данные соревнования
подключены в /kaggle/input/... Если данные не подключены, запасной путь
скачивает их через Kaggle API.
"""

import os
from pathlib import Path

SEED = 42
COMPETITION = "mephi-llm-ner-product-attributes"
KAGGLE_INPUT_DIR = Path(
    os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"),
)

# МЕСТО ДЛЯ ТОКЕНА KAGGLE (запасная загрузка через Kaggle API).
# Токен будет предоставлен позднее. Не записывать значение токена в код:
# читать его из переменной окружения или секретов Kaggle/Colab.
KAGGLE_API_TOKEN_PLACEHOLDER = ""
KAGGLE_TOKEN_ENV = "KAGGLE_API_TOKEN"

# Имя файла -> SHA-256. Заполнить после первого получения данных.
DATA_MANIFEST: dict[str, str] = {}

LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LLM_REVISION = "main"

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
