# avo_llm1 — извлечение атрибутов товара

Учебный проект Яндекс Практикума «Домашнее задание №1. Извлечение атрибутов товара — LLM NER». По карточке товара извлекаем 11 атрибутов и приводим их к значениям закрытого словаря `vocabs.json`. Соревнование: [MEPhI: LLM: NER: Product Attributes](https://www.kaggle.com/competitions/mephi-llm-ner-product-attributes).

## Состояние

- Реализован пакет `src/avo_llm1/` (данные, EDA, разметка, извлекатели, метрика, сабмит, CLI).
- Тесты на синтетических фикстурах в `tests/fixtures/synthetic/`.
- Монолитный ноутбук `notebooks/avo_llm1.ipynb` (сборка: `python3 scripts/build_notebook.py`).
- Полный прогон на данных соревнования (12 000 / 400 строк) — на Kaggle с GPU после подключения датасета.

## Разработка

```bash
pip install -r requirements.txt
PYTHONPATH=src:/workspace python3 -m pytest -q
PYTHONPATH=src python3 -m flake8 src tests --max-line-length=79
PYTHONPATH=src python3 -m avo_llm1.cli \
  --data-dir tests/fixtures/synthetic \
  --output-dir artifacts \
  --synthetic \
  --dev-size 20 --holdout-size 20
```

## Kaggle

1. Создать ноутбук, привязать к соревнованию, включить **GPU** и **Internet**.
2. Подключить датасет `mephi-llm-ner-product-attributes`.
3. Загрузить `notebooks/avo_llm1.ipynb` и выполнить **Run All**.
4. Сабмиты: `/kaggle/working/submission_baseline.csv` и `submission.csv` (автоотправка в ноутбуке не делается).

Запасной путь: переменная `KAGGLE_API_TOKEN` (секрет Kaggle), если input не подключён.

Оценка времени на Kaggle (проектная, до замера): ~20–45 мин на GPU T4/P100 с `Qwen2.5-1.5B-Instruct`; без LLM (только газетир/классификатор) — несколько минут.

## Структура

| Путь | Назначение |
|---|---|
| `src/avo_llm1/` | Код решения |
| `tests/` | pytest |
| `notebooks/avo_llm1.ipynb` | Сдача |
| `scripts/build_notebook.py` | Пересборка ноутбука из `src/` |
| `Разработка/` | ТЗ, техдизайн, эпики |

Документация: см. `Разработка/` (ТЗ, техдизайн, открытые вопросы).
