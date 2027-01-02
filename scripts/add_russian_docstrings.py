#!/usr/bin/env python3
"""Добавляет русские docstrings в модули avo_llm1 без перезаписи файла."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "avo_llm1"

NAME_HINTS: dict[str, str] = {
    "_sha256": "Считает SHA-256 файла.",
    "_directory_has_required_files": "Проверяет обязательные файлы в каталоге.",
    "_dedupe_paths_by_realpath": "Убирает дубликаты путей по realpath.",
    "_download_via_kaggle_api": "Скачивает данные через Kaggle API.",
    "_read_csv": "Читает CSV карточек.",
    "_check_schema": "Проверяет схему таблицы.",
    "_check_manifest": "Формирует строки манифеста файлов.",
    "cuda_count": "Число GPU CUDA.",
    "release_cuda_memory": "Освобождает память CUDA.",
    "cuda_mem_mib": "Свободная и полная память CUDA в МиБ.",
    "_guess_reason": "Краткая причина ошибки извлечения.",
    "fit": "Обучает извлекатель.",
    "predict": "Предсказывает атрибуты карточек.",
    "_build_group_prompt": "Промпт для группы слотов.",
    "_ground_text": "Ограничивает ответ словарём и текстом карточки.",
    "_keyword_hit": "Ищет ключевое слово в тексте.",
    "_ground_word_hits": "Сопоставляет слова со словарём.",
    "_normalize_token": "Нормализует токен.",
    "ground_card_slots": "Grounding по всем слотам карточки.",
    "photo_url_nonempty": "Доля карточек с непустым photo_url.",
    "_cache_path": "Путь кэша изображения по URL.",
    "_parse_cell": "Разбирает JSON-ячейку сабмита.",
    "_card_text": "Склеивает title и description.",
    "write_submission": "Записывает сабмит в CSV.",
}


def _doc_for(name: str, kind: str) -> str:
    if name in NAME_HINTS:
        return NAME_HINTS[name]
    if name.startswith("_"):
        return f"Служебная функция `{name}`."
    if kind == "class":
        return f"Класс `{name}`."
    if name == "__init__":
        return "Инициализация."
    return f"Функция `{name.replace('_', ' ')}`."


def _indent_of_line(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def process_file(path: Path) -> bool:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    inserts: list[tuple[int, str]] = []

    for node in ast.walk(tree):
        if not isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            continue
        if ast.get_docstring(node):
            continue
        kind = "class" if isinstance(node, ast.ClassDef) else "function"
        text = _doc_for(node.name, kind)
        base = node.lineno - 1
        indent = _indent_of_line(lines[base]) + "    "
        if node.body:
            at = node.body[0].lineno - 1
        else:
            at = base + 1
        block = f'{indent}"""{text}"""\n'
        inserts.append((at, block))

    if not inserts:
        return False
    for line_no, block in sorted(inserts, key=lambda x: -x[0]):
        lines.insert(line_no, block)
    path.write_text("".join(lines), encoding="utf-8")
    return True


def main() -> None:
    n = 0
    for path in sorted(SRC.glob("*.py")):
        if path.name == "__init__.py":
            continue
        if process_file(path):
            n += 1
            print("updated", path.name)
    print("files_changed", n)


if __name__ == "__main__":
    main()