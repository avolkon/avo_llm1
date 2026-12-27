"""Командный интерфейс для воспроизведения результатов."""

from __future__ import annotations

import argparse
from pathlib import Path

from avo_llm1.pipeline import run


def main() -> None:
    """Запускает конвейер без интерактивного ввода."""
    parser = argparse.ArgumentParser(description="Конвейер avo_llm1")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="каталог с train/test/vocabs (иначе kaggle input или data/)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="куда сохранить сабмиты и отчёты",
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="загрузить реальную LLM (нужен GPU)",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="не требовать 12000/400 строк (локальные фикстуры)",
    )
    parser.add_argument("--dev-size", type=int, default=40)
    parser.add_argument("--holdout-size", type=int, default=40)
    args = parser.parse_args()

    result = run(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        use_llm=args.use_llm,
        expect_full_size=not args.synthetic,
        dev_size=args.dev_size,
        holdout_size=args.holdout_size,
    )
    print("chosen:", result.chosen_extractor)
    print("holdout proxy f1:", round(result.holdout_mean_f1, 4))


if __name__ == "__main__":
    main()
