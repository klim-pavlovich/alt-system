#!/usr/bin/env python3
"""
Пункт 2. Балансировка классов (языков) в датасете.

По умолчанию запускает текущую стратегию balanced-60 на основе create_subset_60.py.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description="Create balanced ASR subset by language")
    p.add_argument("--source", type=str, default="final_dataset", help="Папка исходного датасета")
    p.add_argument("--output", type=str, default="final_dataset_new", help="Папка выходного датасета")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--validation-report", action="store_true", help="Сгенерировать validation_report.md")
    p.add_argument(
        "--project-root",
        type=str,
        default=str(Path(__file__).resolve().parents[2]),
        help="Корень проекта, где лежит create_subset_60.py",
    )
    args = p.parse_args()

    project_root = Path(args.project_root).resolve()
    script = project_root / "create_subset_60.py"
    if not script.exists():
        raise FileNotFoundError(f"Не найден файл: {script}")

    cmd = [
        sys.executable,
        str(script),
        "--source",
        args.source,
        "--output",
        args.output,
        "--seed",
        str(args.seed),
    ]
    if args.validation_report:
        cmd.append("--validation-report")

    print("Запуск балансировки классов...")
    subprocess.run(cmd, cwd=project_root, check=True)
    print(f"Балансировка завершена. Результат: {args.output}")


if __name__ == "__main__":
    main()
