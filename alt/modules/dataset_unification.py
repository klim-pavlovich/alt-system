#!/usr/bin/env python3
"""
Унификация датасета:
- нормализация текста
- унификация имен файлов
- сбор единого metadata.json

Модуль переиспользует текущий скрипт create_final_dataset.py.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description="Unify MulJam + Jamendo dataset for ASR experiments")
    p.add_argument(
        "--project-root",
        type=str,
        default=str(Path(__file__).resolve().parents[2]),
        help="Корень проекта, где лежит create_final_dataset.py",
    )
    args = p.parse_args()

    project_root = Path(args.project_root).resolve()
    script = project_root / "create_final_dataset.py"
    if not script.exists():
        raise FileNotFoundError(f"Не найден файл: {script}")

    print(f"Запуск унификации датасета: {script}")
    subprocess.run([sys.executable, str(script)], cwd=project_root, check=True)
    print("Унификация завершена. Результат: final_dataset/")


if __name__ == "__main__":
    main()
