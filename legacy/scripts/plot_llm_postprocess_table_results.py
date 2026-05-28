#!/usr/bin/env python3
"""
Обёртка для локального скрипта (каталог _internal в .gitignore):

  python legacy/scripts/_internal/plot_llm_postprocess_comparison.py
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "legacy" / "scripts" / "_internal" / "plot_llm_postprocess_comparison.py"

if __name__ == "__main__":
    if not SCRIPT.exists():
        raise FileNotFoundError(
            f"Локальный скрипт не найден: {SCRIPT}\n"
            "Каталог legacy/scripts/_internal/ не публикуется в git — скопируйте с рабочей машины."
        )
    sys.argv[0] = str(SCRIPT)
    runpy.run_path(str(SCRIPT), run_name="__main__")
