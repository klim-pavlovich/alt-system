#!/usr/bin/env python3
"""
Пункт 4. Отдельный запуск модуля транскрипции.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description="Run faster-whisper transcription module")
    p.add_argument("--input", type=str, required=True, help="Путь к папке с vocals.wav")
    p.add_argument("--out", type=str, default="data/transcriptions", help="Папка вывода транскрипций")
    p.add_argument("--model", type=str, default="medium", help="Whisper model size")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = p.parse_args()

    alt_root = Path(__file__).resolve().parents[1]
    script = alt_root / "2_transcription" / "run_transcribe.py"
    cmd = [
        sys.executable,
        str(script),
        "--input",
        str(Path(args.input).resolve()),
        "--out",
        str(Path(args.out).resolve()),
        "--model",
        args.model,
        "--device",
        args.device,
    ]

    print("Запуск транскрипции...")
    subprocess.run(cmd, cwd=script.parent, check=True)
    print("Транскрипция завершена.")


if __name__ == "__main__":
    main()
