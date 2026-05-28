#!/usr/bin/env python3
"""
Унифицированный пайплайн:
separation (HT-Demucs) -> transcription (faster-whisper).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ALT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ALT_ROOT.parent


def run(cmd: list[str], cwd: Path) -> None:
    proc = subprocess.run(cmd, cwd=cwd)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")


def main() -> None:
    p = argparse.ArgumentParser(description="Unified ASR pipeline (no LLM stage)")
    p.add_argument("--data-root", type=str, default=str(PROJECT_ROOT / "data"))
    p.add_argument("--skip-separation", action="store_true")
    p.add_argument("--skip-transcription", action="store_true")
    p.add_argument("--whisper-model", type=str, default="medium")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = p.parse_args()

    data_root = Path(args.data_root).resolve()
    input_dir = data_root / "input"
    vocals_dir = data_root / "vocals"
    transcriptions_dir = data_root / "transcriptions"

    if not args.skip_separation:
        if not input_dir.exists():
            raise FileNotFoundError(f"Не найдена папка входа: {input_dir}")
        vocals_dir.mkdir(parents=True, exist_ok=True)
        run(
            [
                sys.executable,
                str(ALT_ROOT / "1_vocal_separation" / "run_demucs.py"),
                "--input",
                str(input_dir),
                "--out",
                str(vocals_dir),
            ],
            ALT_ROOT / "1_vocal_separation",
        )

    if not args.skip_transcription:
        transcriptions_dir.mkdir(parents=True, exist_ok=True)
        vocals_input = vocals_dir / "transcription_input"
        if not vocals_input.exists():
            legacy = vocals_dir / "htdemucs"
            vocals_input = legacy if legacy.exists() else vocals_dir
        run(
            [
                sys.executable,
                str(ALT_ROOT / "2_transcription" / "run_transcribe.py"),
                "--input",
                str(vocals_input),
                "--out",
                str(transcriptions_dir),
                "--model",
                args.whisper_model,
                "--device",
                args.device,
            ],
            ALT_ROOT / "2_transcription",
        )

    print("Unified pipeline finished.")


if __name__ == "__main__":
    main()
