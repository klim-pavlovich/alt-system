#!/usr/bin/env python3
"""Unified CLI for modular ALT pipeline and experiments."""
import argparse
import subprocess
import sys
from pathlib import Path

ALT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ALT_DIR.parent
DEFAULT_DATA = PROJECT_ROOT / "data"


def run(cmd: list[str], cwd: Path) -> bool:
    r = subprocess.run(cmd, cwd=cwd)
    if r.returncode != 0:
        print(f"Ошибка: {' '.join(cmd)}")
        return False
    return True


def resolve_vocals_input(vocals_dir: Path) -> Path:
    if (vocals_dir / "transcription_input").exists():
        return vocals_dir / "transcription_input"
    if (vocals_dir / "htdemucs").exists():
        return vocals_dir / "htdemucs"
    return vocals_dir


def run_full_pipeline(args: argparse.Namespace) -> int:
    data = Path(args.data).resolve()
    input_dir = data / "input"
    vocals_dir = data / "vocals"
    trans_dir = data / "transcriptions"

    if not args.skip_separation:
        if not input_dir.exists():
            print("Нет папки data/input. Создайте и положите туда аудио или укажите --data.")
            return 1
        vocals_dir.mkdir(parents=True, exist_ok=True)
        sep_cmd = [
            sys.executable,
            "run_demucs.py",
            "--input",
            str(input_dir),
            "--out",
            str(vocals_dir),
        ]
        if not run(sep_cmd, ALT_DIR / "1_vocal_separation"):
            return 1
        vocals_input = resolve_vocals_input(vocals_dir)
    else:
        vocals_input = resolve_vocals_input(vocals_dir)

    if not args.skip_transcription:
        trans_dir.mkdir(parents=True, exist_ok=True)
        trans_cmd = [
            sys.executable,
            "run_transcribe.py",
            "--input",
            str(vocals_input),
            "--out",
            str(trans_dir),
            "--model",
            args.whisper_model,
            "--device",
            args.device,
        ]
        if not run(trans_cmd, ALT_DIR / "2_transcription"):
            return 1

    print("Пайплайн завершён.")
    return 0


def run_experiment(args: argparse.Namespace) -> int:
    cmd = [
        sys.executable,
        str(ALT_DIR / "modules" / "experiment_runner.py"),
        "--dataset",
        str(Path(args.dataset).resolve()),
        "--out-csv",
        str(Path(args.out_csv).resolve()),
        "--whisper-model",
        args.whisper_model,
        "--device",
        args.device,
        "--limit",
        str(args.limit),
    ]
    if args.use_demucs:
        cmd.append("--use-demucs")
    if not run(cmd, PROJECT_ROOT):
        return 1
    return 0


def main() -> None:
    p = argparse.ArgumentParser(description="ALT modular pipeline and test runner")
    subparsers = p.add_subparsers(dest="command", required=False)

    run_parser = subparsers.add_parser("run", help="Запуск Demucs -> Whisper")
    run_parser.add_argument("--data", type=str, default=str(DEFAULT_DATA), help="Корневая папка data/ (input, vocals, transcriptions)")
    run_parser.add_argument("--skip-separation", "--skip-sep", action="store_true", help="Пропустить этап 1")
    run_parser.add_argument("--skip-transcription", "--skip-transcribe", action="store_true", help="Пропустить этап 2")
    run_parser.add_argument("--whisper-model", type=str, default="medium")
    run_parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])

    experiment_parser = subparsers.add_parser("experiment", help="Запуск тестового ASR-эксперимента")
    experiment_parser.add_argument("--dataset", type=str, default=str(PROJECT_ROOT / "final_dataset_new"))
    experiment_parser.add_argument("--out-csv", type=str, default=str(PROJECT_ROOT / "reports" / "tables" / "asr_experiment.csv"))
    experiment_parser.add_argument("--use-demucs", action="store_true", help="Включить сепарацию перед ASR")
    experiment_parser.add_argument("--whisper-model", type=str, default="medium")
    experiment_parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    experiment_parser.add_argument("--limit", type=int, default=0, help="Ограничить число треков (0 = все)")

    args = p.parse_args()
    selected = args.command or "run"
    if selected == "run":
        sys.exit(run_full_pipeline(args))
    if selected == "experiment":
        sys.exit(run_experiment(args))
    p.print_help()
    sys.exit(1)


if __name__ == "__main__":
    main()
