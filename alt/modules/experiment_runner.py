#!/usr/bin/env python3
"""
Автоматизация эксперимента:
- загрузка аудио
- опциональный Demucs (bool флаг)
- запуск Whisper/faster-whisper
- расчет метрик
- сохранение результатов в CSV
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALT_ROOT = PROJECT_ROOT / "alt"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from evaluation_system_new import ALTEvaluator  # noqa: E402
from alt.common.audio_processing import collect_audio_files, run_cmd  # noqa: E402


def ffprobe_duration(path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return 0.0
    try:
        return float(proc.stdout.strip())
    except Exception:
        return 0.0


def load_reference_map(dataset_root: Path) -> dict[str, str]:
    metadata_path = dataset_root / "metadata.json"
    references: dict[str, str] = {}
    if metadata_path.exists():
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        for t in meta.get("tracks", []):
            audio_name = t.get("audio_file", "")
            txt_name = t.get("transcription_file", "")
            txt_path = dataset_root / "transcriptions" / txt_name
            if audio_name and txt_path.exists():
                references[audio_name] = txt_path.read_text(encoding="utf-8").strip()
    return references


def transcribe_single(model, audio_path: Path) -> str:
    segments, _ = model.transcribe(str(audio_path), language=None, word_timestamps=False)
    segs = list(segments)
    return " ".join(s.text for s in segs).strip()


def main() -> None:
    p = argparse.ArgumentParser(description="Run ASR experiment with optional Demucs and CSV export")
    p.add_argument("--dataset", type=str, required=True, help="Папка датасета (audio/, transcriptions/, metadata.json)")
    p.add_argument("--out-csv", type=str, default="results_of_experiments/asr_experiment.csv")
    p.add_argument("--use-demucs", action="store_true", help="Включить предварительную HT-Demucs сепарацию")
    p.add_argument("--whisper-model", type=str, default="medium")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--limit", type=int, default=0, help="Ограничить количество треков (0 = все)")
    args = p.parse_args()

    dataset = Path(args.dataset).resolve()
    audio_dir = dataset / "audio"
    if not audio_dir.exists():
        raise FileNotFoundError(f"Нет папки audio: {audio_dir}")

    try:
        from faster_whisper import Whisper
    except ImportError as exc:
        raise RuntimeError("Установите faster-whisper: pip install faster-whisper") from exc

    device = args.device
    if device == "auto":
        try:
            import torch  # type: ignore

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"

    evaluator = ALTEvaluator()
    refs = load_reference_map(dataset)
    tracks = collect_audio_files(audio_dir)
    if args.limit > 0:
        tracks = tracks[: args.limit]
    if not tracks:
        raise RuntimeError("Нет аудиофайлов для эксперимента")

    work_audio_root = audio_dir
    demucs_track_map: dict[str, str] = {}
    if args.use_demucs:
        demucs_out = dataset / "_demucs_tmp"
        run_cmd(
            [
                sys.executable,
                str(ALT_ROOT / "1_vocal_separation" / "run_demucs.py"),
                "--input",
                str(audio_dir),
                "--out",
                str(demucs_out),
            ]
        )
        work_audio_root = demucs_out / "transcription_input"
        manifest = demucs_out / "manifests" / "transcription_manifest.jsonl"
        if manifest.exists():
            for line in manifest.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                demucs_track_map[row.get("track_id", "")] = Path(row.get("source_audio", "")).name

    model = Whisper(args.whisper_model, device=device)
    rows: list[dict[str, object]] = []
    reference_texts = []
    predicted_texts = []
    audio_durations = []
    processing_times = []

    if args.use_demucs:
        candidate_files = sorted(work_audio_root.rglob("vocals.wav"))
    else:
        candidate_files = tracks

    for f in candidate_files:
        logical_name = f.parent.name if f.name == "vocals.wav" else f.name
        ref_key = demucs_track_map.get(logical_name, logical_name)
        started = time.perf_counter()
        pred_text = transcribe_single(model, f)
        elapsed = time.perf_counter() - started
        duration = ffprobe_duration(f)

        ref_text = refs.get(ref_key, refs.get(Path(ref_key).name, ""))
        if ref_text:
            reference_texts.append(ref_text)
            predicted_texts.append(pred_text)
            audio_durations.append(duration)
            processing_times.append(elapsed)

        rows.append(
            {
                "track": logical_name,
                "audio_path": str(f),
                "reference_exists": bool(ref_text),
                "reference_text": ref_text,
                "predicted_text": pred_text,
                "audio_duration": duration,
                "processing_time": elapsed,
                "rtf": (elapsed / duration) if duration > 0 else "",
            }
        )

    out_csv = Path(args.out_csv).resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    if reference_texts:
        summary = evaluator.evaluate_model(
            reference_texts=reference_texts,
            predicted_texts=predicted_texts,
            audio_durations=audio_durations,
            processing_times=processing_times,
        )
        print(
            f"Done. CSV: {out_csv}\n"
            f"Tracks: {len(rows)} | Evaluated: {len(reference_texts)}\n"
            f"WER={summary.wer:.2f}% CER={summary.cer:.2f}% RTF={summary.rtf:.3f}"
        )
    else:
        print(f"Done. CSV: {out_csv}\nНе найдено reference-текстов для расчета WER/CER.")


if __name__ == "__main__":
    main()
