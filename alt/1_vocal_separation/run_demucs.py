#!/usr/bin/env python3
"""
Этап 1 ALT: HT-Demucs сепарация + подготовка данных для транскрипции.

Что делает скрипт:
1) Загружает аудио разных форматов и приводит к единому формату для Demucs.
2) Запускает HT-Demucs, сохраняет стемы в файловую систему.
3) Подготавливает vocals.wav (mono 16k) и манифест для этапа транскрипции.

SDR не вычисляется, т.к. в датасете отсутствуют размеченные стемы.
"""
import argparse
import sys
from pathlib import Path

ALT_DIR = Path(__file__).resolve().parents[1]
if str(ALT_DIR) not in sys.path:
    sys.path.append(str(ALT_DIR))

from common.audio_processing import (  # noqa: E402
    check_ffmpeg,
    collect_audio_files,
    ensure_dir,
    make_track_id,
    preprocess_for_demucs,
    prepare_vocals_for_transcription,
    run_cmd,
    write_json,
    write_jsonl,
)


def main() -> None:
    p = argparse.ArgumentParser(description="HT-Demucs: separation + transcription prep")
    p.add_argument("--input", type=str, required=True, help="Файл или папка с аудио")
    p.add_argument("--out", type=str, default="./separated", help="Корневая папка выхода")
    p.add_argument("--model", type=str, default="htdemucs", help="Модель Demucs")
    p.add_argument("--jobs", type=int, default=0, help="Параллелизм Demucs (--jobs)")
    args = p.parse_args()

    input_path = Path(args.input).resolve()
    out_root = ensure_dir(Path(args.out).resolve())
    normalized_input_dir = ensure_dir(out_root / "normalized_input")
    demucs_root = ensure_dir(out_root / "demucs_raw")
    transcription_input_dir = ensure_dir(out_root / "transcription_input")
    manifests_dir = ensure_dir(out_root / "manifests")

    check_ffmpeg()
    audio_files = collect_audio_files(input_path)
    if not audio_files:
        print("Не найдено аудиофайлов (.mp3, .wav, .flac, .m4a, .ogg)")
        return

    print(f"Найдено треков: {len(audio_files)}")
    tracks = []
    for i, src in enumerate(audio_files, start=1):
        track_id = make_track_id(src, i)
        preprocessed = normalized_input_dir / f"{track_id}.wav"
        print(f"[{i}/{len(audio_files)}] Preprocess: {src.name} -> {preprocessed.name}")
        preprocess_for_demucs(src, preprocessed)
        tracks.append({"track_id": track_id, "source_audio": str(src), "prepared_audio": str(preprocessed)})

    demucs_cmd = [
        sys.executable,
        "-m",
        "demucs",
        "-n",
        args.model,
        "-o",
        str(demucs_root),
    ]
    if args.jobs > 0:
        demucs_cmd.extend(["--jobs", str(args.jobs)])
    demucs_cmd.extend([t["prepared_audio"] for t in tracks])
    print("Запуск Demucs...")
    run_cmd(demucs_cmd)

    manifest_rows = []
    for i, t in enumerate(tracks, start=1):
        prepared_name = Path(t["prepared_audio"]).stem
        vocals_src = demucs_root / args.model / prepared_name / "vocals.wav"
        if not vocals_src.exists():
            print(f"[warn] Не найден vocals.wav для {prepared_name}, пропускаю")
            continue
        vocals_dst = transcription_input_dir / t["track_id"] / "vocals.wav"
        print(f"[{i}/{len(tracks)}] Prepare vocals: {prepared_name}")
        prepare_vocals_for_transcription(vocals_src, vocals_dst)
        manifest_rows.append(
            {
                "track_id": t["track_id"],
                "source_audio": t["source_audio"],
                "prepared_audio": t["prepared_audio"],
                "demucs_vocals": str(vocals_src),
                "transcription_vocals": str(vocals_dst),
                "asr_ready": True,
            }
        )

    write_jsonl(manifests_dir / "transcription_manifest.jsonl", manifest_rows)
    write_json(
        manifests_dir / "summary.json",
        {
            "input": str(input_path),
            "model": args.model,
            "total_found": len(audio_files),
            "total_prepared": len(tracks),
            "total_asr_ready": len(manifest_rows),
            "sdr_computed": False,
        },
    )
    print("Готово.")
    print(f"- Нормализованный вход: {normalized_input_dir}")
    print(f"- Сырые стемы Demucs: {demucs_root / args.model}")
    print(f"- Вокал для ASR: {transcription_input_dir}")
    print(f"- Манифесты: {manifests_dir}")


if __name__ == "__main__":
    main()
