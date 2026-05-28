#!/usr/bin/env python3
"""
Общий модуль аудиообработки для ALT:
- поиск аудиофайлов
- унификация имен
- предобработка до Demucs (wav, stereo, 44.1k)
- нормализация сигнала
- подготовка вокала для транскрипции (wav, mono, 16k)
- построение манифеста соответствий source -> vocals

SDR здесь не рассчитывается (в датасете нет размеченных стемов).
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Iterable, List, Sequence


SUPPORTED_AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".m4a", ".ogg"}


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def slugify_stem(name: str) -> str:
    name = name.lower().strip()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name or "track"


def make_track_id(source_path: Path, index: int) -> str:
    # Добавляем короткий hash пути, чтобы избежать коллизий одинаковых имен.
    digest = hashlib.md5(str(source_path).encode("utf-8")).hexdigest()[:8]
    base = slugify_stem(source_path.stem)
    return f"{index:05d}_{base}_{digest}"


def collect_audio_files(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path] if input_path.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS else []
    files = [p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS]
    files.sort()
    return files


def run_cmd(cmd: Sequence[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed: {' '.join(cmd)}\n"
            f"stdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}"
        )


def check_ffmpeg() -> None:
    run_cmd(["ffmpeg", "-version"])


def preprocess_for_demucs(src: Path, dst_wav: Path) -> None:
    """
    Приведение к единому формату до Demucs:
    - WAV PCM16
    - stereo (2ch)
    - 44.1kHz
    - loudnorm для базовой нормализации сигнала
    """
    ensure_dir(dst_wav.parent)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-ac",
        "2",
        "-ar",
        "44100",
        "-af",
        "loudnorm=I=-16:TP=-1.5:LRA=11",
        "-c:a",
        "pcm_s16le",
        str(dst_wav),
    ]
    run_cmd(cmd)


def prepare_vocals_for_transcription(src_vocals: Path, dst_vocals: Path) -> None:
    """
    Подготовка вокала под ASR:
    - WAV PCM16
    - mono
    - 16kHz
    - нормализация уровня
    """
    ensure_dir(dst_vocals.parent)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src_vocals),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-af",
        "loudnorm=I=-20:TP=-2:LRA=7",
        "-c:a",
        "pcm_s16le",
        str(dst_vocals),
    ]
    run_cmd(cmd)


def write_json(path: Path, obj: object) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def safe_copy(src: Path, dst: Path) -> None:
    ensure_dir(dst.parent)
    shutil.copy2(src, dst)
