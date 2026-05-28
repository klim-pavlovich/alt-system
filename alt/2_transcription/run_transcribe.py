#!/usr/bin/env python3
"""
Этап 2 ALT: транскрипция вокала с помощью faster-whisper (medium).
Вход: папки с vocals.wav. Выход: .txt или .json с текстом.
"""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description="faster-whisper — транскрипция вокала")
    p.add_argument("--input", type=str, required=True, help="Папка с подпапками, в каждой — vocals.wav")
    p.add_argument("--out", type=str, default="./transcriptions", help="Папка для .txt/.json")
    p.add_argument("--model", type=str, default="medium", help="Размер модели: tiny, base, small, medium, large-v3")
    p.add_argument("--device", type=str, default="auto", choices=["cuda", "cpu", "auto"])
    args = p.parse_args()

    input_path = Path(args.input)
    out_path = Path(args.out)
    out_path.mkdir(parents=True, exist_ok=True)

    # Ищем все vocals.wav (в корне или в подпапках по имени трека)
    vocals_files = list(input_path.rglob("vocals.wav"))
    if not vocals_files:
        # Альтернатива: все wav в input
        vocals_files = list(input_path.rglob("*.wav"))
    if not vocals_files:
        print("Не найдено vocals.wav или .wav в --input")
        return

    try:
        from faster_whisper import Whisper
    except ImportError:
        print("Установите: pip install faster-whisper")
        return

    device = args.device
    if device == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    print(f"Загрузка модели '{args.model}' на {device}...")
    model = Whisper(args.model, device=device)

    for vpath in vocals_files:
        name = vpath.parent.name if vpath.parent != input_path else vpath.stem
        out_txt = out_path / f"{name}.txt"
        out_json = out_path / f"{name}.json"
        if out_txt.exists():
            print(f"Пропуск (уже есть): {name}")
            continue
        print(f"Транскрипция: {vpath.name} -> {name}")
        segments, info = model.transcribe(str(vpath), language=None, word_timestamps=False)
        segments = list(segments)
        text = " ".join(s.text for s in segments).strip()
        out_txt.write_text(text, encoding="utf-8")
        out_json.write_text(
            json.dumps({"text": text, "segments": [{"start": s.start, "end": s.end, "text": s.text} for s in segments]}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
