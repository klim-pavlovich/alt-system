# Этап 1: разделение вокала (HT-Demucs)

**Инструмент:** Demucs v4  
**Запуск:** локально или Colab (рекомендуется GPU)

## Установка

```bash
pip install -r requirements.txt
```

Требуется **ffmpeg** в `PATH`.

## Запуск

```bash
# Один файл
python run_demucs.py --input track.mp3 --out ./separated

# Папка
python run_demucs.py --input ../data/input --out ../data/vocals
```

## Выходные каталоги

- `normalized_input/` — аудио в формате для Demucs (wav, stereo, 44.1 kHz)
- `demucs_raw/` — стемы Demucs
- `transcription_input/<track_id>/vocals.wav` — моно 16 kHz для ASR
- `manifests/transcription_manifest.jsonl` — соответствие файлов

SDR не считается: в датасете нет эталонных стемов.
