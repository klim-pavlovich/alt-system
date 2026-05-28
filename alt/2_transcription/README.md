# Этап 2: транскрипция (faster-whisper)

**Инструмент:** faster-whisper (по умолчанию модель `medium`)

## Установка

```bash
pip install -r requirements.txt
```

При первом запуске веса модели скачиваются автоматически.

## Запуск

```bash
python run_transcribe.py --input ../data/vocals --out ../data/transcriptions
```

**Вход:** каталоги с `vocals.wav` (после Demucs).  
**Выход:** текстовые файлы или JSON с сегментами.
