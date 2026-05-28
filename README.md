# ALT System — Automatic Lyrics Transcription

Модульная система автоматической транскрипции вокала в песнях:

**HT-Demucs (сепарация вокала) → faster-whisper (распознавание речи)**

Репозиторий: [github.com/klim-pavlovich/alt-system](https://github.com/klim-pavlovich/alt-system)

## Структура проекта

| Путь | Назначение |
|------|------------|
| `alt/` | Пайплайн: сепарация, транскрипция, эксперименты |
| `data/` | Рабочие каталоги для входного аудио и промежуточных файлов |
| `reports/` | Итоговые таблицы и графики экспериментов |
| `legacy/` | Архив ранних прогонов, ноутбуков и сырых JSON-результатов |
| `scripts/` | Вспомогательные утилиты (подготовка данных, визуализация) |
| `evaluation_system_new.py` | Расчёт WER/CER/RTF и language accuracy |

Датасеты `final_dataset/` (715 треков) и `final_dataset_new/` (60 треков) собираются локально — см. [DATA_PROVENANCE.md](DATA_PROVENANCE.md).

## Быстрый старт

### 1. Зависимости

```bash
pip install -r alt/1_vocal_separation/requirements.txt
pip install -r alt/2_transcription/requirements.txt
pip install pandas matplotlib seaborn editdistance
```

Нужен **ffmpeg** в `PATH`.

### 2. Пайплайн на своих файлах

```bash
python alt/run_pipeline.py run --data data --whisper-model medium --device auto
```

Вокал уже подготовлен:

```bash
python alt/run_pipeline.py run --data data --skip-separation
```

### 3. Эксперимент на eval-наборе (60 треков)

После сборки `final_dataset_new/`:

```bash
python alt/run_pipeline.py experiment --dataset final_dataset_new --out-csv reports/tables/asr_experiment.csv --use-demucs
```

## Подготовка данных

Цепочка описана в [DATA_PROVENANCE.md](DATA_PROVENANCE.md). Кратко:

1. JamendoLyrics → `jamendo_lyrics/`
2. MulJam (метаданные LyricWhiz + аудио balanced sample) → `balanced_sampling_results/`
3. `python create_final_dataset.py` → `final_dataset/`
4. `python create_subset_60.py` → `final_dataset_new/`

Внешний клон метаданных MulJam:

```powershell
.\scripts\bootstrap_data_sources.ps1
```

## Результаты экспериментов

В `reports/` опубликованы сводные материалы:

- сравнение моделей **Whisper** (Large-v3, Medium, Turbo);
- сравнение **ASR** и **ALT** (с Demucs);
- оценка **LLM-постобработки** транскриптов.

Пересборка графиков сравнения Whisper из сырых JSON:

```bash
python scripts/plot_whisper_models_comparison.py
```

## Документация по модулям

- [alt/1_vocal_separation/README.md](alt/1_vocal_separation/README.md) — Demucs
- [alt/2_transcription/README.md](alt/2_transcription/README.md) — faster-whisper
- [reports/README.md](reports/README.md) — графики и таблицы
- [legacy/README.md](legacy/README.md) — архив ранних материалов
- [data/README.md](data/README.md) — рабочие каталоги `data/`
- [scripts/README.md](scripts/README.md) — вспомогательные скрипты

## Лицензия и данные

Аудио и тексты происходят из открытых источников (Jamendo, MulJam/LyricWhiz). Полные датасеты в репозиторий не входят из‑за объёма; воспроизведение — по инструкции в `DATA_PROVENANCE.md`.
