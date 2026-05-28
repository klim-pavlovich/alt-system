# Data Provenance and Dataset Roles

Документ описывает, как собраны датасеты и какие скрипты с ними работают.

## Датасеты

| Каталог | Роль |
|---------|------|
| `final_dataset/` | Master-набор: 715 треков (636 MulJam + 79 Jamendo) |
| `final_dataset_new/` | Eval-подвыборка: 60 треков, стратифицированная балансировка (`seed=42`) |

Каталоги не включены в git (большой объём); собираются локально.

## Источники

1. **JamendoLyrics (79)** — Hugging Face `jamendolyrics/jamendolyrics` → `jamendo_lyrics/`
2. **MulJam** — тексты/мета из [LyricWhiz](https://github.com/zhuole1025/LyricWhiz.git) (`LyricWhiz/MulJam_v2.0/`)
3. **MulJam audio (636)** — balanced sampling (106 язык × 6 языков), скачивание по `https://mp3d.jamendo.com/download/track/{track_id}/mp32` → `balanced_sampling_results/audio/`

## Сборка

```bash
# Клон LyricWhiz (если нет)
.\scripts\bootstrap_data_sources.ps1

python create_final_dataset.py
python create_subset_60.py --source final_dataset --output final_dataset_new --validation-report
```

## Балансировка

- **Этап A:** `balanced_sampling_results` — языковой баланс MulJam (636 треков).
- **Этап B:** `final_dataset_new` — компактный eval-набор (60 треков) для сравнения моделей.

## Связь со скриптами

| Скрипт | Датасет |
|--------|---------|
| `create_final_dataset.py` | → `final_dataset/` |
| `create_subset_60.py` | → `final_dataset_new/` |
| `alt/run_pipeline.py experiment` | `final_dataset_new` (layout: `audio/`, `transcriptions/`, `metadata.json`) |

## Сырые результаты ASR

Потрековые JSON прогонов Whisper: `legacy/results/results_of_experiments/Whisper_*.json`.

Графики `whisper_only_models_comparison_*` пересчитываются скриптом `scripts/plot_whisper_models_comparison.py`.
