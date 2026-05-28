# Reports

Итоговые артефакты экспериментов для отчёта и репозитория.

## Содержимое

- **`figures/`** — графики (PNG/PDF), по два файла на серию: `*_bars` и `*_analysis`.
- **`tables/`** — сводные CSV.

## Серии графиков

| Префикс | Описание |
|---------|----------|
| `whisper_only_models_comparison_*` | Whisper Large-v3, Medium, Turbo (60 треков, ASR на полном миксе) |
| `whisper_models_comparison_*` | ASR vs ALT: Demucs + Whisper Medium/Turbo |
| `llm_postprocess_comparison_*` | Whisper Turbo с LLM-постобработкой (Qwen, Llama) и вариант с Demucs |

## Воспроизведение графиков Whisper

Из потрековых JSON в `legacy/results/results_of_experiments/`:

```bash
python scripts/plot_whisper_models_comparison.py
```

Серии `whisper_models_comparison_*` и `llm_postprocess_comparison_*` — готовые итоги экспериментов (ASR/ALT, LLM-постобработка); пересборка не требуется для просмотра.
