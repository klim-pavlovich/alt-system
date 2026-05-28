## 4. Инструкции для локального анализа

**Результаты сохранены в Google Drive:**
- Путь: `/content/drive/MyDrive/results/`
- Формат: `Whisper_Large_v3_results_YYYYMMDD_HHMMSS.json`

**Для расчета метрик WER, CER, RTF, AUC локально:**

1. **Скачайте файл результатов** из Google Drive
2. **Используйте локальный скрипт `evaluation_system_new.py`:**

```python
import json
from evaluation_system_new import ALTEvaluator

# Загрузка результатов
with open('Whisper_Large_v3_results_YYYYMMDD_HHMMSS.json', 'r', encoding='utf-8') as f:
    results = json.load(f)

# Подготовка данных для evaluator
reference_texts = [r['reference_text'] for r in results['results']]
predicted_texts = [r['predicted_text'] for r in results['results']]
processing_times = [r['processing_time'] for r in results['results']]
audio_durations = [r['audio_duration'] for r in results['results']]
confidences = [r['confidence_scores'] for r in results['results']]

# Вычисление метрик
evaluator = ALTEvaluator()
metrics = evaluator.evaluate_batch(
    reference_texts=reference_texts,
    predicted_texts=predicted_texts,
    processing_times=processing_times,
    audio_durations=audio_durations,
    confidences=confidences
)

print("=== ИТОГОВЫЕ МЕТРИКИ ===")
print(f"WER: {metrics['wer']:.3f}")
print(f"CER: {metrics['cer']:.3f}")
print(f"RTF: {metrics['rtf']:.3f}")
print(f"AUC: {metrics['auc']:.3f}")
```

**Структура сохраненных данных:**
- `track_id`: идентификатор трека
- `language`: язык трека
- `reference_text`: эталонный текст
- `predicted_text`: транскрипция модели
- `audio_duration`: длительность аудио (сек)
- `processing_time`: время обработки (сек)
- `confidence_scores`: показатели уверенности
- `rtf`: Real-Time Factor для каждого файла

