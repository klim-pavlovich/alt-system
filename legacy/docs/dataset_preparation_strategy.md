# Практическая стратегия подготовки датасетов для Google Colab

## 1. АНАЛИЗ ТЕКУЩЕГО СОСТОЯНИЯ

### 1.1. Доступные ресурсы
- ✅ **LyricWhiz репозиторий**: [github.com/zhuole1025/LyricWhiz](https://github.com/zhuole1025/LyricWhiz)
- ✅ **MTG-Jamendo репозиторий**: Уже склонирован
- ✅ **MulJam метаданные**: Доступны в ./MulJam и ./MulJam_v2.0
- ❌ **Аудиофайлы MulJam**: Требуют отдельной загрузки
- ❌ **Hansen Dataset**: Требует получения доступа

### 1.2. Критическое наблюдение: MulJam v2.0

Из README LyricWhiz видно, что **MulJam v2.0 решает проблему data leakage**:
> "We have excluded the songs from the training and validation sets that were present in Jamendo. This exclusion enables a valid comparison with other lyrics transcription systems on the Jamendo dataset."

**Стратегическое решение**: Использовать MulJam v2.0 вместо v1.0 для устранения пересечений с Jamendo-based датасетами.

## 2. ОГРАНИЧЕНИЯ GOOGLE COLAB

### 2.1. Технические лимиты
```
Дисковое пространство: ~100 GB (свободно ~50-70 GB)
RAM: 12-16 GB (в зависимости от плана)
Время сессии: 12 часов (бесплатно), 24 часа (Pro)
GPU: NVIDIA T4/V100 (ограниченное время)
```

### 2.2. Оценка объема MulJam
```
Аудиоданные: 381.9 часов × ~10 MB/мин = ~230 GB
Проблема: Превышает лимиты Colab в 3-4 раза
```

## 3. СТРАТЕГИЯ РАБОТЫ С MULJAM

### 3.1. Подход "Умной выборки"

**Вместо полного датасета использовать стратифицированную выборку:**

```python
# Предлагаемая структура выборки
sample_strategy = {
    "total_target": "50 GB аудио (~80 часов)",
    "language_distribution": {
        "english": "30%",      # 24 часа
        "french": "15%",       # 12 часов  
        "german": "15%",       # 12 часов
        "spanish": "15%",      # 12 часов
        "italian": "15%",      # 12 часов
        "russian": "10%"       # 8 часов
    },
    "sampling_criteria": [
        "Сбалансированность по жанрам",
        "Разнообразие исполнителей", 
        "Различная длительность треков",
        "Качество аннотаций"
    ]
}
```

### 3.2. Поэтапная загрузка

**Этап 1: Анализ метаданных (без аудио)**
```bash
# В Colab
!git clone https://github.com/zhuole1025/LyricWhiz.git
cd LyricWhiz/MulJam_v2.0

# Анализ структуры данных
import json
import pandas as pd

# Загрузка метаданных для планирования выборки
metadata = load_muljam_metadata()
sample_plan = create_stratified_sample(metadata, target_hours=80)
```

**Этап 2: Селективная загрузка аудио**
```python
# Загрузка только выбранных треков
def download_selected_tracks(sample_plan):
    """
    Загрузка аудио только для треков из стратифицированной выборки
    """
    for track_id in sample_plan['selected_tracks']:
        download_audio(track_id)
        if get_total_size() > 50_GB:
            break
```

### 3.3. Альтернативная стратегия: Локальная обработка + облачное хранение

```python
# Опция для больших экспериментов
cloud_storage_strategy = {
    "preprocessing": "Локальная машина с полным датасетом",
    "feature_extraction": "Локально извлечь признаки",
    "cloud_storage": "Google Drive/Dropbox для признаков",
    "colab_usage": "Только inference на готовых признаках"
}
```

## 4. ПОЛУЧЕНИЕ HANSEN DATASET

### 4.1. Официальные источники

**A) MIREX Archive**
```bash
# Проверить доступность в MIREX архиве
# URL: https://www.music-ir.org/mirex/wiki/MIREX_HOME
# Обычно доступны результаты и иногда тестовые данные
```

**Б) Прямое обращение к авторам**
```
Hansen Dataset contact:
- Автор: Якоб Дренан Хансен (Jakob Drehn Hansen)
- Контекст: A cappella recordings для MIREX
- Поиск: Академические публикации с контактами
```

**В) MIREX 2020 Participants**
```
Стратегия: Связаться с участниками MIREX 2020 Lyrics-to-Audio Alignment
Они должны иметь доступ к Hansen dataset
```

### 4.2. Альтернативные стратегии

**Если Hansen недоступен:**

1. **Использовать Mauch Dataset**
   - Также MIREX-validated
   - Возможно, более доступный
   - Похожий размер и качество

2. **Создать собственный A Cappella набор**
   ```python
   acappella_alternative = {
       "source": "YouTube a cappella covers (Creative Commons)",
       "size": "10-20 треков", 
       "annotation": "Ручная разметка высокого качества",
       "purpose": "Precision benchmark для лучших моделей"
   }
   ```

3. **Использовать MIREX 2024 данные**
   - Более свежие данные
   - Потенциально лучшая доступность

## 5. ПРАКТИЧЕСКИЙ ПЛАН ДЕЙСТВИЙ

### 5.1. Немедленные шаги (1-2 дня)

```bash
# 1. Анализ MulJam v2.0 метаданных
cd LyricWhiz/MulJam_v2.0
python analyze_metadata.py

# 2. Создание стратифицированной выборки
python create_sample_plan.py --target_hours 80 --output sample_plan.json

# 3. Поиск Hansen Dataset
# Проверить MIREX архивы
# Отправить запросы контактам
```

### 5.2. Среднесрочные задачи (1 неделя)

```python
# 1. Реализация загрузчика выборки
def implement_selective_downloader():
    """Загрузка только нужных треков из MulJam"""
    pass

# 2. Подготовка Colab notebook
def create_colab_pipeline():
    """Полный pipeline для работы с ограниченной выборкой"""
    pass

# 3. Тестирование в Colab
def test_colab_limits():
    """Проверка реальных ограничений и оптимизация"""
    pass
```

## 6. РЕКОМЕНДАЦИИ ПО ОПТИМИЗАЦИИ

### 6.1. Технические оптимизации

```python
colab_optimizations = {
    "audio_format": "MP3 320kbps (вместо WAV)",
    "preprocessing": "Локальная конвертация в 16kHz mono",
    "caching": "Google Drive для промежуточных результатов",
    "batch_processing": "Обработка по языковым группам",
    "memory_management": "Освобождение RAM после каждого трека"
}
```

### 6.2. Научная валидность

```python
validity_preservation = {
    "stratified_sampling": "Сохранение представительности",
    "documentation": "Детальное описание выборки",
    "reproducibility": "Зафиксированный random seed",
    "comparison": "Сравнение результатов на полном vs выборочном наборе"
}
```

## 7. ПЛАН B: МИНИМАЛЬНАЯ ЖИЗНЕСПОСОБНАЯ КОНФИГУРАЦИЯ

### 7.1. Ultra-light Setup для Colab

```python
minimal_setup = {
    "muljam_sample": "20 часов аудио (лучшие треки по языкам)",
    "hansen_alternative": "5-10 a cappella треков из открытых источников", 
    "total_size": "<20 GB",
    "focus": "Proof of concept + методологическая валидация"
}
```

### 7.2. Масштабирование при необходимости

```python
scaling_options = {
    "local_machine": "Полные эксперименты на локальном железе",
    "cloud_gpu": "AWS/GCP для больших экспериментов",
    "university_cluster": "Академические вычислительные ресурсы"
}
```

## 8. СЛЕДУЮЩИЕ ШАГИ

1. **Анализировать MulJam v2.0 метаданные** для понимания структуры
2. **Создать стратифицированную выборку** 80 часов из 381.9 часов
3. **Запросить Hansen Dataset** через MIREX каналы
4. **Протестировать загрузку** небольшой выборки в Colab
5. **Оптимизировать pipeline** под ограничения Colab

Этот подход обеспечивает научную валидность при практической реализуемости в ограничениях Google Colab. 