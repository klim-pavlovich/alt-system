#!/usr/bin/env python3
"""
Скрипт для создания финального датасета из MulJam и JamendoLyrics
Объединяет аудио и транскрипции из двух источников
"""

import os
import json
import csv
import re
import shutil
from typing import Dict, List, Any

# Конфигурация путей
MULJAM_AUDIO_PATH = "balanced_sampling_results/audio"
MULJAM_METADATA_PATH = "balanced_sampling_results/balanced_sample_metadata.json"
MULJAM_TEXTS_PATH = "LyricWhiz/MulJam_v2.0/song-level-test"
MULJAM_META_FILE = "LyricWhiz/MulJam_v2.0/preconstructed-split/test.meta"

JAMENDO_AUDIO_PATH = "jamendo_lyrics/mp3"
JAMENDO_TEXTS_PATH = "jamendo_lyrics/lyrics"
JAMENDO_ANNOTATIONS_LINES = "jamendo_lyrics/annotations/lines"
JAMENDO_ANNOTATIONS_WORDS = "jamendo_lyrics/annotations/words"

FINAL_DATASET_PATH = "final_dataset"
FINAL_AUDIO_PATH = os.path.join(FINAL_DATASET_PATH, "audio")
FINAL_TRANSCRIPTIONS_PATH = os.path.join(FINAL_DATASET_PATH, "transcriptions")

def validate_required_sources() -> None:
    """Проверяет наличие обязательных источников данных перед сборкой датасета."""
    required_paths = [
        (MULJAM_TEXTS_PATH, "LyricWhiz MulJam texts"),
        (MULJAM_META_FILE, "LyricWhiz MulJam metadata file"),
        (JAMENDO_AUDIO_PATH, "Jamendo audio directory"),
        (JAMENDO_TEXTS_PATH, "Jamendo lyrics directory"),
    ]

    missing = [(path, label) for path, label in required_paths if not os.path.exists(path)]
    if not missing:
        return

    print("Ошибка: не найдены обязательные источники данных для сборки final_dataset.")
    for path, label in missing:
        print(f" - {label}: {path}")

    lyricwhiz_missing = any(path.startswith("LyricWhiz/") for path, _ in missing)
    if lyricwhiz_missing:
        print(
            "\nИнструкция: клонируйте LyricWhiz в корень проекта:\n"
            "  powershell -ExecutionPolicy Bypass -File scripts/bootstrap_data_sources.ps1\n"
            "или вручную:\n"
            "  git clone https://github.com/zhuole1025/LyricWhiz.git LyricWhiz"
        )

    raise FileNotFoundError("Missing required source paths for dataset build.")

def normalize_text(text: str) -> str:
    """
    Нормализует текст для метрик:
    1. Приводит к нижнему регистру
    2. Удаляет пунктуацию
    3. Убирает лишние пробелы (последовательности пробелов заменяет на один)
    4. Удаляет начальные и конечные пробелы
    
    Примеры:
    "Hello,   world!  How are    you?  " -> "hello world how are you"
    "¡Óyeme tiburón!" -> "oyeme tiburon"
    """
    # Приводим к нижнему регистру
    text = text.lower()
    
    # Удаляем пунктуацию (оставляем только буквы, цифры и пробелы)
    text = re.sub(r'[^\w\s]', '', text)
    
    # Заменяем последовательности пробелов на один пробел
    text = re.sub(r'\s+', ' ', text)
    
    # Удаляем начальные и конечные пробелы
    text = text.strip()
    
    return text

def create_directories():
    """Создает необходимые директории"""
    os.makedirs(FINAL_AUDIO_PATH, exist_ok=True)
    os.makedirs(FINAL_TRANSCRIPTIONS_PATH, exist_ok=True)
    print(f"Созданы директории: {FINAL_AUDIO_PATH}, {FINAL_TRANSCRIPTIONS_PATH}")

def load_muljam_metadata() -> Dict[str, Any]:
    """Загружает метаданные MulJam из balanced_sample_metadata.json"""
    try:
        with open(MULJAM_METADATA_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Извлекаем tracks_metadata из структуры
        if 'tracks_metadata' in data:
            tracks_metadata = data['tracks_metadata']
            # Преобразуем в словарь с track_id как ключ
            metadata = {}
            for track in tracks_metadata:
                track_id = track['track_id']
                metadata[track_id] = track
            
            print(f"Загружены метаданные MulJam: {len(metadata)} треков")
            return metadata
        else:
            print(f"Не найден tracks_metadata в файле {MULJAM_METADATA_PATH}")
            return {}
    except Exception as e:
        print(f"Ошибка загрузки метаданных MulJam: {e}")
        return {}

def load_muljam_meta_file() -> Dict[str, Dict]:
    """Загружает мета-файл MulJam с дополнительной информацией"""
    track_info = {}
    try:
        with open(MULJAM_META_FILE, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                track_id = row['id'].split('_')[0]  # Извлекаем основной ID трека
                if track_id not in track_info:
                    track_info[track_id] = {
                        'language': row['lang'],
                        'segments': []
                    }
                track_info[track_id]['segments'].append({
                    'start': float(row['start']),
                    'end': float(row['end']),
                    'text': row['wrd']
                })
        print(f"Загружена дополнительная информация для {len(track_info)} треков MulJam")
        return track_info
    except Exception as e:
        print(f"Ошибка загрузки мета-файла MulJam: {e}")
        return {}

def process_muljam_tracks(metadata: Dict, track_info: Dict) -> List[Dict]:
    """Обрабатывает треки MulJam"""
    processed_tracks = []
    
    for track_id, meta in metadata.items():
        # Путь к аудиофайлу
        audio_source = os.path.join(MULJAM_AUDIO_PATH, f"{track_id}.mp3")
        audio_dest = os.path.join(FINAL_AUDIO_PATH, f"muljam_{track_id}.mp3")
        
        # Путь к транскрипции
        transcription_dest = os.path.join(FINAL_TRANSCRIPTIONS_PATH, f"muljam_{track_id}.txt")
        
        # Проверяем наличие аудиофайла
        if not os.path.exists(audio_source):
            print(f"Аудиофайл не найден: {audio_source}")
            continue
        
        # Получаем текст из метаданных
        original_text = meta.get('text', '')
        if not original_text:
            print(f"Текст не найден для трека: {track_id}")
            continue
        
        try:
            # Копируем аудиофайл
            shutil.copy2(audio_source, audio_dest)
            
            # Нормализуем транскрипцию
            normalized_text = normalize_text(original_text)
            
            # Сохраняем нормализованную транскрипцию
            with open(transcription_dest, 'w', encoding='utf-8') as f:
                f.write(normalized_text)
            
            # Получаем дополнительную информацию
            raw_language = meta.get('language', track_info.get(track_id, {}).get('language', 'unknown'))
            language = normalize_language_code(raw_language)
            segments = track_info.get(track_id, {}).get('segments', [])
            
            # Создаем запись о треке
            track_record = {
                'id': f'muljam_{track_id}',
                'original_id': track_id,
                'source': 'muljam',
                'language': language,
                'audio_file': f"muljam_{track_id}.mp3",
                'transcription_file': f"muljam_{track_id}.txt",
                'original_text': original_text,
                'normalized_text': normalized_text,
                'text_length': len(normalized_text),
                'word_count': len(normalized_text.split()) if normalized_text else 0,
                'duration': meta.get('duration', 0),
                'num_segments': meta.get('num_segments', 0),
                'has_timing': len(segments) > 0,
                'segments_count': len(segments),
                'metadata': meta
            }
            
            processed_tracks.append(track_record)
            
        except Exception as e:
            print(f"Ошибка обработки трека {track_id}: {e}")
    
    print(f"Обработано треков MulJam: {len(processed_tracks)}")
    return processed_tracks

def normalize_language_code(language: str) -> str:
    """Нормализует языковые коды к стандартным ISO 639-1"""
    language_mapping = {
        'english': 'en',
        'german': 'de',
        'spanish': 'es',
        'french': 'fr',
        'italian': 'it',
        'russian': 'ru',
        'en': 'en',
        'de': 'de',
        'es': 'es',
        'fr': 'fr',
        'it': 'it',
        'ru': 'ru'
    }
    
    normalized = language.lower().strip()
    return language_mapping.get(normalized, normalized)

def load_jamendo_metadata() -> Dict[str, Dict]:
    """Загружает метаданные JamendoLyrics из CSV файла"""
    jamendo_csv_path = "jamendo_lyrics/JamendoLyrics.csv"
    metadata = {}
    
    try:
        with open(jamendo_csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Извлекаем имя файла из Filepath
                filepath = row['Filepath']
                if filepath.endswith('.mp3'):
                    track_name = filepath[:-4]  # Убираем .mp3
                    # Нормализуем язык к стандартному коду
                    normalized_language = normalize_language_code(row['Language'])
                    metadata[track_name] = {
                        'language': normalized_language,
                        'artist': row['Artist'],
                        'title': row['Title'],
                        'genre': row['Genre'],
                        'license': row['LicenseType'],
                        'url': row['URL']
                    }
        
        print(f"Загружены метаданные JamendoLyrics: {len(metadata)} треков")
        return metadata
    except Exception as e:
        print(f"Ошибка загрузки метаданных JamendoLyrics: {e}")
        return {}

def get_jamendo_track_files() -> Dict[str, Dict]:
    """Находит все файлы треков JamendoLyrics"""
    track_files = {}
    
    # Ищем аудиофайлы
    for audio_file in os.listdir(JAMENDO_AUDIO_PATH):
        if audio_file.endswith('.mp3'):
            track_name = audio_file[:-4]  # Убираем .mp3
            track_files[track_name] = {'audio': audio_file}
    
    # Ищем файлы с текстами
    for text_file in os.listdir(JAMENDO_TEXTS_PATH):
        if text_file.endswith('.txt') and not text_file.endswith('.words.txt'):
            track_name = text_file[:-4]  # Убираем .txt
            if track_name in track_files:
                track_files[track_name]['lyrics'] = text_file
    
    # Ищем word-level файлы
    for text_file in os.listdir(JAMENDO_TEXTS_PATH):
        if text_file.endswith('.words.txt'):
            track_name = text_file[:-10]  # Убираем .words.txt
            if track_name in track_files:
                track_files[track_name]['words'] = text_file
    
    # Ищем аннотации lines
    if os.path.exists(JAMENDO_ANNOTATIONS_LINES):
        for ann_file in os.listdir(JAMENDO_ANNOTATIONS_LINES):
            if ann_file.endswith('.csv'):
                track_name = ann_file[:-4]  # Убираем .csv
                if track_name in track_files:
                    track_files[track_name]['lines_annotations'] = ann_file
    
    # Ищем аннотации words
    if os.path.exists(JAMENDO_ANNOTATIONS_WORDS):
        for ann_file in os.listdir(JAMENDO_ANNOTATIONS_WORDS):
            if ann_file.endswith('.csv'):
                track_name = ann_file[:-4]  # Убираем .csv
                if track_name in track_files:
                    track_files[track_name]['words_annotations'] = ann_file
    
    print(f"Найдено файлов JamendoLyrics для {len(track_files)} треков")
    return track_files

def process_jamendo_tracks(track_files: Dict, jamendo_metadata: Dict) -> List[Dict]:
    """Обрабатывает треки JamendoLyrics"""
    processed_tracks = []
    
    for track_name, files in track_files.items():
        # Проверяем наличие основных файлов
        if 'audio' not in files or 'lyrics' not in files:
            print(f"Неполные данные для трека: {track_name}")
            continue
        
        # Пути к файлам
        audio_source = os.path.join(JAMENDO_AUDIO_PATH, files['audio'])
        audio_dest = os.path.join(FINAL_AUDIO_PATH, f"jamendo_{track_name}.mp3")
        
        lyrics_source = os.path.join(JAMENDO_TEXTS_PATH, files['lyrics'])
        transcription_dest = os.path.join(FINAL_TRANSCRIPTIONS_PATH, f"jamendo_{track_name}.txt")
        
        try:
            # Копируем аудиофайл
            shutil.copy2(audio_source, audio_dest)
            
            # Читаем и нормализуем транскрипцию
            with open(lyrics_source, 'r', encoding='utf-8') as f:
                original_text = f.read().strip()
            
            normalized_text = normalize_text(original_text)
            
            # Сохраняем нормализованную транскрипцию
            with open(transcription_dest, 'w', encoding='utf-8') as f:
                f.write(normalized_text)
            
            # Получаем язык из метаданных CSV
            metadata = jamendo_metadata.get(track_name, {})
            language = metadata.get('language', 'unknown')
            
            # Создаем запись о треке
            track_record = {
                'id': f'jamendo_{track_name}',
                'original_id': track_name,
                'source': 'jamendo_lyrics',
                'language': language,
                'artist': metadata.get('artist', ''),
                'title': metadata.get('title', ''),
                'genre': metadata.get('genre', ''),
                'license': metadata.get('license', ''),
                'url': metadata.get('url', ''),
                'audio_file': f"jamendo_{track_name}.mp3",
                'transcription_file': f"jamendo_{track_name}.txt",
                'original_text': original_text,
                'normalized_text': normalized_text,
                'text_length': len(normalized_text),
                'word_count': len(normalized_text.split()) if normalized_text else 0,
                'has_timing': 'lines_annotations' in files,
                'has_word_level': 'words' in files,
                'has_word_annotations': 'words_annotations' in files,
                'available_files': list(files.keys()),
                'metadata': metadata
            }
            
            processed_tracks.append(track_record)
            
        except Exception as e:
            print(f"Ошибка обработки трека {track_name}: {e}")
    
    print(f"Обработано треков JamendoLyrics: {len(processed_tracks)}")
    return processed_tracks

def create_metadata_file(muljam_tracks: List[Dict], jamendo_tracks: List[Dict]):
    """Создает файл метаданных для финального датасета"""
    all_tracks = muljam_tracks + jamendo_tracks
    
    # Общая статистика
    total_tracks = len(all_tracks)
    muljam_count = len(muljam_tracks)
    jamendo_count = len(jamendo_tracks)
    
    # Статистика по языкам
    languages = {}
    for track in all_tracks:
        lang = track['language']
        languages[lang] = languages.get(lang, 0) + 1
    
    # Статистика по источникам
    sources = {
        'muljam': muljam_count,
        'jamendo_lyrics': jamendo_count
    }
    
    # Общая длина текста
    total_text_length = sum(track['text_length'] for track in all_tracks)
    total_word_count = sum(track['word_count'] for track in all_tracks)
    
    metadata = {
        'dataset_info': {
            'name': 'Combined MulJam + JamendoLyrics Dataset',
            'version': '1.0',
            'created_at': None,  # Будет заполнено при создании
            'description': 'Объединенный датасет из MulJam v2.0 и JamendoLyrics v1.3.0 для исследования автоматической транскрипции музыкальных текстов'
        },
        'statistics': {
            'total_tracks': total_tracks,
            'sources': sources,
            'languages': languages,
            'total_text_length': total_text_length,
            'total_word_count': total_word_count,
            'avg_text_length': total_text_length / total_tracks if total_tracks > 0 else 0,
            'avg_word_count': total_word_count / total_tracks if total_tracks > 0 else 0
        },
        'tracks': all_tracks
    }
    
    # Сохраняем метаданные
    metadata_file = os.path.join(FINAL_DATASET_PATH, 'metadata.json')
    with open(metadata_file, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    
    print(f"Создан файл метаданных: {metadata_file}")
    return metadata

def create_dataset_info():
    """Создает информационный файл о датасете"""
    info_content = """# Объединенный датасет MulJam + JamendoLyrics

## Описание
Этот датасет объединяет данные из двух источников:
1. **MulJam v2.0**: Многоязычный датасет с временными метками
2. **JamendoLyrics v1.3.0**: Премиум аннотации с word-level разметкой

## Структура
```
final_dataset/
├── audio/              # MP3 файлы (префиксы: muljam_, jamendo_)
├── transcriptions/     # Нормализованные тексты (.txt)
├── metadata.json       # Полные метаданные
└── dataset_info.md     # Этот файл
```

## Нормализация текста
Все тексты нормализованы для метрик:
- Приведение к нижнему регистру
- Удаление пунктуации
- Удаление лишних пробелов
- Удаление начальных/конечных пробелов

## Именование файлов
- MulJam: `muljam_{track_id}.mp3` и `muljam_{track_id}.txt`
- JamendoLyrics: `jamendo_{track_name}.mp3` и `jamendo_{track_name}.txt`

## Метаданные
Файл `metadata.json` содержит:
- Статистику датасета
- Информацию о каждом треке
- Языковое распределение
- Характеристики текстов
"""
    
    info_file = os.path.join(FINAL_DATASET_PATH, 'dataset_info.md')
    with open(info_file, 'w', encoding='utf-8') as f:
        f.write(info_content)
    
    print(f"Создан файл описания: {info_file}")

def main():
    """Основная функция"""
    print("Создание финального датасета...")
    print("=" * 50)

    validate_required_sources()
    
    # Создаем директории
    create_directories()
    
    # Обрабатываем MulJam
    print("\nОбработка MulJam...")
    muljam_metadata = load_muljam_metadata()
    muljam_meta_info = load_muljam_meta_file()
    muljam_tracks = process_muljam_tracks(muljam_metadata, muljam_meta_info)
    
    # Обрабатываем JamendoLyrics
    print("\nОбработка JamendoLyrics...")
    jamendo_metadata = load_jamendo_metadata()
    jamendo_files = get_jamendo_track_files()
    jamendo_tracks = process_jamendo_tracks(jamendo_files, jamendo_metadata)
    
    # Создаем метаданные
    print("\nСоздание метаданных...")
    metadata = create_metadata_file(muljam_tracks, jamendo_tracks)
    create_dataset_info()
    
    # Финальная статистика
    print("\n" + "=" * 50)
    print("Завершено. Статистика финального датасета:")
    print(f"Всего треков: {metadata['statistics']['total_tracks']}")
    print(f"MulJam: {metadata['statistics']['sources']['muljam']}")
    print(f"JamendoLyrics: {metadata['statistics']['sources']['jamendo_lyrics']}")
    print(f"Языки: {', '.join(metadata['statistics']['languages'].keys())}")
    print(f"Среднее количество слов: {metadata['statistics']['avg_word_count']:.1f}")
    print(f"Путь к датасету: {FINAL_DATASET_PATH}")
    print("=" * 50)

if __name__ == "__main__":
    main() 