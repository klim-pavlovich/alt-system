#!/usr/bin/env python3
"""
Создание сбалансированной выборки 60 треков из final_dataset
с идеальным языковым балансом
"""

import json
import random
import shutil
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

# Константы
RANDOM_SEED = 42

# Квоты для сбалансированной выборки 60 треков
# Теперь все языки используют стандартные ISO 639-1 коды
JAMENDO_LANGUAGE_QUOTAS = {
    'en': 5,  # English
    'de': 5,  # German
    'es': 5,  # Spanish
    'fr': 5   # French (19 треков доступно)
}  # Итого: 20 треков

MULJAM_LANGUAGE_QUOTAS = {
    'en': 5,  # English
    'de': 5,  # German
    'es': 5,  # Spanish
    'fr': 5,  # French
    'it': 10, # Italian (эксклюзивно в MulJam)
    'ru': 10  # Russian (эксклюзивно в MulJam)
}  # Итого: 40 треков

# ОБЩИЙ ИТОГ: 60 треков

def load_metadata(metadata_path: Path) -> Dict:
    """Загружает метаданные датасета"""
    with open(metadata_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def separate_tracks_by_source(tracks: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
    """Разделяет треки на MulJam и Jamendo"""
    muljam_tracks = []
    jamendo_tracks = []
    
    for track in tracks:
        if track['source'] == 'muljam':
            muljam_tracks.append(track)
        elif track['source'] == 'jamendo_lyrics':
            jamendo_tracks.append(track)
    
    return muljam_tracks, jamendo_tracks

def group_tracks_by_language(tracks: List[Dict]) -> Dict[str, List[Dict]]:
    """Группирует треки по языкам"""
    language_groups = {}
    
    for track in tracks:
        lang = track['language']
        if lang not in language_groups:
            language_groups[lang] = []
        language_groups[lang].append(track)
    
    return language_groups

def create_stratified_sample(language_groups: Dict[str, List[Dict]], 
                           quotas: Dict[str, int], 
                           source_name: str,
                           seed: int = RANDOM_SEED) -> List[Dict]:
    """Создает стратифицированную выборку треков по языкам"""
    random.seed(seed)
    selected_tracks = []
    
    print(f"\nСоздание выборки {source_name}:")
    total_quota = sum(quotas.values())
    print(f"  Плановый размер: {total_quota} треков")
    
    for language, quota in quotas.items():
        if language in language_groups:
            available = language_groups[language]
            if len(available) >= quota:
                selected = random.sample(available, quota)
                selected_tracks.extend(selected)
                print(f"{language.upper()}: выбрано {quota} из {len(available)} доступных треков")
            else:
                selected_tracks.extend(available)
                print(f"Внимание!{language.upper()}: доступно только {len(available)} треков, нужно {quota}")
        else:
            print(f"Ошибка! Язык {language} не найден в {source_name} треках")
    
    print(f"Фактически выбрано: {len(selected_tracks)} треков")
    return selected_tracks

def copy_files(selected_tracks: List[Dict], source_dir: Path, output_dir: Path):
    """Копирует аудио и транскрипции выбранных треков"""
    audio_dir = output_dir / 'audio'
    transcriptions_dir = output_dir / 'transcriptions'
    
    audio_dir.mkdir(parents=True, exist_ok=True)
    transcriptions_dir.mkdir(parents=True, exist_ok=True)
    
    copied_audio = 0
    copied_transcriptions = 0
    
    for track in selected_tracks:
        # Используем имена файлов, которые уже есть в метаданных
        audio_filename = track['audio_file']
        transcription_filename = track['transcription_file']
        
        # Копируем аудио
        source_audio = source_dir / 'audio' / audio_filename
        target_audio = audio_dir / audio_filename
        
        if source_audio.exists():
            shutil.copy2(source_audio, target_audio)
            copied_audio += 1
        else:
            print(f"Внимание! Аудио файл не найден: {source_audio}")
        
        # Копируем транскрипцию
        source_transcription = source_dir / 'transcriptions' / transcription_filename
        target_transcription = transcriptions_dir / transcription_filename
        
        if source_transcription.exists():
            shutil.copy2(source_transcription, target_transcription)
            copied_transcriptions += 1
        else:
            print(f"Внимание! Файл транскрипции не найден: {source_transcription}")
    
    print(f"\nСкопировано файлов:")
    print(f"Аудио: {copied_audio}")
    print(f"Транскрипции: {copied_transcriptions}")

def create_subset_metadata(selected_tracks: List[Dict], 
                          original_metadata: Dict,
                          output_dir: Path):
    """Создает метаданные для выборки"""
    # Статистика выборки
    muljam_count = sum(1 for t in selected_tracks if t['source'] == 'muljam')
    jamendo_count = sum(1 for t in selected_tracks if t['source'] == 'jamendo_lyrics')
    
    # Языковая статистика
    language_stats = {}
    language_by_source = {'muljam': {}, 'jamendo_lyrics': {}}
    
    for track in selected_tracks:
        lang = track['language']
        source = track['source']
        
        # Общая статистика по языкам
        if lang not in language_stats:
            language_stats[lang] = 0
        language_stats[lang] += 1
        
        # Статистика по языкам и источникам
        if lang not in language_by_source[source]:
            language_by_source[source][lang] = 0
        language_by_source[source][lang] += 1
    
    # Создаем новые метаданные
    subset_metadata = {
        'dataset_info': {
            'name': 'Balanced 60-Track Subset',
            'version': '1.0',
            'parent_dataset': original_metadata['dataset_info']['name'],
            'selection_method': 'stratified_balanced_sampling',
            'random_seed': RANDOM_SEED,
            'description': 'Сбалансированная выборка 60 треков с идеальным языковым балансом (6 языков по 10 треков каждый)'
        },
        'quotas': {
            'jamendo': JAMENDO_LANGUAGE_QUOTAS,
            'muljam': MULJAM_LANGUAGE_QUOTAS,
            'total_planned': sum(JAMENDO_LANGUAGE_QUOTAS.values()) + sum(MULJAM_LANGUAGE_QUOTAS.values())
        },
        'statistics': {
            'total_tracks': len(selected_tracks),
            'sources': {
                'muljam': muljam_count,
                'jamendo_lyrics': jamendo_count
            },
            'languages': language_stats,
            'language_by_source': language_by_source,
            'total_text_length': sum(track['text_length'] for track in selected_tracks),
            'total_word_count': sum(track['word_count'] for track in selected_tracks),
        },
        'tracks': selected_tracks
    }
    
    # Вычисляем средние значения
    total_tracks = len(selected_tracks)
    subset_metadata['statistics']['avg_text_length'] = subset_metadata['statistics']['total_text_length'] / total_tracks
    subset_metadata['statistics']['avg_word_count'] = subset_metadata['statistics']['total_word_count'] / total_tracks
    
    # Сохраняем метаданные
    with open(output_dir / 'metadata.json', 'w', encoding='utf-8') as f:
        json.dump(subset_metadata, f, indent=2, ensure_ascii=False)
    
    return subset_metadata

def create_validation_report(selected_tracks: List[Dict], 
                           subset_metadata: Dict,
                           original_metadata: Dict,
                           output_dir: Path):
    """Создает отчет валидации выборки"""
    report_lines = []
    report_lines.append("# Отчет валидации сбалансированной выборки 60 треков\n")
    
    # Общая статистика
    report_lines.append("## Общая статистика")
    planned_total = subset_metadata['quotas']['total_planned']
    actual_total = len(selected_tracks)
    report_lines.append(f"Планируемый размер: {planned_total} треков")
    report_lines.append(f"Фактический размер: {actual_total} треков")
    report_lines.append(f"Оригинальный датасет: {original_metadata['statistics']['total_tracks']} треков")
    report_lines.append(f"Процент от оригинала: {actual_total/original_metadata['statistics']['total_tracks']*100:.1f}%\n")
    
    # Детализация по источникам
    report_lines.append("## Детализация по источникам")
    subset_sources = subset_metadata['statistics']['sources']
    
    jamendo_planned = sum(JAMENDO_LANGUAGE_QUOTAS.values())
    jamendo_actual = subset_sources['jamendo_lyrics']
    muljam_planned = sum(MULJAM_LANGUAGE_QUOTAS.values())
    muljam_actual = subset_sources['muljam']
    
    report_lines.append(f"### Jamendo")
    report_lines.append(f"Планировано: {jamendo_planned} треков")
    report_lines.append(f"Фактически: {jamendo_actual} треков")
    report_lines.append(f"Процент от выборки: {jamendo_actual/actual_total*100:.1f}%")
    
    report_lines.append(f"\n### MulJam")
    report_lines.append(f"Планировано: {muljam_planned} треков")
    report_lines.append(f"Фактически: {muljam_actual} треков")
    report_lines.append(f"Процент от выборки: {muljam_actual/actual_total*100:.1f}%")
    
    # Языковой баланс
    report_lines.append("\n## Языковой баланс")
    subset_languages = subset_metadata['statistics']['languages']
    language_by_source = subset_metadata['statistics']['language_by_source']
    
    report_lines.append("### Общее распределение по языкам")
    for lang in sorted(subset_languages.keys()):
        count = subset_languages[lang]
        pct = count / actual_total * 100
        report_lines.append(f"**{lang.upper()}**: {count} треков ({pct:.1f}%)")
    
    report_lines.append("\n### Детализация по источникам")
    report_lines.append("**MulJam:**")
    for lang, quota in MULJAM_LANGUAGE_QUOTAS.items():
        actual = language_by_source['muljam'].get(lang, 0)
        status = "ОК" if actual == quota else "Недобор"
        report_lines.append(f"{lang.upper()}: {actual}/{quota} треков {status}")
    
    report_lines.append("\n**Jamendo:**")  
    for lang, quota in JAMENDO_LANGUAGE_QUOTAS.items():
        actual = language_by_source['jamendo_lyrics'].get(lang, 0)
        status = "ОК" if actual == quota else "Недобор"
        report_lines.append(f"{lang.upper()}: {actual}/{quota} треков {status}")
    
    # Анализ баланса
    report_lines.append("\n## Анализ качества баланса")
    language_counts = list(subset_languages.values())
    if len(set(language_counts)) == 1:
        report_lines.append("Баланс: все языки представлены одинаково")
        report_lines.append(f"Стандартное отклонение по языкам: 0.0")
    else:
        import statistics
        std_dev = statistics.stdev(language_counts) if len(language_counts) > 1 else 0
        report_lines.append(f"Стандартное отклонение по языкам: {std_dev:.2f}")
        report_lines.append(f"Минимум: {min(language_counts)}, Максимум: {max(language_counts)}")
    
    # Средние значения
    report_lines.append("\n## Средние характеристики")
    report_lines.append(f"Средняя длина текста: {subset_metadata['statistics']['avg_text_length']:.0f} символов")
    report_lines.append(f"Среднее количество слов: {subset_metadata['statistics']['avg_word_count']:.1f}")
    report_lines.append(f"Оригинал - длина текста: {original_metadata['statistics']['avg_text_length']:.0f} символов")
    report_lines.append(f"Оригинал - количество слов: {original_metadata['statistics']['avg_word_count']:.1f}")
    
    # Сохраняем отчет
    with open(output_dir / 'validation_report.md', 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    print("\nОтчет валидации сохранен в validation_report.md")

def main():
    parser = argparse.ArgumentParser(description='Создание сбалансированной выборки 60 треков')
    parser.add_argument('--source', type=str, default='final_dataset', help='Путь к исходному датасету')
    parser.add_argument('--output', type=str, default='final_dataset_new', help='Путь для выходной выборки')
    parser.add_argument('--seed', type=int, default=RANDOM_SEED, help='Random seed для воспроизводимости')
    parser.add_argument('--validation-report', action='store_true', help='Создать отчет валидации')
    
    args = parser.parse_args()
    
    source_dir = Path(args.source)
    output_dir = Path(args.output)
    
    # Проверяем существование исходного датасета
    if not source_dir.exists():
        print(f"Ошибка! Исходный датасет не найден: {source_dir}")
        return 1
    
    # Создаем выходную директорию
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Создание сбалансированной выборки 60 треков...")
    print(f"Источник: {source_dir}")
    print(f"Назначение: {output_dir}")
    print(f"Random seed: {args.seed}")
    print(f"="*50)
    
    # Отображаем план
    jamendo_total = sum(JAMENDO_LANGUAGE_QUOTAS.values())
    muljam_total = sum(MULJAM_LANGUAGE_QUOTAS.values())
    grand_total = jamendo_total + muljam_total
    
    print(f"План выборки:")
    print(f"Jamendo: {jamendo_total} треков ({', '.join([f'{k.capitalize()}:{v}' for k,v in JAMENDO_LANGUAGE_QUOTAS.items()])})")
    print(f"MulJam:  {muljam_total} треков ({', '.join([f'{k.upper()}:{v}' for k,v in MULJAM_LANGUAGE_QUOTAS.items()])})")
    print(f"ИТОГО:   {grand_total} треков")
    print(f"="*50)
    
    # Загружаем метаданные
    metadata_path = source_dir / 'metadata.json'
    if not metadata_path.exists():
        print(f"Ошибка! Файл метаданных не найден: {metadata_path}")
        return 1
    
    original_metadata = load_metadata(metadata_path)
    all_tracks = original_metadata['tracks']
    
    print(f"Загружено {len(all_tracks)} треков из метаданных")
    
    # Разделяем по источникам
    muljam_tracks, jamendo_tracks = separate_tracks_by_source(all_tracks)
    print(f"MulJam треков: {len(muljam_tracks)}")
    print(f"Jamendo треков: {len(jamendo_tracks)}")
    
    # Группируем по языкам
    muljam_by_language = group_tracks_by_language(muljam_tracks)
    jamendo_by_language = group_tracks_by_language(jamendo_tracks)
    
    print(f"\nРаспределение MulJam по языкам:")
    for lang, tracks in sorted(muljam_by_language.items()):
        print(f"    {lang.upper()}: {len(tracks)} треков")
        
    print(f"\nРаспределение Jamendo по языкам:")
    for lang, tracks in sorted(jamendo_by_language.items()):
        print(f"    {lang.upper()}: {len(tracks)} треков")
    
    # Создаем стратифицированные выборки
    selected_jamendo = create_stratified_sample(
        jamendo_by_language, JAMENDO_LANGUAGE_QUOTAS, "Jamendo", args.seed)
    
    selected_muljam = create_stratified_sample(
        muljam_by_language, MULJAM_LANGUAGE_QUOTAS, "MulJam", args.seed)
    
    # Объединяем выборки
    selected_tracks = selected_jamendo + selected_muljam
    print(f"\n" + "="*50)
    print(f"ИТОГО выбрано треков: {len(selected_tracks)}")
    print(f"Jamendo: {len(selected_jamendo)} треков")
    print(f"MulJam: {len(selected_muljam)} треков")
    
    # Копируем файлы
    print(f"\nКопирование файлов...")
    copy_files(selected_tracks, source_dir, output_dir)
    
    # Создаем метаданные выборки
    print(f"\nСоздание метаданных выборки...")
    subset_metadata = create_subset_metadata(selected_tracks, original_metadata, output_dir)
    
    # Создаем отчет валидации
    if args.validation_report:
        print(f"\nСоздание отчета валидации...")
        create_validation_report(selected_tracks, subset_metadata, original_metadata, output_dir)
    
    # Итоговая статистика
    print(f"\n" + "="*50)
    print(f"Сбалансированная выборка 60 треков успешно создана в {output_dir}")
    print(f"\nФинальная статистика:")
    print(f"Общее количество: {len(selected_tracks)} треков")
    print(f"Источники:")
    print(f"MulJam: {subset_metadata['statistics']['sources']['muljam']} треков")
    print(f"Jamendo: {subset_metadata['statistics']['sources']['jamendo_lyrics']} треков")
    print(f"Языки (идеальный баланс):")
    for lang, count in sorted(subset_metadata['statistics']['languages'].items()):
        print(f"{lang.upper()}: {count} треков")
    print(f"="*50)
    
    return 0

if __name__ == "__main__":
    exit(main()) 