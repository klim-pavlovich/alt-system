"""
Прямая загрузка Jam-ALT через datasets библиотеку
Попробуем загрузить напрямую без удаления audio колонки
"""

import pandas as pd
import json
from pathlib import Path

def try_direct_download():
    """Пробуем разные способы загрузки"""
    
    print("Пробуем прямую загрузку Jam-ALT...")
    
    # Создаем папку для данных
    output_dir = Path("jam_alt_dataset")
    output_dir.mkdir(exist_ok=True)
    
    try:
        # Попытка 1: Прямая загрузка
        print("Попытка 1: Прямая загрузка...")
        from datasets import load_dataset
        
        dataset = load_dataset("jamendolyrics/jam-alt", split="test")
        print(f"Загружено {len(dataset)} треков")
        
        # Анализируем структуру
        print("\nСтруктура данных:")
        if len(dataset) > 0:
            first_item = dataset[0]
            print("Доступные поля:")
            for key in first_item.keys():
                if key != "audio":  # Не показываем содержимое audio
                    print(f"  - {key}: {type(first_item[key])}")
                else:
                    print(f"  - {key}: <audio data>")
        
        # Создаем DataFrame без audio
        print("\nСохранение метаданных...")
        data_for_df = []
        for item in dataset:
            row = {k: v for k, v in item.items() if k != "audio"}
            data_for_df.append(row)
        
        df = pd.DataFrame(data_for_df)
        
        # Сохраняем
        csv_path = output_dir / "jam_alt_metadata.csv"
        df.to_csv(csv_path, index=False, encoding='utf-8')
        print(f"Метаданные сохранены: {csv_path}")
        
        # Анализ
        print(f"\nАнализ: {len(df)} треков")
        
        if 'language' in df.columns:
            lang_counts = df['language'].value_counts()
            print("\nЯзыки:")
            for lang, count in lang_counts.items():
                print(f"  {lang}: {count}")
        
        # Пример
        if len(df) > 0:
            print("\nПример:")
            example = df.iloc[0]
            print(f"Название: {example.get('name', 'N/A')}")
            print(f"Язык: {example.get('language', 'N/A')}")
            if 'text' in example:
                print(f"Текст: {str(example['text'])[:150]}...")
        
        # Отчет
        report = {
            "status": "success",
            "dataset": "Jam-ALT v1.3.0",
            "total_tracks": len(df),
            "languages": lang_counts.to_dict() if 'language' in df.columns else {},
            "columns": list(df.columns),
            "source": "Hugging Face datasets",
            "has_audio": True,
            "has_text": "text" in df.columns,
            "has_timestamps": "lines" in df.columns
        }
        
        report_path = output_dir / "download_report.json"
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        print(f"\nОтчет: {report_path}")
        return True, dataset
        
    except Exception as e:
        print(f"Ошибка прямой загрузки: {e}")
        return False, None

def try_alternative_approach():
    """Альтернативный подход через существующие данные"""
    
    print("\nАльтернативный подход...")
    
    # Проверяем, есть ли уже загруженные файлы
    existing_files = list(Path(".").glob("**/*.mp3"))
    if existing_files:
        print(f"Найдено {len(existing_files)} аудиофайлов")
        
        # Создаем базовый отчет
        output_dir = Path("jam_alt_dataset")
        output_dir.mkdir(exist_ok=True)
        
        report = {
            "status": "partial",
            "found_audio_files": len(existing_files),
            "audio_files": [str(f) for f in existing_files[:10]],  # Первые 10
            "note": "Найдены аудиофайлы, но нет метаданных"
        }
        
        report_path = output_dir / "partial_report.json"
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        print(f"Частичный отчет: {report_path}")
        return True
    
    return False

if __name__ == "__main__":
    print("Загрузка Jam-ALT (прямой способ)")
    
    success, dataset = try_direct_download()
    
    if not success:
        print("\nПробуем альтернативный подход...")
        success = try_alternative_approach()
    
    if success:
        print("\Датасет получен")
    else:
        print("\nНе удалось получить датасет")