# Полностью доступные датасеты для тестирования моделей транскрипции

## ✅ **Jamendo Lyrics Dataset** - РЕКОМЕНДУЕМЫЙ
**Источник**: https://github.com/f90/jamendolyrics
**Статус**: 🟢 Полностью открытый, готов к загрузке

### Характеристики:
- **Размер**: 80 песен, 4 языка (английский, французский, испанский, немецкий)
- **Аннотации**: Word-level временная привязка (start/end timestamps)
- **Качество**: Профессионально размеченный MIREX-validated датасет
- **Лицензия**: Creative Commons (полная свобода использования)
- **Формат**: MP3 + CSV с timestamps + TXT с lyrics

### Научная ценность:
- ✅ Используется в MIREX 2020, 2024 соревнованиях
- ✅ Peer-reviewed (ICASSP 2023)
- ✅ Multi-language evaluation
- ✅ Word-level и line-level аннотации

### Загрузка:
```bash
git clone https://github.com/f90/jamendolyrics.git
```

---

## ✅ **MTG-Jamendo Dataset** (У нас уже есть!)
**Источник**: У нас в папке `mtg-jamendo-dataset/`
**Статус**: 🟢 Уже загружен

### Характеристики:
- **Размер**: 55,000+ треков
- **Метаданные**: Жанры, инструменты, настроения
- **Проблема**: НЕТ lyrics аннотаций (только музыкальная классификация)
- **Решение**: Можно использовать как источник аудио + добавить lyrics извне

---

## ✅ **LFM2b Lyrics Descriptors**
**Источник**: https://zenodo.org/records/7740045
**Статус**: 🟢 Открытый доступ (580K песен)

### Характеристики:
- **Размер**: 580,000 песен с lyrics дескрипторами
- **Особенность**: Lyrics analysis (НЕ временная привязка!)
- **Лицензия**: CC BY 4.0
- **Данные**: Lexical, emotional, structural descriptors
- **Ограничение**: НЕТ audio files, только текстовый анализ

---

## ✅ **Mendeley Music Dataset**
**Источник**: https://data.mendeley.com/datasets/3t9vbwxgr5/2
**Статус**: 🟢 CC BY 4.0 лицензия

### Характеристики:
- **Размер**: Lyrics от 1950-2019
- **Данные**: Spotify metadata + Genius lyrics
- **Проблема**: НЕТ audio files (только metadata + lyrics)
- **Применение**: Можно использовать для поиска lyrics к имеющимся аудио

---

## 🎯 **РЕКОМЕНДАЦИЯ**

### **Для второго датасета - Jamendo Lyrics (80 songs)**

**Почему именно он:**
1. ✅ **Полная доступность** - нет запросов/ограничений
2. ✅ **Word-level timestamps** - именно то, что нужно для transcription
3. ✅ **MIREX-validated** - научная валидность
4. ✅ **Multi-language** - 4 языка для comprehensive evaluation
5. ✅ **Готов к использованию** - MP3 + аннотации включены

### **Финальная конфигурация датасетов:**
1. **Dataset 1**: MulJam balanced sample (636 треков, 6 языков)
2. **Dataset 2**: Jamendo Lyrics (80 треков, 4 языка)

### **Научное обоснование:**
- **Cross-dataset evaluation**: разные источники, методы аннотации
- **Scale diversity**: большой (636) vs малый (80) датасет
- **Language coverage**: 6+4 = 8 языков total
- **Annotation quality**: оба профессионально размечены

## 📋 **Следующие шаги:**

1. **Загрузить Jamendo Lyrics**:
```bash
cd НИР/
git clone https://github.com/f90/jamendolyrics.git jamendo_lyrics/
```

2. **Проверить структуру данных**
3. **Адаптировать под наши метрики**
4. **Готово для экспериментов!** 