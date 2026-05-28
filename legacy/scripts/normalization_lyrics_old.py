#!/usr/bin/env python3
"""
Модуль нормализации текстов песен для ALT систем
"""

import re
import string
from typing import List, Tuple

class TextNormalizer:
    """Нормализация текстов для единообразного сравнения в ALT системах"""
    
    def __init__(self):
        # Расширенная пунктуация без апострофа ('), сохраняется согласно vocab
        self.punctuation_to_remove = string.punctuation.replace("'", "") + "¿¡«»„""''—–"
        
    def normalize_basic(self, text: str) -> str:
        """
        Базовая нормализация для ALT систем:
        - Нижний регистр (обязательно из-за разного регистра в датасетах)
        - Удаление пунктуации кроме апострофа (сохраняется согласно vocab)
        - Нормализация пробелов
        - Сохранение диакритических знаков (é, ñ, ö, etc.)
        
        Используется для:
        - WER/CER расчетов
        - Сравнения между Jamendo Lyrics (lowercase) и MulJam (UPPERCASE)
        
        Args:
            text: Исходный текст
            
        Returns:
            Нормализованный текст готовый для сравнения
        """
        # Приведение к нижнему регистру (обязательно!)
        text = text.lower()
        
        # Удаление пунктуации без апострофа (')
        text = text.translate(str.maketrans('', '', self.punctuation_to_remove))
        
        # Нормализация пробелов (включая неразрывные пробелы)
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    def tokenize_for_formatting(self, text: str) -> List[Tuple[str, str]]:
        """
        Токенизация для анализа форматирования
        """
        tokens = []
        
        # Регулярное выражение для токенизации
        pattern = r'''
            (?P<word>\w+)|                                   # Слова (включая апостроф)
            (?P<punct>[^\w\s\n\[\](){}])|                    # Пунктуация (без апострофа)
            (?P<newline>\n)|                                 # Переносы строк
            (?P<bracket>[\[\](){}])                          # Скобки
        '''
        
        for match in re.finditer(pattern, text, re.VERBOSE | re.IGNORECASE):
            if match.group('word'):
                tokens.append(('W', match.group('word').lower()))
            elif match.group('punct'):
                # Проверяем, что это не апостроф
                punct_char = match.group('punct')
                if punct_char != "'":
                    tokens.append(('P', punct_char))
            elif match.group('newline'):
                tokens.append(('L', '\n'))
            elif match.group('bracket'):
                tokens.append(('B', match.group('bracket')))
                
        return tokens
    
    def extract_words_only(self, text: str) -> List[str]:
        """
        Извлекает только слова из текста (всегда в нижнем регистре)
        
        Args:
            text: Исходный текст
            
        Returns:
            Список слов в нижнем регистре
        """
        normalized = self.normalize_basic(text)
        return normalized.split()
    
    def get_text_statistics(self, text: str) -> dict:
        """
        Получение статистики текста
        
        Args:
            text: Исходный текст
            
        Returns:
            Словарь со статистикой
        """
        normalized = self.normalize_basic(text)
        words = normalized.split()
        
        return {
            'character_count': len(text),
            'character_count_normalized': len(normalized),
            'word_count': len(words),
            'unique_words': len(set(words)),
            'avg_word_length': sum(len(word) for word in words) / len(words) if words else 0,
            'has_apostrophe': "'" in text,
            'has_other_punctuation': any(char in self.punctuation_to_remove for char in text),
            'has_newlines': '\n' in text,
            'has_brackets': any(char in '[](){}' for char in text),
            'original_case': 'mixed' if any(c.isupper() for c in text) and any(c.islower() for c in text) 
                           else 'upper' if any(c.isupper() for c in text)
                           else 'lower' if any(c.islower() for c in text)
                           else 'no_letters'
        }


# Функции для обратной совместимости
def normalize_text(text: str) -> str:
    """
    Функция нормализации для обратной совместимости с create_final_dataset.py
    
    Args:
        text: Исходный текст
        
    Returns:
        Нормализованный текст
    """
    normalizer = TextNormalizer()
    return normalizer.normalize_basic(text)


# Создаем глобальный экземпляр для удобства использования
_default_normalizer = TextNormalizer()

# Экспортируем основные функции для прямого использования
normalize_basic = _default_normalizer.normalize_basic
tokenize_for_formatting = _default_normalizer.tokenize_for_formatting
extract_words_only = _default_normalizer.extract_words_only
get_text_statistics = _default_normalizer.get_text_statistics


if __name__ == "__main__":
    # Демонстрация работы нормализации
    print("ДЕМОНСТРАЦИЯ НОРМАЛИЗАЦИИ ТЕКСТОВ (универсальная для всех датасетов)")
    print("="*50)
    
    test_texts = [
        "Hello,   world!  How are    you?  ",              # Смешанный регистр
        "¡Óyeme tiburón! - Corrientes",                    # Jamendo-стиль (нижний)
        "DON'T STOP, CAN'T WAIT, IT'S AMAZING!",           # MulJam-стиль (верхний) 
        "I'm gonna be there, we're ready!",                # Апострофы нижний
        "WE'RE SINGING TODAY, DON'T FORGET!",              # Апострофы верхний
        "Music is the universal language",                 # Простой текст
        "HELLO world... Test!!! (with brackets)"
    ]
    
    normalizer = TextNormalizer()
    
    for i, text in enumerate(test_texts, 1):
        print(f"\nТест {i}: '{text}'")
        normalized = normalizer.normalize_basic(text)
        print(f"Результат: '{normalized}'")
        
        stats = normalizer.get_text_statistics(text)
        print(f"Статистика: {stats['word_count']} слов, регистр: {stats['original_case']}, апостроф: {stats['has_apostrophe']}")
        
        if i == 3:  # Детальный анализ для MulJam примера
            words_only = normalizer.extract_words_only(text)
            print(f"Только слова: {words_only}")