#!/usr/bin/env python3
"""
Система оценки эффективности ALT моделей 
"""

import json
import re
import editdistance
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict, Counter
import json


def normalize_text_basic(text: str) -> str:
    """
    Базовая нормализация: нижний регистр
    """
    # Приводим к нижнему регистру
    text = text.lower()
    
    # Заменяем последовательности пробелов на один пробел
    text = re.sub(r'\s+', ' ', text)
    
    # Удаляем начальные и конечные пробелы
    return text.strip()


def normalize_text_case_sensitive(text: str) -> str:
    """
    Нормализация с сохранением регистра
    """
    # Заменяем последовательности пробелов на один пробел
    text = re.sub(r'\s+', ' ', text)
    
    # Удаляем начальные и конечные пробелы
    return text.strip()


def tokenize_for_formatting(text: str) -> List[Tuple[str, str]]:
    """
    Простая токенизация для анализа форматирования
    """
    tokens = []
    
    # Сначала находим и заменяем секции в скобках
    section_pattern = r'\[(?:verse\s*\d*|chorus|bridge|intro|outro|refrain|pre-chorus|interlude|solo|coda)\]'
    sections_found = []
    
    def replace_section(match):
        section_text = match.group(0)[1:-1].strip().lower()  # Убираем скобки и нормализуем
        sections_found.append(section_text)
        return f"__SECTION_{len(sections_found)-1}__"
    
    # Заменяем секции временными маркерами
    processed_text = re.sub(section_pattern, replace_section, text, flags=re.IGNORECASE)
    
    # Основное регулярное выражение для токенизации
    pattern = r'''
        (?P<section_marker>__SECTION_\d+__)|             # Маркеры секций
        (?P<repeat>x\d+)|                                # Повторы типа x2, x3
        (?P<word>\w+)|                                   # Слова
        (?P<punct>[^\w\s\n\[\](){}])|                    # Пунктуация 
        (?P<newline>\n)|                                 # Переносы строк
        (?P<bracket>[\[\](){}])                          # Скобки
    '''
    
    for match in re.finditer(pattern, processed_text, re.VERBOSE | re.IGNORECASE):
        if match.group('section_marker'):
            marker = match.group('section_marker')
            # Парсим __SECTION_0__ -> получаем индекс 0
            section_idx = int(marker.replace('__', '').split('_')[-1])
            tokens.append(('S', sections_found[section_idx]))
        elif match.group('repeat'):
            tokens.append(('S', match.group('repeat').lower()))
        elif match.group('word'):
            tokens.append(('W', match.group('word').lower()))
        elif match.group('punct'):
            tokens.append(('P', match.group('punct')))
        elif match.group('newline'):
            tokens.append(('L', '\n'))
        elif match.group('bracket'):
            tokens.append(('B', match.group('bracket')))
            
    return tokens


@dataclass
class EvaluationResult:
    """Результаты оценки модели ALT"""
    wer: float
    cer: float
    wer_case_sensitive: float
    rtf: float
    token_metrics: Dict[str, Dict[str, float]]
    language_accuracy: Optional[float]
    processing_time: float
    audio_duration: float


class ALTEvaluator:
    """Система оценки ALT моделей"""
    
    def __init__(self):
        """
        Инициализация системы оценки ALT моделей
        """
        pass
    
    def calculate_wer(self, reference: str, hypothesis: str, case_sensitive: bool = False) -> float:
        """
        Вычисление Word Error Rate (WER)
        
        WER = (S + D + I) / N × 100%
        где S=замены, D=удаления, I=вставки, N=общее количество слов
        """
        if case_sensitive:
            ref_words = normalize_text_case_sensitive(reference).split()
            hyp_words = normalize_text_case_sensitive(hypothesis).split()
        else:
            ref_words = normalize_text_basic(reference).split()
            hyp_words = normalize_text_basic(hypothesis).split()
        
        if len(ref_words) == 0:
            return 0.0 if len(hyp_words) == 0 else 100.0
            
        # Вычисление редакционного расстояния
        edit_dist = editdistance.eval(ref_words, hyp_words)
        wer = (edit_dist / len(ref_words)) * 100.0
        
        return min(wer, 100.0)  # Ограничение максимального значения
    
    def calculate_cer(self, reference: str, hypothesis: str) -> float:
        """
        Вычисление Character Error Rate (CER)
        
        CER = (Sc + Dc + Ic) / Nc × 100%
        где Sc=замены символов, Dc=удаления, Ic=вставки, Nc=общее количество символов
        """
        ref_chars = normalize_text_basic(reference).replace(' ', '')
        hyp_chars = normalize_text_basic(hypothesis).replace(' ', '')
        
        if len(ref_chars) == 0:
            return 0.0 if len(hyp_chars) == 0 else 100.0
            
        # Вычисление редакционного расстояния на уровне символов
        edit_dist = editdistance.eval(list(ref_chars), list(hyp_chars))
        cer = (edit_dist / len(ref_chars)) * 100.0
        
        return min(cer, 100.0)
    
    def calculate_token_metrics(self, reference: str, hypothesis: str) -> Dict[str, Dict[str, float]]:
        """
        Вычисление Token-wise Precision, Recall, F1-score
        
        Типы токенов: W (слова), P (пунктуация), B (скобки), L (переносы), S (секции)
        
        Формулы метрик:
        Precision = TP / (TP + FP)  - доля правильных среди предсказанных
        Recall = TP / (TP + FN)     - доля найденных среди всех правильных  
        F1-score = 2 × (Precision × Recall) / (Precision + Recall)  - гармоническое среднее
        
        где:
        TP (True Positives) = количество правильно предсказанных токенов
        FP (False Positives) = количество ложно предсказанных токенов
        FN (False Negatives) = количество пропущенных токенов
        """
        ref_tokens = tokenize_for_formatting(reference)
        hyp_tokens = tokenize_for_formatting(hypothesis)
        
        # Группировка токенов по типам с подсчетом количества
        ref_by_type = defaultdict(Counter)
        hyp_by_type = defaultdict(Counter)
        
        for token_type, token_value in ref_tokens:
            ref_by_type[token_type][token_value] += 1
            
        for token_type, token_value in hyp_tokens:
            hyp_by_type[token_type][token_value] += 1
        
        metrics = {}
        token_types = ['W', 'P', 'B', 'L', 'S']
        
        for token_type in token_types:
            ref_counter = ref_by_type[token_type]
            hyp_counter = hyp_by_type[token_type]
            
            # True Positives: минимальное количество совпадающих токенов
            tp = sum(min(ref_counter[token], hyp_counter[token]) 
                    for token in set(ref_counter.keys()) & set(hyp_counter.keys()))
            
            # False Positives: лишние токены в hypothesis
            fp = sum(max(0, hyp_counter[token] - ref_counter.get(token, 0)) 
                    for token in hyp_counter)
            
            # False Negatives: недостающие токены в hypothesis
            fn = sum(max(0, ref_counter[token] - hyp_counter.get(token, 0)) 
                    for token in ref_counter)
            
            # Вычисление метрик
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            
            metrics[token_type] = {
                'precision': precision,
                'recall': recall,
                'f1': f1
            }
        
        # Средние значения по всем типам токенов
        valid_metrics = [m for m in metrics.values() if any(m.values())]
        if valid_metrics:
            avg_precision = np.mean([m['precision'] for m in valid_metrics])
            avg_recall = np.mean([m['recall'] for m in valid_metrics])
            avg_f1 = np.mean([m['f1'] for m in valid_metrics])
        else:
            avg_precision = avg_recall = avg_f1 = 0.0
        
        metrics['average'] = {
            'precision': avg_precision,
            'recall': avg_recall,
            'f1': avg_f1
        }
        
        return metrics
    

    def calculate_language_accuracy(self, 
                                  reference_languages: Optional[List[str]], 
                                  predicted_languages: Optional[List[str]] = None) -> Optional[float]:
        """
        Вычисление Language Identification Accuracy (LID Accuracy)
        
        LID_Accuracy = (Количество правильно определенных языков) / (Общее количество образцов) × 100%
        
        Args:
            reference_languages: Эталонные языки (коды ISO 639-1: 'en', 'es', 'fr', 'ru' и т.д.)
            predicted_languages: Предсказанные языки моделью (коды ISO 639-1)
            
        Returns:
            Language Accuracy в процентах или None если данные недоступны
        """
        if not reference_languages or not predicted_languages:
            return None
        
        if len(reference_languages) != len(predicted_languages):
            return None
        
        # Подсчет правильных определений языка
        correct_predictions = 0
        total_predictions = len(reference_languages)
        
        for ref_lang, pred_lang in zip(reference_languages, predicted_languages):
            if ref_lang and pred_lang:
                if ref_lang.lower() == pred_lang.lower():
                    correct_predictions += 1
        
        return (correct_predictions / total_predictions)
    
    def evaluate_model(self, 
                      reference_texts: List[str],
                      predicted_texts: List[str],
                      audio_durations: List[float],
                      processing_times: List[float],
                      reference_languages: Optional[List[str]] = None,
                      predicted_languages: Optional[List[str]] = None) -> EvaluationResult:
        """
        Комплексная оценка модели ALT
        
        Args:
            reference_texts: Эталонные тексты
            predicted_texts: Предсказанные тексты  
            audio_durations: Длительности аудио (секунды)
            processing_times: Времена обработки (секунды)
            reference_languages: Эталонные языки (ISO 639-1 коды, опционально)
            predicted_languages: Предсказанные языки моделью (опционально)
        """
        if len(reference_texts) != len(predicted_texts):
            raise ValueError("Количество эталонных и предсказанных текстов должно совпадать")
        
        # Инициализация аккумуляторов
        wer_scores = []
        cer_scores = []
        wer_case_scores = []
        token_metrics_list = []
        
        # Вычисление метрик для каждого примера
        for ref, pred in zip(reference_texts, predicted_texts):
            wer_scores.append(self.calculate_wer(ref, pred, case_sensitive=False))
            cer_scores.append(self.calculate_cer(ref, pred))
            wer_case_scores.append(self.calculate_wer(ref, pred, case_sensitive=True))
            token_metrics_list.append(self.calculate_token_metrics(ref, pred))
        
        # Усреднение основных метрик
        avg_wer = np.mean(wer_scores)
        avg_cer = np.mean(cer_scores)
        avg_wer_case = np.mean(wer_case_scores)
        
        # Усреднение токенных метрик
        token_types = ['W', 'P', 'B', 'L', 'S', 'average']
        avg_token_metrics = {}
        
        for token_type in token_types:
            metrics_for_type = [tm[token_type] for tm in token_metrics_list if token_type in tm]
            if metrics_for_type:
                avg_token_metrics[token_type] = {
                    'precision': np.mean([m['precision'] for m in metrics_for_type]),
                    'recall': np.mean([m['recall'] for m in metrics_for_type]),
                    'f1': np.mean([m['f1'] for m in metrics_for_type])
                }
            else:
                avg_token_metrics[token_type] = {
                    'precision': 0.0,
                    'recall': 0.0,
                    'f1': 0.0
                }
        
        # RTF (Real-time Factor)
        total_audio_duration = sum(audio_durations)
        total_processing_time = sum(processing_times)
        rtf = total_processing_time / total_audio_duration if total_audio_duration > 0 else float('inf')
        

        # Language Identification Accuracy
        language_accuracy = self.calculate_language_accuracy(
            reference_languages, predicted_languages
        )
        
        return EvaluationResult(
            wer=avg_wer,
            cer=avg_cer,
            wer_case_sensitive=avg_wer_case,
            rtf=rtf,
            token_metrics=avg_token_metrics,
            language_accuracy=language_accuracy,
            processing_time=total_processing_time,
            audio_duration=total_audio_duration
        )


def save_evaluation_results(results: Dict[str, EvaluationResult], output_path: str):
    """Сохранение результатов оценки в JSON файл"""
    
    results_dict = {}
    for model_name, result in results.items():
                results_dict[model_name] = {
            'wer': result.wer,
            'cer': result.cer,
            'wer_case_sensitive': result.wer_case_sensitive,
            'rtf': result.rtf,
            'token_metrics': result.token_metrics,
            'language_accuracy': result.language_accuracy,
            'processing_time': result.processing_time,
            'audio_duration': result.audio_duration
        }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results_dict, f, indent=2, ensure_ascii=False)
    
    print(f"Результаты сохранены в файл: {output_path}")


def demo_evaluation_system():
    """Демонстрация работы системы оценки"""
    
    print("="*50)
    print("ДЕМОНСТРАЦИЯ СИСТЕМЫ ОЦЕНКИ ALT МОДЕЛЕЙ")
    print("="*50)
    
    # Инициализация системы оценки
    evaluator = ALTEvaluator()
    
    # Реалистичные тестовые данные на основе реальных результатов транскрипции
    reference_texts = [
        # Английская песня с правильным определением языка
        "[Verse 1]\nI see your face everywhere that I go,\nOn the clouds in the sky, on the faces of strangers.\nThe birds sing your name and the fish try to talk,\n'Cause without you the world would be too dark to matter.\n\n[Chorus]\nYou're like the sun! You're so far away,\nBut your light shines on and brightens each day.\nWhen you're not around, you make it worthwhile to expect you.\nYou're like the sun! (x2)",
        
        # Русская песня с неправильным определением языка (модель определила как английский)
        "[Куплет 1]\nВ темноте ночной я иду домой,\nИ звёзды мне светят дорогу.\nТы где-то далеко, но сердце моё\nВсё ещё помнит твой голос.\n\n[Припев]\nЛюбовь как огонь горит в душе,\nИ ничто не сможет её потушить! (x2)\n(Ла-ла-ла, ла-ла-ла)"
    ]
    
    predicted_texts = [
        # Английская - модель добавила лишние "do-do-do", но язык определила правильно
        "Do-do-do-do, do-do-do-do-do-do\n[Verse 1]\nI see your face everywhere that I go,\nOn the clouds and the sky, on the faces of strangers.\nThe birds sing your name and the fists try to talk,\nCause without you the world would be too dark to mask.\n\n[Chorus]\nYou like the sun! You're so far away,\nbut your light shines on and brightens each day.\nWhen you're not around, you make it worthwhile to expect you.\nYou like the sun! Do-do-do-do-do",
        
        # Русская - модель сильно исказила текст и неправильно определила язык
        "scholar She genes Entry, echt They inclusion Cait een shampoo\n[Verse 1]\nV temnote nochnoj ya idu domoj,\nI stars mne svetyat dorogu.\nTy gde-to daleko, but serdtse moyo\nVsyo eshche pomnit tvoj voice.\n\n[Chorus]\nLove kak ogon gorit v soul,\nI nichto ne smozhet yeyo potushit!\nLa-la-la, la-la-la"
    ]
    
    audio_durations = [192.9, 245.8]  # секунды (реалистичные длительности песен)
    processing_times = [24.3, 18.7]   # секунды (реалистичное время обработки)
    
    
    # Эталонные и предсказанные языки
    reference_languages = ["en", "ru"]  # Английский и русский
    predicted_languages = ["en", "en"]  # Модель определила оба как английский (одна ошибка)
    
    # Оценка модели
    result = evaluator.evaluate_model(
        reference_texts=reference_texts,
        predicted_texts=predicted_texts,
        audio_durations=audio_durations,
        processing_times=processing_times,
        reference_languages=reference_languages,
        predicted_languages=predicted_languages
    )
    
    # Создание словаря результатов для демонстрации
    demo_results = {"Demo_Model": result}
    
    # Вывод всех метрик
    print(f"\n" + "="*50)
    print("РЕЗУЛЬТАТЫ ОЦЕНКИ DEMO_MODEL")
    print("="*50)
    
    print(f"\n1. ОСНОВНЫЕ МЕТРИКИ ТОЧНОСТИ:")
    print(f"   WER (Word Error Rate): {result.wer:.2f}%")
    print(f"   CER (Character Error Rate): {result.cer:.2f}%") 
    print(f"   WER' (Case-sensitive WER): {result.wer_case_sensitive:.2f}%")
    
    print(f"\n2. МЕТРИКИ ПРОИЗВОДИТЕЛЬНОСТИ:")
    print(f"   RTF (Real-time Factor): {result.rtf:.3f}")
    print(f"   Время обработки: {result.processing_time:.1f} сек")
    print(f"   Длительность аудио: {result.audio_duration:.1f} сек")
    
    print(f"\n3. ЯЗЫКОВАЯ ИДЕНТИФИКАЦИЯ:")
    if result.language_accuracy is not None:
        print(f"   LID Accuracy: {result.language_accuracy:.3f} ({result.language_accuracy*100:.1f}%)")
    else:
        print(f"   LID Accuracy: N/A")
    
    print(f"\n4. ТОКЕННЫЕ МЕТРИКИ (Precision/Recall/F1):")
    token_names = {
        'W': 'Слова        ',
        'P': 'Пунктуация   ',
        'B': 'Скобки       ',
        'L': 'Переносы строк',
        'S': 'Секции       '
    }
    
    for token_type, metrics in result.token_metrics.items():
        if token_type != 'average':
            name = token_names.get(token_type, token_type)
            print(f"   {name}: P={metrics['precision']:.3f}, R={metrics['recall']:.3f}, F1={metrics['f1']:.3f}")
    
    avg_metrics = result.token_metrics.get('average', {})
    print(f"   Среднее      : P={avg_metrics.get('precision', 0):.3f}, R={avg_metrics.get('recall', 0):.3f}, F1={avg_metrics.get('f1', 0):.3f}")
    
    # Сохранение результатов в JSON файл
    save_evaluation_results(demo_results, "demo_evaluation_results.json")
    
    print("\n" + "="*50)
    print("Система оценки готова к работе с реальными моделями")


if __name__ == "__main__":
    # Запуск демонстрации
    demo_evaluation_system()