#!/usr/bin/env python3
"""
Система оценки эффективности ALT моделей 
"""

import json
import re
import editdistance
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass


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


@dataclass
class EvaluationResult:
    """Результаты оценки модели ALT"""
    wer: float
    cer: float
    rtf: float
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
    
    def calculate_wer(self, reference: str, hypothesis: str) -> float:
        """
        Вычисление Word Error Rate (WER)
        
        WER = (S + D + I) / N × 100%
        где S=замены, D=удаления, I=вставки, N=общее количество слов
        """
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
    
    def calculate_language_accuracy(self, 
                                  reference_languages: Optional[List[str]], 
                                  predicted_languages: Optional[List[str]] = None) -> Optional[float]:
        """
        Вычисление Language Identification Accuracy (LID Accuracy)
        
        LID_Accuracy = (Количество правильно определенных языков) / (Общее количество образцов)
        
        Args:
            reference_languages: Эталонные языки (коды ISO 639-1: 'en', 'es', 'fr', 'ru' и т.д.)
            predicted_languages: Предсказанные языки моделью (коды ISO 639-1)
            
        Returns:
            Language Accuracy от 0 до 1 или None если данные недоступны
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
        
        # Вычисление метрик для каждого примера
        wer_scores = []
        cer_scores = []
        
        for ref, pred in zip(reference_texts, predicted_texts):
            wer_scores.append(self.calculate_wer(ref, pred))
            cer_scores.append(self.calculate_cer(ref, pred))
        
        # Усреднение основных метрик
        avg_wer = np.mean(wer_scores)
        avg_cer = np.mean(cer_scores)
        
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
            rtf=rtf,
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
            'rtf': result.rtf,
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
    
    # Реалистичные тестовые данные
    reference_texts = [
        # Английская песня с правильным определением языка
        "I see your face everywhere that I go, on the clouds in the sky, on the faces of strangers. The birds sing your name and the fish try to talk, 'cause without you the world would be too dark to matter. You're like the sun! You're so far away, but your light shines on and brightens each day.",
        
        # Русская песня с неправильным определением языка (модель определила как английский)
        "В темноте ночной я иду домой, и звёзды мне светят дорогу. Ты где-то далеко, но сердце моё всё ещё помнит твой голос. Любовь как огонь горит в душе, и ничто не сможет её потушить!"
    ]
    
    predicted_texts = [
        # Английская - модель добавила лишние звуки, но язык определила правильно
        "Do-do-do-do, I see your face everywhere that I go, on the clouds and the sky, on the faces of strangers. The birds sing your name and the fists try to talk, cause without you the world would be too dark to mask. You like the sun! You're so far away, but your light shines on and brightens each day.",
        
        # Русская - модель сильно исказила текст и неправильно определила язык
        "V temnote nochnoj ya idu domoj, i stars mne svetyat dorogu. Ty gde-to daleko, but serdtse moyo vsyo eshche pomnit tvoj voice. Love kak ogon gorit v soul, i nichto ne smozhet yeyo potushit!"
    ]
    
    audio_durations = [192.9, 245.8]  # секунды
    processing_times = [24.3, 18.7]   # секунды
    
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
    
    print(f"\n2. МЕТРИКА ПРОИЗВОДИТЕЛЬНОСТИ:")
    print(f"   RTF (Real-time Factor): {result.rtf:.3f}")
    print(f"   Время обработки: {result.processing_time:.1f} сек")
    print(f"   Длительность аудио: {result.audio_duration:.1f} сек")
    
    print(f"\n3. ЯЗЫКОВАЯ ИДЕНТИФИКАЦИЯ:")
    if result.language_accuracy is not None:
        print(f"   LID Accuracy: {result.language_accuracy:.3f} ({result.language_accuracy*100:.1f}%)")
    else:
        print(f"   LID Accuracy: N/A")
    
    # Сохранение результатов в JSON файл
    save_evaluation_results(demo_results, "simple_evaluation_results.json")
    
    print("\n" + "="*50)
    print("Упрощенная система оценки готова к работе с реальными моделями")
    
    print(f"\nИтоговые метрики:")
    print(f"1. WER: {result.wer:.2f}% - основная метрика точности транскрипции")
    print(f"2. CER: {result.cer:.2f}% - детализация ошибок на уровне символов")  
    print(f"3. RTF: {result.rtf:.3f} - производительность (< 1.0 = быстрее реального времени)")
    print(f"4. LID: {result.language_accuracy:.3f} - точность определения языка")


if __name__ == "__main__":
    # Запуск демонстрации
    demo_evaluation_system()