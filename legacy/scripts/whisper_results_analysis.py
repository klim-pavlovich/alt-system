#!/usr/bin/env python3
"""
Анализ результатов тестирования моделей Whisper
Включает: расчеты, сводную таблицу, графики и анализ
Использует систему оценки из evaluation_system_new.py
"""

import argparse
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

# Импортируем систему оценки
from evaluation_system_new import ALTEvaluator

warnings.filterwarnings('ignore')

# Настройка для отображения русского текста в matplotlib
plt.rcParams['font.family'] = ['DejaVu Sans', 'Arial Unicode MS', 'Tahoma']
plt.rcParams['axes.unicode_minus'] = False

class WhisperResultsAnalyzer:
    """Анализатор результатов тестирования моделей Whisper"""
    
    def __init__(self):
        self.results_data = {}
        self.summary_stats = {}
        self.evaluator = ALTEvaluator()
        
    def load_results(self, results_dir: str | Path = "results_of_experiments") -> None:
        """Загрузка результатов из JSON файлов (только Whisper_*.json)."""
        results_path = Path(results_dir)
        
        if not results_path.exists():
            print(f"Папка {results_dir} не найдена!")
            return
            
        json_files = sorted(results_path.glob("Whisper_*.json"))
        
        if not json_files:
            print(f"JSON файлы не найдены в папке {results_dir}")
            return
            
        print(f"Найдено {len(json_files)} JSON файлов:")
        
        for json_file in json_files:
            print(f"  - {json_file.name}")
            
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    
                # Извлекаем название модели из имени файла
                model_name = self._extract_model_name(json_file.name)
                self.results_data[model_name] = data
                
            except Exception as e:
                print(f"Ошибка при загрузке {json_file.name}: {e}")
                
        print(f"\nУспешно загружено результатов для {len(self.results_data)} моделей")
        
    def _extract_model_name(self, filename: str) -> str:
        """Извлечение названия модели из имени файла"""
        if "Large_v3" in filename:
            return "Whisper Large-v3"
        elif "Turbo" in filename:
            return "Whisper Turbo"
        elif "Medium" in filename:
            return "Whisper Medium"
        else:
            return filename.replace(".json", "").replace("Whisper_", "Whisper ")
            
    def calculate_statistics(self) -> None:
        """Расчет статистических показателей для каждой модели используя ALTEvaluator"""
        print("\n" + "="*50)
        print("РАСЧЕТ СТАТИСТИЧЕСКИХ ПОКАЗАТЕЛЕЙ")
        print("="*50)
        
        for model_name, data in self.results_data.items():
            print(f"\nОбработка модели: {model_name}")
            
            # Извлечение данных для оценки из структуры JSON
            reference_texts = []
            predicted_texts = []
            audio_durations = []
            processing_times = []
            reference_languages = []
            predicted_languages = []
            
            # Обрабатываем результаты из массива 'results'
            if 'results' in data and isinstance(data['results'], list):
                for result in data['results']:
                    if isinstance(result, dict):
                        reference_texts.append(result.get('reference_text', ''))
                        predicted_texts.append(result.get('predicted_text', ''))
                        audio_durations.append(result.get('audio_duration', 180.0))
                        processing_times.append(result.get('processing_time', 30.0))
                        reference_languages.append(result.get('language', 'en'))
                        predicted_languages.append(result.get('detected_language', 'en'))
            
            if not reference_texts or not predicted_texts:
                print(f"  Нет данных для анализа модели {model_name}")
                continue
                
            # Используем ALTEvaluator для расчета метрик
            try:
                evaluation_result = self.evaluator.evaluate_model(
                    reference_texts=reference_texts,
                    predicted_texts=predicted_texts,
                    audio_durations=audio_durations,
                    processing_times=processing_times,
                    reference_languages=reference_languages,
                    predicted_languages=predicted_languages
                )
                
                # Сохраняем результаты в удобном формате
                self.summary_stats[model_name] = {
                    'tracks_count': len(reference_texts),
                    'wer': {
                        'mean': evaluation_result.wer,
                        'std': 0.0,  # Для совместимости, можно вычислить отдельно
                        'min': 0.0,
                        'max': 100.0,
                        'median': evaluation_result.wer
                    },
                    'cer': {
                        'mean': evaluation_result.cer,
                        'std': 0.0,
                        'min': 0.0,
                        'max': 100.0,
                        'median': evaluation_result.cer
                    },
                    'rtf': {
                        'mean': evaluation_result.rtf,
                        'std': 0.0,
                        'min': evaluation_result.rtf,
                        'max': evaluation_result.rtf,
                        'median': evaluation_result.rtf
                    },
                    'total_processing_time': evaluation_result.processing_time,
                    'total_audio_duration': evaluation_result.audio_duration,
                    'language_accuracy': evaluation_result.language_accuracy
                }
                
                print(f"  Обработано треков: {len(reference_texts)}")
                print(f"  WER: {evaluation_result.wer:.2f}%")
                print(f"  CER: {evaluation_result.cer:.2f}%")
                print(f"  RTF: {evaluation_result.rtf:.3f}")
                if evaluation_result.language_accuracy is not None:
                    print(f"  Language Accuracy: {evaluation_result.language_accuracy:.3f}")
                    
            except Exception as e:
                print(f"  Ошибка при оценке модели {model_name}: {e}")
                continue
            
    def calculate_individual_metrics(self) -> None:
        """Вычисление индивидуальных метрик для каждого трека для расчета статистик"""
        print("\n" + "="*50)
        print("РАСЧЕТ ИНДИВИДУАЛЬНЫХ МЕТРИК")
        print("="*50)
        
        for model_name, data in self.results_data.items():
            print(f"\nОбработка модели: {model_name}")
            
            wer_scores = []
            cer_scores = []
            rtf_scores = []
            
            # Обрабатываем результаты из массива 'results'
            if 'results' in data and isinstance(data['results'], list):
                for result in data['results']:
                    if isinstance(result, dict):
                        ref_text = result.get('reference_text', '')
                        pred_text = result.get('predicted_text', '')
                        
                        if ref_text and pred_text:
                            # Вычисляем индивидуальные метрики
                            wer = self.evaluator.calculate_wer(ref_text, pred_text)
                            cer = self.evaluator.calculate_cer(ref_text, pred_text)
                            
                            wer_scores.append(wer)
                            cer_scores.append(cer)
                            
                            # RTF из данных результата
                            rtf_scores.append(result.get('rtf', 0.1))
            
            if wer_scores and model_name in self.summary_stats:
                # Обновляем статистики
                self.summary_stats[model_name]['wer'].update({
                    'std': np.std(wer_scores),
                    'min': np.min(wer_scores),
                    'max': np.max(wer_scores),
                    'median': np.median(wer_scores)
                })
                
                self.summary_stats[model_name]['cer'].update({
                    'std': np.std(cer_scores),
                    'min': np.min(cer_scores),
                    'max': np.max(cer_scores),
                    'median': np.median(cer_scores)
                })
                
                self.summary_stats[model_name]['rtf'].update({
                    'std': np.std(rtf_scores),
                    'min': np.min(rtf_scores),
                    'max': np.max(rtf_scores),
                    'median': np.median(rtf_scores)
                })
                
                print(f"  Обновлены статистики для {len(wer_scores)} треков")
            
    def create_summary_table(self, output_prefix: str = "whisper_models_comparison") -> pd.DataFrame:
        """Создание сводной таблицы результатов"""
        print("\n" + "="*50)
        print("СОЗДАНИЕ СВОДНОЙ ТАБЛИЦЫ")
        print("="*50)
        
        summary_data = []
        
        for model_name, stats in self.summary_stats.items():
            row = {
                'Модель': model_name,
                'Треков': stats['tracks_count'],
                'WER (%)': f"{stats['wer']['mean']:.2f} ± {stats['wer']['std']:.2f}",
                'WER_медиана (%)': f"{stats['wer']['median']:.2f}",
                'WER_мин (%)': f"{stats['wer']['min']:.2f}",
                'WER_макс (%)': f"{stats['wer']['max']:.2f}",
                'CER (%)': f"{stats['cer']['mean']:.2f} ± {stats['cer']['std']:.2f}",
                'CER_медиана (%)': f"{stats['cer']['median']:.2f}",
                'RTF': f"{stats['rtf']['mean']:.3f} ± {stats['rtf']['std']:.3f}",
                'RTF_медиана': f"{stats['rtf']['median']:.3f}",
                'Общее_время_обработки (мин)': f"{stats['total_processing_time']/60:.1f}",
                'Общая_длительность_аудио (мин)': f"{stats['total_audio_duration']/60:.1f}"
            }
            
            # Добавляем Language Accuracy если доступна
            if stats.get('language_accuracy') is not None:
                row['Language_Accuracy'] = f"{stats['language_accuracy']:.3f}"
            
            summary_data.append(row)
        
        df = pd.DataFrame(summary_data)
        
        # Сохранение в CSV
        csv_path = f"{output_prefix}.csv"
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"Сводная таблица сохранена в файл: {csv_path}")
        
        # Вывод таблицы
        print("\nСВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ:")
        print("-"*50)
        print(df.to_string(index=False))
        
        return df
        
    @staticmethod
    def _configure_model_xticks(ax, models: list[str]) -> None:
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=25, ha='right', fontsize=9)
        ax.tick_params(axis='x', pad=8)

    def _save_figure(self, fig, png_path: str, pdf_path: str) -> None:
        fig.savefig(png_path, dpi=300, bbox_inches='tight')
        fig.savefig(pdf_path, bbox_inches='tight')
        print(f"  - {png_path}")
        print(f"  - {pdf_path}")
        plt.close(fig)

    def create_visualizations(
        self,
        title: str | None = None,
        title_bars: str | None = None,
        title_analysis: str | None = None,
        output_prefix: str = "whisper_models_comparison",
    ) -> None:
        """Создание двух рисунков: столбчатые метрики и дополнительный анализ."""
        # Короткие заголовки по умолчанию; title — устаревший общий заголовок для обоих рисунков.
        if title_bars is None:
            title_bars = title or "ASR и ALT: WER, CER, RTF"
        if title_analysis is None:
            title_analysis = title or "ASR и ALT: сводный анализ"
        print("\n" + "="*50)
        print("СОЗДАНИЕ ГРАФИКОВ")
        print("="*50)

        plt.style.use('default')
        sns.set_palette("husl")

        models = list(self.summary_stats.keys())
        x = np.arange(len(models))
        wer_means = [self.summary_stats[m]['wer']['mean'] for m in models]
        wer_stds = [self.summary_stats[m]['wer']['std'] for m in models]
        cer_means = [self.summary_stats[m]['cer']['mean'] for m in models]
        cer_stds = [self.summary_stats[m]['cer']['std'] for m in models]
        rtf_means = [self.summary_stats[m]['rtf']['mean'] for m in models]
        rtf_stds = [self.summary_stats[m]['rtf']['std'] for m in models]
        colors = sns.color_palette("tab10", n_colors=max(len(models), 1))

        language_accuracies = []
        for m in models:
            lang_acc = self.summary_stats[m].get('language_accuracy')
            language_accuracies.append(lang_acc * 100 if lang_acc is not None else 0)

        # --- Рисунок 1: WER, CER, RTF ---
        fig_bars, axes_bars = plt.subplots(1, 3, figsize=(22, 7))
        fig_bars.suptitle(title_bars, fontsize=16, fontweight='bold', y=0.98)

        bars1 = axes_bars[0].bar(x, wer_means, yerr=wer_stds, capsize=5, alpha=0.7)
        axes_bars[0].set_title('Word Error Rate (WER)', fontweight='bold')
        axes_bars[0].set_ylabel('WER (%)')
        self._configure_model_xticks(axes_bars[0], models)
        axes_bars[0].grid(True, alpha=0.3)
        for bar, mean in zip(bars1, wer_means):
            axes_bars[0].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f'{mean:.1f}%',
                ha='center',
                va='bottom',
                fontweight='bold',
            )

        bars2 = axes_bars[1].bar(x, cer_means, yerr=cer_stds, capsize=5, alpha=0.7, color='orange')
        axes_bars[1].set_title('Character Error Rate (CER)', fontweight='bold')
        axes_bars[1].set_ylabel('CER (%)')
        self._configure_model_xticks(axes_bars[1], models)
        axes_bars[1].grid(True, alpha=0.3)
        for bar, mean in zip(bars2, cer_means):
            axes_bars[1].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f'{mean:.1f}%',
                ha='center',
                va='bottom',
                fontweight='bold',
            )

        bars3 = axes_bars[2].bar(x, rtf_means, yerr=rtf_stds, capsize=5, alpha=0.7, color='green')
        axes_bars[2].set_title('Real-time Factor (RTF)', fontweight='bold')
        axes_bars[2].set_ylabel('RTF')
        self._configure_model_xticks(axes_bars[2], models)
        axes_bars[2].grid(True, alpha=0.3)
        for bar, mean in zip(bars3, rtf_means):
            axes_bars[2].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f'{mean:.3f}',
                ha='center',
                va='bottom',
                fontweight='bold',
            )

        fig_bars.subplots_adjust(top=0.88, bottom=0.28, wspace=0.28)
        bars_png = f"{output_prefix}_bars.png"
        bars_pdf = f"{output_prefix}_bars.pdf"

        # --- Рисунок 2: scatter, LID, radar ---
        fig_extra, axes_extra = plt.subplots(1, 3, figsize=(22, 8))
        fig_extra.suptitle(title_analysis, fontsize=16, fontweight='bold', y=0.98)

        for i, model in enumerate(models):
            axes_extra[0].scatter(
                wer_means[i],
                cer_means[i],
                s=200,
                alpha=0.7,
                color=colors[i],
                label=model,
                edgecolors='black',
            )
        axes_extra[0].set_xlabel('WER (%)')
        axes_extra[0].set_ylabel('CER (%)')
        axes_extra[0].set_title('WER vs CER', fontweight='bold')
        axes_extra[0].legend(
            loc='upper center',
            bbox_to_anchor=(0.5, -0.28),
            ncol=2,
            fontsize=7,
            frameon=True,
        )
        axes_extra[0].grid(True, alpha=0.3)

        bars4 = axes_extra[1].bar(x, language_accuracies, alpha=0.7, color='purple')
        axes_extra[1].set_title('Language Identification Accuracy', fontweight='bold')
        axes_extra[1].set_ylabel('Accuracy (%)')
        self._configure_model_xticks(axes_extra[1], models)
        axes_extra[1].grid(True, alpha=0.3)
        axes_extra[1].set_ylim(0, 100)
        for bar, acc in zip(bars4, language_accuracies):
            axes_extra[1].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1,
                f'{acc:.1f}%',
                ha='center',
                va='bottom',
                fontweight='bold',
            )

        wer_norm = [(100 - w) / 100 for w in wer_means]
        cer_norm = [(100 - c) / 100 for c in cer_means]
        rtf_norm = [min(1 / r, 2) / 2 for r in rtf_means]
        lang_norm = [acc / 100 for acc in language_accuracies]
        categories = [
            'Точность\n(100-WER)',
            'Точность\n(100-CER)',
            'Скорость\n(1/RTF)',
            'Язык\n(LID Accuracy)',
        ]
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]

        axes_extra[2].remove()
        ax_radar = fig_extra.add_subplot(1, 3, 3, projection='polar')
        for i, model in enumerate(models):
            values = [wer_norm[i], cer_norm[i], rtf_norm[i], lang_norm[i]]
            values += values[:1]
            ax_radar.plot(angles, values, 'o-', linewidth=2, label=model, color=colors[i])
            ax_radar.fill(angles, values, alpha=0.25, color=colors[i])

        ax_radar.set_xticks(angles[:-1])
        ax_radar.set_xticklabels(categories, fontsize=9)
        ax_radar.set_ylim(0, 1)
        ax_radar.set_title('Комплексная оценка моделей', fontweight='bold', pad=12)
        ax_radar.legend(
            loc='upper center',
            bbox_to_anchor=(0.5, -0.18),
            ncol=1,
            fontsize=7,
            frameon=True,
        )
        ax_radar.grid(True)

        fig_extra.subplots_adjust(top=0.88, bottom=0.32, wspace=0.38)

        extra_png = f"{output_prefix}_analysis.png"
        extra_pdf = f"{output_prefix}_analysis.pdf"

        print("Графики сохранены:")
        self._save_figure(fig_bars, bars_png, bars_pdf)
        self._save_figure(fig_extra, extra_png, extra_pdf)
        
    def create_detailed_analysis(self, output_path: str | Path = "whisper_analysis_report.md") -> None:
        """Создание детального анализа результатов"""
        print("\n" + "="*50)
        print("ДЕТАЛЬНЫЙ АНАЛИЗ РЕЗУЛЬТАТОВ")
        print("="*50)
        
        analysis_text = []
        analysis_text.append("# Анализ результатов тестирования моделей Whisper\n")
        
        # 1. Общая информация
        analysis_text.append("## 1. Общая информация о тестировании\n")
        total_tracks = sum(stats['tracks_count'] for stats in self.summary_stats.values())
        analysis_text.append(f"- Общее количество протестированных треков: {total_tracks}")
        analysis_text.append(f"- Количество моделей: {len(self.summary_stats)}")
        analysis_text.append(f"- Модели: {', '.join(self.summary_stats.keys())}\n")
        
        # 2. Детальные результаты по каждой модели
        analysis_text.append("## 2. Детальные результаты по моделям\n")
        
        for model_name, stats in self.summary_stats.items():
            analysis_text.append(f"### {model_name}\n")
            analysis_text.append(f"**Количество треков**: {stats['tracks_count']}\n")
            
            # WER
            analysis_text.append("**Word Error Rate (WER)**:")
            analysis_text.append(f"- Среднее: {stats['wer']['mean']:.2f}%")
            analysis_text.append(f"- Стандартное отклонение: {stats['wer']['std']:.2f}%")
            analysis_text.append(f"- Медиана: {stats['wer']['median']:.2f}%")
            analysis_text.append(f"- Минимум: {stats['wer']['min']:.2f}%")
            analysis_text.append(f"- Максимум: {stats['wer']['max']:.2f}%\n")
            
            # CER
            analysis_text.append("**Character Error Rate (CER)**:")
            analysis_text.append(f"- Среднее: {stats['cer']['mean']:.2f}%")
            analysis_text.append(f"- Стандартное отклонение: {stats['cer']['std']:.2f}%")
            analysis_text.append(f"- Медиана: {stats['cer']['median']:.2f}%")
            analysis_text.append(f"- Минимум: {stats['cer']['min']:.2f}%")
            analysis_text.append(f"- Максимум: {stats['cer']['max']:.2f}%\n")
            
            # RTF
            analysis_text.append("**Real-time Factor (RTF)**:")
            analysis_text.append(f"- Среднее: {stats['rtf']['mean']:.3f}")
            analysis_text.append(f"- Стандартное отклонение: {stats['rtf']['std']:.3f}")
            analysis_text.append(f"- Медиана: {stats['rtf']['median']:.3f}")
            analysis_text.append(f"- Минимум: {stats['rtf']['min']:.3f}")
            analysis_text.append(f"- Максимум: {stats['rtf']['max']:.3f}")
            
            speed_desc = "быстрее реального времени" if stats['rtf']['mean'] < 1.0 else "медленнее реального времени"
            analysis_text.append(f"- Производительность: {speed_desc}\n")
            
            # Language Accuracy
            if stats.get('language_accuracy') is not None:
                analysis_text.append("**Language Identification Accuracy**:")
                analysis_text.append(f"- Точность: {stats['language_accuracy']:.3f} ({stats['language_accuracy']*100:.1f}%)\n")
            
            # Времена обработки
            analysis_text.append("**Производительность**:")
            analysis_text.append(f"- Общее время обработки: {stats['total_processing_time']/60:.1f} минут")
            analysis_text.append(f"- Общая длительность аудио: {stats['total_audio_duration']/60:.1f} минут")
            analysis_text.append(f"- Эффективность: обработка в {1/stats['rtf']['mean']:.1f} раз быстрее реального времени\n")
            
            analysis_text.append("---\n")
        
        # 3. Сравнительный анализ
        analysis_text.append("## 3. Сравнительный анализ\n")
        
        # WER сравнение
        wer_results = [(name, stats['wer']['mean']) for name, stats in self.summary_stats.items()]
        wer_results.sort(key=lambda x: x[1])
        
        best_wer = wer_results[0]
        worst_wer = wer_results[-1]
        
        analysis_text.append("### Word Error Rate (WER)\n")
        analysis_text.append(f"**Лучшая модель**: {best_wer[0]} ({best_wer[1]:.2f}%)")
        analysis_text.append(f"**Худшая модель**: {worst_wer[0]} ({worst_wer[1]:.2f}%)")
        analysis_text.append(f"**Разница**: {worst_wer[1] - best_wer[1]:.2f} п.п.\n")
        
        # CER сравнение
        cer_results = [(name, stats['cer']['mean']) for name, stats in self.summary_stats.items()]
        cer_results.sort(key=lambda x: x[1])
        
        best_cer = cer_results[0]
        worst_cer = cer_results[-1]
        
        analysis_text.append("### Character Error Rate (CER)\n")
        analysis_text.append(f"**Лучшая модель**: {best_cer[0]} ({best_cer[1]:.2f}%)")
        analysis_text.append(f"**Худшая модель**: {worst_cer[0]} ({worst_cer[1]:.2f}%)")
        analysis_text.append(f"**Разница**: {worst_cer[1] - best_cer[1]:.2f} п.п.\n")
        
        # RTF сравнение
        rtf_results = [(name, stats['rtf']['mean']) for name, stats in self.summary_stats.items()]
        rtf_results.sort(key=lambda x: x[1])
        
        fastest_model = rtf_results[0]
        slowest_model = rtf_results[-1]
        
        analysis_text.append("### Real-time Factor (RTF)\n")
        analysis_text.append(f"**Самая быстрая модель**: {fastest_model[0]} (RTF: {fastest_model[1]:.3f})")
        analysis_text.append(f"**Самая медленная модель**: {slowest_model[0]} (RTF: {slowest_model[1]:.3f})")
        
        real_time_models = [name for name, rtf in rtf_results if rtf < 1.0]
        analysis_text.append(f"**Модели быстрее реального времени**: {', '.join(real_time_models) if real_time_models else 'Нет'}\n")
        
        # Language Accuracy сравнение
        lang_results = [(name, stats.get('language_accuracy', 0)) for name, stats in self.summary_stats.items()]
        lang_results.sort(key=lambda x: x[1], reverse=True)
        
        if any(acc > 0 for _, acc in lang_results):
            best_lang = lang_results[0]
            worst_lang = lang_results[-1]
            
            analysis_text.append("### Language Identification Accuracy\n")
            analysis_text.append(f"**Лучшая модель**: {best_lang[0]} ({best_lang[1]*100:.1f}%)")
            analysis_text.append(f"**Худшая модель**: {worst_lang[0]} ({worst_lang[1]*100:.1f}%)")
            analysis_text.append(f"**Разница**: {(best_lang[1] - worst_lang[1])*100:.1f} п.п.\n")
        
        # 4. Рекомендации
        analysis_text.append("## 4. Рекомендации\n")
        
        if best_wer[0] == fastest_model[0]:
            analysis_text.append(f"**{best_wer[0]}** показывает лучшие результаты как по точности, так и по скорости.")
        else:
            analysis_text.append("**Компромисс точность/скорость**:")
            analysis_text.append(f"- Для максимальной точности: **{best_wer[0]}** (WER: {best_wer[1]:.2f}%)")
            analysis_text.append(f"- Для максимальной скорости: **{fastest_model[0]}** (RTF: {fastest_model[1]:.3f})")
        
        # Статистические наблюдения
        analysis_text.append(f"\n**Статистические наблюдения**:")
        wer_values = [stats['wer']['mean'] for stats in self.summary_stats.values()]
        cer_values = [stats['cer']['mean'] for stats in self.summary_stats.values()]
        correlation = np.corrcoef(wer_values, cer_values)[0, 1]
        analysis_text.append(f"- Корреляция WER и CER: {correlation:.3f}")
        
        # Общая оценка
        if len(lang_results) > 0 and lang_results[0][1] > 0:
            best_overall = best_wer[0]
            if best_wer[0] == best_cer[0] == fastest_model[0] == lang_results[0][0]:
                analysis_text.append(f"- **{best_overall}** лидирует по всем метрикам")
        
        # Сохранение анализа
        analysis_content = '\n'.join(analysis_text)
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(analysis_content)
            
        print(f"Детальный анализ сохранен в файл: {output_path}")
        print("\nКРАТКИЕ ВЫВОДЫ:")
        print(f"Лучшая точность: {best_wer[0]} (WER: {best_wer[1]:.2f}%)")
        print(f"Лучшая скорость: {fastest_model[0]} (RTF: {fastest_model[1]:.3f})")
        print(f"Корреляция WER-CER: {correlation:.3f}")
        
    def run_full_analysis(self) -> None:
        """Запуск полного анализа"""
        print("АНАЛИЗ РЕЗУЛЬТАТОВ ТЕСТИРОВАНИЯ МОДЕЛЕЙ WHISPER")
        print("="*50)
        
        # Шаг 1: Загрузка данных
        self.load_results()
        
        if not self.results_data:
            print("Нет данных для анализа!")
            return
            
        # Шаг 2: Расчет статистик с использованием ALTEvaluator
        self.calculate_statistics()
        
        # Шаг 3: Расчет индивидуальных метрик для статистик
        self.calculate_individual_metrics()
        
        # Шаг 4: Создание сводной таблицы
        summary_df = self.create_summary_table()
        
        # Шаг 5: Создание графиков
        self.create_visualizations()
        
        # Шаг 6: Детальный анализ
        self.create_detailed_analysis()
        
        print("\n" + "="*50)
        print("АНАЛИЗ ЗАВЕРШЕН")
        print("Созданные файлы:")
        print("  whisper_models_comparison.csv - сводная таблица")
        print("  whisper_models_comparison_bars.png / _analysis.png - графики")
        print("  whisper_models_comparison.pdf - графики (PDF)")
        print("  whisper_analysis_report.md - детальный анализ")
        print("="*50)


def main():
    """Основная функция"""
    analyzer = WhisperResultsAnalyzer()
    analyzer.run_full_analysis()


if __name__ == "__main__":
    main() 