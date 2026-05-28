#!/usr/bin/env python3
"""
Построение графиков и отчета "старым пайплайном" (whisper_results_analysis.py)
по агрегированным метрикам из JSON-входа.

Локальная пересборка: legacy/scripts/_internal/plot_asr_alt_comparison.py
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from whisper_results_analysis import WhisperResultsAnalyzer


@dataclass
class RowMetrics:
    name: str
    wer_mean: float
    wer_std: float
    wer_median: float
    cer_mean: float
    cer_std: float
    cer_median: float
    rtf_mean: float
    rtf_std: float
    language_accuracy: float


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def build_summary_row(row: RowMetrics, tracks_count: int, total_audio_duration_sec: float) -> Dict:
    """
    Преобразует строку из таблицы в формат summary_stats старого анализатора.
    Дополнительные производные поля (min/max, total_processing_time)
    вычисляются автоматически из входных агрегатов для совместимости старого формата.
    """
    wer_min = clamp(row.wer_mean - 2 * row.wer_std, 0.0, 100.0)
    wer_max = clamp(row.wer_mean + 2 * row.wer_std, 0.0, 100.0)
    cer_min = clamp(row.cer_mean - 2 * row.cer_std, 0.0, 100.0)
    cer_max = clamp(row.cer_mean + 2 * row.cer_std, 0.0, 100.0)
    rtf_min = max(row.rtf_mean - 2 * row.rtf_std, 0.0)
    rtf_max = row.rtf_mean + 2 * row.rtf_std
    total_processing_time_sec = row.rtf_mean * total_audio_duration_sec

    return {
        "tracks_count": tracks_count,
        "wer": {
            "mean": row.wer_mean,
            "std": row.wer_std,
            "min": wer_min,
            "max": wer_max,
            "median": row.wer_median,
        },
        "cer": {
            "mean": row.cer_mean,
            "std": row.cer_std,
            "min": cer_min,
            "max": cer_max,
            "median": row.cer_median,
        },
        "rtf": {
            "mean": row.rtf_mean,
            "std": row.rtf_std,
            "min": rtf_min,
            "max": rtf_max,
            "median": row.rtf_mean,
        },
        "total_processing_time": total_processing_time_sec,
        "total_audio_duration": total_audio_duration_sec,
        "language_accuracy": row.language_accuracy,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Build legacy plots from aggregated metrics JSON")
    p.add_argument(
        "--input-json",
        type=str,
        default="../../legacy/reports_inputs/table_metrics_input.json",
        help="JSON с агрегированными метриками",
    )
    args = p.parse_args()

    input_path = Path(args.input_json).resolve()
    payload = json.loads(input_path.read_text(encoding="utf-8"))

    rows = [RowMetrics(**row) for row in payload["rows"]]
    tracks_count = int(payload.get("tracks_count", 60))
    avg_track_duration_sec = float(payload.get("avg_track_duration_sec", 180.0))
    total_audio_duration_sec = tracks_count * avg_track_duration_sec

    analyzer = WhisperResultsAnalyzer()
    analyzer.summary_stats = {
        row.name: build_summary_row(row, tracks_count=tracks_count, total_audio_duration_sec=total_audio_duration_sec)
        for row in rows
    }

    title = payload.get("title")
    title_bars = payload.get("title_bars", title)
    title_analysis = payload.get("title_analysis", title)

    analyzer.create_summary_table()
    analyzer.create_visualizations(title_bars=title_bars, title_analysis=title_analysis)

    print(f"Готово. Вход: {input_path}")
    print("Созданы файлы:")
    print("- whisper_models_comparison.csv")
    print("- whisper_models_comparison_bars.png / .pdf")
    print("- whisper_models_comparison_analysis.png / .pdf")


if __name__ == "__main__":
    main()
