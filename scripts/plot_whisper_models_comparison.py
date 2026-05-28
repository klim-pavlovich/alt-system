#!/usr/bin/env python3
"""
Сравнение только моделей Whisper по JSON-результатам экспериментов.

Источник данных по умолчанию:
  legacy/results/results_of_experiments/Whisper_*.json

Выход:
  reports/tables/whisper_only_models_comparison.csv
  reports/tables/whisper_only_models_comparison_report.md
  reports/figures/whisper_only_models_comparison_bars.{png,pdf}
  reports/figures/whisper_only_models_comparison_analysis.{png,pdf}

Пример:
  python scripts/plot_whisper_models_comparison.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "legacy" / "scripts"))

from whisper_results_analysis import WhisperResultsAnalyzer  # noqa: E402


def parse_args() -> argparse.Namespace:
    default_results = PROJECT_ROOT / "legacy" / "results" / "results_of_experiments"
    default_figures = PROJECT_ROOT / "reports" / "figures"
    default_tables = PROJECT_ROOT / "reports" / "tables"

    parser = argparse.ArgumentParser(
        description="Построить графики сравнения моделей Whisper из JSON-результатов",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=default_results,
        help="Папка с Whisper_*_results_*.json",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=default_figures,
        help="Куда сохранить PNG/PDF графиков",
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=default_tables,
        help="Куда сохранить CSV и markdown-отчёт",
    )
    parser.add_argument(
        "--output-prefix",
        default="whisper_only_models_comparison",
        help="Префикс имён выходных файлов",
    )
    parser.add_argument(
        "--title-bars",
        default="Сравнение моделей Whisper: WER, CER, RTF",
        help="Заголовок столбчатых графиков",
    )
    parser.add_argument(
        "--title-analysis",
        default="Сравнение моделей Whisper: сводный анализ",
        help="Заголовок дополнительных графиков",
    )
    return parser.parse_args()


def load_whisper_json_results(analyzer: WhisperResultsAnalyzer, results_dir: Path) -> int:
    """Загружает только файлы Whisper_*_results_*.json."""
    if not results_dir.is_dir():
        raise FileNotFoundError(f"Папка с результатами не найдена: {results_dir}")

    json_files = sorted(results_dir.glob("Whisper_*.json"))
    if not json_files:
        raise FileNotFoundError(
            f"В {results_dir} нет файлов Whisper_*.json",
        )

    analyzer.results_data = {}
    for json_file in json_files:
        model_name = analyzer._extract_model_name(json_file.name)
        with json_file.open(encoding="utf-8") as f:
            analyzer.results_data[model_name] = json.load(f)
        print(f"  - {json_file.name} -> {model_name}")

    return len(analyzer.results_data)


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir.resolve()
    figures_dir = args.figures_dir.resolve()
    tables_dir = args.tables_dir.resolve()
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    prefix_figures = figures_dir / args.output_prefix
    prefix_tables = tables_dir / args.output_prefix
    report_path = tables_dir / f"{args.output_prefix}_report.md"

    print("Сравнение моделей Whisper (только ASR, без Demucs)")
    print("=" * 50)
    print(f"JSON: {results_dir}")

    analyzer = WhisperResultsAnalyzer()
    count = load_whisper_json_results(analyzer, results_dir)
    print(f"\nЗагружено моделей: {count}")

    analyzer.calculate_statistics()
    analyzer.calculate_individual_metrics()
    analyzer.create_summary_table(output_prefix=str(prefix_tables))
    analyzer.create_visualizations(
        title_bars=args.title_bars,
        title_analysis=args.title_analysis,
        output_prefix=str(prefix_figures),
    )
    analyzer.create_detailed_analysis(output_path=report_path)

    print("\n" + "=" * 50)
    print("Готово. Созданы файлы:")
    print(f"  {prefix_tables}.csv")
    print(f"  {report_path}")
    print(f"  {prefix_figures}_bars.png / .pdf")
    print(f"  {prefix_figures}_analysis.png / .pdf")


if __name__ == "__main__":
    main()
