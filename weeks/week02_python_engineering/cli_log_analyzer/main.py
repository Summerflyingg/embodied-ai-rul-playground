from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

if __package__ in (None, ""):
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from cli_log_analyzer.analyzer import summarize_rows
    from cli_log_analyzer.io_utils import load_csv_rows, load_json, save_json, save_summary_csv
else:
    from .analyzer import summarize_rows
    from .io_utils import load_csv_rows, load_json, save_json, save_summary_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze experiment logs and save column summaries.")
    parser.add_argument("--input", help="CSV file to analyze.")
    parser.add_argument("--columns", nargs="+", help="Specific numeric columns to summarize.")
    parser.add_argument("--config", help="Optional JSON config file.")
    parser.add_argument("--output-dir", default="outputs", help="Where summary files will be written.")
    return parser.parse_args()


def merge_inputs(args: argparse.Namespace) -> tuple[Path, List[str]]:
    config = load_json(Path(args.config)) if args.config else {}
    raw_input_path = args.input or config.get("input")
    if not raw_input_path:
        raise ValueError("Please provide --input or a config file with an input path.")
    input_path = Path(raw_input_path)

    config_columns = config.get("columns", [])
    selected_columns = args.columns or config_columns
    return input_path, list(selected_columns)


def main() -> None:
    args = parse_args()
    input_path, selected_columns = merge_inputs(args)
    rows = load_csv_rows(input_path)
    summary = summarize_rows(rows, selected_columns or None)

    output_dir = Path(args.output_dir)
    save_json(output_dir / "summary.json", summary)
    save_summary_csv(output_dir / "summary.csv", summary)

    print(f"Analyzed {len(rows)} rows from {input_path}")
    for column, stats in summary.items():
        print(f"{column}: mean={stats['mean']:.4f}, min={stats['min']:.4f}, max={stats['max']:.4f}")


if __name__ == "__main__":
    main()
