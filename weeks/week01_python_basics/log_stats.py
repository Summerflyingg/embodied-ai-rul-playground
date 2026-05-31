from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path
from typing import Iterable, List, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute simple statistics from a CSV or text file.")
    parser.add_argument("--input", required=True, help="Path to a .csv or .txt file.")
    parser.add_argument(
        "--column",
        help="Column name for CSV files. If omitted, the first numeric column is used.",
    )
    return parser.parse_args()


def load_numeric_values(path: Path, column: Optional[str]) -> List[float]:
    if not path.exists():
        raise FileNotFoundError(f"Input file does not exist: {path}")

    if path.suffix.lower() == ".csv":
        return load_csv_values(path, column)

    return load_text_values(path)


def load_csv_values(path: Path, column: Optional[str]) -> List[float]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError("The CSV file is empty.")

    selected_column = column or infer_first_numeric_column(rows[0])
    if selected_column is None:
        raise ValueError("Could not infer a numeric column. Please pass --column explicitly.")

    values: List[float] = []
    for row in rows:
        raw_value = row.get(selected_column)
        if raw_value is None or raw_value == "":
            continue
        values.append(float(raw_value))

    if not values:
        raise ValueError(f"No numeric values were found in column '{selected_column}'.")

    return values


def infer_first_numeric_column(example_row: dict) -> Optional[str]:
    for key, value in example_row.items():
        try:
            float(value)
            return key
        except (TypeError, ValueError):
            continue
    return None


def load_text_values(path: Path) -> List[float]:
    values: List[float] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        values.append(float(stripped))

    if not values:
        raise ValueError("The text file did not contain any numeric values.")

    return values


def describe(values: Iterable[float]) -> dict:
    values = list(values)
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "min": min(values),
        "max": max(values),
    }


def main() -> None:
    args = parse_args()
    path = Path(args.input)
    stats = describe(load_numeric_values(path, args.column))
    print(f"File: {path}")
    for key, value in stats.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")


if __name__ == "__main__":
    main()

