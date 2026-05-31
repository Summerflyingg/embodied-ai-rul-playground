from __future__ import annotations

import statistics
from typing import Dict, Iterable, List, Optional


def summarize_rows(rows: List[dict], selected_columns: Optional[Iterable[str]] = None) -> Dict[str, dict]:
    if not rows:
        raise ValueError("No rows were loaded from the CSV file.")

    numeric_columns = list(selected_columns) if selected_columns else infer_numeric_columns(rows[0])
    if not numeric_columns:
        raise ValueError("No numeric columns were found.")

    summary: Dict[str, dict] = {}
    for column in numeric_columns:
        values = []
        for row in rows:
            raw_value = row.get(column)
            if raw_value in (None, ""):
                continue
            values.append(float(raw_value))

        if not values:
            continue

        summary[column] = {
            "count": len(values),
            "mean": statistics.fmean(values),
            "min": min(values),
            "max": max(values),
            "stdev": statistics.pstdev(values),
        }

    if not summary:
        raise ValueError("Selected columns did not contain numeric data.")

    return summary


def infer_numeric_columns(example_row: dict) -> List[str]:
    columns: List[str] = []
    for key, value in example_row.items():
        try:
            float(value)
            columns.append(key)
        except (TypeError, ValueError):
            continue
    return columns

