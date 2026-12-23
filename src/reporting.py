"""Aggregate result files and comparisons with the values reported by Li (2026)."""

import json
import math
from pathlib import Path

import pandas as pd

from src import config

REPRODUCED = "reproduced"
PARTIAL = "partially reproduced"
NOT_REPRODUCED = "not reproduced"


def verdict(measured: float, paper: float, rounding: float = 0.0) -> str:
    """Classify a measured value against a reported one.

    Within 10% of the paper's value with the same sign (or within its rounding):
    reproduced. Opposite sign or more than 50% away: not reproduced. Else partial.
    """
    if not math.isfinite(measured):
        return NOT_REPRODUCED
    difference = abs(measured - paper)
    if difference <= rounding:
        return REPRODUCED
    if measured * paper <= 0.0 or difference > config.VERDICT_MATERIAL * abs(paper):
        return NOT_REPRODUCED
    if difference <= config.VERDICT_TOLERANCE * abs(paper):
        return REPRODUCED
    return PARTIAL


def comparison_row(
    metric: str, setting: str, paper: float, measured: float, rounding: float = 0.0
) -> dict:
    """One row of a paper-versus-replication table."""
    return {
        "metric": metric,
        "setting": setting,
        "paper": paper,
        "replication": measured,
        "verdict": verdict(measured, paper, rounding),
    }


def count_row(metric: str, setting: str, paper: int, measured: int) -> dict:
    """Comparison of an exact count: any difference is a failure to reproduce it."""
    return {
        "metric": metric,
        "setting": setting,
        "paper": paper,
        "replication": measured,
        "verdict": REPRODUCED if measured == paper else NOT_REPRODUCED,
    }


def save_table(rows: list[dict], name: str, directory: Path = config.RESULTS_DIR) -> Path:
    """Write an aggregate table as CSV."""
    if not rows:
        raise ValueError(f"No rows to write for {name}.")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.csv"
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.10g")
    return path


def save_metrics(metrics: dict, name: str, directory: Path = config.RESULTS_DIR) -> Path:
    """Write machine-readable scalar metrics as JSON; non-finite numbers are rejected."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json"
    path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    return path


def print_table(rows: list[dict], title: str) -> None:
    """Print an aggregate table to the console."""
    print(f"\n{title}\n{pd.DataFrame(rows).to_string(index=False)}")
