from __future__ import annotations

"""
Chunked enhancement of EURUSD M1 dataset.
Reads the original CSV in streaming chunks, engineers additional features,
builds a thresholded label, and writes an enhanced dataset without ever
loading the full file into memory.
"""

import argparse
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd

# Paths and settings
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SYMBOL = "EURUSD"
CHUNK_SIZE = 200_000
HORIZON = 3  # bars ahead for label
THRESHOLD = 0.0003  # roughly 3 pips on EURUSD


def detect_time_column(columns: Iterable[str]) -> Optional[str]:
    """Detect a datetime-like column."""
    candidates = ("timestamp", "time", "datetime", "date", "dt")
    for col in columns:
        low = col.lower()
        if any(low == c or c in low for c in candidates):
            return col
    return None


def process_chunk(chunk: pd.DataFrame, time_col: str) -> pd.DataFrame:
    """Clean, feature engineer, and label a single chunk."""
    if time_col not in chunk.columns:
        raise ValueError(f"Timestamp column '{time_col}' missing in chunk.")

    # Parse time and keep only needed base columns
    chunk = chunk.rename(columns={time_col: "time"})
    chunk["time"] = pd.to_datetime(chunk["time"], errors="coerce")
    base_cols = ["time", "open", "high", "low", "close", "volume"]
    missing_base = [c for c in base_cols if c not in chunk.columns]
    if missing_base:
        raise ValueError(f"Missing required columns: {missing_base}")

    chunk = chunk[base_cols].dropna(subset=["time"])
    chunk = chunk.sort_values("time").reset_index(drop=True)

    # Lagged closes and returns
    chunk["close_lag_1"] = chunk["close"].shift(1)
    chunk["close_lag_3"] = chunk["close"].shift(3)
    chunk["close_lag_5"] = chunk["close"].shift(5)
    chunk["ret_1"] = chunk["close"].pct_change(1)
    chunk["ret_3"] = chunk["close"].pct_change(3)
    chunk["ret_5"] = chunk["close"].pct_change(5)

    # Rolling extremes and range
    chunk["rolling_high_10"] = chunk["high"].rolling(10, min_periods=10).max()
    chunk["rolling_low_10"] = chunk["low"].rolling(10, min_periods=10).min()
    chunk["rolling_range_10"] = chunk["rolling_high_10"] - chunk["rolling_low_10"]

    # ATR-like volatility
    prev_close = chunk["close"].shift(1)
    tr = pd.concat(
        [
            chunk["high"] - chunk["low"],
            (chunk["high"] - prev_close).abs(),
            (chunk["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    chunk["atr_14"] = tr.rolling(14, min_periods=14).mean()

    # Time-of-day features
    chunk["hour"] = chunk["time"].dt.hour
    chunk["minute"] = chunk["time"].dt.minute
    chunk["dayofweek"] = chunk["time"].dt.dayofweek
    chunk["hour_sin"] = np.sin(2 * np.pi * chunk["hour"] / 24)
    chunk["hour_cos"] = np.cos(2 * np.pi * chunk["hour"] / 24)
    chunk["is_london"] = chunk["hour"].between(7, 16).astype(int)
    chunk["is_ny"] = chunk["hour"].between(12, 21).astype(int)

    # Label with thresholded future move
    future_close = chunk["close"].shift(-HORIZON)
    future_return = (future_close / chunk["close"]) - 1.0
    chunk["y"] = np.where(
        future_return > THRESHOLD,
        1,
        np.where(future_return < -THRESHOLD, 0, np.nan),
    )

    feature_cols = [
        "time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_lag_1",
        "close_lag_3",
        "close_lag_5",
        "ret_1",
        "ret_3",
        "ret_5",
        "rolling_high_10",
        "rolling_low_10",
        "rolling_range_10",
        "atr_14",
        "hour",
        "minute",
        "dayofweek",
        "hour_sin",
        "hour_cos",
        "is_london",
        "is_ny",
        "y",
    ]

    chunk = chunk[feature_cols]
    chunk.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Drop rows without label or with missing features
    chunk = chunk.dropna()
    return chunk


def process_file(input_csv: Path, output_csv: Path) -> Tuple[int, int, int]:
    """Stream input CSV, process chunks, and write enhanced dataset."""
    total_rows = 0
    y1_count = 0
    y0_count = 0
    header_written = False

    # Remove existing output file to avoid mixing old data
    if output_csv.exists():
        output_csv.unlink()

    time_col: Optional[str] = None
    reader = pd.read_csv(input_csv, chunksize=CHUNK_SIZE, low_memory=False)
    for idx, chunk in enumerate(reader):
        if time_col is None:
            time_col = detect_time_column(chunk.columns)
            if time_col is None:
                raise ValueError("No datetime column detected in input CSV.")

        processed = process_chunk(chunk, time_col)
        if processed.empty:
            print(f"[Chunk {idx + 1}] No rows after filtering; skipping write.")
            continue

        mode = "a" if header_written else "w"
        processed.to_csv(output_csv, mode=mode, header=not header_written, index=False)
        header_written = True

        chunk_y_counts = processed["y"].value_counts().to_dict()
        y1_count += int(chunk_y_counts.get(1, 0))
        y0_count += int(chunk_y_counts.get(0, 0))
        rows_written = len(processed)
        total_rows += rows_written

        print(
            f"[Chunk {idx + 1}] Wrote {rows_written} rows "
            f"(y==1: {chunk_y_counts.get(1, 0)}, y==0: {chunk_y_counts.get(0, 0)})"
        )

    return total_rows, y1_count, y0_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Enhance M1 dataset with additional features/labels.")
    parser.add_argument("--symbol", type=str, default=DEFAULT_SYMBOL, help="FX symbol, e.g., EURUSD")
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Input CSV path (default: data/history/<SYMBOL>/m1_dataset.csv)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output CSV path (default: data/history/<SYMBOL>/<SYMBOL>_M1_dataset_v2.csv)",
    )
    args = parser.parse_args()

    symbol = args.symbol.upper()
    input_csv = Path(args.input) if args.input else BASE_DIR / "data" / "history" / symbol / "m1_dataset.csv"
    output_csv = (
        Path(args.output)
        if args.output
        else BASE_DIR / "data" / "history" / symbol / f"{symbol}_M1_dataset_v2.csv"
    )

    print(f"Input CSV: {input_csv}")
    print(f"Output CSV: {output_csv}")
    if not input_csv.exists():
        raise FileNotFoundError(f"Input dataset not found at {input_csv}")

    output_csv.parent.mkdir(parents=True, exist_ok=True)

    total_rows, y1_count, y0_count = process_file(input_csv, output_csv)

    print("\n=== Enhancement complete ===")
    print(f"Total rows written: {total_rows}")
    total_labeled = y1_count + y0_count
    if total_labeled > 0:
        pct1 = (y1_count / total_labeled) * 100
        pct0 = (y0_count / total_labeled) * 100
        print(f"Class balance: y==1 {y1_count} ({pct1:.2f}%), y==0 {y0_count} ({pct0:.2f}%)")
    else:
        print("No labeled rows were written.")


if __name__ == "__main__":
    main()
