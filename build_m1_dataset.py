from __future__ import annotations

"""
Build a symbol-specific M1 dataset from yearly tick CSVs while keeping memory usage bounded.

Pipeline per year:
1) Stream the tick CSV in chunks.
2) Aggregate ticks -> 1-minute OHLCV + average spread.
3) Compute shared features and triple-barrier label.
4) Append results to data/history/<SYMBOL>/m1_dataset.csv.
"""

import re
import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from ml_models.feature_spec import compute_features
from ml_models.labeling import BarrierConfig, triple_barrier_labels
from risk.risk_manager import pip_size

ROOT = Path(__file__).resolve().parent
DEFAULT_SYMBOL = "EURUSD"
CHUNK_SIZE = 2_000_000


def _canon(col: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", col.lower())


COL_ALIASES = {
    "timestamp": {"timestamp", "time", "datetime", "timeeet", "timeutc"},
    "bid": {"bid", "bidprice"},
    "ask": {"ask", "askprice"},
    "volume": {"volume", "tickvolume", "vol", "ticks"},
}


def detect_columns(path: Path) -> Dict[str, Optional[str]]:
    """Infer timestamp/bid/ask(/volume) column names from a tick CSV header."""
    header = pd.read_csv(path, nrows=0)
    cols = list(header.columns)

    mapping: Dict[str, Optional[str]] = {k: None for k in COL_ALIASES}
    for col in cols:
        canon = _canon(col)
        for key, aliases in COL_ALIASES.items():
            if canon in aliases and mapping[key] is None:
                mapping[key] = col

    if not mapping["timestamp"] or not mapping["bid"] or not mapping["ask"]:
        raise ValueError(f"Required columns not found in {path.name}. Found columns: {cols}")
    return mapping


class M1Resampler:
    """Accumulate tick chunks and output M1 OHLC rows without losing minute boundaries."""

    def __init__(self) -> None:
        self._carry_ticks: pd.DataFrame = pd.DataFrame()

    def _resample(self, ticks: pd.DataFrame) -> pd.DataFrame:
        if ticks.empty:
            return pd.DataFrame()

        ticks = ticks.set_index("timestamp")
        grouped = ticks.resample("1min")

        ohlc = grouped["mid"].agg(["first", "max", "min", "last"])
        ohlc.columns = ["open", "high", "low", "close"]
        volume = grouped["volume"].sum().rename("volume")
        spread_mean = grouped["spread"].mean().rename("spread_mean")

        m1 = pd.concat([ohlc, volume, spread_mean], axis=1)
        m1.dropna(subset=["open", "close"], inplace=True)
        m1.index.name = "timestamp"

        float_cols = [c for c in m1.columns if m1[c].dtype.kind == "f"]
        m1[float_cols] = m1[float_cols].astype("float32")
        return m1

    def add_chunk(self, ticks: pd.DataFrame) -> pd.DataFrame:
        """Merge a new tick chunk, keeping the last minute unprocessed for continuity."""
        if ticks.empty:
            return pd.DataFrame()

        df = ticks if self._carry_ticks.empty else pd.concat([self._carry_ticks, ticks], ignore_index=True)
        df.sort_values("timestamp", inplace=True)
        df["minute"] = df["timestamp"].dt.floor("T")

        last_minute = df["minute"].max()
        carry_mask = df["minute"] == last_minute
        self._carry_ticks = df.loc[carry_mask, ["timestamp", "mid", "spread", "volume"]].copy()
        to_process = df.loc[~carry_mask, ["timestamp", "mid", "spread", "volume"]]

        return self._resample(to_process)

    def flush(self) -> pd.DataFrame:
        """Process any remaining ticks (final minute) after all chunks are read."""
        result = self._resample(self._carry_ticks)
        self._carry_ticks = pd.DataFrame()
        return result


def iter_tick_chunks(path: Path, mapping: Dict[str, Optional[str]]) -> Iterable[pd.DataFrame]:
    """Yield normalized tick chunks with timestamp/mid/spread/volume columns."""
    usecols = [mapping["timestamp"], mapping["bid"], mapping["ask"]]
    if mapping.get("volume"):
        usecols.append(mapping["volume"])

    dtype_map = {
        mapping["bid"]: "float32",
        mapping["ask"]: "float32",
    }
    if mapping.get("volume"):
        dtype_map[mapping["volume"]] = "float32"

    reader = pd.read_csv(
        path,
        usecols=usecols,
        dtype=dtype_map,
        parse_dates=[mapping["timestamp"]],
        chunksize=CHUNK_SIZE,
        low_memory=False,
        engine="c",
    )

    rename_map = {
        mapping["timestamp"]: "timestamp",
        mapping["bid"]: "bid",
        mapping["ask"]: "ask",
    }
    if mapping.get("volume"):
        rename_map[mapping["volume"]] = "volume"

    for chunk in reader:
        chunk.rename(columns=rename_map, inplace=True)
        chunk.sort_values("timestamp", inplace=True)

        if "volume" not in chunk.columns:
            chunk["volume"] = 1.0
        chunk["volume"] = chunk["volume"].astype("float32")

        chunk["mid"] = ((chunk["bid"] + chunk["ask"]) * 0.5).astype("float32")
        chunk["spread"] = (chunk["ask"] - chunk["bid"]).astype("float32")

        yield chunk[["timestamp", "mid", "spread", "volume"]]


def add_features_and_labels(m1: pd.DataFrame, symbol: str, barrier: BarrierConfig) -> pd.DataFrame:
    """Compute shared features + triple barrier labels for M1."""
    pip = pip_size(symbol)
    m1_sorted = m1.sort_index()
    features = compute_features(m1_sorted, symbol=symbol, tf_label="M1")
    labels = triple_barrier_labels(m1_sorted.loc[features.index], barrier, pip_size=pip)
    base_cols = ["open", "high", "low", "close", "volume"]
    extras = [c for c in ("spread", "spread_mean") if c in m1_sorted.columns]
    base = m1_sorted.loc[features.index, base_cols + extras]
    labeled = pd.concat([base, features, labels], axis=1)
    labeled = labeled.dropna(subset=["label"])
    labeled.reset_index(inplace=True)
    labeled.rename(columns={"timestamp": "time"}, inplace=True)
    labeled["label"] = labeled["label"].astype("int8")
    return labeled


def find_year_files(symbol: str, ticks_dir: Path) -> List[Path]:
    pattern = re.compile(rf"{symbol.upper()}_(\d{{4}})\.csv$")
    files = []
    for path in ticks_dir.glob(f"{symbol.upper()}_*.csv"):
        m = pattern.search(path.name)
        if m:
            year = int(m.group(1))
            files.append((year, path))
    files.sort(key=lambda x: x[0])
    return [p for _, p in files]


def process_file(path: Path, write_header: bool, symbol: str, output_csv: Path, barrier: BarrierConfig) -> int:
    print(f"Processing {path.name} ...")
    mapping = detect_columns(path)
    resampler = M1Resampler()
    m1_parts: List[pd.DataFrame] = []

    for idx, tick_chunk in enumerate(iter_tick_chunks(path, mapping), start=1):
        m1_chunk = resampler.add_chunk(tick_chunk)
        if not m1_chunk.empty:
            m1_parts.append(m1_chunk)
        print(f"  Chunk {idx}: +{len(m1_chunk):,} M1 rows")

    tail = resampler.flush()
    if not tail.empty:
        m1_parts.append(tail)
        print(f"  Final minute: +{len(tail):,} M1 rows")

    if not m1_parts:
        print(f"  No data produced from {path.name}")
        return 0

    m1_df = pd.concat(m1_parts).sort_index()
    features = add_features_and_labels(m1_df, symbol=symbol, barrier=barrier)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(
        output_csv,
        mode="w" if write_header else "a",
        header=write_header,
        index=False,
        date_format="%Y-%m-%d %H:%M:%S",
    )
    print(f"Wrote {len(features):,} rows from {path.name}")
    return len(features)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build symbol-specific M1 dataset with triple-barrier labels.")
    parser.add_argument("--symbol", type=str, default=DEFAULT_SYMBOL, help="FX symbol, e.g., EURUSD")
    parser.add_argument("--tp-pips", type=float, default=2.0, help="Upper barrier in pips")
    parser.add_argument("--sl-pips", type=float, default=1.5, help="Lower barrier in pips")
    parser.add_argument("--max-hold", type=int, default=30, help="Max holding period in bars")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output CSV path (default: data/history/<SYMBOL>/m1_dataset.csv)",
    )
    args = parser.parse_args()

    symbol = args.symbol.upper()
    ticks_dir = ROOT / "data" / "history" / symbol / "ticks"
    output_csv = Path(args.output) if args.output else ROOT / "data" / "history" / symbol / "m1_dataset.csv"
    barrier = BarrierConfig(tp_pips=args.tp_pips, sl_pips=args.sl_pips, max_hold_bars=args.max_hold)

    files = find_year_files(symbol, ticks_dir)
    if not files:
        raise FileNotFoundError(f"No yearly tick files found in {ticks_dir}")

    total_rows = 0
    for i, path in enumerate(files):
        rows = process_file(path, write_header=(i == 0), symbol=symbol, output_csv=output_csv, barrier=barrier)
        total_rows += rows

    print(f"DONE: {symbol} M1 dataset built with {total_rows:,} rows -> {output_csv}")


if __name__ == "__main__":
    main()
