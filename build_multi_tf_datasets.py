from __future__ import annotations

"""
Build multi-timeframe datasets (M1 -> M5/M15/H1) for any symbol using shared feature spec + triple barrier labels.

Usage:
    python build_multi_tf_datasets.py --symbol EURUSD
"""

import argparse
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

from ml_models.feature_spec import compute_features
from ml_models.labeling import BarrierConfig, triple_barrier_labels
from risk.risk_manager import pip_size

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SYMBOL = "EURUSD"

TF_RULES: Dict[str, str] = {
    "M5": "5T",
    "M15": "15T",
    "H1": "1h",
}

DEFAULT_BARRIERS: Dict[str, BarrierConfig] = {
    "M1": BarrierConfig(tp_pips=2.0, sl_pips=1.5, max_hold_bars=30),
    "M5": BarrierConfig(tp_pips=5.0, sl_pips=3.0, max_hold_bars=24),
    "M15": BarrierConfig(tp_pips=12.0, sl_pips=8.0, max_hold_bars=16),
    "H1": BarrierConfig(tp_pips=30.0, sl_pips=20.0, max_hold_bars=12),
}


def _resample_tf(base_m1: pd.DataFrame, tf_label: str, rule: str) -> pd.DataFrame:
    grouped = base_m1.resample(rule)
    ohlc = grouped[["open", "high", "low", "close"]].agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    )
    vol = grouped["volume"].sum().rename("volume")
    spread = None
    if "spread_mean" in base_m1.columns:
        spread = grouped["spread_mean"].mean().rename("spread_mean")

    resampled = pd.concat([ohlc, vol, spread], axis=1) if spread is not None else pd.concat([ohlc, vol], axis=1)
    resampled.dropna(subset=["open", "close"], inplace=True)
    return resampled


def build_tf_dataset(
    base_m1: pd.DataFrame,
    symbol: str,
    tf_label: str,
    rule: str,
    output_dir: Path,
    barriers: Dict[str, BarrierConfig],
) -> Tuple[pd.DataFrame, Path]:
    resampled = _resample_tf(base_m1, tf_label, rule)
    feats = compute_features(resampled, symbol=symbol, tf_label=tf_label)
    pip = pip_size(symbol)
    label = triple_barrier_labels(resampled.loc[feats.index], barriers.get(tf_label, barriers["M1"]), pip_size=pip)
    dataset = pd.concat([resampled.loc[feats.index, ["open", "high", "low", "close", "volume"]], feats, label], axis=1)
    dataset = dataset.dropna(subset=["label"])
    dataset.reset_index(inplace=True)
    dataset.rename(columns={"timestamp": "time"}, inplace=True)
    output_path = output_dir / f"{symbol.upper()}_{tf_label}_dataset.csv"
    return dataset, output_path


def build_all(symbol: str, m1_path: Path, output_dir: Path, barriers: Dict[str, BarrierConfig]) -> None:
    if not m1_path.exists():
        raise FileNotFoundError(f"M1 dataset not found at {m1_path}")

    print(f"Loading M1 dataset from {m1_path} ...")
    m1 = pd.read_csv(m1_path, parse_dates=["time"])
    if "time" not in m1.columns:
        raise ValueError("Expected 'time' column in M1 dataset.")
    base_cols = ["time", "open", "high", "low", "close", "volume"]
    extra = [c for c in ("spread", "spread_mean") if c in m1.columns]
    m1_base = m1[base_cols + extra].set_index("time").sort_index()

    output_dir.mkdir(parents=True, exist_ok=True)

    for tf_label, rule in TF_RULES.items():
        print(f"\nBuilding {symbol} {tf_label} dataset using rule '{rule}' ...")
        tf_df, out_path = build_tf_dataset(m1_base, symbol, tf_label, rule, output_dir, barriers)
        tf_df.to_csv(out_path, index=False, date_format="%Y-%m-%d %H:%M:%S")
        print(f"Wrote {len(tf_df):,} rows to {out_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build multi-timeframe datasets from M1 base.")
    parser.add_argument("--symbol", type=str, default=DEFAULT_SYMBOL, help="FX symbol, e.g., EURUSD")
    parser.add_argument(
        "--m1-path",
        type=str,
        default=None,
        help="Path to symbol M1 dataset (default: data/history/<SYMBOL>/m1_dataset.csv)",
    )
    args = parser.parse_args()

    symbol = args.symbol.upper()
    m1_path = Path(args.m1_path) if args.m1_path else BASE_DIR / "data" / "history" / symbol / "m1_dataset.csv"
    output_dir = BASE_DIR / "data" / "history" / symbol

    build_all(symbol, m1_path, output_dir, DEFAULT_BARRIERS)


if __name__ == "__main__":
    main()
