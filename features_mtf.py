"""
Feature engineering and labeling utilities for multi-timeframe (H1/H6/D1/W1) OHLC datasets.

Usage:
    from features_mtf import (
        SYMBOLS,
        TIMEFRAME_RULES,
        ensure_datetime_index,
        resample_ohlc,
        add_common_features,
        add_horizon_labels,
    )
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

# Default symbol universe for horizon models
SYMBOLS: List[str] = [
    "EURUSD",
    "GBPUSD",
    "USDJPY",
    "USDCHF",
    "AUDUSD",
    "NZDUSD",
    "USDCAD",
    "USDSEK",
]

# Resample rules for pandas
TIMEFRAME_RULES: Dict[str, str] = {
    "h1": "1h",
    "h6": "6h",
    "d1": "1D",
    "w1": "1W",
    "mn1": "MS",  # month start
}


@dataclass
class HorizonConfig:
    """Simple container describing horizon label parameters."""

    lookahead: int
    tp_mult: float = 1.5  # Take-profit multiplier vs ATR(14)
    sl_mult: float = 1.0  # Stop-loss multiplier vs ATR(14)


def ensure_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize the time column into a UTC DatetimeIndex sorted ascending.
    Accepts either a 'time' column or an existing DatetimeIndex.
    """
    if "time" in df.columns:
        idx = pd.to_datetime(df["time"], utc=True)
    elif isinstance(df.index, pd.DatetimeIndex):
        idx = pd.to_datetime(df.index, utc=True)
    else:
        raise ValueError("Input DataFrame must have a 'time' column or a DatetimeIndex.")

    normalized = df.copy()
    normalized.index = idx
    normalized = normalized.sort_index()
    return normalized


def _rename_volume(df: pd.DataFrame) -> pd.DataFrame:
    """Unify volume column naming."""
    renamed = df.copy()
    if "volume" not in renamed.columns and "tick_volume" in renamed.columns:
        renamed = renamed.rename(columns={"tick_volume": "volume"})
    return renamed


def resample_ohlc(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """
    Resample M1 OHLCV data into a higher timeframe using standard OHLC aggregations.
    Volume is summed over the window.
    """
    normalized = ensure_datetime_index(_rename_volume(df))
    required = {"open", "high", "low", "close"}
    if not required.issubset(set(normalized.columns)):
        missing = required.difference(set(normalized.columns))
        raise ValueError(f"Missing OHLC columns for resampling: {missing}")

    grouped = normalized.resample(rule, label="right", closed="right")
    ohlc = grouped[["open", "high", "low", "close"]].agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    )
    vol = grouped["volume"].sum() if "volume" in normalized.columns else None
    resampled = pd.concat([ohlc, vol.rename("volume") if vol is not None else None], axis=1)
    resampled = resampled.dropna(subset=["open", "close"])
    return resampled


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def add_common_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a compact technical feature set used across all horizons.
    Expects columns: open, high, low, close, volume (volume optional but preferred).
    Returns a new DataFrame with NaNs dropped after feature computation.
    """
    work = _rename_volume(df.copy())
    required = {"open", "high", "low", "close"}
    if not required.issubset(set(work.columns)):
        missing = required.difference(set(work.columns))
        raise ValueError(f"Cannot compute features; missing columns: {missing}")

    work["ret_1"] = work["close"].pct_change(1)
    work["ret_3"] = work["close"].pct_change(3)
    work["ret_5"] = work["close"].pct_change(5)
    work["ret_10"] = work["close"].pct_change(10)

    for span in (10, 20, 50, 100):
        work[f"ema_{span}"] = _ema(work["close"], span)

    delta = work["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    work["rsi_14"] = 100 - (100 / (1 + rs))

    ema_fast = _ema(work["close"], 12)
    ema_slow = _ema(work["close"], 26)
    macd_line = ema_fast - ema_slow
    macd_signal = _ema(macd_line, 9)
    work["macd_line"] = macd_line
    work["macd_signal"] = macd_signal
    work["macd_hist"] = macd_line - macd_signal

    work["atr_14"] = _atr(work, 14)

    work["body"] = work["close"] - work["open"]
    work["range"] = work["high"] - work["low"]
    work["upper_wick"] = work["high"] - work[["open", "close"]].max(axis=1)
    work["lower_wick"] = work[["open", "close"]].min(axis=1) - work["low"]
    work["vol_regime"] = work["atr_14"] / work["close"]

    work = work.replace([np.inf, -np.inf], np.nan)
    work = work.dropna()
    return work


def add_horizon_labels(df: pd.DataFrame, horizon: HorizonConfig) -> pd.DataFrame:
    """
    Add long-setup labels using ATR-based TP/SL thresholds and a fixed lookahead window.
    target = 1 when TP reached before SL within the lookahead window, 0 when SL hit first,
    NaN otherwise.
    """
    if "atr_14" not in df.columns:
        df = df.copy()
        df["atr_14"] = _atr(df, 14)
    work = df.copy()
    look = int(horizon.lookahead)
    if look <= 0:
        raise ValueError("lookahead must be positive.")

    work["future_max"] = work["high"].rolling(look, min_periods=look).max().shift(-look)
    work["future_min"] = work["low"].rolling(look, min_periods=look).min().shift(-look)

    tp = horizon.tp_mult * work["atr_14"]
    sl = horizon.sl_mult * work["atr_14"]

    hit_tp = (work["future_max"] - work["close"]) >= tp
    hit_sl = (work["close"] - work["future_min"]) >= sl

    work["target"] = np.where(hit_tp & ~hit_sl, 1, np.where(hit_sl & ~hit_tp, 0, np.nan))
    return work.dropna(subset=["target"])


def build_timeframe_dataset(
    m1_df: pd.DataFrame,
    tf_label: str,
    rule: str,
    horizon: HorizonConfig,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Resample M1 to a timeframe, add features + labels, and return dataset plus feature list.
    """
    resampled = resample_ohlc(m1_df, rule)
    featured = add_common_features(resampled)
    labeled = add_horizon_labels(featured, horizon)

    base_cols: Iterable[str] = ["open", "high", "low", "close", "volume", "future_max", "future_min", "target"]
    feature_cols = [c for c in labeled.columns if c not in base_cols]
    dataset = labeled.reset_index().rename(columns={"index": "time"})
    if "time" not in dataset.columns:
        dataset = dataset.rename(columns={"timestamp": "time"})
    return dataset, feature_cols
