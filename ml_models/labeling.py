from __future__ import annotations

"""
Triple-barrier labeling utilities shared by offline dataset builders and online inference.
Labels each bar based on which barrier (TP/SL) is hit first within a maximum holding window.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class BarrierConfig:
    tp_pips: float
    sl_pips: float
    max_hold_bars: int


def _validate_inputs(df: pd.DataFrame) -> None:
    required = {"high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame missing required columns for triple barrier: {missing}")
    if not isinstance(df.index, (pd.DatetimeIndex, pd.RangeIndex, pd.Index)):
        raise ValueError("DataFrame index must be sortable for triple barrier labeling.")


def triple_barrier_labels(
    df: pd.DataFrame,
    config: BarrierConfig,
    pip_size: float,
    price_col: str = "close",
    high_col: str = "high",
    low_col: str = "low",
) -> pd.Series:
    """
    Apply triple-barrier labeling.
    Returns a pandas Series aligned to df.index with labels:
        1 -> TP hit first
        0 -> SL hit first
        NaN -> no barrier hit within max_hold_bars (drop from training)
    """
    _validate_inputs(df)
    if pip_size <= 0:
        raise ValueError("pip_size must be positive.")

    arr_close = df[price_col].to_numpy()
    arr_high = df[high_col].to_numpy()
    arr_low = df[low_col].to_numpy()

    n = len(df)
    labels = np.full(n, np.nan, dtype="float32")

    tp_mult = config.tp_pips * pip_size
    sl_mult = config.sl_pips * pip_size
    horizon = max(int(config.max_hold_bars), 1)

    # O(n * horizon) scan; horizon is small (<= ~64) so acceptable and clearer than vector tricks.
    for i in range(n - 1):  # last bar cannot be labeled
        start = arr_close[i]
        upper = start + tp_mult
        lower = start - sl_mult
        end_idx = min(i + horizon, n - 1)

        hit: Optional[float] = np.nan
        for j in range(i + 1, end_idx + 1):
            if arr_high[j] >= upper:
                hit = 1.0
                break
            if arr_low[j] <= lower:
                hit = 0.0
                break
        labels[i] = hit

    return pd.Series(labels, index=df.index, name="label")


__all__ = ["BarrierConfig", "triple_barrier_labels"]
