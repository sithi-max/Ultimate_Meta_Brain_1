from __future__ import annotations

import pandas as pd

import config
from core.logging_utils import get_logger

_logger = get_logger(__name__)


def _compute_sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window).mean()


def detect_regime(df: pd.DataFrame, window: int = 200) -> str:
    if df is None or df.empty or len(df) < 60:
        _logger.warning("Not enough data for regime detection. Returning range.")
        return "range"

    thresholds = config.get_regime_thresholds()
    slope_up = thresholds.get("slope_up", 0.0)
    slope_down = thresholds.get("slope_down", 0.0)
    vol_low = thresholds.get("vol_low", 0.0005)
    vol_high = thresholds.get("vol_high", 0.002)

    recent = df.tail(min(window, len(df))).copy()
    if "sma_50" not in recent.columns:
        recent["sma_50"] = _compute_sma(recent["close"], 50)
    sma_series = recent["sma_50"].dropna()
    if sma_series.empty:
        return "range"

    slope = (sma_series.iloc[-1] - sma_series.iloc[0]) / max(len(sma_series), 1)
    vol = recent["return_1"].std() if "return_1" in recent.columns else recent["close"].pct_change().std()
    atr_val = recent["atr_14"].iloc[-1] if "atr_14" in recent.columns else None

    if vol is not None:
        if vol < vol_low:
            return "low_vol"
        if vol > vol_high:
            return "high_vol"

    if slope > slope_up:
        return "trend_up"
    if slope < slope_down:
        return "trend_down"

    if atr_val is not None and atr_val < vol_low:
        return "low_vol"
    if atr_val is not None and atr_val > vol_high:
        return "high_vol"

    return "range"
