from __future__ import annotations

import pandas as pd

from core.logging_utils import get_logger

_logger = get_logger(__name__)


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = (delta.where(delta > 0, 0.0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=period).mean()
    rs = gain / (loss.replace(0, pd.NA))
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(window=period).mean()


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    required_cols = {"open", "high", "low", "close"}
    if not required_cols.issubset(df.columns):
        _logger.warning("Insufficient columns for feature engineering. Returning empty frame.")
        return pd.DataFrame()

    data = df.copy().sort_values("time")
    data["return_1"] = data["close"].pct_change(1)
    data["return_5"] = data["close"].pct_change(5)
    data["return_15"] = data["close"].pct_change(15)

    for window in [5, 10, 20, 50]:
        data[f"sma_{window}"] = data["close"].rolling(window=window).mean()

    for span in [5, 10, 20]:
        data[f"ema_{span}"] = _ema(data["close"], span)

    data["rsi_14"] = _rsi(data["close"], 14)

    ema12 = _ema(data["close"], 12)
    ema26 = _ema(data["close"], 26)
    data["macd_line"] = ema12 - ema26
    data["macd_signal"] = _ema(data["macd_line"], 9)
    data["macd_hist"] = data["macd_line"] - data["macd_signal"]

    data["atr_14"] = _atr(data, 14)

    bb_mid = data["close"].rolling(window=20).mean()
    bb_std = data["close"].rolling(window=20).std()
    data["bb_mid_20"] = bb_mid
    data["bb_up_20"] = bb_mid + 2 * bb_std
    data["bb_low_20"] = bb_mid - 2 * bb_std

    vol_col = "tick_volume" if "tick_volume" in data.columns else "volume"
    data["vol_z_20"] = (data[vol_col] - data[vol_col].rolling(window=20).mean()) / (
        data[vol_col].rolling(window=20).std()
    )

    data.dropna(inplace=True)
    data.reset_index(drop=True, inplace=True)
    return data
