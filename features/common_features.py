# features/common_features.py

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "ret_1",
    "ret_5",
    "vol_10",
    "vol_20",
    "rsi_14",
    "ema20",
    "ema50",
    "ema_gap",
    "atr_14",
]


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - df["close"].shift()).abs(),
            (df["low"] - df["close"].shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period).mean()


def add_common_features(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"]

    df["ret_1"] = close.pct_change(1)
    df["ret_5"] = close.pct_change(5)

    df["vol_10"] = df["ret_1"].rolling(10).std()
    df["vol_20"] = df["ret_1"].rolling(20).std()

    df["ema20"] = _ema(close, 20)
    df["ema50"] = _ema(close, 50)
    df["ema_gap"] = df["ema20"] - df["ema50"]

    df["rsi_14"] = _rsi(close, 14)
    df["atr_14"] = _atr(df, 14)

    df = df.dropna()
    return df
