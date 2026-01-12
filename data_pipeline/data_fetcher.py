from __future__ import annotations

import pandas as pd

from core.logging_utils import get_logger
from data_pipeline.mt5_connection import mt5

_logger = get_logger(__name__)


def fetch_live_ohlc(symbol: str, timeframe: int, bars: int = 300) -> pd.DataFrame:
    if mt5 is None:
        _logger.error("MetaTrader5 package not available, cannot fetch live OHLC.")
        return pd.DataFrame()
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, bars)
    if rates is None or len(rates) == 0:
        _logger.error("Failed to fetch live OHLC for %s: %s", symbol, mt5.last_error())
        return pd.DataFrame()
    df = pd.DataFrame(rates)
    df.rename(columns={"tick_volume": "tick_volume"}, inplace=True)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df[["time", "open", "high", "low", "close", "tick_volume"]]


def load_history_csv(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        _logger.error("History file not found at %s", path)
        return pd.DataFrame()
    except Exception as exc:  # pragma: no cover - defensive
        _logger.error("Failed to read history CSV %s: %s", path, exc)
        return pd.DataFrame()
    time_col = "time" if "time" in df.columns else df.columns[0]
    df["time"] = pd.to_datetime(df[time_col], utc=True)
    volume_col = "tick_volume" if "tick_volume" in df.columns else "volume"
    if volume_col not in df.columns:
        df[volume_col] = 0
    df = df[["time", "open", "high", "low", "close", volume_col]].copy()
    df.rename(columns={volume_col: "tick_volume"}, inplace=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df
