from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

import config
from core.logging_utils import get_logger

_logger = get_logger(__name__)


def _validate(df: pd.DataFrame) -> bool:
    needed = {"sma_20", "sma_50", "macd_line", "macd_signal", "rsi_14", "bb_mid_20", "atr_14"}
    return not df.empty and needed.issubset(df.columns)


def generate_signal(market_state: Dict) -> Dict:
    symbol = market_state.get("symbol", "UNKNOWN")
    df: pd.DataFrame = market_state.get("df", pd.DataFrame())
    regime = market_state.get("regime", "range")

    if not _validate(df) or len(df) < 60:
        _logger.warning("Brain A insufficient data for %s", symbol)
        return {"name": "Brain_A_Hybrid_Scalper", "symbol": symbol, "direction": "flat", "confidence": 0.0, "risk_score": 1.0}

    row = df.iloc[-1]
    direction = "flat"
    filters = 0

    if regime in ["trend_up", "high_vol"] and row["sma_20"] > row["sma_50"] and row["macd_line"] > row["macd_signal"]:
        direction = "buy"
        filters += 2
    if regime in ["trend_down", "high_vol"] and row["sma_20"] < row["sma_50"] and row["macd_line"] < row["macd_signal"]:
        direction = "sell"
        filters += 2

    bb_mid = row.get("bb_mid_20", row["close"])
    distance = abs(row["close"] - bb_mid) / max(bb_mid, 1e-6)
    if distance > 0:
        filters += min(distance * 10, 1.5)

    rsi = row["rsi_14"]
    if direction == "buy" and rsi > 80:
        direction = "flat"
    if direction == "sell" and rsi < 20:
        direction = "flat"

    confidence = min(100.0, 40.0 + filters * 15.0)
    atr = row.get("atr_14", 0)
    risk_score = min(1.0, (atr / max(row["close"], 1e-6)) * 200)

    return {
        "name": "Brain_A_Hybrid_Scalper",
        "symbol": symbol,
        "direction": direction,
        "confidence": round(confidence, 2) if direction != "flat" else 0.0,
        "risk_score": float(risk_score),
        "meta": {"regime": regime, "filters": filters, "distance_from_bb_mid": distance},
    }
