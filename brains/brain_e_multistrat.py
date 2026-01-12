from __future__ import annotations

from typing import Dict

import pandas as pd

from core.logging_utils import get_logger

_logger = get_logger(__name__)


def generate_signal(market_state: Dict) -> Dict:
    symbol = market_state.get("symbol", "UNKNOWN")
    df: pd.DataFrame = market_state.get("df", pd.DataFrame())
    regime = market_state.get("regime", "range")

    if df is None or len(df) < 60:
        _logger.warning("Brain E insufficient data for %s", symbol)
        return {"name": "Brain_E_MultiStrat", "symbol": symbol, "direction": "flat", "confidence": 0.0, "risk_score": 1.0}

    row = df.iloc[-1]
    recent = df.tail(30)
    direction = "flat"
    confidence = 0.0
    risk_score = 0.5
    reasons = []

    # Breakout logic
    recent_high = recent["high"].max()
    recent_low = recent["low"].min()
    if regime == "trend_up" and row["close"] > recent_high:
        direction = "buy"
        confidence += 40
        reasons.append("trend_breakout_up")
    elif regime == "trend_down" and row["close"] < recent_low:
        direction = "sell"
        confidence += 40
        reasons.append("trend_breakout_down")

    # Mean reversion in range
    if regime == "range":
        if row.get("rsi_14", 50) > 70:
            direction = "sell"
            confidence += 30
            reasons.append("rsi_overbought")
        elif row.get("rsi_14", 50) < 30:
            direction = "buy"
            confidence += 30
            reasons.append("rsi_oversold")

    # Trend-following reinforcement
    if "sma_50" in row and "sma_20" in row:
        if row["sma_20"] > row["sma_50"]:
            if direction == "buy":
                confidence += 20
                reasons.append("sma_alignment_up")
            elif direction == "flat":
                direction = "buy"
                confidence += 20
                reasons.append("sma_alignment_up")
        elif row["sma_20"] < row["sma_50"]:
            if direction == "sell":
                confidence += 20
                reasons.append("sma_alignment_down")
            elif direction == "flat":
                direction = "sell"
                confidence += 20
                reasons.append("sma_alignment_down")

    confidence = min(100.0, confidence)
    return {
        "name": "Brain_E_MultiStrat",
        "symbol": symbol,
        "direction": direction,
        "confidence": confidence if direction != "flat" else 0.0,
        "risk_score": risk_score,
        "meta": {"reasons": reasons, "regime": regime},
    }
