from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

import config
from core.logging_utils import get_logger

_logger = get_logger(__name__)


def generate_signal(market_state: Dict) -> Dict:
    symbol = market_state.get("symbol", "UNKNOWN")
    df: pd.DataFrame = market_state.get("df", pd.DataFrame())
    spread = market_state.get("spread_points", 0.0)
    scalper_cfg = config.get_scalper_params()
    max_spread = scalper_cfg.get("MAX_SPREAD_PIPS", 0.4)

    if df is None or len(df) < 20:
        _logger.warning("Brain D insufficient data for %s", symbol)
        return {"name": "Brain_D_Micro_Scalper", "symbol": symbol, "direction": "flat", "confidence": 0.0, "risk_score": 1.0}

    if spread > max_spread:
        return {
            "name": "Brain_D_Micro_Scalper",
            "symbol": symbol,
            "direction": "flat",
            "confidence": 90.0,
            "risk_score": 0.9,
            "meta": {"reason": "spread_too_wide", "spread": spread},
        }

    closes = df["close"].tail(6).values
    atr = df["atr_14"].iloc[-1] if "atr_14" in df.columns else 0.0
    highs = df["high"].tail(10)
    lows = df["low"].tail(10)

    direction = "flat"
    confidence = 0.0
    reasons = []

    higher_seq = np.all(np.diff(closes[-4:]) > 0)
    lower_seq = np.all(np.diff(closes[-4:]) < 0)
    breakout_up = closes[-1] >= highs.max()
    breakout_down = closes[-1] <= lows.min()

    if higher_seq or breakout_up:
        direction = "buy"
        confidence += 40 if higher_seq else 0
        confidence += 30 if breakout_up else 0
        reasons.append("micro_momentum_up" if higher_seq else "breakout_up")
    elif lower_seq or breakout_down:
        direction = "sell"
        confidence += 40 if lower_seq else 0
        confidence += 30 if breakout_down else 0
        reasons.append("micro_momentum_down" if lower_seq else "breakout_down")

    confidence = min(100.0, confidence + min(max(atr, 1e-6) * 1000, 20))
    risk_score = 0.7
    if confidence > 60:
        risk_score = 0.5

    return {
        "name": "Brain_D_Micro_Scalper",
        "symbol": symbol,
        "direction": direction,
        "confidence": confidence if direction != "flat" else 0.0,
        "risk_score": risk_score,
        "meta": {"reasons": reasons, "atr": atr, "spread": spread},
    }
