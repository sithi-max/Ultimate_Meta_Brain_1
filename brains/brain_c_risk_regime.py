from __future__ import annotations

from typing import Dict

import pandas as pd

import config
from core.logging_utils import get_logger

_logger = get_logger(__name__)


def generate_signal(market_state: Dict) -> Dict:
    symbol = market_state.get("symbol", "UNKNOWN")
    df: pd.DataFrame = market_state.get("df", pd.DataFrame())
    regime = market_state.get("regime", "range")

    risk_cfg = config.get_risk_params()
    scalper_cfg = config.get_scalper_params()
    max_spread = scalper_cfg.get("MAX_SPREAD_PIPS", 1.0)

    daily_pl_pct = market_state.get("daily_pl_pct", 0.0)
    total_open_risk_pct = market_state.get("total_open_risk_pct", 0.0)
    consecutive_losses = market_state.get("consecutive_losses", 0)
    spread = market_state.get("spread_points", 0.0)

    reasons = []
    direction = "flat"
    confidence = 20.0
    risk_score = 0.2

    if daily_pl_pct <= -risk_cfg.get("MAX_DAILY_LOSS_PCT", 0.05):
        reasons.append("daily_loss_limit")
        return {
            "name": "Brain_C_Risk_Regime",
            "symbol": symbol,
            "direction": "flat",
            "confidence": 100.0,
            "risk_score": 1.0,
            "meta": {"reasons": reasons, "regime": regime},
        }

    if consecutive_losses >= risk_cfg.get("MAX_CONSECUTIVE_LOSSES", 5):
        reasons.append("consecutive_losses_limit")
        confidence = 90.0
        risk_score = 1.0

    if spread > max_spread:
        reasons.append("spread_too_wide")
        confidence = max(confidence, 80.0)
        risk_score = 0.9

    if regime == "high_vol":
        reasons.append("high_vol_regime")
        confidence = max(confidence, 70.0)
        risk_score = max(risk_score, 0.8)

    if total_open_risk_pct > risk_cfg.get("MAX_TOTAL_OPEN_RISK_PCT", 0.03):
        reasons.append("open_risk_high")
        confidence = max(confidence, 85.0)
        risk_score = 1.0

    return {
        "name": "Brain_C_Risk_Regime",
        "symbol": symbol,
        "direction": direction,
        "confidence": confidence,
        "risk_score": risk_score,
        "meta": {"reasons": reasons, "regime": regime},
    }
