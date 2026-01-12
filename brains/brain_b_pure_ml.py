from __future__ import annotations

from typing import Dict

import pandas as pd

from core.logging_utils import get_logger
from ml_models import model_registry

_logger = get_logger(__name__)


def generate_signal(market_state: Dict) -> Dict:
    symbol = market_state.get("symbol", "UNKNOWN")
    df: pd.DataFrame = market_state.get("df", pd.DataFrame())
    regime = market_state.get("regime", "range")

    if df is None or df.empty:
        _logger.warning("Brain B empty dataframe for %s", symbol)
        return {"name": "Brain_B_Pure_ML", "symbol": symbol, "direction": "flat", "confidence": 0.0, "risk_score": 1.0}

    row = df.iloc[-1]
    try:
        p_up = model_registry.predict_p_up(row, regime)
    except Exception as exc:  # pragma: no cover - defensive
        _logger.error("Brain B prediction failed: %s", exc)
        p_up = 0.5

    direction = "flat"
    if p_up > 0.6:
        direction = "buy"
    elif p_up < 0.4:
        direction = "sell"

    confidence = abs(p_up - 0.5) * 200
    risk_score = max(0.0, 1.0 - confidence / 100.0)

    return {
        "name": "Brain_B_Pure_ML",
        "symbol": symbol,
        "direction": direction,
        "confidence": float(confidence) if direction != "flat" else 0.0,
        "risk_score": float(min(1.0, risk_score + 0.1)),
        "meta": {"p_up": p_up, "regime": regime},
    }
