from __future__ import annotations

"""
Trade profile classifier: decides between scalp / intraday / swing based on
multi-timeframe ML signals, trend strength, and regime.
"""

from typing import Dict


def decide_trade_profile(
    multi_tf_signal: Dict,
    trend_sig: Dict,
    regime_sig: Dict,
) -> Dict:
    """
    Returns a trade profile descriptor.

    Args:
        multi_tf_signal: output of ensemble_decision_multi
        trend_sig: output of trend_engine
        regime_sig: output of regime_engine
    """
    direction = multi_tf_signal.get("direction", "flat")
    per_tf = multi_tf_signal.get("per_tf", {})
    trend_strength = float(trend_sig.get("strength", 0.0) or 0.0)
    regime = regime_sig.get("regime", "normal")

    if direction == "flat" or not per_tf:
        return {"profile": "none", "tp_multiplier": 0.0, "sl_multiplier": 0.0, "hold_minutes": 0}

    aligned = sum(1 for tf_info in per_tf.values() if tf_info.get("direction") == direction)
    strong_trend = trend_strength >= 0.6
    high_alignment = aligned >= 3
    medium_alignment = aligned >= 2

    if regime == "wild" and direction:
        # Avoid over-leveraging in wild regimes; prefer smaller size and faster exits
        return {"profile": "scalp", "tp_multiplier": 1.0, "sl_multiplier": 0.8, "hold_minutes": 30}

    if high_alignment and strong_trend and regime == "normal":
        return {"profile": "swing", "tp_multiplier": 3.0, "sl_multiplier": 1.6, "hold_minutes": 360}

    if medium_alignment and trend_strength >= 0.4 and regime in {"normal", "calm"}:
        return {"profile": "intraday", "tp_multiplier": 2.0, "sl_multiplier": 1.2, "hold_minutes": 180}

    # Default: scalp if only lower TFs agree
    return {"profile": "scalp", "tp_multiplier": 1.2, "sl_multiplier": 1.0, "hold_minutes": 45}
