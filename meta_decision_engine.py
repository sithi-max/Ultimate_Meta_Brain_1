from __future__ import annotations

"""
Meta-decision engine that fuses ML signals with rule-based microstructure, trend, and regime engines.
"""

from datetime import datetime
from typing import Any, Dict, Optional

import numpy as np

import config
from risk.risk_manager import pip_size

DEFAULT_CONFIG: Dict[str, Any] = {
    "ML_MIN_CONF": 0.55,
    "MIN_TRADE_SCORE": 0.55,
}


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def decide_trade(
    symbol: str,
    tf: str,
    ml_signal: Dict[str, Any],
    micro_sig: Dict[str, Any],
    trend_sig: Dict[str, Any],
    regime_sig: Dict[str, Any],
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cfg = {**DEFAULT_CONFIG, **(config or {})}

    ml_direction = ml_signal.get("direction", "flat")
    ml_conf = float(ml_signal.get("confidence", 0.0) or 0.0)

    if ml_direction == "flat" or ml_conf < cfg["ML_MIN_CONF"]:
        reason = f"ML weak or flat: dir={ml_direction}, conf={ml_conf:.3f}"
        print(f"[meta_decision] Rejecting trade: {reason}")
        return {
            "symbol": symbol,
            "tf": tf,
            "should_trade": False,
            "direction": ml_direction,
            "final_score": 0.0,
            "trade_type": "none",
            "reasons": {"reason": reason},
        }

    bias = trend_sig.get("bias", "neutral")
    bias_strength = float(trend_sig.get("strength", 0.0) or 0.0)
    trend_alignment = 0
    if bias == "up" and ml_direction == "buy":
        trend_alignment = 1
    elif bias == "down" and ml_direction == "sell":
        trend_alignment = 1
    elif bias in {"up", "down"} and ml_direction in {"buy", "sell"}:
        trend_alignment = -1

    # Microstructure
    micro_quality = float(micro_sig.get("quality", 0.0) or 0.0)
    scalp_allowed = bool(micro_sig.get("scalp_allowed", False))

    # Regime
    regime = regime_sig.get("regime", "normal")
    regime_score = float(regime_sig.get("score", 0.0) or 0.0)

    # Start from ML confidence
    base = ml_conf

    if trend_alignment > 0:
        base *= (1.0 + 0.3 * bias_strength)
    elif trend_alignment < 0:
        base *= (1.0 - 0.5 * bias_strength)

    base *= (0.5 + 0.5 * micro_quality)  # quality 0->0.5, 1->1.0
    base *= regime_score
    final_score = _clamp(base)

    trade_type = "none"
    should_trade = True

    if regime == "dead":
        should_trade = False
        trade_type = "none"
    elif final_score < cfg["MIN_TRADE_SCORE"]:
        should_trade = False
        trade_type = "none"
    else:
        if final_score >= 0.75 and bias_strength >= 0.5:
            trade_type = "intraday"
        elif final_score >= 0.65:
            trade_type = "scalp"
        else:
            trade_type = "scalp"

    if trade_type == "scalp" and not scalp_allowed:
        should_trade = False
        print("[meta_decision] Scalp conditions not allowed by microstructure.")

    if regime == "wild" and trade_type == "scalp":
        # Avoid aggressive scalps in wild regimes
        should_trade = False
        print("[meta_decision] Avoiding scalp in wild regime.")

    decision = {
        "symbol": symbol,
        "tf": tf,
        "should_trade": should_trade,
        "direction": ml_direction,
        "final_score": final_score,
        "trade_type": trade_type if should_trade else "none",
        "reasons": {
            "ml_conf": ml_conf,
            "trend_bias": bias,
            "trend_strength": bias_strength,
            "trend_alignment": trend_alignment,
            "micro_quality": micro_quality,
            "scalp_allowed": scalp_allowed,
            "regime": regime,
            "regime_score": regime_score,
        },
    }

    print(f"[meta_decision] Decision: {decision}")
    return decision


def _session_label(now_utc: datetime) -> str:
    hour = now_utc.hour
    if 7 <= hour < 12:
        return "LONDON"
    if 12 <= hour < 17:
        return "NY_OVERLAP"
    if 17 <= hour < 22:
        return "NY"
    return "ASIA"


def _scalp_params(symbol: str, micro_brain: Dict[str, Any]) -> Dict[str, float]:
    spread_pips = micro_brain.get("details", {}).get("spread_pips")
    spread_buffer = (spread_pips * 1.2) if spread_pips else 0.0
    tp_pips = max(config.SCALP_TP_PIPS_BASE, spread_buffer)
    sl_pips = max(config.SCALP_SL_PIPS_BASE, tp_pips * 0.7)
    return {
        "tp_pips": float(tp_pips),
        "sl_pips": float(sl_pips),
        "trail_start_pips": float(config.SCALP_TRAIL_START_PIPS),
        "trail_step_pips": float(config.SCALP_TRAIL_STEP_PIPS),
        "max_hold_seconds": int(config.SCALP_MAX_HOLD_SECONDS),
    }


def _swing_params(symbol: str, trend_brain: Dict[str, Any]) -> Dict[str, float]:
    pip = pip_size(symbol)
    atr_h1 = trend_brain.get("details", {}).get("atr_h1")
    if atr_h1 is None or not np.isfinite(atr_h1) or atr_h1 <= 0:
        atr_h1 = 0.001 if "JPY" not in symbol.upper() else 0.1
    atr_pips = atr_h1 / pip if pip else atr_h1 * 10000
    sl_pips = max(config.SWING_SL_ATR_MULTIPLIER * atr_pips, 5.0)
    tp_pips = config.SWING_TP_R_MULTIPLIER * sl_pips
    return {
        "tp_pips": float(tp_pips),
        "sl_pips": float(sl_pips),
        "trail_start_pips": float(config.SWING_TRAIL_START_R * sl_pips),
        "trail_step_pips": float(config.SWING_TRAIL_STEP_R * sl_pips),
        "max_hold_seconds": int(config.SWING_MAX_HOLD_SECONDS),
    }


def meta_decide(
    symbol: str,
    ml_signal: Dict[str, Any],
    trend_brain: Dict[str, Any],
    micro_brain: Dict[str, Any],
    now_utc: datetime,
) -> Dict[str, Any]:
    """
    Combines the three brains and returns a meta decision object.
    """
    symbol_clean = (symbol or "").upper()
    ml_dir = str(ml_signal.get("direction", "flat"))
    ml_conf = _clamp(float(ml_signal.get("confidence", 0.0) or 0.0))
    per_tf = ml_signal.get("per_tf", {}) or {}
    if ml_dir == "buy":
        probs = [float(v.get("prob_up", 0.5)) for v in per_tf.values()]
        p_good = float(np.mean(probs)) if probs else ml_conf
    elif ml_dir == "sell":
        probs = [1.0 - float(v.get("prob_up", 0.5)) for v in per_tf.values()]
        p_good = float(np.mean(probs)) if probs else ml_conf
    else:
        p_good = ml_conf
    trend_bias = str(trend_brain.get("bias", "neutral"))
    trend_strength = _clamp(float(trend_brain.get("strength", 0.0) or 0.0))
    micro_quality = _clamp(float(micro_brain.get("quality", 0.0) or 0.0))
    micro_allowed = bool(micro_brain.get("scalp_allowed", False))

    decision = {
        "symbol": symbol_clean,
        "tf": "M1",
        "should_trade": False,
        "direction": "flat",
        "profile": "none",
        "trade_type": "none",
        "final_score": 0.0,
        "tp_pips": 0.0,
        "sl_pips": 0.0,
        "max_hold_seconds": 0,
        "trail_start_pips": None,
        "trail_step_pips": None,
        "reasons": {},
    }

    reasons: Dict[str, Any] = {
        "ml_conf": ml_conf,
        "ml_p_good": p_good,
        "ml_dir": ml_dir,
        "trend_bias": trend_bias,
        "trend_strength": trend_strength,
        "micro_quality": micro_quality,
        "micro_allowed": micro_allowed,
        "thresholds": {
            "ml_scalp": config.ML_CONF_THRESHOLD_SCALP,
            "ml_swing": config.ML_CONF_THRESHOLD_SWING,
            "micro_quality": config.MICRO_MIN_QUALITY,
            "trend_strength": config.TREND_MIN_STRENGTH_SWING,
        },
    }

    if ml_dir not in {"buy", "sell"}:
        reasons["reject"] = "ml_flat"
        decision["reasons"] = reasons
        return decision

    min_conf_gate = max(0.40, config.ML_CONF_THRESHOLD_SCALP - 0.07)
    p_use = max(ml_conf, p_good)

    trend_alignment = 0.0
    if trend_bias == "up" and ml_dir == "buy":
        trend_alignment = trend_strength
    elif trend_bias == "down" and ml_dir == "sell":
        trend_alignment = trend_strength
    elif trend_bias in {"up", "down"}:
        trend_alignment = -0.6 * trend_strength  # penalize fighting HTF trend

    trend_component = trend_alignment
    micro_component = micro_quality if micro_allowed else micro_quality * 0.6

    base_score = _clamp(
        0.55 * p_use
        + 0.25 * trend_component
        + 0.20 * micro_component
    )

    mode = str(getattr(config, "TRADING_STYLE_MODE", "balanced") or "balanced").lower()
    thresholds = {"conservative": 0.62, "balanced": 0.54, "aggressive": 0.48}
    score_threshold = thresholds.get(mode, 0.54)

    reasons["score_components"] = {
        "ml": p_use,
        "trend": trend_component,
        "micro": micro_component,
        "threshold": score_threshold,
    }

    session_tag = _session_label(now_utc)
    allowed_sessions = [s.upper() for s in config.ALLOW_SCALP_IN_SESSIONS]
    session_allowed = True
    if config.SESSION_FILTERS_ENABLED:
        session_allowed = session_tag.upper() in allowed_sessions

    if p_use < min_conf_gate:
        reasons["reject"] = f"ml_conf_low ({p_use:.3f}<{min_conf_gate:.3f})"
        reasons["session"] = {"tag": session_tag, "allowed": session_allowed, "required": allowed_sessions}
        decision["reasons"] = reasons
        return decision

    swing_possible = trend_bias in {"up", "down"} and trend_strength >= config.TREND_MIN_STRENGTH_SWING
    scalp_possible = micro_allowed

    profile = "none"
    if base_score >= score_threshold:
        if swing_possible and base_score >= (score_threshold + 0.05):
            profile = "swing"
        elif scalp_possible:
            profile = "scalp"
        elif swing_possible:
            profile = "swing"

    should_trade = base_score >= score_threshold and profile != "none" and session_allowed

    if not should_trade:
        reasons["session"] = {"tag": session_tag, "allowed": session_allowed, "required": allowed_sessions}
        reasons["reject"] = reasons.get("reject") or ("session_blocked" if not session_allowed else "score_or_profile_gate")
        decision["reasons"] = reasons
        return decision

    # Profile-specific ML probability gates (soft)
    if profile == "scalp" and p_use < max(config.ML_CONF_THRESHOLD_SCALP - 0.05, min_conf_gate):
        reasons["reject"] = f"ml_prob_scap_low ({p_use:.3f})"
        decision["reasons"] = reasons
        return decision
    if profile == "swing" and p_use < max(config.ML_CONF_THRESHOLD_SWING - 0.05, min_conf_gate):
        reasons["reject"] = f"ml_prob_swing_low ({p_use:.3f})"
        decision["reasons"] = reasons
        return decision

    params = _scalp_params(symbol_clean, micro_brain) if profile == "scalp" else _swing_params(symbol_clean, trend_brain)
    final_score = base_score

    decision.update(
        {
            "tf": "M1" if profile == "scalp" else "H1",
            "should_trade": True,
            "direction": ml_dir,
            "profile": profile,
            "trade_type": "market",
            "final_score": final_score,
            "tp_pips": params["tp_pips"],
            "sl_pips": params["sl_pips"],
            "max_hold_seconds": params["max_hold_seconds"],
            "trail_start_pips": params["trail_start_pips"],
            "trail_step_pips": params["trail_step_pips"],
            "reasons": {
                **reasons,
                "session": {"tag": session_tag, "allowed": session_allowed, "required": allowed_sessions},
            },
        }
    )
    return decision


if __name__ == "__main__":
    dummy_ml = {"direction": "buy", "confidence": 0.7}
    dummy_micro = {"scalp_allowed": True, "quality": 0.8}
    dummy_trend = {"bias": "up", "strength": 0.6}
    dummy_regime = {"regime": "normal", "score": 0.9}
    print(decide_trade("EURUSD", "M1", dummy_ml, dummy_micro, dummy_trend, dummy_regime))
