from __future__ import annotations

"""
Meta selector that chooses between scalper and swing decisions.
"""

from typing import Any, Dict

import numpy as np

from scalper_engine import build_scalper_decision
from swing_engine import build_swing_decision
import config


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        if np.isnan(f):
            return default
        return f
    except Exception:
        return default


def choose_final_decision(
    symbol: str,
    ml_signal: Dict[str, Any],
    micro_signal: Dict[str, Any],
    trend_signal: Dict[str, Any],
    regime_signal: Dict[str, Any],
    equity: float,
    config: object | Dict[str, Any],
) -> Dict[str, Any]:
    """
    Run scalper + swing engines and return a unified decision.
    """
    base = {
        "symbol": symbol,
        "tf": "M1",
        "should_trade": False,
        "direction": "flat",
        "profile": "scalp",
        "trade_type": "none",
        "final_score": 0.0,
        "tp_pips": 0.0,
        "sl_pips": 0.0,
        "max_hold_seconds": 0,
        "trail_start_pips": None,
        "trail_step_pips": None,
        "reasons": {},
    }

    reasons: Dict[str, Any] = {}

    try:
        scalper_decision = build_scalper_decision(
            symbol=symbol,
            ml_signal=ml_signal,
            micro_signal=micro_signal,
            trend_signal=trend_signal,
            regime_signal=regime_signal,
            equity=equity,
            config=config if isinstance(config, dict) else config.get_scalper_params() if hasattr(config, "get_scalper_params") else config,  # type: ignore[arg-type]
        )
    except Exception as exc:  # defensive
        scalper_decision = {
            "enabled": False,
            "should_trade": False,
            "direction": "flat",
            "reason": f"scalper_error:{exc}",
        }

    try:
        swing_decision = build_swing_decision(
            symbol=symbol,
            ml_signal=ml_signal,
            trend_signal=trend_signal,
            regime_signal=regime_signal,
            equity=equity,
            config=config if isinstance(config, dict) else config.get_swing_params() if hasattr(config, "get_swing_params") else config,  # type: ignore[arg-type]
        )
    except Exception as exc:  # defensive
        swing_decision = {
            "enabled": False,
            "should_trade": False,
            "direction": "flat",
            "reason": f"swing_error:{exc}",
        }

    reasons["scalper"] = scalper_decision
    reasons["swing"] = swing_decision

    ml_conf = _safe_float(ml_signal.get("confidence", 0.0))
    micro_quality = _safe_float(micro_signal.get("quality", 0.0))
    regime_score = _safe_float(regime_signal.get("score", 0.0))
    trend_strength = _safe_float(trend_signal.get("strength", 0.0))
    regime_state = str(regime_signal.get("regime", "unknown"))
    trend_bias = str(trend_signal.get("bias", "neutral"))

    reasons.update(
        {
            "ml_conf": ml_conf,
            "micro_quality": micro_quality,
            "regime_score": regime_score,
            "regime": regime_state,
            "trend_bias": trend_bias,
            "trend_strength": trend_strength,
        }
    )

    if not config.BALANCED_MODE:
        # fallback to previous conservative logic
        scalper_ok = bool(scalper_decision.get("should_trade"))
        swing_ok = bool(swing_decision.get("should_trade"))
        if not scalper_ok and not swing_ok:
            base["reasons"] = reasons
            return base
        if scalper_ok and not swing_ok:
            chosen = "scalp"
        elif swing_ok and not scalper_ok:
            chosen = "swing"
        else:
            scalper_score = ml_conf * max(0.01, micro_quality) * max(0.01, regime_score)
            swing_score = ml_conf * max(0.01, trend_strength) * max(0.01, regime_score)
            reasons["scores"] = {"scalper_score": scalper_score, "swing_score": swing_score}
            chosen = "scalp" if scalper_score >= swing_score else "swing"
        decision_ok = scalper_ok if chosen == "scalp" else swing_ok
        if chosen == "scalp":
            base.update(
                {
                    "tf": "M1",
                    "should_trade": decision_ok,
                    "direction": scalper_decision.get("direction", "flat"),
                    "profile": "scalp",
                    "trade_type": "market" if decision_ok else "none",
                    "final_score": float(reasons.get("scores", {}).get("scalper_score", 0.0)) if "scores" in reasons else ml_conf,
                    "tp_pips": float(scalper_decision.get("tp_pips", 0.0) or 0.0),
                    "sl_pips": float(scalper_decision.get("sl_pips", 0.0) or 0.0),
                    "max_hold_seconds": int(scalper_decision.get("max_hold_seconds", 120)),
                    "trail_start_pips": None,
                    "trail_step_pips": None,
                }
            )
        else:
            base.update(
                {
                    "tf": "H1",
                    "should_trade": decision_ok,
                    "direction": swing_decision.get("direction", "flat"),
                    "profile": "swing",
                    "trade_type": "market" if decision_ok else "none",
                    "final_score": float(reasons.get("scores", {}).get("swing_score", 0.0)) if "scores" in reasons else ml_conf,
                    "tp_pips": float(swing_decision.get("tp_pips", 0.0) or 0.0),
                    "sl_pips": float(swing_decision.get("sl_pips", 0.0) or 0.0),
                    "max_hold_seconds": int(swing_decision.get("max_hold_seconds", 6 * 3600)),
                    "trail_start_pips": float(swing_decision.get("trail_start_pips", 0.0) or 0.0),
                    "trail_step_pips": float(swing_decision.get("trail_step_pips", 0.0) or 0.0),
                }
            )
        base["reasons"] = reasons
        return base

    # BALANCED_MODE logic
    final_score = 0.4 * ml_conf + 0.25 * micro_quality + 0.25 * regime_score + 0.10 * trend_strength
    reasons["final_score_raw"] = final_score

    scalp_allowed = bool(micro_signal.get("scalp_allowed"))
    scalp_pass = (
        ml_signal.get("direction") in {"buy", "sell"}
        and ml_conf >= 0.45
        and scalp_allowed
        and final_score >= 0.38
    )

    swing_pass = (
        ml_signal.get("direction") in {"buy", "sell"}
        and ml_conf >= 0.50
        and trend_strength >= 0.2
        and final_score >= 0.40
    )

    candidates: Dict[str, Dict[str, Any]] = {}
    if scalp_pass:
        candidates["scalp"] = scalper_decision
    if swing_pass:
        candidates["swing"] = swing_decision

    if not candidates:
        base["reasons"] = reasons
        return base

    # choose higher final_score (bias swing if trend stronger)
    chosen_profile = "scalp"
    if swing_pass and (not scalp_pass or trend_strength > 0.35 or final_score >= 0.45):
        chosen_profile = "swing"

    chosen_decision = candidates[chosen_profile]
    base.update(
        {
            "tf": "M1" if chosen_profile == "scalp" else "H1",
            "should_trade": True,
            "direction": chosen_decision.get("direction", ml_signal.get("direction", "flat")),
            "profile": chosen_profile,
            "trade_type": "market",
            "final_score": float(final_score),
            "tp_pips": float(chosen_decision.get("tp_pips", 0.0) or 0.0),
            "sl_pips": float(chosen_decision.get("sl_pips", 0.0) or 0.0),
            "max_hold_seconds": int(chosen_decision.get("max_hold_seconds", 0)),
            "trail_start_pips": chosen_decision.get("trail_start_pips"),
            "trail_step_pips": chosen_decision.get("trail_step_pips"),
        }
    )
    reasons["final_choice"] = chosen_profile
    base["reasons"] = reasons
    return base
