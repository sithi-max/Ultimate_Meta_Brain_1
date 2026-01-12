from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

import numpy as np

import config
from data_pipeline.mt5_connection import mt5
from risk.risk_manager import pip_size


def _infer_profile_from_comment(comment: str) -> str:
    text = (comment or "").lower()
    if "scalp" in text:
        return "scalp"
    if "swing" in text:
        return "swing"
    if "ubr:scalp" in text:
        return "scalp"
    if "ubr:swing" in text:
        return "swing"
    return "unknown"


def _profit_pips(pos: Any, pip: float) -> float:
    if pip <= 0:
        return 0.0
    if pos.type == mt5.POSITION_TYPE_BUY:
        return (pos.price_current - pos.price_open) / pip
    return (pos.price_open - pos.price_current) / pip


def _sl_distance_pips(pos: Any, pip: float) -> float:
    if pip <= 0 or pos.sl is None or pos.sl <= 0:
        return 0.0
    return abs(pos.price_open - pos.sl) / pip


def evaluate_open_positions(
    symbol: str,
    now: datetime,
    equity: float,
    config: object | Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Inspect open positions for this bot and return suggested exit/modify actions.
    """
    actions: List[Dict[str, Any]] = []
    if mt5 is None:
        return actions

    exec_cfg = config.get_execution_config() if hasattr(config, "get_execution_config") else {}
    scalper_cfg = config.get_scalper_params() if hasattr(config, "get_scalper_params") else {}
    swing_cfg = config.get_swing_params() if hasattr(config, "get_swing_params") else {}

    magic_map = exec_cfg.get("MAGIC_NUMBERS", {}) if isinstance(exec_cfg, dict) else {}
    magic_scalp = magic_map.get("scalp", 0)
    magic_swing = magic_map.get("swing", 0)

    try:
        positions = mt5.positions_get(symbol=symbol)
    except Exception:
        return actions
    if not positions:
        return actions

    for pos in positions:
        if pos.magic not in {magic_scalp, magic_swing}:
            continue

        profile = _infer_profile_from_comment(getattr(pos, "comment", ""))
        if pos.magic == magic_scalp:
            profile = "scalp"
        elif pos.magic == magic_swing:
            profile = "swing"

        pip = pip_size(symbol)
        profit_pips = _profit_pips(pos, pip)
        hold_seconds = (now - datetime.fromtimestamp(pos.time)).total_seconds()

        if profile == "scalp":
            max_hold = float(scalper_cfg.get("SCALPER_MAX_HOLD_SECONDS", 90))
            if hold_seconds > max_hold:
                actions.append(
                    {
                        "ticket": pos.ticket,
                        "action": "close",
                        "new_sl": None,
                        "new_tp": None,
                        "reason": f"time stop ({hold_seconds:.0f}s > {max_hold}s)",
                    }
                )
                continue
            # Quick profit close
            tp_map = scalper_cfg.get("SCALPER_TP_PIPS", {}) or {}
            sym_tp = tp_map.get(symbol.upper(), 1.2) if isinstance(tp_map, dict) else 1.2
            quick_target = max(1.0, float(sym_tp) * 0.8)
            if profit_pips >= quick_target:
                actions.append(
                    {
                        "ticket": pos.ticket,
                        "action": "close",
                        "new_sl": None,
                        "new_tp": None,
                        "reason": f"quick target hit ({profit_pips:.2f} pips >= {quick_target:.2f})",
                    }
                )
        elif profile == "swing":
            max_hold = float(swing_cfg.get("SWING_MAX_HOLD_SECONDS", 6 * 3600))
            if hold_seconds > max_hold:
                actions.append(
                    {
                        "ticket": pos.ticket,
                        "action": "close",
                        "new_sl": None,
                        "new_tp": None,
                        "reason": f"time stop ({hold_seconds:.0f}s > {max_hold}s)",
                    }
                )
                continue

            sl_dist = _sl_distance_pips(pos, pip)
            if sl_dist <= 0:
                sl_dist = 15.0  # fallback
            trail_start_r = float(swing_cfg.get("SWING_TRAIL_START_R", 1.0))
            trail_step_r = float(swing_cfg.get("SWING_TRAIL_STEP_R", 0.7))
            trail_start_pips = sl_dist * trail_start_r
            trail_step_pips = sl_dist * trail_step_r

            if profit_pips >= trail_start_pips:
                price_curr = pos.price_current
                if pos.type == mt5.POSITION_TYPE_BUY:
                    new_sl = price_curr - trail_step_pips * pip
                    improve = new_sl > (pos.sl or 0)
                else:
                    new_sl = price_curr + trail_step_pips * pip
                    improve = (pos.sl == 0) or new_sl < pos.sl

                if improve:
                    actions.append(
                        {
                            "ticket": pos.ticket,
                            "action": "modify",
                            "new_sl": new_sl,
                            "new_tp": None,
                            "reason": f"trail update profit={profit_pips:.1f}p trail_start={trail_start_pips:.1f}p",
                        }
                    )

    return actions
