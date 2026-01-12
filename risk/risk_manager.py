from __future__ import annotations

from typing import Any, Dict, Tuple

import config
from core.constants import PIP_SIZE_DEFAULT, PIP_SIZE_JPY

MAJOR_SYMBOLS = {
    "EURUSD",
    "GBPUSD",
    "USDJPY",
    "USDCHF",
    "AUDUSD",
    "NZDUSD",
    "USDCAD",
}


def pip_size(symbol: str) -> float:
    return PIP_SIZE_JPY if "JPY" in symbol.upper() else PIP_SIZE_DEFAULT


def pip_size_from_mt5(symbol_info: Any | None) -> float:
    """
    Derive pip size from MT5 symbol_info using digits/point conventions.
    - 5-digit / 3-digit symbols: pip = point * 10
    - 4-digit / 2-digit symbols: pip = point
    Falls back to PIP_SIZE_DEFAULT when data is missing.
    """
    if symbol_info is None:
        return PIP_SIZE_DEFAULT

    point = getattr(symbol_info, "point", None)
    digits = getattr(symbol_info, "digits", None)
    try:
        point_val = float(point) if point is not None else 0.0
    except Exception:
        point_val = 0.0
    try:
        digits_val = int(digits) if digits is not None else 0
    except Exception:
        digits_val = 0

    if point_val <= 0:
        return PIP_SIZE_DEFAULT

    if digits_val in (2, 4):
        return point_val
    if digits_val in (3, 5):
        return point_val * 10.0

    # Fallback: assume standard FX 5-digit
    return max(point_val * 10.0, PIP_SIZE_DEFAULT)


def spread_limit_bounds(symbol: str) -> Tuple[float, float]:
    """
    Return (soft_low, hard_high) spread bounds in pips for the symbol class.
    Majors default to 3-5 pips. Others default to 20-40 pips.
    """
    sym = symbol.upper()
    if sym in MAJOR_SYMBOLS:
        return 3.0, 5.0
    return 20.0, 40.0


def spread_glitch_threshold(symbol: str) -> float:
    """
    Threshold beyond which a spread reading is assumed to be a bad tick (in pips).
    """
    _, high = spread_limit_bounds(symbol)
    return max(high * 6.0, high + 20.0)


def compute_lot(symbol: str, equity: float, sl_pips: float, risk_per_trade: float | None = None) -> float:
    risk_cfg = config.get_risk_params()
    risk_pct = risk_per_trade if risk_per_trade is not None else risk_cfg.get("RISK_PER_TRADE", 0.01)
    risk_amount = equity * risk_pct
    pip_value_per_lot = 10.0  # Approx for major FX
    if sl_pips <= 0:
        sl_pips = 1.0
    lot = risk_amount / (sl_pips * pip_value_per_lot)
    lot = max(0.01, round(lot, 2))
    max_open = risk_cfg.get("MAX_OPEN_TRADES_TOTAL", 5)
    return min(lot, max_open)  # basic cap


def can_open_new_trade(
    equity: float,
    daily_pl_pct: float,
    total_open_risk_pct: float,
    consecutive_losses: int,
    cfg: Dict,
) -> Tuple[bool, str]:
    max_daily = cfg.get("MAX_DAILY_LOSS_PCT", 0.05)
    max_total_risk = cfg.get("MAX_TOTAL_OPEN_RISK_PCT", 0.03)
    max_consec = cfg.get("MAX_CONSECUTIVE_LOSSES", 5)
    if daily_pl_pct <= -max_daily:
        return False, "daily_loss_limit"
    if total_open_risk_pct >= max_total_risk:
        return False, "total_risk_limit"
    if consecutive_losses >= max_consec:
        return False, "consecutive_losses_limit"
    return True, ""


# ---------------------------------------------------------------------------
# Long-horizon risk helpers
# ---------------------------------------------------------------------------
def horizon_risk_caps(symbol: str, timeframe: str, risk_cfg: Dict | None = None) -> Dict[str, float]:
    """
    Return per-symbol, per-timeframe risk caps.
    Defaults:
        max_risk_per_trade: 1% equity
        max_open_risk_pct: 5% equity
        max_concurrent: 6 trades total
    """
    cfg = risk_cfg or config.get_risk_params()
    caps_cfg = cfg.get("PER_TF_RISK", {})
    tf_cfg = caps_cfg.get(timeframe.lower(), caps_cfg.get("default", {}))

    return {
        "max_risk_per_trade": float(tf_cfg.get("max_risk_per_trade", cfg.get("RISK_PER_TRADE", 0.01))),
        "max_open_risk_pct": float(tf_cfg.get("max_open_risk_pct", 0.05)),
        "max_concurrent": int(tf_cfg.get("max_concurrent_trades", cfg.get("MAX_OPEN_TRADES_TOTAL", 6))),
    }


def atr_based_sl_tp(atr_value: float, timeframe: str) -> Tuple[float, float]:
    """
    Suggest SL/TP distances (in price units) based on ATR(14) for the execution timeframe.
    """
    tf = timeframe.lower()
    if atr_value is None or atr_value <= 0:
        return 0.0, 0.0

    if tf in {"h1", "h6"}:
        sl_mult = 1.25  # midpoint of 1.0–1.5
        tp_mult = 2.0   # midpoint of 1.5–2.5
    else:  # d1 / w1 swing
        sl_mult = 1.5   # midpoint of 1–2
        tp_mult = 3.0   # midpoint of 2–4

    sl = float(sl_mult * atr_value)
    tp = float(tp_mult * atr_value)
    return sl, tp
