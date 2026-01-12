from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple
import math


@dataclass
class LadderTrailConfig:
    """
    Your ladder idea implemented safely:

    - Define a base "ladder unit" distance (in pips).
      Example: ladder_unit_pips=50 => 10% step = 5 pips.

    - TP moves forward to the NEXT milestone above current profit.
      Profit milestones: 10%,20%,...,100%

    - SL stays at initial SL until profit >= 40%.
      After that:
        40% => SL locks 10%
        50% => SL locks 20%
        60% => SL locks 30%
        ...
      i.e. lock_pct = milestone_pct - 30%

    This produces "let winners run" behavior while gradually locking profit.
    """
    ladder_unit_pips: float = 50.0
    step_pct: float = 0.10          # 10% steps
    start_lock_pct: float = 0.40    # start moving SL at 40% profit
    lock_offset_pct: float = 0.30   # 40->10, 50->20 ... (profit - 30)
    max_pct: float = 1.00

    # Safety: never set TP closer than current profit + this buffer (in pct of base)
    tp_buffer_pct: float = 0.02     # 2% of base distance


def _sign(direction: str) -> int:
    d = (direction or "").upper()
    return 1 if d == "LONG" else -1


def _step_floor(x: float, step: float) -> float:
    return math.floor(x / step) * step


def _step_ceil(x: float, step: float) -> float:
    return math.ceil(x / step) * step


def compute_ladder_sltp(
    *,
    direction: str,
    entry_price: float,
    current_price: float,
    base_distance_price: float,
    current_sl: float,
    current_tp: float,
    cfg: LadderTrailConfig,
) -> Tuple[Optional[float], Optional[float], Dict[str, Any]]:
    """
    Returns: (new_sl, new_tp, meta)
    - Only tightens SL (never loosens).
    - TP is always placed "ahead" of current profit to avoid immediate close.
    """

    s = _sign(direction)
    if base_distance_price <= 0:
        return None, None, {"reason": "bad_base_distance"}

    # Profit distance in price units
    profit_dist = (current_price - entry_price) * s
    profit_pct = profit_dist / base_distance_price

    meta: Dict[str, Any] = {
        "profit_pct": profit_pct,
        "profit_dist": profit_dist,
        "base_distance_price": base_distance_price,
    }

    if profit_pct <= 0:
        return None, None, {**meta, "reason": "not_in_profit"}

    # --- TP logic: set to next milestone above profit_pct (+buffer) ---
    want_tp_pct = min(cfg.max_pct, _step_ceil(profit_pct + cfg.tp_buffer_pct, cfg.step_pct))
    want_tp_pct = max(cfg.step_pct, want_tp_pct)  # at least 10%
    want_tp_price = entry_price + s * (want_tp_pct * base_distance_price)

    # Only update TP if it meaningfully changes
    new_tp: Optional[float] = None
    if current_tp <= 0:
        new_tp = want_tp_price
    else:
        # For LONG: TP should be > current price; for SHORT: TP should be < current price
        # If current TP is behind/invalid, replace it.
        if (s == 1 and current_tp <= current_price) or (s == -1 and current_tp >= current_price):
            new_tp = want_tp_price
        else:
            # Only push TP further out (never pull TP closer)
            if (s == 1 and want_tp_price > current_tp) or (s == -1 and want_tp_price < current_tp):
                new_tp = want_tp_price

    # --- SL logic: stays until profit >= 40%, then locks progressively ---
    new_sl: Optional[float] = None
    if profit_pct >= cfg.start_lock_pct:
        # milestone at current profit (floor to step)
        milestone = min(cfg.max_pct, _step_floor(profit_pct, cfg.step_pct))
        lock_pct = max(0.0, milestone - cfg.lock_offset_pct)

        want_sl_price = entry_price + s * (lock_pct * base_distance_price)

        # Only tighten SL
        if current_sl <= 0:
            new_sl = want_sl_price
        else:
            if (s == 1 and want_sl_price > current_sl) or (s == -1 and want_sl_price < current_sl):
                new_sl = want_sl_price

        meta.update({"milestone": milestone, "lock_pct": lock_pct, "want_sl_price": want_sl_price})

    meta.update({"want_tp_pct": want_tp_pct, "want_tp_price": want_tp_price})
    return new_sl, new_tp, meta
