from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple
import math
import time


@dataclass
class ExitEngineConfig:
    # --- Ladder / R logic ---
    # MFE in R -> SL lock rules
    ladder_r_1: float = 1.0
    ladder_r_2: float = 2.0
    ladder_r_3: float = 3.0
    ladder_r_4: float = 4.0
    ladder_r_5: float = 5.0
    ladder_r_6: float = 6.0

    # After 4R: SL -> +1R, after 5R: SL -> +2R
    lock_r_at_4: float = 1.0
    lock_r_at_5: float = 2.0

    # After 6R: SL trails % of MFE (in R)
    trail_pct_after_6: float = 0.50     # 50% of MFE
    trail_pct_after_6_high: float = 0.60 # once very extended

    # --- Time decay exit ---
    # If not reaching +0.5R within N seconds -> exit
    time_decay_enable: bool = True
    time_decay_need_r: float = 0.5
    time_decay_seconds: int = 60 * 60   # 1 hour default (adjust for M15/M5 systems)

    # --- Volatility shock exit ---
    vol_shock_enable: bool = True
    vol_shock_mult: float = 2.5         # ATR_now > 2.5 * ATR_mean triggers

    # --- MFE drawdown exit ---
    mfe_dd_enable: bool = True
    mfe_min_r: float = 3.0              # only apply if MFE >= 3R
    mfe_dd_frac: float = 0.50           # exit if drawdown >= 50% of MFE

    # --- Safety ---
    min_sl_distance_points: int = 100   # avoid invalid stops


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def compute_ladder_sl_r(mfe_r: float, cfg: ExitEngineConfig) -> Optional[float]:
    """
    Returns desired SL position in R-units relative to entry:
      - For LONG: SL = entry + (sl_r * R)
      - For SHORT: SL = entry - (sl_r * R)
    sl_r can be None => keep current SL unchanged.

    Ladder rules:
      1R-3R: extend TP virtually, keep SL unchanged
      4R: SL -> +1R
      5R: SL -> +2R
      >=6R: SL trails 50% of MFE, then 60% if very extended
    """
    if mfe_r < cfg.ladder_r_4:
        return None

    if cfg.ladder_r_4 <= mfe_r < cfg.ladder_r_5:
        return cfg.lock_r_at_4

    if cfg.ladder_r_5 <= mfe_r < cfg.ladder_r_6:
        return cfg.lock_r_at_5

    # >= 6R
    trail_pct = cfg.trail_pct_after_6
    if mfe_r >= 10.0:
        trail_pct = cfg.trail_pct_after_6_high

    # Example: MFE=6R, trail 50% => lock 3R
    return max(cfg.lock_r_at_5, mfe_r * trail_pct)


def should_time_decay_exit(open_seconds: float, mfe_r: float, cfg: ExitEngineConfig) -> bool:
    if not cfg.time_decay_enable:
        return False
    if open_seconds < cfg.time_decay_seconds:
        return False
    return mfe_r < cfg.time_decay_need_r


def should_mfe_drawdown_exit(mfe_r: float, current_profit_r: float, cfg: ExitEngineConfig) -> bool:
    """
    current_profit_r = current profit in R (can be negative)
    drawdown = mfe - current
    """
    if not cfg.mfe_dd_enable:
        return False
    if mfe_r < cfg.mfe_min_r:
        return False
    dd = mfe_r - current_profit_r
    return dd >= (mfe_r * cfg.mfe_dd_frac)


def now_ts() -> float:
    return time.time()