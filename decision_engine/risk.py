from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple
import pandas as pd


@dataclass
class RiskConfig:
    cooldown_after_loss_bars: int = 6       # skip next N M15 bars after a loss
    daily_loss_limit_pips: float = 40.0     # stop for the day if <= -limit
    daily_profit_lock_pips: Optional[float] = None  # optional: stop after +X


class RiskManager:
    """
    Stateless w.r.t. models; stateful w.r.t. trading session.
    Designed to be used inside backtests and later in paper/live.
    """

    def __init__(self, cfg: RiskConfig):
        self.cfg = cfg
        self.cooldown_until_i = -1
        self.day_key = None
        self.day_pnl_pips = 0.0
        self.day_locked = False

    def _day_from_ts(self, ts) -> str:
        # Default: use timestamp's own date (UTC if index is UTC).
        # If you later want Asia/Colombo day boundaries, we can add tz convert.
        t = pd.Timestamp(ts)
        return t.date().isoformat()

    def can_trade(self, *, i: int, ts) -> Tuple[bool, str]:
        day = self._day_from_ts(ts)
        if self.day_key != day:
            self.day_key = day
            self.day_pnl_pips = 0.0
            self.day_locked = False

        if self.day_locked:
            return False, f"DAY_LOCKED pnl={self.day_pnl_pips:.1f}p"

        if i <= self.cooldown_until_i:
            return False, f"COOLDOWN until_i={self.cooldown_until_i}"

        if self.cfg.daily_loss_limit_pips is not None and self.day_pnl_pips <= -abs(self.cfg.daily_loss_limit_pips):
            self.day_locked = True
            return False, f"DAILY_LOSS_LIMIT pnl={self.day_pnl_pips:.1f}p"

        if self.cfg.daily_profit_lock_pips is not None and self.day_pnl_pips >= abs(self.cfg.daily_profit_lock_pips):
            self.day_locked = True
            return False, f"DAILY_PROFIT_LOCK pnl={self.day_pnl_pips:.1f}p"

        return True, "OK"

    def on_trade_close(self, *, i: int, ts, pnl_pips: float) -> None:
        # Update day pnl
        day = self._day_from_ts(ts)
        if self.day_key != day:
            self.day_key = day
            self.day_pnl_pips = 0.0
            self.day_locked = False

        self.day_pnl_pips += float(pnl_pips)

        # Cooldown after a loss
        if pnl_pips < 0 and self.cfg.cooldown_after_loss_bars > 0:
            self.cooldown_until_i = max(self.cooldown_until_i, i + int(self.cfg.cooldown_after_loss_bars))
