from __future__ import annotations

import datetime as dt
from typing import Optional, Tuple


class DailyLimits:
    def __init__(self, max_daily_loss_pct: float, max_consecutive_losses: int):
        self.max_daily_loss_pct = max_daily_loss_pct
        self.max_consecutive_losses = max_consecutive_losses
        self.trading_disabled_until: Optional[dt.datetime] = None

    def set_disabled_until(self, until: dt.datetime) -> None:
        self.trading_disabled_until = until

    def check(self, daily_pl_pct: float, consecutive_losses: int) -> Tuple[bool, str]:
        now = dt.datetime.utcnow()
        if self.trading_disabled_until and now < self.trading_disabled_until:
            return False, "temporarily_disabled"
        if daily_pl_pct <= -self.max_daily_loss_pct:
            return False, "daily_loss_limit"
        if consecutive_losses >= self.max_consecutive_losses:
            return False, "consecutive_losses_limit"
        return True, ""
