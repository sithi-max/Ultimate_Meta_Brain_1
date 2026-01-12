from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, date
from typing import Dict, Optional


@dataclass
class PortfolioGovernor:
    """
    Minimal, stable governor with the same API your live_loop uses.

    Used by live_loop:
      - allow_trade(symbol, usd_side, now, gap, h1_regime) -> (ok, reason)
      - on_trade_opened(...)
      - reset_daily()
      - usd_exposure() -> str
      - fields:
          trades_today: Dict[symbol, int]
          total_trades_today: int
          daily_loss: float
    """

    # Per-symbol limits
    max_trades_per_symbol_per_day: int = 3

    # Simple exposure rules (optional)
    max_usd_long: int = 3
    max_usd_short: int = 3

    # If you want to require some minimum score gap
    min_gap: float = 0.0

    # Runtime state
    trades_today: Dict[str, int] = field(default_factory=dict)
    total_trades_today: int = 0
    daily_loss: float = 0.0

    _usd_long_count: int = 0
    _usd_short_count: int = 0
    _last_day: Optional[date] = None

    def reset_daily(self) -> None:
        self.trades_today = {}
        self.total_trades_today = 0
        self.daily_loss = 0.0
        self._usd_long_count = 0
        self._usd_short_count = 0
        self._last_day = None

    def usd_exposure(self) -> str:
        return f"USD_LONG={self._usd_long_count} USD_SHORT={self._usd_short_count}"

    def _tick_day(self, now: datetime) -> None:
        d = now.date()
        if self._last_day is None:
            self._last_day = d
            return
        if d != self._last_day:
            # auto reset (live_loop also resets, but this keeps it safe)
            self.reset_daily()
            self._last_day = d

    def allow_trade(self, *, symbol: str, usd_side: str, now: datetime, gap: float, h1_regime: str | None = None):
        """
        Returns (ok, reason).
        """
        self._tick_day(now)

        # Minimum gap (optional)
        if self.min_gap and float(gap) < float(self.min_gap):
            return False, f"GOV_MIN_GAP gap={gap:.3f} < {self.min_gap:.3f}"

        # Per-symbol cap
        n_sym = int(self.trades_today.get(symbol, 0))
        if n_sym >= int(self.max_trades_per_symbol_per_day):
            return False, f"GOV_SYMBOL_DAILY_CAP trades_today_symbol={n_sym} cap={self.max_trades_per_symbol_per_day}"

        # USD exposure caps
        if usd_side == "USD_LONG" and self._usd_long_count >= int(self.max_usd_long):
            return False, f"GOV_USD_LONG_CAP count={self._usd_long_count} cap={self.max_usd_long}"
        if usd_side == "USD_SHORT" and self._usd_short_count >= int(self.max_usd_short):
            return False, f"GOV_USD_SHORT_CAP count={self._usd_short_count} cap={self.max_usd_short}"

        return True, "OK"

    def on_trade_opened(self, *, symbol: str, direction: str, usd_side: str, now: datetime, gap: float, h1_regime: str | None = None):
        """
        Called by live_loop after a trade is opened.
        """
        self._tick_day(now)

        self.trades_today[symbol] = int(self.trades_today.get(symbol, 0)) + 1
        self.total_trades_today = int(self.total_trades_today) + 1

        if usd_side == "USD_LONG":
            self._usd_long_count += 1
        elif usd_side == "USD_SHORT":
            self._usd_short_count += 1

    def on_trade_closed(self, *, symbol: str, net_profit: float):
        """
        Optional hook: call this from your TradeManager when a trade closes.
        We'll use it later to feed SymbolHealth correctly.
        """
        try:
            p = float(net_profit)
        except Exception:
            p = 0.0

        if p < 0:
            self.daily_loss += abs(p)
