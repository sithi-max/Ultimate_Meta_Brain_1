from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class LiveExecResult:
    ok: bool
    ticket: Optional[int] = None
    reason: str = ""
    meta: Dict[str, Any] = None


class LiveExecutionAdapter:
    """
    Thin adapter around your existing MT5 executor / trade manager layer.
    Keeps meta_brain SAFE by default, but enables live mode from live/main_live.py.
    """

    def __init__(self, *, dry_run: bool = True) -> None:
        self.dry_run = dry_run

        # Best-effort import: do not crash if MT5 not available in some envs
        self._mt5_executor = None
        try:
            from execution.mt5_executor import MT5Executor  # your project already has this:contentReference[oaicite:1]{index=1}
            self._mt5_executor = MT5Executor()
        except Exception:
            self._mt5_executor = None

    def available(self) -> bool:
        return self._mt5_executor is not None

    def place_trade(self, symbol: str, direction: str, lot: float, *, sl: float | None = None, tp: float | None = None) -> LiveExecResult:
        """
        direction: "LONG" or "SHORT"
        """
        if self.dry_run:
            return LiveExecResult(True, None, "DRY_RUN (no order sent)", {"symbol": symbol, "dir": direction, "lot": lot})

        if self._mt5_executor is None:
            return LiveExecResult(False, None, "MT5_EXECUTOR_NOT_AVAILABLE", {"symbol": symbol})

        try:
            # Adapt to your executor API (common pattern: create_order / market_order / execute)
            # If your MT5Executor has different method names, just map here.
            ticket = self._mt5_executor.market_order(
                symbol=symbol,
                direction=direction,
                lot=lot,
                sl=sl,
                tp=tp,
            )
            return LiveExecResult(True, int(ticket), "OK", {"symbol": symbol, "dir": direction, "lot": lot})
        except Exception as e:
            return LiveExecResult(False, None, f"EXEC_ERROR: {e}", {"symbol": symbol, "dir": direction, "lot": lot})
