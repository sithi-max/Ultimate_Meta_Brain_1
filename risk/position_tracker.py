from __future__ import annotations

from typing import Dict, List

from core.logging_utils import get_logger

_logger = get_logger(__name__)


class PositionTracker:
    def __init__(self):
        self.open_positions: Dict[str, List[Dict]] = {}
        self.daily_realized_pl: float = 0.0
        self.consecutive_losses: int = 0

    def update_from_mt5(self):
        try:
            from execution.position_reader import get_open_positions
        except Exception:  # pragma: no cover - optional dependency
            return
        positions = get_open_positions()
        self.open_positions.clear()
        for pos in positions:
            sym = pos.get("symbol")
            self.open_positions.setdefault(sym, []).append(pos)
        _logger.info("Synced %d positions from MT5", sum(len(v) for v in self.open_positions.values()))

    def register_new_position(self, symbol: str, risk_pct: float):
        self.open_positions.setdefault(symbol, []).append({"risk_pct": risk_pct})

    def close_position(self, symbol: str, pnl: float):
        if symbol in self.open_positions and self.open_positions[symbol]:
            self.open_positions[symbol].pop(0)
        self.daily_realized_pl += pnl
        if pnl < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0

    def get_total_open_risk_pct(self, equity: float) -> float:
        total = 0.0
        for positions in self.open_positions.values():
            for pos in positions:
                total += pos.get("risk_pct", 0.0)
        return total

    def get_daily_pl_pct(self, equity_start: float, current_equity: float) -> float:
        if equity_start <= 0:
            return 0.0
        return (current_equity - equity_start) / equity_start

    def get_consecutive_losses(self) -> int:
        return self.consecutive_losses
