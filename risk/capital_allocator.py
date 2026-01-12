from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Any


@dataclass
class Allocation:
    symbol: str
    lot: float
    usd_risk: float
    reason: str


class CapitalAllocator:
    """
    Input: allowed decisions from meta_brain / engine
    Output: lot sizes per symbol
    """

    def __init__(
        self,
        *,
        max_total_usd_risk: float = 5.0,
        per_trade_usd_risk: float = 1.0,
        min_lot: float = 0.01,
        max_lot: float = 0.20,
    ) -> None:
        self.max_total_usd_risk = float(max_total_usd_risk)
        self.per_trade_usd_risk = float(per_trade_usd_risk)
        self.min_lot = float(min_lot)
        self.max_lot = float(max_lot)

    def allocate(self, allowed: List[Dict[str, Any]]) -> List[Allocation]:
        """
        allowed: list of dicts like:
          {symbol, allow=True, direction, score_gap, ...}
        """
        # prioritize strongest score_gap first
        allowed_sorted = sorted(allowed, key=lambda d: float(d.get("score_gap", 0.0) or 0.0), reverse=True)

        out: List[Allocation] = []
        budget_left = self.max_total_usd_risk

        for d in allowed_sorted:
            if budget_left <= 0:
                break

            sym = str(d["symbol"])
            usd_risk = min(self.per_trade_usd_risk, budget_left)

            # super-simple mapping usd_risk -> lot
            # (Replace later with ATR/SL-distance pip-value model)
            lot = usd_risk * 0.01  # $1 risk => 0.01 lot (placeholder heuristic)
            lot = max(self.min_lot, min(self.max_lot, lot))

            out.append(Allocation(sym, lot, usd_risk, reason=f"budget_left={budget_left:.2f}"))
            budget_left -= usd_risk

        return out
