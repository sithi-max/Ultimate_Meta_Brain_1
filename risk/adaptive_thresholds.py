from __future__ import annotations

from dataclasses import dataclass


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


@dataclass
class AdaptiveParams:
    min_gap: float
    max_spread_atr: float


class AdaptiveThresholds:
    """
    Adaptive thresholds that tighten/loosen trading filters based on recent behavior.

    Goals:
      - Prevent 'dead bot' from over-strict spread/ATR.
      - Tighten when broker rejects (invalid stops, trade disabled, etc.).
      - Loosen when spread-skips dominate.
    """

    def __init__(
        self,
        *,
        base_min_gap: float = 0.30,
        base_max_spread_atr: float = 0.24,
        spread_floor: float = 0.14,
        spread_ceiling: float = 0.34,
    ):
        self.base_min_gap = float(base_min_gap)
        self.base_max_spread_atr = float(base_max_spread_atr)
        self.spread_floor = float(spread_floor)
        self.spread_ceiling = float(spread_ceiling)

    def params_for_symbol(self, st) -> AdaptiveParams:
        min_gap = float(self.base_min_gap)
        max_spread_atr = float(self.base_max_spread_atr)

        exec_rejects = float(getattr(st, "exec_rejects", 0) or 0)
        exec_fills = float(getattr(st, "exec_fills", 0) or 0)
        spread_skips = float(getattr(st, "spread_skips", 0) or 0)

        # Tighten on execution rejects (broker unhappy)
        if exec_rejects > 0:
            max_spread_atr -= 0.01 * min(exec_rejects, 5)
            min_gap += 0.02 * min(exec_rejects, 5)

        # Loosen slightly when fills are happening (system is healthy)
        if exec_fills > 0:
            max_spread_atr += 0.005
            min_gap -= 0.005

        # If we’re skipping way more than filling, loosen meaningfully
        if spread_skips > (exec_fills + 3):
            max_spread_atr += 0.015
        elif spread_skips > 0:
            max_spread_atr += 0.005

        max_spread_atr = _clamp(max_spread_atr, self.spread_floor, self.spread_ceiling)
        min_gap = _clamp(min_gap, 0.20, 0.60)

        return AdaptiveParams(min_gap=min_gap, max_spread_atr=max_spread_atr)
