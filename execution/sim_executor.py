from __future__ import annotations
import os
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple
import pandas as pd

from execution.trade_types import SimTrade

def _latest_price(symbol: str) -> Optional[float]:
    # Prefer M1 close if available, else fall back to M15 close
    p1 = os.path.join("data", "processed", symbol, "m1", "data.parquet")
    p2 = os.path.join("data", "processed", symbol, "m15", "data.parquet")

    path = p1 if os.path.exists(p1) else p2 if os.path.exists(p2) else None
    if path is None:
        return None

    df = pd.read_parquet(path).sort_index()
    if len(df) == 0 or "close" not in df.columns:
        return None
    return float(df["close"].iloc[-1])

def compute_sl_tp(entry: float, atr: float, direction: str) -> Tuple[float, float]:
    if atr is None or atr <= 0:
        atr = entry * 0.001  # safe fallback

    risk = 1.5 * atr
    if direction == "LONG":
        sl = entry - risk
        tp = entry + 2.0 * risk
    else:
        sl = entry + risk
        tp = entry - 2.0 * risk
    return float(sl), float(tp)

class SimExecutor:
    """
    Paper/sim executor:
    - opens trades using decision meta price+atr
    - checks TP/SL each loop using latest close
    """
    def __init__(self):
        self.open_trades: Dict[str, SimTrade] = {}

    def open_trade(self, symbol: str, direction: str, usd_side: str, price: float, atr_m15: float) -> SimTrade:
        entry = float(price)
        sl, tp = compute_sl_tp(entry, atr_m15, direction)
        tid = f"{symbol}-{int(datetime.now(timezone.utc).timestamp())}"
        t = SimTrade(
            trade_id=tid,
            symbol=symbol,
            direction=direction,
            entry_price=entry,
            sl=sl,
            tp=tp,
            opened_utc=datetime.now(timezone.utc),
            usd_side=usd_side,
        )
        self.open_trades[tid] = t
        return t

    def check_closes(self) -> Dict[str, float]:
        """
        Returns trade_id -> pnl_r
        For now:
          TP hit => +2R
          SL hit => -1R
        """
        closed: Dict[str, float] = {}

        for tid, t in list(self.open_trades.items()):
            px = _latest_price(t.symbol)
            if px is None:
                continue

            hit_tp = (px >= t.tp) if t.direction == "LONG" else (px <= t.tp)
            hit_sl = (px <= t.sl) if t.direction == "LONG" else (px >= t.sl)

            if not (hit_tp or hit_sl):
                continue

            closed[tid] = 2.0 if hit_tp else -1.0
            del self.open_trades[tid]

        return closed
