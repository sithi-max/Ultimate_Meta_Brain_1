from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime

@dataclass
class SimTrade:
    trade_id: str
    symbol: str
    direction: str        # LONG/SHORT
    entry_price: float
    sl: float
    tp: float
    opened_utc: datetime
    usd_side: str         # USD_LONG/USD_SHORT
