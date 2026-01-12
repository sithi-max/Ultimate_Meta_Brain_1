from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Dict


@dataclass
class SessionWindow:
    name: str
    # hours in UTC
    start_hour: int
    end_hour: int  # non-inclusive


# Simple FX session buckets (UTC). Adjust later if you want.
SESSIONS = [
    SessionWindow("ASIA",   0, 9),
    SessionWindow("LONDON", 7, 16),
    SessionWindow("NY",     12, 21),
]


# Practical defaults: JPY/AUD/NZD during Asia; EUR/GBP/CHF during London; USD crosses during NY
SESSION_CCY_BIAS: Dict[str, List[str]] = {
    "ASIA":   ["JPY", "AUD", "NZD"],
    "LONDON": ["EUR", "GBP", "CHF"],
    "NY":     ["USD", "CAD"],
}


def _utc_hour(now_utc: datetime | None = None) -> int:
    now_utc = now_utc or datetime.now(timezone.utc)
    return int(now_utc.hour)


def current_session(now_utc: datetime | None = None) -> str:
    h = _utc_hour(now_utc)
    for s in SESSIONS:
        if s.start_hour <= h < s.end_hour:
            return s.name
    return "OFF"


def filter_symbols_for_session(symbols: List[str], now_utc: datetime | None = None) -> List[str]:
    """
    Keeps your suffix symbols (EURUSDm etc). Filters by currency relevance.
    If OFF session, return empty list to avoid random low-liquidity trading.
    """
    sess = current_session(now_utc)
    if sess == "OFF":
        return []

    bias = SESSION_CCY_BIAS.get(sess, [])
    out: List[str] = []

    for sym in symbols:
        core = sym.strip().upper()
        # handle suffix like "m"
        if len(core) >= 6:
            pair = core[:6]
            base, quote = pair[:3], pair[3:]
            if (base in bias) or (quote in bias):
                out.append(sym)

    return sorted(list(dict.fromkeys(out)))
