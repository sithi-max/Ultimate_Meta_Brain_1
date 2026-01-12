from __future__ import annotations

from datetime import datetime, timezone
import importlib
from engine.voters.common import Vote, safe_vote


def _call_scalper(symbol: str) -> Vote:
    mod = importlib.import_module("scalper_engine")

    now_utc = datetime.now(timezone.utc)

    # Try common function names (so we don't have to edit scalper_engine.py)
    candidates = [
        "get_signal",
        "signal",
        "decide",
        "decide_trade",
        "scalper_signal",
        "run_scalper",
        "generate_signal",
    ]

    for name in candidates:
        fn = getattr(mod, name, None)
        if callable(fn):
            # Try (symbol, now_utc) then (symbol)
            v = safe_vote("SCALPER", fn, symbol, now_utc)
            if "VOTER_ERROR" not in v.reason:
                return v
            v2 = safe_vote("SCALPER", fn, symbol)
            return v2

    return Vote(
        name="SCALPER",
        allow=False,
        direction="NONE",
        confidence=0.0,
        reason="NO_CALLABLE_FOUND in scalper_engine.py",
        meta={},
    )


def vote_scalper(symbol: str) -> Vote:
    return _call_scalper(symbol)
