from __future__ import annotations

from datetime import datetime, timezone
import importlib
from engine.voters.common import Vote, safe_vote


def _call_swing(symbol: str) -> Vote:
    mod = importlib.import_module("swing_engine")

    now_utc = datetime.now(timezone.utc)

    candidates = [
        "get_signal",
        "signal",
        "decide",
        "decide_trade",
        "swing_signal",
        "run_swing",
        "generate_signal",
    ]

    for name in candidates:
        fn = getattr(mod, name, None)
        if callable(fn):
            v = safe_vote("SWING", fn, symbol, now_utc)
            if "VOTER_ERROR" not in v.reason:
                return v
            v2 = safe_vote("SWING", fn, symbol)
            return v2

    return Vote(
        name="SWING",
        allow=False,
        direction="NONE",
        confidence=0.0,
        reason="NO_CALLABLE_FOUND in swing_engine.py",
        meta={},
    )


def vote_swing(symbol: str) -> Vote:
    return _call_swing(symbol)
