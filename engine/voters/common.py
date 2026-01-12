from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional
import traceback


@dataclass
class Vote:
    name: str
    allow: bool
    direction: str  # "LONG" | "SHORT" | "NONE"
    confidence: float
    reason: str
    meta: Dict[str, Any]


def _to_direction(x: Any) -> str:
    if x is None:
        return "NONE"
    s = str(x).strip().upper()
    if s in ("BUY", "LONG", "BULL", "UP"):
        return "LONG"
    if s in ("SELL", "SHORT", "BEAR", "DOWN"):
        return "SHORT"
    if s in ("NONE", "NO_TRADE", "FLAT", "HOLD"):
        return "NONE"
    return "NONE"


def safe_vote(name: str, fn, *args, **kwargs) -> Vote:
    try:
        v = fn(*args, **kwargs)
        if isinstance(v, Vote):
            return v

        # dict-style
        if isinstance(v, dict):
            direction = _to_direction(v.get("direction"))
            allow = bool(v.get("allow", direction != "NONE"))
            conf = float(v.get("confidence", 0.0) or 0.0)
            reason = str(v.get("reason", "OK"))
            meta = dict(v.get("meta", {}))
            return Vote(name=name, allow=allow, direction=direction, confidence=conf, reason=reason, meta=meta)

        # tuple-style (direction, confidence, allow?, reason?, meta?)
        if isinstance(v, tuple) and len(v) >= 2:
            direction = _to_direction(v[0])
            conf = float(v[1] or 0.0)
            allow = bool(v[2]) if len(v) >= 3 else (direction != "NONE")
            reason = str(v[3]) if len(v) >= 4 else "OK"
            meta = dict(v[4]) if len(v) >= 5 and isinstance(v[4], dict) else {}
            return Vote(name=name, allow=allow, direction=direction, confidence=conf, reason=reason, meta=meta)

        # unknown output
        return Vote(
            name=name,
            allow=False,
            direction="NONE",
            confidence=0.0,
            reason=f"VOTER_BAD_OUTPUT type={type(v).__name__}",
            meta={"raw": repr(v)},
        )

    except Exception as e:
        return Vote(
            name=name,
            allow=False,
            direction="NONE",
            confidence=0.0,
            reason=f"VOTER_ERROR: {e}",
            meta={"traceback": traceback.format_exc()},
        )
