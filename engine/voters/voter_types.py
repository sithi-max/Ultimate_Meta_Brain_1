from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class Vote:
    name: str
    direction: str          # "LONG" / "SHORT" / "NONE"
    confidence: float       # 0..1 (best-effort)
    allow: bool
    reason: str
    meta: Dict[str, Any]


def clamp01(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
    except Exception:
        return float(default)
    if v != v:  # NaN
        return float(default)
    if v < 0:
        return 0.0
    if v > 1:
        return 1.0
    return float(v)


def norm_dir(d: Any) -> str:
    s = str(d or "").upper().strip()
    if s in ("LONG", "BUY"):
        return "LONG"
    if s in ("SHORT", "SELL"):
        return "SHORT"
    return "NONE"
