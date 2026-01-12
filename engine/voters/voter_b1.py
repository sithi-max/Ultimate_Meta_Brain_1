from __future__ import annotations

from engine.voters.common import Vote
from engine.decision_adapter import get_decision_for_symbol


def vote_b1(symbol: str) -> Vote:
    d = get_decision_for_symbol(symbol)

    # We normalize to Vote
    direction = getattr(d, "direction", "NONE")
    allow = bool(getattr(d, "allow", False))
    reason = str(getattr(d, "reason", ""))
    meta = dict(getattr(d, "meta", {}) or {})

    # A confidence number isn't guaranteed; use score_gap when available
    score_gap = float(getattr(d, "score_gap", 0.0) or 0.0)
    confidence = max(0.0, min(1.0, score_gap))  # clamp

    return Vote(
        name="B1_ENGINE_V2",
        allow=allow,
        direction=str(direction).upper(),
        confidence=confidence,
        reason=reason,
        meta=meta,
    )
