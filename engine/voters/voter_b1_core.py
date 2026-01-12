from __future__ import annotations

import math
from typing import Any, Dict


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _normalize_gap(gap_raw: float) -> float:
    """
    Convert any 'gap' into a stable 0..1 confidence-like value.

    Rules:
    - If already looks like probability-ish (0..1.25), just clip.
    - If it's bigger (e.g., 7.3), treat it as a logit-like margin and squash with sigmoid.
      This keeps ordering but prevents insane values.
    """
    g = float(gap_raw or 0.0)

    # already bounded-ish
    if 0.0 <= g <= 1.25:
        return _clip01(g)

    # negative or weird -> make safe
    if g < 0.0:
        return 0.0

    # squash large margins (logit-ish) into (0,1)
    # g=0 -> 0.5, g=2 -> 0.88, g=5 -> 0.99, g=7.3 -> ~0.9993
    try:
        return _clip01(1.0 / (1.0 + math.exp(-g)))
    except Exception:
        return 1.0


def vote_b1_core(dec: Any) -> Dict[str, Any]:
    """
    Direct vote from DecisionOut (your B1 engine output).

    We keep:
      - score_gap_raw (debug)
      - score_gap (normalized 0..1 used by master-vote and gates)
    """
    direction = str(getattr(dec, "direction", "NONE")).upper()
    allow = bool(getattr(dec, "allow", False)) and direction in ("LONG", "SHORT")

    meta_in = getattr(dec, "meta", {}) or {}

    gap_raw = float(getattr(dec, "score_gap", 0.0) or 0.0)
    gap = _normalize_gap(gap_raw)

    atr_m15 = meta_in.get("atr_m15", None)
    h1_regime = meta_in.get("h1_regime", None)
    probs = meta_in.get("probs", None)

    return {
        "name": "B1_CORE",
        "allow": allow,
        "direction": direction if allow else "NONE",
        # confidence must be 0..1 always
        "confidence": gap if allow else 0.0,
        "reason": str(getattr(dec, "reason", "")),
        "meta": {
            "score_gap": gap,               # ✅ bounded value
            "score_gap_raw": gap_raw,       # ✅ debug original
            "atr_m15": atr_m15,
            "h1_regime": h1_regime,
            "probs": probs,
            "tfs_used": meta_in.get("tfs_used"),
            "symbol": meta_in.get("symbol"),
            "broker_symbol": meta_in.get("broker_symbol"),
            "ts": meta_in.get("ts"),
        },
    }
