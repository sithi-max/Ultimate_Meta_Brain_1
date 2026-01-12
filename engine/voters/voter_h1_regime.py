from __future__ import annotations

from typing import Any, Dict

H1_STRONG = 0.70
H1_FLAT_BLOCK = 0.95
H1_OPP_VETO = 0.97

def vote_h1_regime(dec) -> Dict[str, Any]:
    """
    H1 regime voter:
      - If H1 flat is too high => NO vote (blocks chop)
      - If H1 strongly up/down => votes with that direction
      - If H1 extremely opposite to B1 direction => votes opposite (acts like a safety voter)
    """
    meta = getattr(dec, "meta", {}) or {}
    probs = meta.get("probs", {}) or {}
    h1 = probs.get("h1")

    if not isinstance(h1, dict):
        return {"name": "H1_REGIME", "allow": False, "direction": "NONE", "confidence": 0.0, "reason": "NO_H1", "meta": {}}

    flat = float(h1.get("flat", 0.0) or 0.0)
    up = float(h1.get("up", 0.0) or 0.0)
    dn = float(h1.get("down", 0.0) or 0.0)

    if flat >= H1_FLAT_BLOCK:
        return {
            "name": "H1_REGIME",
            "allow": False,
            "direction": "NONE",
            "confidence": 0.0,
            "reason": f"H1_FLAT_BLOCK flat={flat:.3f} >= {H1_FLAT_BLOCK:.2f}",
            "meta": {"h1": h1},
        }

    b1_dir = str(getattr(dec, "direction", "NONE")).upper()
    if b1_dir == "LONG" and dn >= H1_OPP_VETO:
        return {
            "name": "H1_REGIME",
            "allow": True,
            "direction": "SHORT",
            "confidence": float(dn),
            "reason": f"H1_OPP_VETO down={dn:.3f} vs B1_LONG",
            "meta": {"h1": h1},
        }
    if b1_dir == "SHORT" and up >= H1_OPP_VETO:
        return {
            "name": "H1_REGIME",
            "allow": True,
            "direction": "LONG",
            "confidence": float(up),
            "reason": f"H1_OPP_VETO up={up:.3f} vs B1_SHORT",
            "meta": {"h1": h1},
        }

    if up >= H1_STRONG:
        return {"name": "H1_REGIME", "allow": True, "direction": "LONG", "confidence": float(up), "reason": f"H1_UP_STRONG up={up:.3f}", "meta": {"h1": h1}}
    if dn >= H1_STRONG:
        return {"name": "H1_REGIME", "allow": True, "direction": "SHORT", "confidence": float(dn), "reason": f"H1_DOWN_STRONG down={dn:.3f}", "meta": {"h1": h1}}

    return {
        "name": "H1_REGIME",
        "allow": False,
        "direction": "NONE",
        "confidence": 0.0,
        "reason": "H1_NOT_STRONG",
        "meta": {"h1": h1},
    }
