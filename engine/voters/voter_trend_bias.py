from __future__ import annotations

from typing import Any, Dict


# Strong-bias threshold (prob must be >= this)
BIAS_STRONG = 0.90  # was likely too strict when requiring D1+H4 agreement


def _get_probs(dec: Any) -> Dict[str, Any]:
    # Try common locations
    if hasattr(dec, "probs") and isinstance(getattr(dec, "probs"), dict):
        return getattr(dec, "probs")
    meta = getattr(dec, "meta", None)
    if isinstance(meta, dict) and isinstance(meta.get("probs"), dict):
        return meta["probs"]
    # Sometimes decision_adapter stores on dec itself in a dict-like shape
    if isinstance(dec, dict) and isinstance(dec.get("probs"), dict):
        return dec["probs"]
    return {}


def _dir_from_probs(p: Dict[str, float], strong: float) -> tuple[str, float]:
    """
    Returns (dir, confidence) where dir in LONG/SHORT/NONE.
    LONG maps to up, SHORT maps to down.
    """
    if not isinstance(p, dict) or not p:
        return "NONE", 0.0
    up = float(p.get("up", 0.0) or 0.0)
    down = float(p.get("down", 0.0) or 0.0)

    if up >= strong and up > down:
        return "LONG", up
    if down >= strong and down > up:
        return "SHORT", down
    return "NONE", max(up, down)


def vote_trend_bias(dec: Any) -> Dict[str, Any]:
    """
    TREND_BIAS (fixed):
      - If base_dir is LONG/SHORT, we confirm when EITHER D1 or H4 strongly matches it.
      - If base_dir is NONE, we don't vote (unless you later want override-mode support).
    """
    base_dir = str(getattr(dec, "direction", "NONE")).upper()
    probs = _get_probs(dec)

    d1 = probs.get("d1", {}) if isinstance(probs, dict) else {}
    h4 = probs.get("h4", {}) if isinstance(probs, dict) else {}

    d1_dir, d1_conf = _dir_from_probs(d1, BIAS_STRONG)
    h4_dir, h4_conf = _dir_from_probs(h4, BIAS_STRONG)

    if base_dir not in ("LONG", "SHORT"):
        return {
            "name": "TREND_BIAS",
            "allow": False,
            "direction": "NONE",
            "confidence": 0.0,
            "reason": f"NO_BASE_DIR base_dir={base_dir}",
            "meta": {"d1": d1, "h4": h4},
        }

    # ✅ NEW LOGIC: allow if ANY strong TF matches base_dir
    d1_match = (d1_dir == base_dir)
    h4_match = (h4_dir == base_dir)

    if d1_match or h4_match:
        conf = max(d1_conf if d1_match else 0.0, h4_conf if h4_match else 0.0)
        return {
            "name": "TREND_BIAS",
            "allow": True,
            "direction": base_dir,
            "confidence": float(conf),
            "reason": f"TREND_OK base={base_dir} d1={d1_dir}({d1_conf:.3f}) h4={h4_dir}({h4_conf:.3f})",
            "meta": {"d1": d1, "h4": h4, "bias_strong": BIAS_STRONG},
        }

    return {
        "name": "TREND_BIAS",
        "allow": False,
        "direction": "NONE",
        "confidence": 0.0,
        "reason": f"NO_STRONG_BIAS base={base_dir} d1={d1_dir} h4={h4_dir}",
        "meta": {"d1": d1, "h4": h4, "bias_strong": BIAS_STRONG},
    }
