from __future__ import annotations

from typing import Any, Dict

M1_MIN = 0.25
M5_MIN = 0.32

# ✅ your requested rule
HIGH_GAP_BYPASS = 1.20


def _get_probs(dec: Any) -> Dict[str, Any]:
    if hasattr(dec, "probs") and isinstance(getattr(dec, "probs"), dict):
        return getattr(dec, "probs")
    meta = getattr(dec, "meta", None)
    if isinstance(meta, dict) and isinstance(meta.get("probs"), dict):
        return meta["probs"]
    if isinstance(dec, dict) and isinstance(dec.get("probs"), dict):
        return dec["probs"]
    return {}


def _get_gap(dec: Any) -> float:
    for k in ("gap", "score_gap"):
        try:
            v = getattr(dec, k, None)
            if v is not None:
                return float(v or 0.0)
        except Exception:
            pass

    # sometimes stored inside meta
    meta = getattr(dec, "meta", None)
    if isinstance(meta, dict):
        try:
            return float(meta.get("score_gap", 0.0) or 0.0)
        except Exception:
            return 0.0

    return 0.0


def vote_micro_timing(dec: Any) -> Dict[str, Any]:
    base_dir = str(getattr(dec, "direction", "NONE")).upper()
    probs = _get_probs(dec)
    gap = _get_gap(dec)

    m1 = probs.get("m1", {}) if isinstance(probs, dict) else {}
    m5 = probs.get("m5", {}) if isinstance(probs, dict) else {}

    if base_dir not in ("LONG", "SHORT"):
        return {
            "name": "MICRO_TIMING",
            "allow": False,
            "direction": "NONE",
            "confidence": 0.0,
            "reason": f"NO_BASE_DIR base_dir={base_dir}",
            "meta": {"m1": m1, "m5": m5},
        }

    if base_dir == "LONG":
        m1_v = float(m1.get("up", 0.0) or 0.0)
        m5_v = float(m5.get("up", 0.0) or 0.0)
        conf = float(min(m1_v, m5_v))
        ok = (m1_v >= M1_MIN) and (m5_v >= M5_MIN)

        if ok:
            return {
                "name": "MICRO_TIMING",
                "allow": True,
                "direction": "LONG",
                "confidence": conf,
                "reason": f"MICRO_LONG_OK m1_up={m1_v:.3f} m5_up={m5_v:.3f}",
                "meta": {"m1": m1, "m5": m5, "M1_MIN": M1_MIN, "M5_MIN": M5_MIN},
            }

        if gap >= HIGH_GAP_BYPASS:
            return {
                "name": "MICRO_TIMING",
                "allow": True,
                "direction": "LONG",
                "confidence": max(conf, 0.0001),
                "reason": (
                    f"MICRO_BYPASS_HIGH_GAP gap={gap:.3f} "
                    f"m1_up={m1_v:.3f} m5_up={m5_v:.3f} need>={M1_MIN}/{M5_MIN}"
                ),
                "meta": {"m1": m1, "m5": m5, "HIGH_GAP_BYPASS": HIGH_GAP_BYPASS, "M1_MIN": M1_MIN, "M5_MIN": M5_MIN},
            }

        return {
            "name": "MICRO_TIMING",
            "allow": False,
            "direction": "NONE",
            "confidence": 0.0,
            "reason": f"NO_MICRO_CONFIRM base=LONG m1_up={m1_v:.3f} m5_up={m5_v:.3f} need>={M1_MIN}/{M5_MIN}",
            "meta": {"m1": m1, "m5": m5, "M1_MIN": M1_MIN, "M5_MIN": M5_MIN},
        }

    # SHORT
    m1_v = float(m1.get("down", 0.0) or 0.0)
    m5_v = float(m5.get("down", 0.0) or 0.0)
    conf = float(min(m1_v, m5_v))
    ok = (m1_v >= M1_MIN) and (m5_v >= M5_MIN)

    if ok:
        return {
            "name": "MICRO_TIMING",
            "allow": True,
            "direction": "SHORT",
            "confidence": conf,
            "reason": f"MICRO_SHORT_OK m1_down={m1_v:.3f} m5_down={m5_v:.3f}",
            "meta": {"m1": m1, "m5": m5, "M1_MIN": M1_MIN, "M5_MIN": M5_MIN},
        }

    if gap >= HIGH_GAP_BYPASS:
        return {
            "name": "MICRO_TIMING",
            "allow": True,
            "direction": "SHORT",
            "confidence": max(conf, 0.0001),
            "reason": (
                f"MICRO_BYPASS_HIGH_GAP gap={gap:.3f} "
                f"m1_down={m1_v:.3f} m5_down={m5_v:.3f} need>={M1_MIN}/{M5_MIN}"
            ),
            "meta": {"m1": m1, "m5": m5, "HIGH_GAP_BYPASS": HIGH_GAP_BYPASS, "M1_MIN": M1_MIN, "M5_MIN": M5_MIN},
        }

    return {
        "name": "MICRO_TIMING",
        "allow": False,
        "direction": "NONE",
        "confidence": 0.0,
        "reason": f"NO_MICRO_CONFIRM base=SHORT m1_down={m1_v:.3f} m5_down={m5_v:.3f} need>={M1_MIN}/{M5_MIN}",
        "meta": {"m1": m1, "m5": m5, "M1_MIN": M1_MIN, "M5_MIN": M5_MIN},
    }
