from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from config.symbols import BROKER_SUFFIX


@dataclass
class Vote:
    name: str
    allow: bool
    direction: str          # LONG / SHORT / NONE
    confidence: float       # 0..1-ish
    reason: str
    meta: Dict[str, Any]


def _strip_suffix(symbol: str) -> str:
    if BROKER_SUFFIX and symbol.endswith(BROKER_SUFFIX):
        return symbol[: -len(BROKER_SUFFIX)]
    return symbol


def _normalize_candidates(symbol: str) -> list[str]:
    """
    Try common variations so ensemble registry lookups don't fail because of suffix/case.
    """
    s = symbol.strip()
    core = _strip_suffix(s)
    cands = []
    for x in [s, core, s.lower(), core.lower(), s.upper(), core.upper()]:
        if x and x not in cands:
            cands.append(x)
    return cands


def _call_ensemble(symbol: str) -> Vote:
    """
    Calls the legacy ensemble engine safely.
    We try multiple symbol spellings (EURUSDm, EURUSD, eurusdm, eurusd, etc).
    """
    try:
        import ensemble_brain
    except Exception as e:
        return Vote(
            name="ENSEMBLE",
            allow=False,
            direction="NONE",
            confidence=0.0,
            reason=f"IMPORT_ERROR: {e}",
            meta={},
        )

    now_utc = datetime.now(timezone.utc)

    # Try to locate a callable function
    fn = None
    for cand in ("generate_ml_multi_tf_signal", "generate_signal", "get_signal"):
        if hasattr(ensemble_brain, cand):
            fn = getattr(ensemble_brain, cand)
            break

    if fn is None:
        return Vote(
            name="ENSEMBLE",
            allow=False,
            direction="NONE",
            confidence=0.0,
            reason="NO_ENTRYPOINT (missing generate_ml_multi_tf_signal)",
            meta={},
        )

    last_reason: Optional[str] = None

    for sym in _normalize_candidates(symbol):
        try:
            # Many legacy versions expect: (symbol, now_utc)
            out = fn(sym, now_utc=now_utc)  # keyword style first
        except TypeError:
            try:
                out = fn(sym, now_utc)       # positional fallback
            except Exception as e2:
                last_reason = f"CALL_ERROR {sym}: {e2}"
                continue
        except Exception as e:
            last_reason = f"CALL_ERROR {sym}: {e}"
            continue

        # If ensemble prints "No registry entry", it often still returns None/empty.
        if out is None:
            last_reason = f"NO_SIGNAL (None) sym={sym}"
            continue

        # Try to interpret output in a flexible way:
        # Accept dict-like with keys: direction/confidence/allow/reason
        if isinstance(out, dict):
            direction = str(out.get("direction", "NONE")).upper()
            allow = bool(out.get("allow", False)) and direction in ("LONG", "SHORT")
            conf = float(out.get("confidence", 0.0) or 0.0)
            reason = str(out.get("reason", ""))
            meta = dict(out)
        else:
            # Unknown type, treat as no-signal but keep meta
            direction = "NONE"
            allow = False
            conf = 0.0
            reason = f"UNSUPPORTED_OUTPUT_TYPE type={type(out)}"
            meta = {"raw": repr(out)}

        # If it didn't allow a trade, make sure reason reflects that
        if not allow and not reason:
            reason = "NO_SIGNAL"

        return Vote(
            name="ENSEMBLE",
            allow=allow,
            direction=direction if allow else "NONE",
            confidence=conf if allow else 0.0,
            reason=reason if reason else "NO_SIGNAL",
            meta=meta,
        )

    return Vote(
        name="ENSEMBLE",
        allow=False,
        direction="NONE",
        confidence=0.0,
        reason=last_reason or "NO_SIGNAL (all symbol candidates failed)",
        meta={"symbol": symbol, "ts": now_utc.isoformat()},
    )


def vote_ensemble(symbol: str) -> Dict[str, Any]:
    v = _call_ensemble(symbol)
    return {
        "name": v.name,
        "allow": v.allow,
        "direction": v.direction,
        "confidence": v.confidence,
        "reason": v.reason,
        "meta": v.meta,
    }
