from __future__ import annotations

"""
swing_engine.py

FIX:
- Stop crashing at import-time due to:
    DEFAULT_CFG = config.get_swing_params()
- Provide safe defaults if config.get_swing_params doesn't exist
- Expose a callable `get_signal(symbol, now_utc=None)` for voter_swing

Right now this returns NONE as a placeholder so the vote pipeline can run.
Later we will wire real swing logic into `_dummy_swing_logic`.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

try:
    import config  # could be top-level config.py
except Exception:
    config = None


@dataclass
class SwingCfg:
    min_confidence: float = 0.55
    # Add more knobs later if needed


def get_default_cfg() -> SwingCfg:
    if config is not None and hasattr(config, "get_swing_params"):
        try:
            raw = config.get_swing_params()
            if isinstance(raw, dict):
                return SwingCfg(
                    min_confidence=float(raw.get("min_confidence", 0.55)),
                )
            mc = getattr(raw, "min_confidence", 0.55)
            return SwingCfg(min_confidence=float(mc))
        except Exception:
            return SwingCfg()
    return SwingCfg()


def _normalize_direction(x: Any) -> str:
    s = str(x).strip().upper()
    if s in ("LONG", "BUY", "UP"):
        return "LONG"
    if s in ("SHORT", "SELL", "DOWN"):
        return "SHORT"
    return "NONE"


def _dummy_swing_logic(symbol: str, now_utc: datetime, cfg: SwingCfg) -> Tuple[str, float, str, Dict[str, Any]]:
    """
    Placeholder swing logic.
    Replace later with your real swing logic if needed.
    """
    return "NONE", 0.0, "SWING_PLACEHOLDER (no real logic wired)", {"symbol": symbol, "ts": now_utc.isoformat()}


def get_signal(symbol: str, now_utc: Optional[datetime] = None) -> Dict[str, Any]:
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)

    cfg = get_default_cfg()

    direction, confidence, reason, meta = _dummy_swing_logic(symbol, now_utc, cfg)
    direction = _normalize_direction(direction)
    confidence = float(confidence or 0.0)

    allow = direction in ("LONG", "SHORT") and confidence >= float(cfg.min_confidence)

    return {
        "direction": direction,
        "confidence": confidence,
        "allow": allow,
        "reason": reason,
        "meta": {"cfg": cfg.__dict__, **(meta or {})},
    }


# Backward-compatible aliases
signal = get_signal
decide = get_signal
decide_trade = get_signal
generate_signal = get_signal
