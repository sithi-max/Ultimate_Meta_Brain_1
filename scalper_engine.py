from __future__ import annotations

"""
scalper_engine.py

IMPORTANT FIX:
- This module used to crash at import-time because it executed:
    DEFAULT_CFG = config.get_scalper_params()
  but your repo has BOTH a top-level config.py and a package config/,
  and neither guarantees get_scalper_params exists.

This version makes the module SAFE to import:
- No required config calls at import time
- Provides a small default cfg fallback
- Exposes a simple callable `get_signal(symbol, now_utc=None)` that voters can use

If you already had your own scalper functions below, you can keep them.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

# Try to import your config in a safe way
try:
    import config  # could be top-level config.py
except Exception:
    config = None


@dataclass
class ScalperCfg:
    min_confidence: float = 0.55
    # Add more defaults if you want later
    # e.g. max_spread: float = 0.0002


def get_default_cfg() -> ScalperCfg:
    """
    Return scalper cfg.
    If config.get_scalper_params exists, use it.
    Otherwise fallback to safe defaults.
    """
    if config is not None and hasattr(config, "get_scalper_params"):
        try:
            raw = config.get_scalper_params()
            # raw may be dict or object; normalize
            if isinstance(raw, dict):
                return ScalperCfg(
                    min_confidence=float(raw.get("min_confidence", 0.55)),
                )
            # object style
            mc = getattr(raw, "min_confidence", 0.55)
            return ScalperCfg(min_confidence=float(mc))
        except Exception:
            return ScalperCfg()
    return ScalperCfg()


def _normalize_direction(x: Any) -> str:
    s = str(x).strip().upper()
    if s in ("LONG", "BUY", "UP"):
        return "LONG"
    if s in ("SHORT", "SELL", "DOWN"):
        return "SHORT"
    return "NONE"


def _dummy_scalper_logic(symbol: str, now_utc: datetime, cfg: ScalperCfg) -> Tuple[str, float, str, Dict[str, Any]]:
    """
    Placeholder logic (so the engine is callable).
    Replace this with your real scalper logic later if needed.

    Return: (direction, confidence, reason, meta)
    """
    # For now: always no-trade
    return "NONE", 0.0, "SCALPER_PLACEHOLDER (no real logic wired)", {"symbol": symbol, "ts": now_utc.isoformat()}


def get_signal(symbol: str, now_utc: Optional[datetime] = None) -> Dict[str, Any]:
    """
    Standard callable for voter_scalper.
    Returns dict with: direction, confidence, allow, reason, meta
    """
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)

    cfg = get_default_cfg()

    direction, confidence, reason, meta = _dummy_scalper_logic(symbol, now_utc, cfg)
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


# Backward-compatible aliases (in case something imports these names)
signal = get_signal
decide = get_signal
decide_trade = get_signal
generate_signal = get_signal
