from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Tuple, Optional
import re


@dataclass
class SessionFilterConfig:
    """
    Simple session gate.

    Default behavior:
      - allow all symbols 24x5 (forex style)
      - block weekends by default
      - optionally restrict by sessions using UTC hours
    """
    enabled: bool = True

    # Weekend block (recommended)
    block_weekends: bool = True

    # If True, allow any time Mon-Fri (ignores sessions list)
    allow_24x5: bool = True

    # Optional session windows (UTC hour ranges), used only if allow_24x5=False
    # Example:
    # sessions_utc=[("tokyo", 0, 9), ("london", 7, 16), ("newyork", 12, 21)]
    sessions_utc: List[Tuple[str, int, int]] = field(default_factory=list)

    # Optional per-symbol overrides:
    # {"XAUUSDm": {"allow_24x5": True}, "US30": {"block_weekends": True}}
    overrides: Dict[str, Dict[str, object]] = field(default_factory=dict)

    # Normalize suffix (e.g., broker adds "m")
    normalize_symbol: bool = False
    normalize_suffix_regex: str = r"(m|\.m)$"


class SessionFilter:
    def __init__(self, cfg: SessionFilterConfig):
        self.cfg = cfg
        self._suffix_re = re.compile(cfg.normalize_suffix_regex, re.IGNORECASE)

    def _norm(self, sym: str) -> str:
        if not self.cfg.normalize_symbol:
            return sym
        return self._suffix_re.sub("", sym)

    def is_allowed(self, symbol: str) -> Tuple[bool, str]:
        """
        Returns (ok, reason). Reason is human-readable.
        """
        if not self.cfg.enabled:
            return True, "SESSION_OK:disabled"

        sym = symbol or ""
        if not sym:
            return False, "SESSION_BLOCK:empty_symbol"

        # Apply override config if present
        override = self.cfg.overrides.get(sym) or self.cfg.overrides.get(self._norm(sym)) or {}
        block_weekends = bool(override.get("block_weekends", self.cfg.block_weekends))
        allow_24x5 = bool(override.get("allow_24x5", self.cfg.allow_24x5))
        sessions_utc = override.get("sessions_utc", self.cfg.sessions_utc)

        now = datetime.now(timezone.utc)
        wd = now.weekday()  # Mon=0..Sun=6

        if block_weekends and wd >= 5:
            return False, "SESSION_BLOCK:weekend"

        if allow_24x5:
            return True, "SESSION_OK:24x5"

        # If sessions list empty and not 24x5, default allow
        if not sessions_utc:
            return True, "SESSION_OK:no_sessions_config"

        h = now.hour
        for name, start_h, end_h in sessions_utc:
            # inclusive start, exclusive end
            if start_h <= h < end_h:
                return True, f"SESSION_OK:{name}"

        return False, f"SESSION_BLOCK:out_of_session utc_hour={h}"
