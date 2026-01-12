from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Tuple, Optional, List
from pathlib import Path
import csv
import os


@dataclass
class MemoryPatternConfig:
    """
    Blocks symbols temporarily when repeated execution failures happen.

    Reads journal/events.csv (best effort) and blocks if recent errors match.
    """
    enabled: bool = True

    # Where your event logger writes
    events_csv_path: str = "journal/events.csv"

    # How far back we look for failures
    lookback_minutes: int = 180

    # If we see >= N failures in lookback -> block
    min_failures_to_block: int = 1

    # Cooldown after failure, in minutes
    cooldown_minutes: int = 30

    # Which error phrases should trigger a block
    # (Keep this conservative; you can tune)
    block_phrases: tuple[str, ...] = (
        "no_tick",
        "no tick",
        "market closed",
        "autotrading disabled",
        "trade disabled",
        "invalid stops",
        "not enough money",
        "not enough margin",
        "off quotes",
        "requote",
        "no prices",
        "symbol not found",
        "no symbol info",
    )


class MemoryPatternStore:
    def __init__(self, cfg: MemoryPatternConfig):
        self.cfg = cfg
        self._path = Path(cfg.events_csv_path)

    def _parse_dt(self, s: str) -> Optional[datetime]:
        # Your CSV timestamps look like: 2025-12-23T14:25:09.562607+00:00
        try:
            # handle Z or offset
            if s.endswith("Z"):
                return datetime.fromisoformat(s.replace("Z", "+00:00"))
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except Exception:
            return None

    def _recent_failures(self, symbol: str) -> List[datetime]:
        """
        Return timestamps of failures matching block phrases for given symbol in lookback window.
        """
        if not self._path.exists():
            return []

        now = datetime.now(timezone.utc)
        lookback = now - timedelta(minutes=int(self.cfg.lookback_minutes))
        symbol = (symbol or "").strip()

        hits: List[datetime] = []
        phrases = tuple(p.lower() for p in self.cfg.block_phrases)

        # Read file safely
        try:
            with self._path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
                reader = csv.reader(f)
                # We don't assume headers; we just scan rows.
                for row in reader:
                    if not row or len(row) < 4:
                        continue

                    # Typical row format in your project:
                    # ts,event_type,symbol,side,allow,...,message/meta...
                    ts_raw = row[0]
                    sym = row[2] if len(row) > 2 else ""
                    if sym != symbol:
                        continue

                    dt = self._parse_dt(ts_raw)
                    if dt is None or dt < lookback:
                        continue

                    # Search all fields for known bad phrases
                    blob = " ".join(str(x) for x in row).lower()
                    if any(p in blob for p in phrases):
                        hits.append(dt)

        except Exception:
            return []

        return hits

    def is_allowed(self, symbol: str) -> Tuple[bool, str]:
        """
        Returns (ok, reason). Blocks if recent failure pattern exceeded.
        """
        if not self.cfg.enabled:
            return True, "MEMORY_OK:disabled"

        symbol = (symbol or "").strip()
        if not symbol:
            return False, "MEMORY_BLOCK:empty_symbol"

        hits = self._recent_failures(symbol)
        if not hits:
            return True, "MEMORY_OK"

        # If enough failures, block for cooldown window from most recent hit
        hits.sort()
        if len(hits) < int(self.cfg.min_failures_to_block):
            return True, f"MEMORY_OK:hits={len(hits)}"

        last = hits[-1]
        now = datetime.now(timezone.utc)
        cooldown = timedelta(minutes=int(self.cfg.cooldown_minutes))
        until = last + cooldown
        if now < until:
            remaining = int((until - now).total_seconds() // 60)
            return False, f"MEMORY_BLOCK:recent_failure cooldown_remaining_min={remaining}"

        return True, "MEMORY_OK:cooldown_expired"
