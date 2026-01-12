from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone, timedelta
from typing import Dict, Tuple


RUNTIME_DIR = os.path.join("data", "runtime")
STATE_FILE = os.path.join(RUNTIME_DIR, "symbol_state.json")
DISABLED_FILE = os.path.join(RUNTIME_DIR, "disabled_symbols.json")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_iso(dt: datetime | None = None) -> str:
    return (dt or _utc_now()).isoformat()


def _parse_utc_iso(s: str) -> datetime | None:
    try:
        if not s:
            return None
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _ensure_dir() -> None:
    os.makedirs(RUNTIME_DIR, exist_ok=True)


@dataclass
class SymbolStats:
    symbol: str

    trades: int = 0
    wins: int = 0
    losses: int = 0
    consecutive_losses: int = 0

    avg_r: float = 0.0

    exec_rejects: int = 0
    spread_filter_skips: int = 0
    last_spread_atr: float = 0.0

    disabled: bool = False
    disabled_reason: str = ""
    disabled_at_utc: str = ""
    disable_until_utc: str = ""

    updated_at_utc: str = field(default_factory=lambda: _utc_iso())


class SymbolHealth:
    """
    Symbol health tracking + persistent auto-disable (with cooldown).

    NOTE: Spread skip logic is intentionally *less aggressive* now:
      - it decays when conditions improve
      - it disables only after MANY skips
    """

    def __init__(
        self,
        *,
        # performance judgement
        min_trades_before_judge: int = 3,
        max_consecutive_losses: int = 3,
        min_winrate_after_n: float = 0.33,
        min_avg_r_after_n: float = -0.30,
        # stability judgement
        max_exec_rejects: int = 5,

        # Spread skip tolerance:
        # Old default 20 could still disable too much if your cap is strict.
        # This new default lets the filter work without killing symbols.
        max_spread_skips: int = 40,

        # cooldown defaults
        cooldown_minutes_exec: int = 180,    # 3 hours
        cooldown_minutes_spread: int = 30,   # was 120; too long for spread spikes
        cooldown_minutes_perf: int = 720,    # 12 hours
        cooldown_minutes_manual: int = 1440, # 24 hours
    ):
        self.min_trades_before_judge = int(min_trades_before_judge)
        self.max_consecutive_losses = int(max_consecutive_losses)
        self.min_winrate_after_n = float(min_winrate_after_n)
        self.min_avg_r_after_n = float(min_avg_r_after_n)

        self.max_exec_rejects = int(max_exec_rejects)
        self.max_spread_skips = int(max_spread_skips)

        self.cooldown_minutes_exec = int(cooldown_minutes_exec)
        self.cooldown_minutes_spread = int(cooldown_minutes_spread)
        self.cooldown_minutes_perf = int(cooldown_minutes_perf)
        self.cooldown_minutes_manual = int(cooldown_minutes_manual)

        self.stats: Dict[str, SymbolStats] = {}
        self._load()

    # ---------------- persistence ----------------
    def _load(self) -> None:
        _ensure_dir()

        if os.path.exists(STATE_FILE):
            try:
                raw = json.load(open(STATE_FILE, "r", encoding="utf-8")) or {}
                for sym, d in raw.items():
                    if isinstance(d, dict):
                        self.stats[sym] = SymbolStats(**d)
            except Exception:
                self.stats = {}

        if os.path.exists(DISABLED_FILE):
            try:
                disabled = json.load(open(DISABLED_FILE, "r", encoding="utf-8")) or {}
                for sym, info in disabled.items():
                    st = self.stats.get(sym) or SymbolStats(symbol=sym)
                    st.disabled = True
                    st.disabled_reason = str((info or {}).get("reason", "DISABLED"))
                    st.disabled_at_utc = str((info or {}).get("disabled_at_utc", st.disabled_at_utc or _utc_iso()))
                    st.disable_until_utc = str((info or {}).get("disable_until_utc", st.disable_until_utc or ""))
                    st.updated_at_utc = _utc_iso()
                    self.stats[sym] = st
            except Exception:
                pass

    def _save(self) -> None:
        _ensure_dir()

        try:
            json.dump({k: asdict(v) for k, v in self.stats.items()}, open(STATE_FILE, "w", encoding="utf-8"), indent=2)
        except Exception:
            pass

        disabled = {}
        for sym, st in self.stats.items():
            if st.disabled:
                disabled[sym] = {
                    "reason": st.disabled_reason,
                    "disabled_at_utc": st.disabled_at_utc,
                    "disable_until_utc": st.disable_until_utc,
                }
        try:
            json.dump(disabled, open(DISABLED_FILE, "w", encoding="utf-8"), indent=2)
        except Exception:
            pass

    # ---------------- API ----------------
    def get(self, symbol: str) -> SymbolStats:
        if symbol not in self.stats:
            self.stats[symbol] = SymbolStats(symbol=symbol)
        return self.stats[symbol]

    def is_disabled(self, symbol: str) -> Tuple[bool, str]:
        st = self.get(symbol)
        if not st.disabled:
            return False, "OK"

        until = _parse_utc_iso(st.disable_until_utc)
        if until is not None and _utc_now() >= until:
            st.disabled = False
            st.disabled_reason = ""
            st.disabled_at_utc = ""
            st.disable_until_utc = ""
            st.updated_at_utc = _utc_iso()
            self._save()
            return False, "COOLDOWN_EXPIRED"

        reason = st.disabled_reason or "DISABLED"
        if until is not None:
            reason = f"{reason} until={st.disable_until_utc}"
        return True, reason

    def disable(self, symbol: str, reason: str) -> None:
        st = self.get(symbol)
        if st.disabled:
            return
        st.disabled = True
        st.disabled_reason = str(reason)
        st.disabled_at_utc = _utc_iso()
        st.disable_until_utc = ""
        st.updated_at_utc = _utc_iso()
        self._save()

    def disable_for(self, symbol: str, reason: str, *, minutes: int | None = None) -> None:
        st = self.get(symbol)

        mins = self.cooldown_minutes_manual if minutes is None else int(minutes)
        until = _utc_now() + timedelta(minutes=mins)

        st.disabled = True
        st.disabled_reason = str(reason)
        st.disabled_at_utc = _utc_iso()
        st.disable_until_utc = _utc_iso(until)
        st.updated_at_utc = _utc_iso()
        self._save()

    def enable(self, symbol: str) -> None:
        st = self.get(symbol)
        st.disabled = False
        st.disabled_reason = ""
        st.disabled_at_utc = ""
        st.disable_until_utc = ""
        st.updated_at_utc = _utc_iso()
        self._save()

    # ---------------- hooks ----------------
    def on_spread_skip(self, symbol: str, spread_atr_ratio: float) -> None:
        """
        Spread skip counter with decay:
          - if ratio is not crazy, we reduce skips slowly over time (prevents permanent punishment)
        """
        st = self.get(symbol)
        ratio = float(spread_atr_ratio)
        st.last_spread_atr = ratio

        # Increment
        st.spread_filter_skips += 1

        # DECAY: if ratio isn't terrible, reduce the counter a bit
        # This stops one bad hour from disabling a symbol all day.
        if ratio < 0.12:
            st.spread_filter_skips = max(0, st.spread_filter_skips - 1)
        elif ratio < 0.16:
            st.spread_filter_skips = max(0, st.spread_filter_skips - 0)  # keep as-is

        st.updated_at_utc = _utc_iso()

        if st.spread_filter_skips >= self.max_spread_skips:
            self.disable_for(
                symbol,
                f"TOO_MANY_SPREAD_SKIPS skips={st.spread_filter_skips} last_ratio={ratio:.3f}",
                minutes=self.cooldown_minutes_spread,
            )
        else:
            self._save()

    def on_exec_reject(self, symbol: str, reason: str) -> None:
        st = self.get(symbol)
        st.exec_rejects += 1
        st.updated_at_utc = _utc_iso()

        if st.exec_rejects >= self.max_exec_rejects:
            self.disable_for(
                symbol,
                f"TOO_MANY_EXEC_REJECTS rejects={st.exec_rejects} last={reason}",
                minutes=self.cooldown_minutes_exec,
            )
        else:
            self._save()

    def on_trade_closed(self, symbol: str, *, net_profit: float) -> None:
        st = self.get(symbol)

        st.trades += 1

        win = float(net_profit) > 0.0
        if win:
            st.wins += 1
            st.consecutive_losses = 0
            r = +1.0
        else:
            st.losses += 1
            st.consecutive_losses += 1
            r = -1.0

        n = float(st.trades)
        st.avg_r = float((st.avg_r * (n - 1.0) + r) / max(n, 1.0))
        st.updated_at_utc = _utc_iso()

        if st.consecutive_losses >= self.max_consecutive_losses:
            self.disable_for(symbol, f"CONSECUTIVE_LOSSES {st.consecutive_losses}", minutes=self.cooldown_minutes_perf)
            return

        if st.trades >= self.min_trades_before_judge:
            winrate = st.wins / max(st.trades, 1)
            if (winrate < self.min_winrate_after_n) and (st.avg_r <= self.min_avg_r_after_n):
                self.disable_for(
                    symbol,
                    f"BAD_EDGE trades={st.trades} winrate={winrate:.2f} avg_r={st.avg_r:.2f}",
                    minutes=self.cooldown_minutes_perf,
                )
                return

        self._save()
