from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Tuple

try:
    from risk.adaptive_thresholds import AdaptiveThresholds
except Exception:
    AdaptiveThresholds = None

BASE_MAX_SPREAD_ATR = 0.24


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _symbol_point(mt5, symbol: str) -> float:
    try:
        if hasattr(mt5, "_symbol_info"):
            info = mt5._symbol_info(symbol)
            p = float(getattr(info, "point", 0.0) or 0.0)
            if p > 0:
                return p
    except Exception:
        pass

    s = symbol.upper()
    return 0.001 if "JPY" in s else 0.00001


def _atr_floor_price(mt5, symbol: str) -> float:
    pt = _symbol_point(mt5, symbol)
    return 25.0 * pt


def _spread_atr_ok(mt5, symbol: str, spread: float, atr: float, *, cap: float) -> Tuple[bool, str, float]:
    spread = float(spread or 0.0)
    atr = float(atr or 0.0)

    atr_eff = max(atr, _atr_floor_price(mt5, symbol))
    ratio = (spread / atr_eff) if atr_eff > 0 else 999.0

    if ratio > float(cap):
        return False, (
            f"SPREAD_FILTER SPREAD_ATR_TOO_HIGH ratio={ratio:.3f} max={float(cap):.3f} "
            f"spread={spread:.6f} atr={atr:.6f} atr_eff={atr_eff:.6f}"
        ), ratio

    return True, "OK", ratio


def _session_spread_cap(now_utc: datetime, base: float) -> float:
    h = int(now_utc.hour)
    m = int(now_utc.minute)

    cap = float(base) + 0.01  # mild global loosen

    # rollover window (approx 21:45–23:15 UTC)
    if (h == 21 and m >= 45) or (h == 22) or (h == 23 and m <= 15):
        cap += 0.05
        return _clamp(cap, 0.16, 0.34)

    # Asia session (approx 00–06 UTC)
    if 0 <= h <= 6:
        cap += 0.02
        return _clamp(cap, 0.14, 0.32)

    # London/NY overlap (approx 13–16 UTC)
    if 13 <= h <= 16:
        cap -= 0.01
        return _clamp(cap, 0.14, 0.30)

    return _clamp(cap, 0.14, 0.32)


@dataclass
class SymbolHealthState:
    exec_rejects: int = 0
    exec_fills: int = 0
    spread_skips: int = 0
    last_spread_atr: float = 0.0


def run_live_loop(mt5, decide_fn, place_trade_fn, log_event, symbol_health_map) -> None:
    """
    mt5: your MT5 adapter
    decide_fn(symbol) -> decision (must contain allow, direction, gap/score_gap, meta['atr_m15'])
    place_trade_fn(symbol, decision) -> executes
    log_event(dict) -> logger
    symbol_health_map[symbol] -> SymbolHealthState
    """
    adaptive = AdaptiveThresholds(base_max_spread_atr=BASE_MAX_SPREAD_ATR) if AdaptiveThresholds else None

    while True:
        now = datetime.utcnow()
        symbols = list(symbol_health_map.keys())

        for symbol in symbols:
            st = symbol_health_map.setdefault(symbol, SymbolHealthState())

            dec = decide_fn(symbol)

            allow = bool(getattr(dec, "allow", False))
            direction = str(getattr(dec, "direction", "NONE") or "NONE").upper()

            gap = float(getattr(dec, "gap", None) or getattr(dec, "score_gap", None) or 0.0)

            atr = 0.0
            try:
                meta = getattr(dec, "meta", {}) or {}
                atr = float(meta.get("atr_m15", 0.0) or 0.0)
            except Exception:
                atr = 0.0

            if not allow or direction == "NONE":
                continue

            spread = float(mt5.get_spread(symbol) or 0.0)

            cap = _session_spread_cap(now, BASE_MAX_SPREAD_ATR)

            if adaptive is not None:
                ap = adaptive.params_for_symbol(st)
                cap = _clamp(float(ap.max_spread_atr), 0.14, 0.34)

            ok_sp, sp_reason, ratio = _spread_atr_ok(mt5, symbol, spread=spread, atr=float(atr), cap=cap)
            st.last_spread_atr = float(ratio)

            if not ok_sp:
                st.spread_skips += 1
                log_event({
                    "event_type": "SKIP_TRADE",
                    "symbol": symbol,
                    "direction": direction,
                    "allow": False,
                    "score_gap": gap,
                    "reason": sp_reason,
                })
                continue

            place_trade_fn(symbol, dec)

        mt5.sleep(1)
