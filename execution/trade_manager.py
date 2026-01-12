from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
import json
import time
import math

from execution.exit_engine import ExitEngineConfig, compute_ladder_sl_r, should_time_decay_exit, should_mfe_drawdown_exit, now_ts

# MT5 connection (best effort)
try:
    from data_pipeline.mt5_connection import mt5
except Exception:
    mt5 = None


def _pip_size_from_digits(digits: int, point: float) -> float:
    # Typical FX: digits=5 -> pip=0.0001 (10 points); digits=3 -> pip=0.01 (10 points)
    if digits in (3, 5):
        return point * 10.0
    return point


def _safe_float(x, default=0.0) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


@dataclass
class TradeManagerConfig:
    magic: int = 20260101
    state_path: str = "runtime/trade_state.json"

    # Initial protection if order opens without SL/TP
    atr_tf: int = 15  # minutes (M15)
    atr_period: int = 14
    atr_sl_mult: float = 2.0
    min_sl_pips: float = 10.0

    # Optional "hard TP" at entry (can be None). Ladder uses SL anyway.
    set_initial_tp: bool = False
    tp_rr: float = 2.0  # TP = entry +/- tp_rr * R (if enabled)

    # How often to manage positions
    manage_every_seconds: int = 3

    # Portfolio governors
    max_positions_total: int = 6
    max_positions_per_currency: int = 2
    max_risk_per_currency_r: float = 1.5  # approximate using R per position


@dataclass
class TradeState:
    # Stored per position ticket
    ticket: int
    symbol: str
    side: str  # "LONG" or "SHORT"
    entry: float
    r: float
    opened_ts: float
    mfe_r: float = 0.0
    mae_r: float = 0.0


class TradeManager:
    def __init__(self, cfg: TradeManagerConfig, exit_cfg: ExitEngineConfig):
        self.cfg = cfg
        self.exit_cfg = exit_cfg
        self._state_file = Path(cfg.state_path)
        self._state: Dict[str, Any] = _load_json(self._state_file, default={"positions": {}, "last_manage_ts": 0.0})

    # ----------------------------
    # State helpers
    # ----------------------------
    def _pos_key(self, ticket: int) -> str:
        return str(ticket)

    def _get_pos_state(self, ticket: int) -> Optional[TradeState]:
        d = self._state.get("positions", {}).get(self._pos_key(ticket))
        if not d:
            return None
        try:
            return TradeState(
                ticket=int(d["ticket"]),
                symbol=str(d["symbol"]),
                side=str(d["side"]),
                entry=float(d["entry"]),
                r=float(d["r"]),
                opened_ts=float(d["opened_ts"]),
                mfe_r=float(d.get("mfe_r", 0.0)),
                mae_r=float(d.get("mae_r", 0.0)),
            )
        except Exception:
            return None

    def _set_pos_state(self, st: TradeState) -> None:
        self._state.setdefault("positions", {})[self._pos_key(st.ticket)] = {
            "ticket": st.ticket,
            "symbol": st.symbol,
            "side": st.side,
            "entry": st.entry,
            "r": st.r,
            "opened_ts": st.opened_ts,
            "mfe_r": st.mfe_r,
            "mae_r": st.mae_r,
        }

    def _drop_pos_state(self, ticket: int) -> None:
        self._state.get("positions", {}).pop(self._pos_key(ticket), None)

    def _flush(self) -> None:
        _save_json(self._state_file, self._state)

    # ----------------------------
    # ATR helpers
    # ----------------------------
    def _compute_atr_points(self, symbol: str) -> Optional[float]:
        """
        Returns ATR in price units (not pips) using MT5 rates.
        """
        if mt5 is None:
            return None

        tf_map = {
            1: mt5.TIMEFRAME_M1,
            5: mt5.TIMEFRAME_M5,
            15: mt5.TIMEFRAME_M15,
            30: mt5.TIMEFRAME_M30,
            60: mt5.TIMEFRAME_H1,
        }
        tf = tf_map.get(int(self.cfg.atr_tf), mt5.TIMEFRAME_M15)

        n = max(self.cfg.atr_period + 50, 200)
        rates = mt5.copy_rates_from_pos(symbol, tf, 0, n)
        if rates is None or len(rates) < self.cfg.atr_period + 2:
            return None

        # ATR classic
        trs: List[float] = []
        prev_close = float(rates[0]["close"])
        for i in range(1, len(rates)):
            high = float(rates[i]["high"])
            low = float(rates[i]["low"])
            close = float(rates[i]["close"])
            tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
            trs.append(tr)
            prev_close = close

        p = self.cfg.atr_period
        if len(trs) < p:
            return None
        atr = sum(trs[-p:]) / float(p)
        return float(atr)

    # ----------------------------
    # MT5 Position helpers
    # ----------------------------
    def _positions(self):
        if mt5 is None:
            return []
        pos = mt5.positions_get()
        if pos is None:
            return []
        return list(pos)

    def _is_our_position(self, p) -> bool:
        try:
            return int(getattr(p, "magic", 0)) == int(self.cfg.magic)
        except Exception:
            return False

    def _pos_side(self, p) -> str:
        # In MT5: type=0 BUY, type=1 SELL
        t = int(getattr(p, "type", 0))
        return "LONG" if t == 0 else "SHORT"

    def _pos_price(self, p) -> float:
        return float(getattr(p, "price_open", 0.0))

    def _pos_sl(self, p) -> float:
        return float(getattr(p, "sl", 0.0))

    def _pos_tp(self, p) -> float:
        return float(getattr(p, "tp", 0.0))

    def _pos_volume(self, p) -> float:
        return float(getattr(p, "volume", 0.0))

    def _pos_symbol(self, p) -> str:
        return str(getattr(p, "symbol", ""))

    def _pos_ticket(self, p) -> int:
        return int(getattr(p, "ticket", 0))

    # ----------------------------
    # SL/TP Modification
    # ----------------------------
    def _modify_sltp(self, ticket: int, symbol: str, sl: float, tp: float) -> Tuple[bool, str]:
        if mt5 is None:
            return False, "MT5_NOT_AVAILABLE"

        req = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": int(ticket),
            "symbol": symbol,
            "sl": float(sl),
            "tp": float(tp),
            "magic": int(self.cfg.magic),
            "comment": "UMB_EXIT_ENGINE",
        }
        res = mt5.order_send(req)
        if res is None:
            return False, "SLTP_SEND_NONE"
        ret = int(getattr(res, "retcode", -1))
        if ret == 10009:
            return True, ""
        return False, str(getattr(res, "comment", f"retcode={ret}"))

    # ----------------------------
    # Portfolio / currency filters
    # ----------------------------
    def _currencies(self, symbol: str) -> Tuple[str, str]:
        # Works for "EURUSDm" too -> take first 6 letters
        s = symbol.replace(".", "")
        core = s[:6]
        if len(core) < 6:
            return ("UNK", "UNK")
        return (core[:3].upper(), core[3:6].upper())

    def _apply_portfolio_governor(self, positions: List[Any]) -> List[Any]:
        """
        If you have too many correlated positions, keep best by MFE and close the worst.
        We implement soft blocking by returning only positions allowed to remain.
        """
        # Hard cap total positions
        if len(positions) <= self.cfg.max_positions_total:
            return positions

        # Sort by stored MFE (higher survives)
        def key(p):
            st = self._get_pos_state(self._pos_ticket(p))
            return float(st.mfe_r) if st else 0.0

        positions_sorted = sorted(positions, key=key, reverse=True)
        return positions_sorted[: self.cfg.max_positions_total]

    # ----------------------------
    # Ensure initial SL exists
    # ----------------------------
    def _ensure_initial_protection(self, p) -> None:
        symbol = self._pos_symbol(p)
        ticket = self._pos_ticket(p)
        side = self._pos_side(p)
        entry = self._pos_price(p)

        sl = self._pos_sl(p)
        tp = self._pos_tp(p)

        if sl and sl > 0:
            # Already protected
            if self._get_pos_state(ticket) is None:
                r = abs(entry - sl)
                if r > 0:
                    self._set_pos_state(TradeState(
                        ticket=ticket, symbol=symbol, side=side,
                        entry=entry, r=r, opened_ts=now_ts(),
                    ))
            return

        # Compute ATR-based SL distance
        info = mt5.symbol_info(symbol) if mt5 else None
        if info is None:
            return
        point = float(getattr(info, "point", 0.0))
        digits = int(getattr(info, "digits", 5))
        pip = _pip_size_from_digits(digits, point)

        atr = self._compute_atr_points(symbol)
        if atr is None or atr <= 0:
            sl_dist = max(self.cfg.min_sl_pips * pip, self.exit_cfg.min_sl_distance_points * point)
        else:
            sl_dist = max(atr * float(self.cfg.atr_sl_mult), self.cfg.min_sl_pips * pip)

        if side == "LONG":
            new_sl = entry - sl_dist
            new_tp = tp
            if self.cfg.set_initial_tp:
                new_tp = entry + (self.cfg.tp_rr * sl_dist)
        else:
            new_sl = entry + sl_dist
            new_tp = tp
            if self.cfg.set_initial_tp:
                new_tp = entry - (self.cfg.tp_rr * sl_dist)

        ok, err = self._modify_sltp(ticket, symbol, new_sl, new_tp if new_tp else 0.0)
        if ok:
            r = abs(entry - new_sl)
            self._set_pos_state(TradeState(
                ticket=ticket, symbol=symbol, side=side,
                entry=entry, r=r, opened_ts=now_ts(),
            ))

    # ----------------------------
    # Core manage loop
    # ----------------------------
    def manage(self) -> Dict[str, Any]:
        """
        Called repeatedly.
        - Ensures SL exists for new positions
        - Updates MFE/MAE in R
        - Applies exit governors
        - Updates trailing SL by ladder
        """
        if mt5 is None:
            return {"ok": False, "error": "MT5_NOT_AVAILABLE"}

        ts = now_ts()
        last = float(self._state.get("last_manage_ts", 0.0))
        if ts - last < float(self.cfg.manage_every_seconds):
            return {"ok": True, "skipped": True}

        self._state["last_manage_ts"] = ts

        positions = [p for p in self._positions() if self._is_our_position(p)]
        # portfolio governor (keep only allowed survivors for management priority)
        positions = self._apply_portfolio_governor(positions)

        updated = 0
        exited = 0
        errors: List[str] = []

        for p in positions:
            symbol = self._pos_symbol(p)
            ticket = self._pos_ticket(p)
            side = self._pos_side(p)
            entry = self._pos_price(p)

            # Ensure SL exists + initialize state
            self._ensure_initial_protection(p)
            st = self._get_pos_state(ticket)
            if st is None or st.r <= 0:
                continue

            tick = mt5.symbol_info_tick(symbol)
            if tick is None:
                continue

            bid = float(getattr(tick, "bid", 0.0))
            ask = float(getattr(tick, "ask", 0.0))
            mid = (bid + ask) / 2.0 if bid > 0 and ask > 0 else (bid or ask)

            # profit in price units
            if side == "LONG":
                pnl = mid - entry
            else:
                pnl = entry - mid

            current_r = pnl / st.r
            st.mfe_r = max(st.mfe_r, current_r)
            st.mae_r = min(st.mae_r, current_r)

            open_seconds = ts - st.opened_ts

            # Governor: time decay exit
            if should_time_decay_exit(open_seconds, st.mfe_r, self.exit_cfg):
                # Close by market
                ok, err = self._close_position_market(p)
                if ok:
                    exited += 1
                    self._drop_pos_state(ticket)
                    continue
                errors.append(f"{symbol} time_decay_close_fail: {err}")

            # Governor: MFE drawdown exit
            if should_mfe_drawdown_exit(st.mfe_r, current_r, self.exit_cfg):
                ok, err = self._close_position_market(p)
                if ok:
                    exited += 1
                    self._drop_pos_state(ticket)
                    continue
                errors.append(f"{symbol} mfe_dd_close_fail: {err}")

            # Ladder SL update
            desired_sl_r = compute_ladder_sl_r(st.mfe_r, self.exit_cfg)
            if desired_sl_r is not None:
                current_sl = self._pos_sl(p)
                current_tp = self._pos_tp(p)

                if side == "LONG":
                    new_sl = st.entry + (desired_sl_r * st.r)
                    # Never loosen SL
                    if current_sl and current_sl > 0:
                        new_sl = max(new_sl, current_sl)
                else:
                    new_sl = st.entry - (desired_sl_r * st.r)
                    if current_sl and current_sl > 0:
                        new_sl = min(new_sl, current_sl)

                # Respect minimum stop distance
                info = mt5.symbol_info(symbol)
                if info is not None:
                    point = float(getattr(info, "point", 0.0))
                    if point > 0:
                        # minimal sanity clamp
                        if side == "LONG":
                            new_sl = min(new_sl, mid - self.exit_cfg.min_sl_distance_points * point)
                        else:
                            new_sl = max(new_sl, mid + self.exit_cfg.min_sl_distance_points * point)

                ok, err = self._modify_sltp(ticket, symbol, new_sl, current_tp if current_tp else 0.0)
                if not ok:
                    errors.append(f"{symbol} sl_update_fail: {err}")
                else:
                    updated += 1

            # Save state
            self._set_pos_state(st)

        self._flush()
        return {"ok": True, "positions": len(positions), "sl_updates": updated, "exits": exited, "errors": errors}

    # ----------------------------
    # Close helper (market close)
    # ----------------------------
    def _close_position_market(self, p) -> Tuple[bool, str]:
        if mt5 is None:
            return False, "MT5_NOT_AVAILABLE"

        symbol = self._pos_symbol(p)
        ticket = self._pos_ticket(p)
        side = self._pos_side(p)
        volume = self._pos_volume(p)

        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            return False, "NO_TICK"

        if side == "LONG":
            order_type = mt5.ORDER_TYPE_SELL
            price = float(getattr(tick, "bid", 0.0))
        else:
            order_type = mt5.ORDER_TYPE_BUY
            price = float(getattr(tick, "ask", 0.0))

        req = {
            "action": mt5.TRADE_ACTION_DEAL,
            "position": int(ticket),
            "symbol": symbol,
            "volume": float(volume),
            "type": int(order_type),
            "price": float(price),
            "deviation": 20,
            "magic": int(self.cfg.magic),
            "comment": "UMB_EXIT_CLOSE",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        res = mt5.order_send(req)
        if res is None:
            return False, "CLOSE_SEND_NONE"
        ret = int(getattr(res, "retcode", -1))
        if ret == 10009:
            return True, ""
        return False, str(getattr(res, "comment", f"retcode={ret}"))