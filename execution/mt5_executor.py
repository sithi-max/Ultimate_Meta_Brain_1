from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Any, List, Dict, Tuple

import pandas as pd
import MetaTrader5 as mt5


@dataclass
class MT5Config:
    login: int
    password: str
    server: str


class MT5Executor:
    def __init__(self, cfg: MT5Config, *, magic: int = 240549, comment: str = "UMB"):
        self.cfg = cfg
        self.magic = int(magic)
        self.comment = str(comment)

    def connect(self) -> None:
        if not mt5.initialize():
            raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
        ok = mt5.login(self.cfg.login, password=self.cfg.password, server=self.cfg.server)
        if not ok:
            raise RuntimeError(f"MT5 login failed: {mt5.last_error()}")

    def ensure_symbol(self, symbol: str) -> bool:
        info = mt5.symbol_info(symbol)
        if info is None:
            return False
        if not info.visible:
            if not mt5.symbol_select(symbol, True):
                return False
        return True

    def can_trade_symbol(self, symbol: str) -> Tuple[bool, str]:
        info = mt5.symbol_info(symbol)
        if info is None:
            return False, "NO_SYMBOL_INFO"
        trade_mode = int(getattr(info, "trade_mode", 0) or 0)
        if trade_mode == 0:
            return False, "TRADE_DISABLED"
        return True, "OK"

    def _symbol_info(self, symbol: str):
        info = mt5.symbol_info(symbol)
        if info is None:
            raise RuntimeError(f"symbol_info None for {symbol}")
        return info

    def _round_price(self, symbol: str, price: Optional[float]) -> Optional[float]:
        if price is None:
            return None
        info = self._symbol_info(symbol)
        digits = int(getattr(info, "digits", 5) or 5)
        return float(round(float(price), digits))

    def get_spread(self, symbol: str) -> float:
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            return 0.0
        return float(tick.ask) - float(tick.bid)

    def _normalize_volume(self, symbol: str, vol: float) -> float:
        info = self._symbol_info(symbol)
        vmin = float(getattr(info, "volume_min", 0.0) or 0.0)
        vmax = float(getattr(info, "volume_max", 0.0) or 0.0)
        vstep = float(getattr(info, "volume_step", 0.0) or 0.0)

        x = float(vol)
        if vmin > 0:
            x = max(x, vmin)
        if vmax > 0:
            x = min(x, vmax)
        if vstep > 0:
            steps = int(x / vstep)
            x = steps * vstep
        if vmin > 0 and x < vmin:
            x = vmin
        if x <= 0:
            x = vmin if vmin > 0 else float(vol)
        return float(x)

    def _min_stop_distance_price(self, symbol: str) -> float:
        info = self._symbol_info(symbol)
        point = float(getattr(info, "point", 0.0) or 0.0)
        stops_level = float(getattr(info, "trade_stops_level", 0.0) or 0.0)
        if point <= 0:
            return 0.0
        return float(stops_level) * float(point)

    def _extra_freeze_distance_price(self, symbol: str) -> float:
        try:
            info = self._symbol_info(symbol)
            point = float(getattr(info, "point", 0.0) or 0.0)
            freeze = float(getattr(info, "trade_freeze_level", 0.0) or 0.0)
            if point <= 0:
                return 0.0
            return float(freeze) * float(point)
        except Exception:
            return 0.0

    def _clamp_sl_tp(
        self,
        symbol: str,
        direction: str,
        price: float,
        sl: Optional[float],
        tp: Optional[float],
    ) -> Tuple[Optional[float], Optional[float]]:
        if sl is None and tp is None:
            return sl, tp

        min_dist = self._min_stop_distance_price(symbol)
        freeze_dist = self._extra_freeze_distance_price(symbol)
        spread = float(self.get_spread(symbol) or 0.0)
        cushion = max(min_dist, freeze_dist, 2.0 * spread)

        new_sl = None if sl is None else float(sl)
        new_tp = None if tp is None else float(tp)

        if direction == "LONG":
            if new_sl is not None:
                max_sl = float(price) - float(cushion)
                if new_sl >= max_sl:
                    new_sl = max_sl
            if new_tp is not None:
                min_tp = float(price) + float(cushion)
                if new_tp <= min_tp:
                    new_tp = min_tp
        elif direction == "SHORT":
            if new_sl is not None:
                min_sl = float(price) + float(cushion)
                if new_sl <= min_sl:
                    new_sl = min_sl
            if new_tp is not None:
                max_tp = float(price) - float(cushion)
                if new_tp >= max_tp:
                    new_tp = max_tp

        # ✅ round to symbol digits to reduce invalid stops
        return self._round_price(symbol, new_sl), self._round_price(symbol, new_tp)

    def open_market_order(
        self,
        symbol: str,
        direction: str,
        lot: float,
        sl: Optional[float] = None,
        tp: Optional[float] = None,
        deviation: int = 20,
    ) -> int:
        if not self.ensure_symbol(symbol):
            raise RuntimeError(f"Symbol not available: {symbol}")

        ok_sym, sym_reason = self.can_trade_symbol(symbol)
        if not ok_sym:
            raise RuntimeError(f"order failed retcode=10017 | {sym_reason}")

        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            raise RuntimeError(f"No tick for {symbol}: {mt5.last_error()}")

        if direction == "LONG":
            order_type = mt5.ORDER_TYPE_BUY
            price = float(tick.ask)
        elif direction == "SHORT":
            order_type = mt5.ORDER_TYPE_SELL
            price = float(tick.bid)
        else:
            raise ValueError(f"Invalid direction: {direction}")

        price = float(self._round_price(symbol, price) or price)
        vol = self._normalize_volume(symbol, float(lot))
        sl2, tp2 = self._clamp_sl_tp(symbol, direction, price, sl, tp)

        filling_modes = []
        if hasattr(mt5, "ORDER_FILLING_FOK"):
            filling_modes.append(mt5.ORDER_FILLING_FOK)
        if hasattr(mt5, "ORDER_FILLING_IOC"):
            filling_modes.append(mt5.ORDER_FILLING_IOC)
        if hasattr(mt5, "ORDER_FILLING_RETURN"):
            filling_modes.append(mt5.ORDER_FILLING_RETURN)
        if not filling_modes:
            filling_modes = [mt5.ORDER_FILLING_FOK]

        last_err = None

        def _send_with_filling(fmode: int, _sl: Optional[float], _tp: Optional[float]):
            req = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": symbol,
                "volume": float(vol),
                "type": order_type,
                "price": float(price),
                "deviation": int(deviation),
                "magic": self.magic,
                "comment": self.comment,
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": fmode,
            }
            if _sl is not None:
                req["sl"] = float(_sl)
            if _tp is not None:
                req["tp"] = float(_tp)
            return mt5.order_send(req)

        for fmode in filling_modes:
            res = _send_with_filling(fmode, sl2, tp2)
            if res is None:
                last_err = f"order_send returned None: {mt5.last_error()}"
                continue

            if res.retcode == mt5.TRADE_RETCODE_DONE:
                return int(getattr(res, "order", 0) or getattr(res, "deal", 0) or 0)

            if int(res.retcode) == 10016:
                sl3, tp3 = self._clamp_sl_tp(symbol, direction, price, sl2, tp2)
                res2 = _send_with_filling(fmode, sl3, tp3)
                if res2 is not None and res2.retcode == mt5.TRADE_RETCODE_DONE:
                    return int(getattr(res2, "order", 0) or getattr(res2, "deal", 0) or 0)

            last_err = f"order failed retcode={res.retcode} | {res.comment}"

            if int(res.retcode) == 10030:
                continue

        raise RuntimeError(last_err or "order failed: unknown error")
