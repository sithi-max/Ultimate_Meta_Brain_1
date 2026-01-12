from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple
import os

try:
    from data_pipeline.mt5_connection import mt5
except Exception:
    mt5 = None

from live.session_filter import SessionFilterConfig, SessionFilter
from live.memory_patterns import MemoryPatternConfig, MemoryPatternStore


@dataclass
class ExecAdapterConfig:
    """
    Live execution adapter config.

    SAFE default:
      - dry_run=True => no real orders
    LIVE mode:
      - set env LIVE_TRADING=1 and dry_run=False
    """
    dry_run: bool = True
    max_orders_per_run: int = 3
    min_score_gap: float = 0.30

    # Prevent spam
    max_positions_per_symbol: int = 1

    session: SessionFilterConfig = field(default_factory=SessionFilterConfig)
    memory: MemoryPatternConfig = field(default_factory=MemoryPatternConfig)

    fixed_lot: float = 0.01
    deviation: int = 20
    magic: int = 20260101
    comment: str = "UMB_META_LIVE"


def build_trade_plan(
    *,
    decisions: List[Dict[str, Any]],
    exec_gate_rows: List[Dict[str, Any]],
    cfg: ExecAdapterConfig,
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    gate_by_symbol: Dict[str, Dict[str, Any]] = {}
    for r in (exec_gate_rows or []):
        if isinstance(r, dict) and r.get("symbol"):
            gate_by_symbol[r["symbol"]] = r

    session_filter = SessionFilter(cfg.session)
    memory_store = MemoryPatternStore(cfg.memory)

    blocks: Dict[str, str] = {}
    intents: List[Dict[str, Any]] = []

    for d in (decisions or []):
        sym = d.get("symbol", "")
        if not sym:
            continue

        allow = bool(d.get("allow", False))
        direction = str(d.get("direction", "NONE")).upper()
        gap = float(d.get("score_gap", 0.0) or 0.0)

        if not allow or direction not in ("LONG", "SHORT"):
            continue

        if gap < float(cfg.min_score_gap):
            blocks[sym] = f"MIN_GAP_BLOCK gap={gap:.3f} < {cfg.min_score_gap:.3f}"
            continue

        g = gate_by_symbol.get(sym)
        if g is not None and not bool(g.get("ok", False)):
            blocks[sym] = f"EXEC_GATE_BLOCK: {g.get('note','')}"
            continue

        ok_sess, reason_sess = session_filter.is_allowed(sym)
        if not ok_sess:
            blocks[sym] = f"SESSION_BLOCK: {reason_sess}"
            continue

        ok_mem, reason_mem = memory_store.is_allowed(sym)
        if not ok_mem:
            blocks[sym] = f"MEMORY_BLOCK: {reason_mem}"
            continue

        intents.append(
            {
                "symbol": sym,
                "direction": direction,
                "score_gap": gap,
                "lot": float(cfg.fixed_lot),
                "note": d.get("reason", ""),
            }
        )

    intents.sort(key=lambda x: float(x.get("score_gap", 0.0)), reverse=True)
    if cfg.max_orders_per_run > 0:
        intents = intents[: int(cfg.max_orders_per_run)]

    return intents, blocks


def _live_allowed(cfg: ExecAdapterConfig) -> bool:
    if cfg.dry_run:
        return False
    return str(os.environ.get("LIVE_TRADING", "")).strip() == "1"


def _mt5_trade_permissions_ok() -> Tuple[bool, str]:
    """
    Checks common causes of: "AutoTrading disabled by client"
    """
    if mt5 is None:
        return False, "MT5_NOT_AVAILABLE"

    try:
        term = mt5.terminal_info()
        acc = mt5.account_info()

        if term is None:
            return False, "TERMINAL_INFO_NONE"
        if acc is None:
            return False, "ACCOUNT_INFO_NONE"

        # terminal trade allowed flag is IMPORTANT
        if not getattr(term, "trade_allowed", False):
            return False, "AutoTrading disabled by client (Terminal trade_allowed=False)"

        # account-level trade allowed
        if not getattr(acc, "trade_allowed", False):
            return False, "Account trade_allowed=False"

        return True, "OK"
    except Exception as e:
        return False, f"MT5_PERMISSION_CHECK_EXC:{e}"


def _open_positions_count(symbol: str) -> int:
    if mt5 is None:
        return 0
    try:
        pos = mt5.positions_get(symbol=symbol)
        return 0 if pos is None else len(pos)
    except Exception:
        return 0


def place_orders(intents: List[Dict[str, Any]], *, cfg: ExecAdapterConfig) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []

    live = _live_allowed(cfg)
    if mt5 is None:
        live = False

    # Permission gate for LIVE orders
    if live:
        ok_perm, reason_perm = _mt5_trade_permissions_ok()
        if not ok_perm:
            # hard stop: every intent fails with this reason
            for it in intents or []:
                results.append(
                    {
                        "symbol": it.get("symbol", ""),
                        "ok": False,
                        "dry_run": False,
                        "direction": it.get("direction", ""),
                        "lot": float(it.get("lot", 0.0) or 0.0),
                        "error": reason_perm,
                    }
                )
            return results

    for it in (intents or []):
        sym = it.get("symbol", "")
        direction = it.get("direction", "")
        lot = float(it.get("lot", 0.0) or 0.0)

        if not sym or direction not in ("LONG", "SHORT") or lot <= 0:
            results.append(
                {"symbol": sym, "ok": False, "dry_run": True, "direction": direction, "lot": lot, "error": "BAD_INTENT"}
            )
            continue

        # Anti-spam: do not open if already have positions
        if live and cfg.max_positions_per_symbol > 0:
            npos = _open_positions_count(sym)
            if npos >= int(cfg.max_positions_per_symbol):
                results.append(
                    {
                        "symbol": sym,
                        "ok": False,
                        "dry_run": False,
                        "direction": direction,
                        "lot": lot,
                        "error": f"POSITION_LIMIT symbol_has_positions={npos} limit={cfg.max_positions_per_symbol}",
                    }
                )
                continue

        if not live:
            results.append({"symbol": sym, "ok": True, "dry_run": True, "direction": direction, "lot": lot, "error": ""})
            continue

        # LIVE: market order
        try:
            info = mt5.symbol_info(sym)
            if info is None:
                results.append({"symbol": sym, "ok": False, "dry_run": False, "direction": direction, "lot": lot, "error": "NO_SYMBOL_INFO"})
                continue

            if not info.visible:
                mt5.symbol_select(sym, True)

            tick = mt5.symbol_info_tick(sym)
            if tick is None:
                results.append({"symbol": sym, "ok": False, "dry_run": False, "direction": direction, "lot": lot, "error": "NO_TICK"})
                continue

            order_type = mt5.ORDER_TYPE_BUY if direction == "LONG" else mt5.ORDER_TYPE_SELL
            price = float(tick.ask) if direction == "LONG" else float(tick.bid)

            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": sym,
                "volume": lot,
                "type": order_type,
                "price": price,
                "deviation": int(cfg.deviation),
                "magic": int(cfg.magic),
                "comment": str(cfg.comment),
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }

            res = mt5.order_send(request)
            if res is None:
                results.append({"symbol": sym, "ok": False, "dry_run": False, "direction": direction, "lot": lot, "error": "ORDER_SEND_NONE"})
                continue

            retcode = int(getattr(res, "retcode", -1))
            comment = str(getattr(res, "comment", ""))

            ok = (retcode == 10009)  # TRADE_RETCODE_DONE typically
            if not ok and comment:
                # normalize a couple common broker messages
                if "market" in comment.lower() and "closed" in comment.lower():
                    comment = "Market closed"

            results.append(
                {
                    "symbol": sym,
                    "ok": ok,
                    "dry_run": False,
                    "direction": direction,
                    "lot": lot,
                    "retcode": retcode,
                    "order": getattr(res, "order", 0),
                    "deal": getattr(res, "deal", 0),
                    "error": "" if ok else comment,
                }
            )

        except Exception as e:
            results.append({"symbol": sym, "ok": False, "dry_run": False, "direction": direction, "lot": lot, "error": f"EXC: {e}"})

    return results

