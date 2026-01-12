from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional


def _get_mt5_module(mt5_obj: Any):
    """
    Try to locate a MetaTrader5-like module inside your wrapper.
    Supports common patterns:
      - wrapper has attribute `.mt5`
      - wrapper has attribute `.api`
      - wrapper is already the MetaTrader5 module
    """
    # If mt5_obj looks like MetaTrader5 module (has history_deals_get), use it
    if hasattr(mt5_obj, "history_deals_get"):
        return mt5_obj

    # Common wrapper patterns
    for attr in ("mt5", "api", "_mt5", "client"):
        inner = getattr(mt5_obj, attr, None)
        if inner is not None and hasattr(inner, "history_deals_get"):
            return inner

    return None


def get_close_deal_info(
    mt5_obj: Any,
    ticket: int,
    time_from: datetime,
    time_to: datetime,
) -> Optional[Dict[str, Any]]:
    """
    Returns close deal info for a position/ticket using MT5 history_deals_get.

    Output dict (if found):
      {
        "exit_reason": "TP"|"SL"|"MANUAL_OR_OTHER"|"UNKNOWN",
        "exit_price": float,
        "profit": float|None,
        "commission": float|None,
        "swap": float|None,
        "close_time": datetime|None
      }
    """
    mt5 = _get_mt5_module(mt5_obj)
    if mt5 is None:
        return None

    try:
        deals = mt5.history_deals_get(time_from, time_to)
    except Exception:
        return None

    if not deals:
        return None

    # Find latest "OUT" deal matching this position id / ticket
    best = None
    best_time = None

    for d in deals:
        # position id field name varies across builds/brokers
        pos_id = getattr(d, "position_id", None)
        if pos_id is None:
            pos_id = getattr(d, "position", None)

        if pos_id is None:
            continue

        if int(pos_id) != int(ticket):
            continue

        # We want the closing side. Many MT5 builds use entry == DEAL_ENTRY_OUT
        entry = getattr(d, "entry", None)
        deal_entry_out = getattr(mt5, "DEAL_ENTRY_OUT", None)

        is_out = False
        if deal_entry_out is not None and entry is not None:
            is_out = (int(entry) == int(deal_entry_out))
        else:
            # If constants not available, accept and choose latest by time.
            is_out = True

        if not is_out:
            continue

        t = getattr(d, "time", None)
        # MT5 often gives integer seconds timestamp
        dt = None
        if isinstance(t, (int, float)):
            try:
                dt = datetime.utcfromtimestamp(int(t))
            except Exception:
                dt = None
        elif isinstance(t, datetime):
            dt = t

        if best is None:
            best = d
            best_time = dt
        else:
            # choose latest time; if no time, keep first
            if dt is not None and (best_time is None or dt > best_time):
                best = d
                best_time = dt

    if best is None:
        return None

    reason_code = getattr(best, "reason", None)

    # Map reason code to label if constants exist
    exit_reason = "MANUAL_OR_OTHER"
    try:
        if reason_code is None:
            exit_reason = "UNKNOWN"
        else:
            if hasattr(mt5, "DEAL_REASON_TP") and int(reason_code) == int(getattr(mt5, "DEAL_REASON_TP")):
                exit_reason = "TP"
            elif hasattr(mt5, "DEAL_REASON_SL") and int(reason_code) == int(getattr(mt5, "DEAL_REASON_SL")):
                exit_reason = "SL"
            else:
                exit_reason = "MANUAL_OR_OTHER"
    except Exception:
        exit_reason = "UNKNOWN"

    exit_price = getattr(best, "price", None)
    profit = getattr(best, "profit", None)
    commission = getattr(best, "commission", None)
    swap = getattr(best, "swap", None)

    try:
        exit_price = float(exit_price) if exit_price is not None else 0.0
    except Exception:
        exit_price = 0.0

    out = {
        "exit_reason": exit_reason,
        "exit_price": exit_price,
        "profit": profit,
        "commission": commission,
        "swap": swap,
        "close_time": best_time,
    }
    return out
