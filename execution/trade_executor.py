from __future__ import annotations

from typing import Dict, List, Optional

from core.logging_utils import get_logger
from data_pipeline.mt5_connection import mt5
from risk.risk_manager import pip_size

_logger = get_logger(__name__)


def send_market_order(
    symbol: str,
    direction: str,
    lot: float,
    tp_pips: float,
    sl_pips: float,
    magic: int = 0,
    deviation: int = 10,
    comment: str = "Ultimate_Meta_Brain",
) -> Optional[object]:
    if mt5 is None:
        _logger.error("MT5 not available for order execution.")
        return None

    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        _logger.error("No tick info for %s", symbol)
        return None

    point = pip_size(symbol)
    if direction == "buy":
        price = tick.ask
        sl = price - sl_pips * point
        tp = price + tp_pips * point
        order_type = mt5.ORDER_TYPE_BUY
    elif direction == "sell":
        price = tick.bid
        sl = price + sl_pips * point
        tp = price - tp_pips * point
        order_type = mt5.ORDER_TYPE_SELL
    else:
        _logger.error("Invalid direction %s", direction)
        return None

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": lot,
        "type": order_type,
        "price": price,
        "sl": sl,
        "tp": tp,
        "deviation": deviation,
        "magic": magic,
        "comment": comment,
        "type_filling": mt5.ORDER_FILLING_FOK,
    }

    result = mt5.order_send(request)
    if result is None:
        _logger.error("Order send returned None: %s", mt5.last_error())
        return None
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        _logger.error("Order failed %s: %s", result.retcode, result.comment)
    else:
        _logger.info(
            "Order sent: %s %s lot=%.2f price=%.5f sl=%.5f tp=%.5f",
            symbol,
            direction,
            lot,
            price,
            sl,
            tp,
        )
    return result


def send_partial_close(
    position_ticket: int,
    close_lot: float,
    deviation: int = 10,
) -> Optional[object]:
    """
    Send an opposite order with close_lot to partially close a position.
    """
    if mt5 is None:
        _logger.error("MT5 not available for partial close.")
        return None
    pos_list = mt5.positions_get(ticket=position_ticket)
    if not pos_list:
        _logger.warning("Position %s not found for partial close.", position_ticket)
        return None
    pos = pos_list[0]
    symbol = pos.symbol
    direction = "sell" if pos.type == mt5.POSITION_TYPE_BUY else "buy"
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        _logger.error("No tick info for %s during partial close.", symbol)
        return None
    price = tick.ask if direction == "buy" else tick.bid

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": close_lot,
        "type": mt5.ORDER_TYPE_BUY if direction == "buy" else mt5.ORDER_TYPE_SELL,
        "position": position_ticket,
        "price": price,
        "deviation": deviation,
        "magic": pos.magic,
        "comment": f"PartialClose:{pos.comment or ''}",
        "sl": pos.sl,
        "tp": pos.tp,
    }
    result = mt5.order_send(request)
    if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
        _logger.error("Partial close failed %s: %s", position_ticket, getattr(result, "comment", ""))
    else:
        _logger.info("Partial close success ticket=%s lot=%.2f", position_ticket, close_lot)
    return result


def close_position_by_ticket(ticket: int) -> Optional[object]:
    if mt5 is None:
        return None
    position = mt5.positions_get(ticket=ticket)
    if not position:
        _logger.warning("Position %s not found", ticket)
        return None
    position = position[0]
    direction = "sell" if position.type == mt5.POSITION_TYPE_BUY else "buy"
    lot = position.volume
    tick = mt5.symbol_info_tick(position.symbol)
    if tick is None:
        _logger.error("No tick info for %s when closing position %s", position.symbol, ticket)
        return None
    price = tick.ask if direction == "buy" else tick.bid
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": position.symbol,
        "volume": lot,
        "type": mt5.ORDER_TYPE_BUY if direction == "buy" else mt5.ORDER_TYPE_SELL,
        "position": ticket,
        "price": price,
        "deviation": 10,
        "magic": position.magic,
        "comment": (position.comment or "").strip(),
        "sl": position.sl,
        "tp": position.tp,
    }
    result = mt5.order_send(request)
    if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
        _logger.error("Close position failed %s: %s", ticket, getattr(result, "comment", ""))
    else:
        _logger.info("Closed position ticket=%s lot=%.2f", ticket, lot)
    return result


def _modify_position_sl_tp(ticket: int, new_sl: float | None = None, new_tp: float | None = None) -> Optional[object]:
    if mt5 is None:
        return None
    pos_list = mt5.positions_get(ticket=ticket)
    if not pos_list:
        _logger.warning("Position %s not found for modify.", ticket)
        return None
    pos = pos_list[0]
    sl = new_sl if new_sl is not None else pos.sl
    tp = new_tp if new_tp is not None else pos.tp
    request = {
        "action": mt5.TRADE_ACTION_SLTP,
        "symbol": pos.symbol,
        "position": ticket,
        "sl": sl,
        "tp": tp,
        "magic": pos.magic,
    }
    result = mt5.order_send(request)
    if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
        _logger.error("Modify SL/TP failed %s: %s", ticket, getattr(result, "comment", ""))
    else:
        _logger.info("Modified SL/TP ticket=%s sl=%.5f tp=%.5f", ticket, sl, tp)
    return result


def apply_exit_actions(actions: List[Dict]) -> None:
    """
    For each action dict, send the appropriate MT5 close or modify request.
    """
    if mt5 is None:
        _logger.error("MT5 not available for exit actions.")
        return

    for action in actions:
        ticket = action.get("ticket")
        act = action.get("action")
        reason = action.get("reason", "")
        _logger.info("Applying exit action %s ticket=%s reason=%s", act, ticket, reason)

        if act == "close":
            close_position_by_ticket(ticket)
        elif act == "modify":
            _modify_position_sl_tp(ticket, new_sl=action.get("new_sl"), new_tp=action.get("new_tp"))
        else:
            _logger.warning("Unknown exit action type: %s", act)
