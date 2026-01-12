from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timedelta
from typing import Any, Dict

import config

ONE_HOUR = timedelta(hours=1)


def _ensure_stats(stats: Dict[str, Any] | None = None) -> Dict[str, Any]:
    if stats is None:
        stats = {}
    if "per_symbol_day" not in stats:
        stats["per_symbol_day"] = defaultdict(int)
    if "per_symbol_hour" not in stats:
        stats["per_symbol_hour"] = defaultdict(deque)
    return stats


def reset_daily_stats(now_utc: datetime, stats: Dict[str, Any], equity_now: float | None = None) -> Dict[str, Any]:
    stats = _ensure_stats(stats)
    stats["day"] = now_utc.date()
    stats["per_symbol_day"] = defaultdict(int)
    stats["per_symbol_hour"] = defaultdict(deque)
    if equity_now is not None:
        stats["day_start_equity"] = equity_now
    stats["daily_pnl"] = 0.0
    return stats


def register_trade_event(symbol: str, now_utc: datetime, stats: Dict[str, Any]) -> Dict[str, Any]:
    stats = _ensure_stats(stats)
    stats["per_symbol_day"][symbol] += 1
    stats["per_symbol_hour"][symbol].append(now_utc)
    stats["total_trades_today"] = stats.get("total_trades_today", 0) + 1
    return stats


def _prune_hourly(stats: Dict[str, Any], now_utc: datetime) -> None:
    for dq in stats.get("per_symbol_hour", {}).values():
        while dq and (now_utc - dq[0]) > ONE_HOUR:
            dq.popleft()


def check_safety(
    symbol: str,
    equity_now: float,
    config_module: Any,
    now_utc: datetime,
    open_positions_info: Dict[str, Any],
    today_stats: Dict[str, Any] | None,
) -> Dict[str, Any]:
    """
    Enforces guardrails.

    Returns:
    {
      "allow_new_trades": bool,
      "kill_switch": bool,
      "reason": Optional[str],
      "stats": updated_today_stats
    }
    """
    stats = _ensure_stats(today_stats)
    stats.setdefault("initial_equity", open_positions_info.get("start_equity"))

    # Reset at UTC midnight
    if stats.get("day") != now_utc.date():
        stats = reset_daily_stats(now_utc, stats, equity_now or open_positions_info.get("start_equity"))

    _prune_hourly(stats, now_utc)

    day_start_equity = stats.get("day_start_equity") or open_positions_info.get("day_start_equity") or open_positions_info.get("start_equity") or equity_now
    daily_pnl = open_positions_info.get("realized_pnl_today")
    if daily_pnl is None and day_start_equity:
        daily_pnl = equity_now - day_start_equity
    stats["daily_pnl"] = daily_pnl if daily_pnl is not None else 0.0

    # Limits
    daily_loss_limit = -abs(config_module.DAILY_MAX_LOSS_PCT) / 100.0 * (day_start_equity or equity_now)
    if daily_pnl is not None and daily_pnl <= daily_loss_limit:
        return {
            "allow_new_trades": False,
            "kill_switch": False,
            "reason": "daily loss limit",
            "stats": stats,
        }

    initial_equity = stats.get("initial_equity") or day_start_equity or equity_now
    kill_switch = False
    reason = None
    if initial_equity:
        drawdown_pct = 100 * max(0.0, (initial_equity - equity_now) / initial_equity)
        if drawdown_pct >= config_module.HARD_EQUITY_DRAWDOWN_PCT:
            return {
                "allow_new_trades": False,
                "kill_switch": True,
                "reason": "hard drawdown",
                "stats": stats,
            }

    per_symbol_day = stats.get("per_symbol_day", {})
    per_symbol_hour = stats.get("per_symbol_hour", {})
    trades_today = per_symbol_day.get(symbol, 0)
    trades_last_hour = len(per_symbol_hour.get(symbol, []))

    if trades_last_hour >= config_module.MAX_TRADES_PER_HOUR_PER_SYMBOL:
        return {
            "allow_new_trades": False,
            "kill_switch": kill_switch,
            "reason": f"hourly limit reached ({trades_last_hour})",
            "stats": stats,
        }

    if trades_today >= config_module.MAX_TRADES_PER_DAY_PER_SYMBOL:
        return {
            "allow_new_trades": False,
            "kill_switch": kill_switch,
            "reason": f"daily limit reached ({trades_today})",
            "stats": stats,
        }

    return {
        "allow_new_trades": True,
        "kill_switch": kill_switch,
        "reason": reason,
        "stats": stats,
    }
