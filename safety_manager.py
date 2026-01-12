# safety_manager.py

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict


@dataclass
class SafetyConfig:
    max_daily_loss_pct: float = 0.05       # 5% of starting equity
    max_open_risk_pct: float = 0.10       # 10% of equity at risk
    spread_limits_pips: Dict[str, float] | None = None


def _get_cfg_value(config: Any, attr: str, default: Any) -> Any:
    """
    Helper to read from config.py or use a default if missing.
    Works whether config is a module or a simple object.
    """
    return getattr(config, attr, default) if config is not None else default


def check_safety(
    equity: float,
    starting_equity: float,
    open_risk: float,
    realized_pnl_today: float,
    symbol: str,
    spread_pips: float,
    regime_signal: Dict[str, Any],
    config: Any = None,
) -> Dict[str, Any]:
    """
    Global safety check.

    Returns a dict:
        {
          "allow_new_trades": bool,
          "reason": str | None,
          "kill_switch": bool,
        }
    """

    # --- Load safety settings from config or use defaults ---
    max_daily_loss_pct = _get_cfg_value(config, "MAX_DAILY_LOSS_PCT", 0.05)
    max_open_risk_pct = _get_cfg_value(config, "MAX_OPEN_RISK_PCT", 0.10)
    spread_limits = _get_cfg_value(config, "SAFETY_SPREAD_LIMIT_PIPS", {})

    # 1) Daily max loss (relative to starting equity)
    # realized_pnl_today is typically in account currency (e.g. USD)
    max_daily_loss_money = -abs(max_daily_loss_pct) * starting_equity
    if realized_pnl_today <= max_daily_loss_money:
        return {
            "allow_new_trades": False,
            "reason": (
                f"Max daily loss exceeded: {realized_pnl_today:.2f} "
                f"<= {max_daily_loss_money:.2f}"
            ),
            "kill_switch": True,
        }

    # 2) Maximum open risk (in % of equity)
    # Here `open_risk` is assumed to already be in MONEY TERMS, not %.
    if equity > 0:
        open_risk_pct = open_risk / equity
    else:
        open_risk_pct = 1.0  # extremely unsafe

    if open_risk_pct > max_open_risk_pct:
        return {
            "allow_new_trades": False,
            "reason": (
                f"Too much open risk: {open_risk_pct*100:.2f}% "
                f"> {max_open_risk_pct*100:.2f}%"
            ),
            "kill_switch": False,
        }

    # 3) Spread-based symbol filter
    max_spread = spread_limits.get(symbol, None)
    if max_spread is not None and spread_pips > max_spread:
        return {
            "allow_new_trades": False,
            "reason": (
                f"Spread too wide for {symbol}: {spread_pips:.2f} pips "
                f"> {max_spread:.2f} pips"
            ),
            "kill_switch": False,
        }

    # 4) Volatility / regime-based kill or slowdown
    regime = regime_signal.get("regime", "unknown")
    regime_score = float(regime_signal.get("score", 0.0))

    # Example: if regime is 'chaos' or extreme
    if regime in {"chaos", "halt"}:
        return {
            "allow_new_trades": False,
            "reason": f"Market regime is {regime}, trading disabled.",
            "kill_switch": False,
        }

    # Otherwise, all safety checks passed
    return {
        "allow_new_trades": True,
        "reason": None,
        "kill_switch": False,
    }
