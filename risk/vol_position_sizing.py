from __future__ import annotations

"""
Volatility-aware position sizing.
"""

from typing import Optional

try:
    from data_pipeline.mt5_connection import mt5
except Exception:  # pragma: no cover - mt5 optional in offline contexts
    mt5 = None

from risk.risk_manager import pip_size


def _pip_value_per_lot(symbol: str) -> float:
    """
    Approximate pip value per standard lot. Uses MT5 symbol info if available;
    falls back to ~10 USD per pip for most majors.
    """
    if mt5:
        info = mt5.symbol_info(symbol)
        if info and getattr(info, "trade_tick_value", 0):
            return float(info.trade_tick_value)
    return 10.0


def compute_lot_size(
    symbol: str,
    equity: float,
    risk_per_trade: float,
    stop_loss_pips: float,
    max_leverage: float = 30.0,
) -> float:
    """
    Compute lot size given equity, % risk, and stop distance.
    Clamps to broker lot step and leverage limits.
    """
    if stop_loss_pips <= 0:
        stop_loss_pips = 1.0

    risk_pct = risk_per_trade / 100.0 if risk_per_trade > 1 else risk_per_trade
    dollar_risk = equity * risk_pct
    pip_val = _pip_value_per_lot(symbol)
    raw_lot = dollar_risk / (pip_val * stop_loss_pips)

    # Leverage cap approximation assuming contract size 100k and price ~1.0
    max_lot_by_leverage = (equity * max_leverage) / 100_000
    lot = min(raw_lot, max_lot_by_leverage)

    # Round to valid lot step (commonly 0.01)
    lot_step = 0.01
    lot = max(lot_step, round(lot / lot_step) * lot_step)
    return lot
