from __future__ import annotations

import numpy as np
import pandas as pd


def max_drawdown(equity_curve: pd.Series) -> float:
    peaks = equity_curve.cummax()
    drawdowns = (equity_curve - peaks) / peaks
    return drawdowns.min()


def win_rate(trades: pd.DataFrame) -> float:
    if trades.empty:
        return 0.0
    wins = trades[trades["pnl"] > 0]
    return len(wins) / len(trades)


def profit_factor(trades: pd.DataFrame) -> float:
    gross_profit = trades[trades["pnl"] > 0]["pnl"].sum()
    gross_loss = trades[trades["pnl"] < 0]["pnl"].sum()
    if gross_loss == 0:
        return np.inf
    return abs(gross_profit / gross_loss)
