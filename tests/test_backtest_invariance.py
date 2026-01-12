from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from umb.backtest.runner import BacktestConfig, BacktestRunner  # noqa: E402
from umb.decision.engine import DecisionEngine  # noqa: E402
from umb.decision.schema import DecisionContext, DecisionResult, TRADE_BUY  # noqa: E402
from umb.risk.manager import RiskManager  # noqa: E402
from umb.brains.base import Signal  # noqa: E402


def _prices(n: int = 50, spread: float = 0.0002) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="T", tz="UTC")
    close = 1.10 + 0.0002 * np.arange(n)
    open_ = close - 0.00005
    high = close + 0.0003
    low = close - 0.0003
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "spread": spread,
            "session": "london",
            "regime": "TREND_UP",
        },
        index=idx,
    )


def _signal_provider(hist: pd.DataFrame):
    if hist.empty:
        return []
    ts = hist.index[-1]
    return [
        Signal(timestamp=ts, symbol="EURUSD", tf="m1", direction="BUY", prob=0.7, confidence=0.8, tags=["test"]),
        Signal(timestamp=ts, symbol="EURUSD", tf="m1", direction="BUY", prob=0.65, confidence=0.7, tags=["trend"]),
    ]


def test_invariance_same_config_same_results() -> None:
    cfg = BacktestConfig(initial_balance=10_000.0, stop_pips=8.0, tp_pips=16.0)
    runner = BacktestRunner(config=cfg, decision_engine=DecisionEngine(cfg.decision), risk_manager=RiskManager(cfg.risk), signal_provider=_signal_provider)
    prices = _prices()
    res1 = runner.run(prices)
    res2 = runner.run(prices)
    pd.testing.assert_series_equal(res1.equity_curve, res2.equity_curve)
    pd.testing.assert_frame_equal(res1.trades, res2.trades)


def test_cost_sensitivity_spread_worse_results() -> None:
    cfg = BacktestConfig(initial_balance=10_000.0, stop_pips=8.0, tp_pips=16.0)
    runner = BacktestRunner(config=cfg, decision_engine=DecisionEngine(cfg.decision), risk_manager=RiskManager(cfg.risk), signal_provider=_signal_provider)
    prices_low = _prices(spread=0.0001)
    prices_high = _prices(spread=0.0010)

    res_low = runner.run(prices_low)
    res_high = runner.run(prices_high)

    assert res_low.trades["pnl"].sum() >= res_high.trades["pnl"].sum()
