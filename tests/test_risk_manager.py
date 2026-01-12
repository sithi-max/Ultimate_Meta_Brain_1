from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from umb.risk.manager import RiskManager, RiskManagerConfig  # noqa: E402


def test_jpy_vs_non_jpy_position_sizing() -> None:
    cfg = RiskManagerConfig(risk_per_trade_pct=0.01, min_stop_pips=5.0, slippage_buffer_pips=1.0, volume_rounding=0.01)
    rm = RiskManager(cfg)
    balance = 10_000

    eurusd = rm.size_and_validate(
        symbol="EURUSD",
        balance=balance,
        entry_price=1.2000,
        stop_price=1.1950,
        tp_price=1.2100,
        spread=0.0002,
        direction="BUY",
        open_trades=0,
        currency_exposure={},
        daily_loss_pct=0.0,
        current_drawdown_pct=0.0,
    )
    usdjpy = rm.size_and_validate(
        symbol="USDJPY",
        balance=balance,
        entry_price=150.0,
        stop_price=149.5,
        tp_price=151.0,
        spread=0.01,
        direction="BUY",
        open_trades=0,
        currency_exposure={},
        daily_loss_pct=0.0,
        current_drawdown_pct=0.0,
    )
    assert eurusd.ok and usdjpy.ok
    # JPY pairs have smaller pip value in USD terms, so size should be larger to risk same amount
    assert usdjpy.lot_size > eurusd.lot_size
    assert 0.15 < eurusd.lot_size < 0.25
    assert 0.25 < usdjpy.lot_size < 0.4


def test_min_stop_with_spread_buffer() -> None:
    cfg = RiskManagerConfig(min_stop_pips=5.0, slippage_buffer_pips=1.0, volume_rounding=0.01)
    rm = RiskManager(cfg)
    # Spread = 4 pips, min required = 5 + 1 + 4 = 10 pips
    result = rm.size_and_validate(
        symbol="EURUSD",
        balance=5_000,
        entry_price=1.2000,
        stop_price=1.1993,  # 7 pips away
        tp_price=1.2050,
        spread=0.0004,
        direction="SELL",
        open_trades=0,
        currency_exposure={},
        daily_loss_pct=0.0,
        current_drawdown_pct=0.0,
    )
    assert not result.ok
    assert "stop_too_tight" in result.reasons
