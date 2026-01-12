from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from umb.brains.base import Signal  # noqa: E402
from umb.decision.engine import DecisionEngine  # noqa: E402
from umb.decision.schema import (  # noqa: E402
    DecisionConfig,
    DecisionContext,
    NO_TRADE,
    TRADE_BUY,
    TRADE_SELL,
)


def _ctx(regime: str = "TREND_UP", bar: int = 0, spread: float = 0.0002) -> DecisionContext:
    ts = pd.Timestamp("2023-01-01") + pd.Timedelta(minutes=bar)
    return DecisionContext(
        timestamp=ts,
        symbol="EURUSD",
        tf="m5",
        session="london",
        spread=spread,
        data_ok=True,
        regime=regime,
        regime_confidence=0.8,
        bar_index=bar,
    )


def test_weighted_vote_produces_buy() -> None:
    cfg = DecisionConfig(min_agreeing_brains=2, min_aggregated_confidence=0.55, strategy_hint="trend_follow")
    engine = DecisionEngine(cfg)
    signals = [
        Signal(timestamp=pd.Timestamp("2023-01-01"), symbol="EURUSD", tf="m5", direction="BUY", prob=0.7, confidence=0.9, tags=["ml"]),
        Signal(timestamp=pd.Timestamp("2023-01-01"), symbol="EURUSD", tf="m5", direction="BUY", prob=0.65, confidence=0.6, tags=["trend"]),
        Signal(timestamp=pd.Timestamp("2023-01-01"), symbol="EURUSD", tf="m5", direction="SELL", prob=0.4, confidence=0.4, tags=["micro"]),
    ]
    result = engine.evaluate(signals, _ctx())
    assert result.action == TRADE_BUY
    assert result.direction == "BUY"
    assert result.aggregate_confidence >= cfg.min_aggregated_confidence
    assert not result.reasons  # no gate triggered


def test_spread_gate_blocks_trade() -> None:
    cfg = DecisionConfig(max_spread=0.0001, strategy_hint="trend_follow")
    engine = DecisionEngine(cfg)
    signals = [
        Signal(timestamp=pd.Timestamp("2023-01-01"), symbol="EURUSD", tf="m5", direction="BUY", prob=0.7, confidence=0.9, tags=["ml"]),
        Signal(timestamp=pd.Timestamp("2023-01-01"), symbol="EURUSD", tf="m5", direction="BUY", prob=0.65, confidence=0.6, tags=["trend"]),
    ]
    result = engine.evaluate(signals, _ctx(spread=0.0005))
    assert result.action == NO_TRADE
    assert "spread_too_wide" in result.reasons


def test_cooldown_prevents_flip_flop() -> None:
    cfg = DecisionConfig(cooldown_bars=2, strategy_hint="trend_follow")
    engine = DecisionEngine(cfg)
    buy_signals = [
        Signal(timestamp=pd.Timestamp("2023-01-01"), symbol="EURUSD", tf="m5", direction="BUY", prob=0.7, confidence=0.9, tags=["ml"]),
        Signal(timestamp=pd.Timestamp("2023-01-01"), symbol="EURUSD", tf="m5", direction="BUY", prob=0.65, confidence=0.8, tags=["trend"]),
    ]
    sell_signals = [
        Signal(timestamp=pd.Timestamp("2023-01-01"), symbol="EURUSD", tf="m5", direction="SELL", prob=0.3, confidence=0.9, tags=["ml"]),
        Signal(timestamp=pd.Timestamp("2023-01-01"), symbol="EURUSD", tf="m5", direction="SELL", prob=0.35, confidence=0.8, tags=["trend"]),
    ]
    first = engine.evaluate(buy_signals, _ctx(bar=10))
    assert first.action == TRADE_BUY

    flip_attempt = engine.evaluate(sell_signals, _ctx(bar=11))
    assert flip_attempt.action == NO_TRADE
    assert "cooldown_active" in flip_attempt.reasons


def test_usd_exposure_blocks_stacking() -> None:
    cfg = DecisionConfig(max_usd_long=1, strategy_hint="trend_follow")
    engine = DecisionEngine(cfg)
    sell_signals = [
        Signal(timestamp=pd.Timestamp("2023-01-01"), symbol="EURUSD", tf="m5", direction="SELL", prob=0.3, confidence=0.9, tags=["ml"]),
        Signal(timestamp=pd.Timestamp("2023-01-01"), symbol="EURUSD", tf="m5", direction="SELL", prob=0.35, confidence=0.8, tags=["trend"]),
    ]
    ctx = _ctx(bar=20)
    ctx.currency_exposure = {"USD_long": 1, "USD_short": 0}
    result = engine.evaluate(sell_signals, ctx)
    assert result.action == NO_TRADE
    assert "usd_long_limit" in result.reasons
