from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from umb.execution.engine import ExecutionConfig, ExecutionEngine, ExecutionMode  # noqa: E402


class _MockBroker:
    def __init__(self, quote=None):
        self.quote = quote or {"bid": 1.0, "ask": 1.0002, "spread": 0.0002}
        self.placed = []

    def get_quote(self, symbol: str):
        return self.quote

    def place_order(self, symbol, side, volume, price, sl, tp):
        self.placed.append((symbol, side, volume, price, sl, tp))
        return {"order_id": "mock", "status": "accepted"}

    def get_positions(self):
        return []

    def cancel_order(self, order_id: str):
        return True


def test_dry_run_parity_logs_intent() -> None:
    cfg = ExecutionConfig(mode=ExecutionMode.DRY_RUN)
    engine = ExecutionEngine(cfg=cfg)
    res1 = engine.place_order("EURUSD", "BUY", 0.1, sl=1.0, tp=1.1, intended_price=1.0000)
    res2 = engine.place_order("EURUSD", "BUY", 0.1, sl=1.0, tp=1.1, intended_price=1.0000)
    assert res1["status"] == "dry_run"
    assert res2["status"] == "dry_run"
    # Ensure events recorded and deterministic
    assert len(engine.get_events(res1["order_id"])) == 1
    assert len(engine.get_events(res2["order_id"])) == 1
    assert engine.get_events(res1["order_id"])[0].state == "would_place"


def test_spread_spike_rejects_order() -> None:
    cfg = ExecutionConfig(mode=ExecutionMode.DRY_RUN, max_spread=0.0005)
    broker = _MockBroker(quote={"bid": 1.0, "ask": 1.0020, "spread": 0.0020})
    engine = ExecutionEngine(cfg=cfg, broker=broker)
    res = engine.place_order("EURUSD", "BUY", 0.1, sl=1.0, tp=1.1, intended_price=1.0010)
    assert res["status"] == "rejected"
    assert res["reason"] == "spread_spike"


def test_paper_simulation_uses_slippage() -> None:
    cfg = ExecutionConfig(mode=ExecutionMode.PAPER, paper_fill_slippage=0.0003)
    broker = _MockBroker()
    engine = ExecutionEngine(cfg=cfg, broker=broker)
    res = engine.place_order("EURUSD", "SELL", 0.2, sl=0.99, tp=0.97, intended_price=1.0001)
    assert res["status"] == "filled"
    assert pytest.approx(res["fill_price"], rel=1e-6) == 1.0 - 0.0003  # bid=1.0, sell slips down
