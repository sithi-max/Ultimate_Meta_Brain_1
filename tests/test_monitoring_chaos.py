from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from umb.monitoring.monitor import Monitor, MonitorConfig  # noqa: E402


def _baseline(n: int = 50) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="T", tz="UTC")
    return pd.DataFrame({"f1": np.random.normal(0, 1, size=n)}, index=idx)


def test_missing_candles_triggers_no_trade() -> None:
    base = _baseline(20)
    # Introduce a gap (skip 5 minutes)
    idx = pd.date_range("2024-01-01", periods=10, freq="T", tz="UTC")
    idx = idx.insert(5, idx[-1] + pd.Timedelta(minutes=6))
    current = pd.DataFrame({"f1": np.random.normal(0, 1, size=len(idx))}, index=idx)

    monitor = Monitor(base, cfg=MonitorConfig(expected_frequency_seconds=60))
    summary = monitor.evaluate(current_features=current)
    assert summary["action"] == "NO_TRADE"
    codes = [a["code"] for a in summary["alerts"]]
    assert "data_gap" in codes


def test_shifted_features_trigger_psi_alert() -> None:
    base = _baseline(200)
    shifted = base.copy()
    shifted["f1"] = shifted["f1"] + 5.0  # strong shift

    monitor = Monitor(base, cfg=MonitorConfig(psi_threshold=0.1))
    summary = monitor.evaluate(current_features=shifted)
    codes = [a["code"] for a in summary["alerts"]]
    assert "feature_drift" in codes
    assert summary["action"] == "NO_TRADE"
