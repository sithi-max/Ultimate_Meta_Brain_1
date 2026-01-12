from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from umb.labels.tp_sl import LabelConfig, derive_target, label_dataset  # noqa: E402


def _idx(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2021-01-01 00:00:00", periods=n, freq="T", tz="UTC")


def test_tp_hits_before_sl() -> None:
    idx = _idx(5)
    df = pd.DataFrame(
        [
            {"open": 1.0000, "high": 1.0000, "low": 0.9990, "close": 1.0000, "spread": 0.0001},
            {"open": 1.0000, "high": 1.0005, "low": 0.9995, "close": 1.0002, "spread": 0.0001},
            {"open": 1.0002, "high": 1.0020, "low": 1.0001, "close": 1.0015, "spread": 0.0001},
            {"open": 1.0015, "high": 1.0016, "low": 1.0005, "close": 1.0007, "spread": 0.0001},
            {"open": 1.0007, "high": 1.0008, "low": 1.0000, "close": 1.0001, "spread": 0.0001},
        ],
        index=idx,
    )
    cfg = LabelConfig(tp_pips=10, sl_pips=10, lookahead_bars=3, slippage_pips=0.0)
    labels = derive_target(df, "EURUSD", "m1", cfg)
    assert labels.iloc[0] == 1.0
    assert np.isnan(labels.iloc[-1])  # last bar has no lookahead


def test_sl_hits_before_tp() -> None:
    idx = _idx(4)
    df = pd.DataFrame(
        [
            {"open": 1.0000, "high": 1.0000, "low": 0.9990, "close": 1.0000, "spread": 0.0001},
            {"open": 1.0000, "high": 1.0003, "low": 0.9985, "close": 0.9988, "spread": 0.0001},
            {"open": 0.9988, "high": 0.9992, "low": 0.9984, "close": 0.9989, "spread": 0.0001},
            {"open": 0.9989, "high": 0.9990, "low": 0.9983, "close": 0.9985, "spread": 0.0001},
        ],
        index=idx,
    )
    cfg = LabelConfig(tp_pips=10, sl_pips=10, lookahead_bars=2, slippage_pips=0.0)
    labels = derive_target(df, "EURUSD", "m1", cfg)
    assert labels.iloc[0] == 0.0


def test_neither_hit_returns_nan() -> None:
    idx = _idx(4)
    df = pd.DataFrame(
        [
            {"open": 1.0000, "high": 1.0000, "low": 0.9990, "close": 1.0000, "spread": 0.0001},
            {"open": 1.0000, "high": 1.0008, "low": 0.9994, "close": 1.0004, "spread": 0.0001},
            {"open": 1.0004, "high": 1.0009, "low": 0.9992, "close": 1.0005, "spread": 0.0001},
            {"open": 1.0005, "high": 1.0006, "low": 0.9993, "close": 1.0004, "spread": 0.0001},
        ],
        index=idx,
    )
    cfg = LabelConfig(tp_pips=10, sl_pips=10, lookahead_bars=2, slippage_pips=0.0)
    labels = derive_target(df, "EURUSD", "m1", cfg)
    assert np.isnan(labels.iloc[0])


def test_ambiguous_same_bar_hits() -> None:
    idx = _idx(4)
    df = pd.DataFrame(
        [
            {"open": 1.0000, "high": 1.0000, "low": 0.9990, "close": 1.0000, "spread": 0.0001},
            {"open": 1.0000, "high": 1.0020, "low": 0.9980, "close": 1.0005, "spread": 0.0001},
            {"open": 1.0005, "high": 1.0006, "low": 0.9990, "close": 1.0002, "spread": 0.0001},
            {"open": 1.0002, "high": 1.0003, "low": 0.9995, "close": 1.0001, "spread": 0.0001},
        ],
        index=idx,
    )
    cfg = LabelConfig(tp_pips=10, sl_pips=10, lookahead_bars=2, slippage_pips=0.0)
    labels = derive_target(df, "EURUSD", "m1", cfg)
    assert np.isnan(labels.iloc[0])


def test_cost_adjustment_changes_outcome() -> None:
    idx = _idx(3)
    base_rows = [
        {"open": 1.0000, "high": 1.0000, "low": 1.0000, "close": 1.0000},
        {"open": 1.0000, "high": 1.0013, "low": 0.9995, "close": 1.0005},
        {"open": 1.0005, "high": 1.0010, "low": 0.9994, "close": 1.0001},
    ]

    df_low_spread = pd.DataFrame(
        [{**row, "spread": 0.00005} for row in base_rows],
        index=idx,
    )
    df_high_spread = pd.DataFrame(
        [{**row, "spread": 0.0010} for row in base_rows],
        index=idx,
    )

    cfg = LabelConfig(tp_pips=12, sl_pips=12, lookahead_bars=2, slippage_pips=0.0)
    labels_low = derive_target(df_low_spread, "EURUSD", "m1", cfg)
    labels_high = derive_target(df_high_spread, "EURUSD", "m1", cfg)

    assert labels_low.iloc[0] == 1.0  # TP hit with small costs
    assert labels_high.iloc[0] == 0.0  # SL hit once costs widen TP and tighten SL


def test_label_dataset_returns_stats() -> None:
    idx = _idx(4)
    df = pd.DataFrame(
        [
            {"open": 1.0000, "high": 1.0000, "low": 0.9990, "close": 1.0000, "spread": 0.0001},
            {"open": 1.0000, "high": 1.0005, "low": 0.9995, "close": 1.0002, "spread": 0.0001},
            {"open": 1.0002, "high": 1.0020, "low": 1.0001, "close": 1.0015, "spread": 0.0001},
            {"open": 1.0015, "high": 1.0016, "low": 1.0005, "close": 1.0007, "spread": 0.0001},
        ],
        index=idx,
    )
    cfg = LabelConfig(tp_pips=10, sl_pips=10, lookahead_bars=2, slippage_pips=0.0)
    df_labeled, stats = label_dataset("EURUSD", "m1", df, cfg)

    assert "label" in df_labeled.columns
    assert stats["tp_ratio"] > 0
    assert stats["mean_time_to_hit"] is None or isinstance(stats["mean_time_to_hit"], pd.Timedelta)
