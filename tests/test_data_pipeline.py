from __future__ import annotations

import pandas as pd
import pytest

from data_pipeline import pipeline


def test_load_m1_cleans_and_normalizes(tmp_path) -> None:
    raw_dir = tmp_path / "data" / "history" / "EURUSD" / "m1" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        # Valid row
        {"time": "2020-01-01 00:00:00", "open": 1.10, "high": 1.20, "low": 1.00, "close": 1.15, "volume": 10},
        # Duplicate timestamp that should be kept (keep='last')
        {"time": "2020-01-01 00:00:00", "open": 1.11, "high": 1.21, "low": 1.01, "close": 1.16, "volume": 8},
        # Invalid time -> removed
        {"time": "bad", "open": 1.0, "high": 1.1, "low": 0.9, "close": 1.0, "volume": 1},
        # Impossible candle -> removed (high < max(open, close))
        {"time": "2020-01-01 00:01:00", "open": 1.2, "high": 1.05, "low": 1.0, "close": 1.15, "volume": 5},
        # Valid with bid/ask -> spread derived
        {
            "time": "2020-01-01 00:02:00",
            "open": 1.2,
            "high": 1.3,
            "low": 1.1,
            "close": 1.25,
            "volume": 7,
            "bid": 1.2490,
            "ask": 1.2510,
        },
    ]
    pd.DataFrame(rows).to_csv(raw_dir / "sample.csv", index=False)

    df = pipeline.load_m1("EURUSD", root=tmp_path / "data" / "history", chunk_size=2)

    assert len(df) == 2
    assert df.index.tz is not None
    assert df.index.is_monotonic_increasing

    first = df.iloc[0]
    assert first["open"] == pytest.approx(1.11)
    assert first["close"] == pytest.approx(1.16)

    last = df.iloc[-1]
    assert last["spread"] == pytest.approx(0.0020)


def test_build_timeframes_and_leakage() -> None:
    idx = pd.date_range("2020-01-01 00:01:00", periods=10, freq="T", tz="UTC")
    opens = pd.Series([1.00 + i * 0.01 for i in range(10)], index=idx)

    df_m1 = pd.DataFrame(
        {
            "open": opens,
            "high": opens + 0.05,
            "low": opens - 0.05,
            "close": opens + 0.02,
            "volume": range(1, 11),
            "spread": [0.0001 * (i + 1) for i in range(10)],
        },
        index=idx,
    )

    tf_dfs = pipeline.build_timeframes(df_m1, tfs=["m5"])
    df_m5 = tf_dfs["m5"]

    assert len(df_m5) == 2
    first = df_m5.iloc[0]
    assert first["open"] == pytest.approx(df_m1.iloc[0]["open"])
    assert first["close"] == pytest.approx(df_m1.iloc[4]["close"])
    assert first["high"] == pytest.approx((df_m1["high"].iloc[:5]).max())
    assert first["low"] == pytest.approx((df_m1["low"].iloc[:5]).min())
    assert first["volume"] == pytest.approx(sum(range(1, 6)))
    assert first["spread"] == pytest.approx(df_m1["spread"].iloc[:5].mean())

    pipeline.validate_no_leakage_resample(df_m1, df_m5, tf="m5")
