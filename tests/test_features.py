from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure src package is importable when running tests from repo root
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from umb.features.common import (  # noqa: E402
    FEATURE_COLUMNS,
    add_common_features,
    assert_no_lookahead,
)
from umb.features.store import save_features  # noqa: E402


def _synthetic_df(length: int = 200) -> pd.DataFrame:
    idx = pd.date_range("2021-01-01 00:00:00", periods=length, freq="T", tz="UTC")
    base = np.linspace(1.0, 1.5, num=length)
    close = pd.Series(base + 0.001 * np.sin(np.arange(length)), index=idx)
    open_ = close - 0.0005
    high = close + 0.001
    low = close - 0.001
    volume = pd.Series(np.arange(1, length + 1), index=idx)
    spread = pd.Series(0.0001 + 0.00001 * np.cos(np.arange(length)), index=idx)
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "spread": spread,
        },
        index=idx,
    )


def test_feature_columns_and_nan_warmup() -> None:
    df = _synthetic_df()
    feats = add_common_features(df)

    assert set(FEATURE_COLUMNS).issubset(set(feats.columns))
    # After sufficient warmup all rolling-based columns should be finite
    warmup_cutoff = 60  # covers max window (50) with buffer
    assert not feats.iloc[warmup_cutoff:][FEATURE_COLUMNS].isna().any().any()


def test_no_lookahead_recompute_matches_truncated() -> None:
    df = _synthetic_df()
    feats = add_common_features(df)

    probe_ts = df.index[120]
    truncated = df.loc[:probe_ts]
    recomputed = add_common_features(truncated)

    pd.testing.assert_series_equal(
        feats.loc[probe_ts, FEATURE_COLUMNS],
        recomputed.loc[probe_ts, FEATURE_COLUMNS],
        check_names=False,
        check_dtype=False,
        check_exact=False,
        rtol=1e-9,
        atol=1e-9,
    )

    # Helper should not raise
    assert_no_lookahead(feats, df, sample_size=3)


def test_save_features_writes_parquet_and_metadata(tmp_path: Path) -> None:
    df = _synthetic_df(length=80)
    feats = add_common_features(df)
    feats.attrs["data_version"] = "v-test"

    out_path = save_features("eurusd", "m5", feats, root=tmp_path)
    assert out_path.exists()

    meta_path = out_path.with_suffix(out_path.suffix + ".metadata.json")
    assert meta_path.exists()

    metadata = json.loads(meta_path.read_text())
    assert metadata["feature_version"]
    assert metadata["data_version"] == "v-test"
    assert metadata["rows"] == len(feats)
    assert metadata["columns"] == FEATURE_COLUMNS
