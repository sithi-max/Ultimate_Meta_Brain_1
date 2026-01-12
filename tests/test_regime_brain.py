from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from umb.brains.regime_brain import RegimeBrain, RegimeBrainConfig  # noqa: E402
from umb.features.regime_features import compute_regime_features  # noqa: E402


def _trend_prices(n: int = 400) -> pd.DataFrame:
    idx = pd.date_range("2022-01-01", periods=n, freq="T", tz="UTC")
    rng = np.random.default_rng(7)
    drift = np.linspace(0, 0.03, num=n)
    noise = rng.normal(0, 0.0003, size=n).cumsum()
    close = 1.0 + drift + noise
    open_ = close - 0.0002
    high = close + 0.0004
    low = close - 0.0004
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


def _range_prices(n: int = 400) -> pd.DataFrame:
    idx = pd.date_range("2022-01-01", periods=n, freq="T", tz="UTC")
    rng = np.random.default_rng(11)
    price = np.ones(n)
    shock = rng.normal(0, 0.0006, size=n)
    for i in range(1, n):
        # Weak mean-reversion around 1.0
        price[i] = price[i - 1] + -0.15 * (price[i - 1] - 1.0) + shock[i]
    close = price
    open_ = close + rng.normal(0, 0.0001, size=n)
    high = np.maximum(open_, close) + 0.0003
    low = np.minimum(open_, close) - 0.0003
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


def test_trending_series_classified_as_trend() -> None:
    df_trend = _trend_prices()
    df_range = _range_prices()

    feats_trend = compute_regime_features(df_trend)
    feats_range = compute_regime_features(df_range)
    train_feats = pd.concat([feats_trend, feats_range]).dropna()

    cfg = RegimeBrainConfig(
        n_clusters=6,
        smoothing_alpha=0.3,
        min_regime_bars=4,
        random_state=0,
        enable_vol_head=False,
    )
    brain = RegimeBrain(cfg=cfg)
    brain.fit(train_feats)

    trend_pred = brain.predict(feats_trend, reset_state=True).dropna()
    counts = trend_pred["regime"].value_counts(normalize=True)
    trend_ratio = counts.get("TREND_UP", 0.0) + counts.get("TREND_DOWN", 0.0)
    assert trend_ratio > 0.55


def test_mean_reverting_series_classified_as_range_or_chop() -> None:
    df_trend = _trend_prices()
    df_range = _range_prices()
    feats_trend = compute_regime_features(df_trend)
    feats_range = compute_regime_features(df_range)

    brain = RegimeBrain(RegimeBrainConfig(random_state=1, enable_vol_head=False))
    brain.fit(pd.concat([feats_trend, feats_range]).dropna())

    range_pred = brain.predict(feats_range, reset_state=True).dropna()
    counts = range_pred["regime"].value_counts(normalize=True)
    range_like = counts.get("RANGE", 0.0) + counts.get("CHOP", 0.0)
    assert range_like > 0.55

    # Probabilities should be well-formed (sum ~ 1) and confidence bounded
    sample_row = range_pred.iloc[-1]
    prob_sum = float(sample_row[["TREND_UP", "TREND_DOWN", "RANGE", "HIGH_VOL", "LOW_VOL", "CHOP"]].sum())
    assert 0.9 <= prob_sum <= 1.1
    assert 0.0 <= float(sample_row["regime_confidence"]) <= 1.0
