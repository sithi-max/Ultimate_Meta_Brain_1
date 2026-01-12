from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from umb.features.stats_features import compute_stats_features  # noqa: E402
from umb.brains.stats_brain import StatsMathBrain, StatsBrainConfig, permutation_test  # noqa: E402


def _synthetic_prices(n: int = 200) -> pd.Series:
    idx = pd.date_range("2022-01-01", periods=n, freq="T", tz="UTC")
    # Generate trending plus noise to induce autocorrelation
    rng = np.random.default_rng(123)
    noise = rng.normal(0, 0.0005, size=n)
    trend = np.linspace(0, 0.02, num=n)
    price = 1.0 + trend + noise.cumsum()
    return pd.Series(price, index=idx)


def _labels_from_returns(returns: pd.Series) -> pd.Series:
    # Positive when return is above its rolling mean
    rolling_mean = returns.rolling(10, min_periods=10).mean()
    return (returns > rolling_mean).astype(int).fillna(0)


def test_stats_features_constant_segment() -> None:
    idx = pd.date_range("2022-01-01", periods=30, freq="T", tz="UTC")
    df = pd.DataFrame({"close": np.ones(len(idx))}, index=idx)
    feats = compute_stats_features(df, return_window=5, long_window=10)
    assert not feats.isnull().all().all()  # returns some NaNs early but not all


def test_stats_brain_training_and_permutation_drop() -> None:
    prices = _synthetic_prices()
    returns = prices.pct_change()
    df = pd.DataFrame({"close": prices})
    feats = compute_stats_features(df, return_window=20, long_window=40)
    labels = _labels_from_returns(returns)

    cfg = StatsBrainConfig(calibration_method="sigmoid", calibration_cv=3, n_splits=4, random_state=42)
    brain = StatsMathBrain(cfg=cfg, feature_columns=list(feats.columns))
    metrics = brain.train(feats, labels)

    assert metrics["auc"] > 0.55  # weak but above random
    assert metrics["pr_auc"] > 0.5
    assert "top_coefficients" in metrics

    perm_aucs = permutation_test(brain, feats, labels, n_permutations=5, random_state=7)
    finite_perm = [a for a in perm_aucs if np.isfinite(a)]
    assert finite_perm  # have some results
    assert np.mean(finite_perm) < metrics["auc"]  # permutation should drop performance

    signal = brain.predict_signal(feats.tail(1), symbol="EURUSD", tf="m5")
    assert signal.direction in {"BUY", "SELL"}
    assert 0.0 <= signal.prob <= 1.0
    assert 0.0 <= signal.confidence <= 1.0
