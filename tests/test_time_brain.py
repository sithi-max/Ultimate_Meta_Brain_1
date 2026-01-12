from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from umb.brains.time_brain import TimeBehaviorBrain, TimeBrainConfig  # noqa: E402


def _synthetic_time_features(n: int = 24 * 20) -> tuple[pd.DataFrame, pd.Series]:
    idx = pd.date_range("2022-01-01", periods=n, freq="H", tz="UTC")
    hours = idx.hour
    days = idx.dayofweek

    # Session flags
    session_asia = ((hours >= 0) & (hours < 8)).astype(int)
    session_london = ((hours >= 7) & (hours < 16)).astype(int)
    session_newyork = ((hours >= 12) & (hours < 21)).astype(int)
    session_overlap = (session_london & session_newyork).astype(int)

    rng = np.random.default_rng(5)
    spread = 0.0003 + 0.00005 * rng.normal(size=n)
    volatility = 0.0015 + 0.0004 * rng.normal(size=n)

    df = pd.DataFrame(
        {
            "hour": hours,
            "day_of_week": days,
            "session_asia": session_asia,
            "session_london": session_london,
            "session_newyork": session_newyork,
            "session_overlap": session_overlap,
            "spread": spread,
            "atr_pct": volatility,
        },
        index=idx,
    )

    # Construct labels with a mild uplift during London morning hours
    base_prob = 0.5
    uplift_hours = ((hours >= 7) & (hours < 12)).astype(float) * 0.15
    probs = np.clip(base_prob + uplift_hours + 0.05 * rng.normal(size=n), 0.01, 0.99)
    labels = pd.Series(rng.binomial(1, probs), index=idx, dtype=float)
    return df, labels


def test_bias_is_bounded_and_reasonable() -> None:
    df, labels = _synthetic_time_features()
    cfg = TimeBrainConfig(bias_cap=0.2, min_samples_total=150, min_bin_samples=10, lr_weight=0.6, random_state=3)
    brain = TimeBehaviorBrain(cfg)
    brain.train(df, labels)

    out = brain.predict_bias(df)
    assert ((out["bias"].abs() <= cfg.bias_cap + 1e-6).all())
    assert ((out["prob"] >= 0.0) & (out["prob"] <= 1.0)).all()
    # Bias alone should not dominate downstream decisions; cap enforces small magnitude
    assert out["bias"].abs().max() <= cfg.bias_cap


def test_stability_under_small_perturbations() -> None:
    df, labels = _synthetic_time_features()
    brain = TimeBehaviorBrain(TimeBrainConfig(bias_cap=0.2, min_samples_total=150, min_bin_samples=10, random_state=4))
    brain.train(df, labels)

    base_out = brain.predict_bias(df)
    perturbed = df.copy()
    rng = np.random.default_rng(42)
    perturbed["spread"] = perturbed["spread"] + 0.00001 * rng.normal(size=len(df))
    perturbed["atr_pct"] = perturbed["atr_pct"] + 0.00005 * rng.normal(size=len(df))

    perturbed_out = brain.predict_bias(perturbed)
    diff = (base_out["bias"] - perturbed_out["bias"]).abs().max()
    assert diff < 0.05  # should be stable to small input noise
