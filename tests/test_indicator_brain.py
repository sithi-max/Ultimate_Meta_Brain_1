from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from umb.brains.indicator_brain import IndicatorBehaviorBrain, IndicatorBrainConfig  # noqa: E402
from umb.features.common import FEATURE_COLUMNS  # noqa: E402
from umb.registry.artifacts import load_artifact, save_artifact  # noqa: E402


def _synthetic_features(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    idx = pd.date_range("2022-01-01", periods=n, freq="T", tz="UTC")
    # Start with zeros for all columns, then overwrite a few with signal
    data = {col: np.zeros(n, dtype=float) for col in FEATURE_COLUMNS}
    signal_base = rng.normal(0, 1, size=n)
    data["rsi_14"] = signal_base * 0.5 + 50
    data["macd"] = signal_base + rng.normal(0, 0.5, size=n)
    data["ema_20"] = rng.normal(0, 1, size=n)
    return pd.DataFrame(data, index=idx)


def _synthetic_labels(df: pd.DataFrame) -> pd.Series:
    # Positive class when macd + rsi deviation is high
    score = df["macd"] + 0.02 * (df["rsi_14"] - 50)
    y = (score > 0).astype(int)
    return y


def test_indicator_brain_training_and_prediction(tmp_path: Path) -> None:
    df = _synthetic_features()
    labels = _synthetic_labels(df)

    cfg = IndicatorBrainConfig(calibration_method="sigmoid", calibration_cv=3, n_splits=4, threshold=0.5, random_state=123)
    brain = IndicatorBehaviorBrain(cfg=cfg)
    metrics = brain.train(df, labels)

    assert "auc" in metrics and metrics["auc"] > 0.7
    assert "pr_auc" in metrics and metrics["pr_auc"] > 0.7

    probs = brain.predict_proba(df.tail(10))
    assert probs.shape[0] == 10
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    signal = brain.predict_signal(df.tail(1), symbol="EURUSD", tf="m15")
    assert signal.symbol == "EURUSD"
    assert signal.tf == "m15"
    assert signal.direction in {"BUY", "SELL"}
    assert 0.0 <= signal.prob <= 1.0
    assert 0.0 <= signal.confidence <= 1.0

    # Persist and reload artifact
    model_path, meta_path = save_artifact("indicator_test", brain.model, brain.to_artifact_metadata(), root=tmp_path)
    assert model_path.exists()
    assert meta_path.exists()

    loaded_model, metadata = load_artifact("indicator_test", root=tmp_path)
    assert metadata["feature_columns"] == brain.feature_columns
    # Predict with loaded model to ensure compatibility
    loaded_probs = loaded_model.predict_proba(df.tail(5))[:, 1]
    assert loaded_probs.shape[0] == 5
