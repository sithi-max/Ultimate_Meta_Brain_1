from __future__ import annotations

from typing import Dict

import joblib
import pandas as pd

import config
from core.logging_utils import get_logger
from ml_models.feature_spec import FEATURE_COLUMNS

_logger = get_logger(__name__)


class ModelRegistry:
    def __init__(self, paths: Dict[str, str]):
        self.paths = paths
        self._cache: Dict[str, object] = {}

    def _load(self, path: str):
        if not path:
            return None
        if path in self._cache:
            return self._cache[path]
        try:
            model = joblib.load(path)
            self._cache[path] = model
            _logger.info("Loaded model from %s", path)
            return model
        except FileNotFoundError:
            _logger.warning("Model file not found at %s", path)
        except Exception as exc:  # pragma: no cover - defensive
            _logger.error("Failed to load model %s: %s", path, exc)
        return None

    def get_model_for_regime(self, regime: str):
        if regime == "trend_up":
            return self._load(self.paths.get("REGIME_UP_MODEL_PATH"))
        if regime == "trend_down":
            return self._load(self.paths.get("REGIME_DOWN_MODEL_PATH"))
        return self._load(self.paths.get("MAIN_MODEL_PATH"))

    def predict_p_up(self, features: pd.Series, regime: str) -> float:
        model = self.get_model_for_regime(regime)
        if model is None:
            return 0.5
        try:
            values = features[FEATURE_COLUMNS].values.reshape(1, -1)
            prob = model.predict_proba(values)[0, 1]
            return float(prob)
        except Exception as exc:  # pragma: no cover - defensive
            _logger.error("Model prediction failed: %s", exc)
            return 0.5


_registry = ModelRegistry(config.get_model_paths())


def get_model_for_regime(regime: str):
    return _registry.get_model_for_regime(regime)


def predict_p_up(features: pd.Series, regime: str) -> float:
    return _registry.predict_p_up(features, regime)
