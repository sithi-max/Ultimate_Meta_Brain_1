from __future__ import annotations

from typing import List

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

import config
from core.logging_utils import get_logger
from data_pipeline import feature_engineer
from data_pipeline.data_fetcher import load_history_csv
from ml_models.feature_spec import FEATURE_COLUMNS

_logger = get_logger(__name__)


def run_walk_forward(segments: int = 3) -> List[float]:
    data_path = config.get_model_paths().get("EURUSD_M1_CSV", "data/history/EURUSD_M1.csv")
    df_raw = load_history_csv(data_path)
    if df_raw.empty:
        _logger.error("No data for walk-forward.")
        return []
    df_feat = feature_engineer.add_features(df_raw)
    df_feat["target"] = (df_feat["close"].shift(-1) > df_feat["close"]).astype(int)
    df_feat.dropna(inplace=True)
    seg_size = len(df_feat) // segments
    accuracies = []
    for i in range(segments - 1):
        train = df_feat.iloc[: seg_size * (i + 1)]
        test = df_feat.iloc[seg_size * (i + 1) : seg_size * (i + 2)]
        if train.empty or test.empty:
            continue
        model = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
        model.fit(train[FEATURE_COLUMNS], train["target"])
        preds = model.predict(test[FEATURE_COLUMNS])
        acc = accuracy_score(test["target"], preds)
        accuracies.append(acc)
        _logger.info("Walk-forward segment %d accuracy: %.4f", i + 1, acc)
    if accuracies:
        _logger.info("Average walk-forward accuracy: %.4f", sum(accuracies) / len(accuracies))
    return accuracies


if __name__ == "__main__":
    run_walk_forward()
