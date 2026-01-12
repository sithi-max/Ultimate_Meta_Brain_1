from __future__ import annotations

"""
Four-model ensemble trainer for EURUSD M1 v2 dataset.

Models:
    A: Trend (LightGBM preferred, RF fallback)
    B: Mean-reversion (LightGBM preferred, RF fallback with different bias)
    C: Meta LightGBM
    D: Meta Logistic Regression

Behavior:
    - Stream dataset in chunks (200k rows) from EURUSD_M1_dataset_v2.csv.
    - Auto-detect datetime column.
    - Keep rows with y in {0, 1}.
    - Build feature sets, drop NaNs, time-based split (last 20% as test).
    - Train/evaluate each model and save artifacts to ml_models/.
"""

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from lgbm_utils import sanitize_lgbm_params

try:
    from lightgbm import LGBMClassifier

    HAS_LGBM = True
except Exception:  # pragma: no cover - optional dependency
    LGBMClassifier = None
    HAS_LGBM = False

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "history" / "EURUSD" / "EURUSD_M1_dataset_v2.csv"
MODELS_DIR = BASE_DIR / "ml_models"
CHUNK_SIZE = 200_000
TEST_FRACTION = 0.2
RANDOM_STATE = 42

TREND_FEATURES: List[str] = [
    "ret_1",
    "ret_3",
    "ret_5",
    "atr_14",
    "rolling_range_10",
    "close_lag_1",
    "close_lag_3",
    "hour_sin",
    "hour_cos",
    "is_london",
    "is_ny",
]

MEANREV_FEATURES_REQUIRED: List[str] = [
    "ret_1",
    "ret_3",
    "rolling_range_10",
    "close_lag_1",
    "close_lag_3",
    "close_lag_5",
    "atr_14",
]
MEANREV_FEATURES_OPTIONAL: List[str] = [
    "rsi_14",
    "ema_10",
    "ema_20",
]

META_FEATURE_CANDIDATES: List[str] = [
    # Base
    "ret_1",
    "ret_3",
    "ret_5",
    "rolling_range_10",
    "atr_14",
    "close_lag_1",
    "close_lag_3",
    "close_lag_5",
    "hour_sin",
    "hour_cos",
    "is_london",
    "is_ny",
    "hour",
    "minute",
    "dayofweek",
    # Optional technicals
    "ema_10",
    "ema_20",
    "ema_50",
    "rsi_14",
    "macd_line",
    "macd_signal",
    "macd_hist",
    "spread_mean",
    "spread_ma_10",
]

LABEL_COLUMN = "y"


def detect_time_column(columns: Iterable[str]) -> Optional[str]:
    candidates = ["time", "Time", "timestamp", "Timestamp", "DateTime"]
    for col in columns:
        if col in candidates or col.lower() in {c.lower() for c in candidates}:
            return col
    return None


def stream_dataset(csv_path: Path, chunk_size: int) -> Tuple[pd.DataFrame, str]:
    """Load dataset in chunks, filter valid labels, return concatenated DataFrame and time column."""
    parts: List[pd.DataFrame] = []
    time_col: Optional[str] = None
    total_rows = 0

    reader = pd.read_csv(csv_path, chunksize=chunk_size, low_memory=False)
    for idx, chunk in enumerate(reader):
        if time_col is None:
            time_col = detect_time_column(chunk.columns)
            if time_col is None:
                raise ValueError("No datetime column found in dataset.")
        if LABEL_COLUMN not in chunk.columns:
            raise ValueError(f"Label column '{LABEL_COLUMN}' not found in dataset.")

        chunk[time_col] = pd.to_datetime(chunk[time_col], errors="coerce")
        chunk = chunk.dropna(subset=[time_col])
        chunk = chunk[chunk[LABEL_COLUMN].isin([0, 1])]

        total_rows += len(chunk)
        parts.append(chunk)
        print(f"[LOAD] Chunk {idx + 1}: kept {len(chunk)} rows (cumulative {total_rows})")
        del chunk

    if not parts:
        raise ValueError("No data loaded from dataset.")

    full_df = pd.concat(parts, ignore_index=True)
    del parts
    return full_df, time_col  # type: ignore[return-value]


def build_feature_list(desired: List[str], available_cols: Sequence[str]) -> List[str]:
    available = [c for c in desired if c in available_cols]
    missing = [c for c in desired if c not in available_cols]
    if missing:
        print(f"Warning: missing features will be skipped: {missing}")
    if not available:
        raise ValueError("No available features from the requested list.")
    return available


def prepare_feature_sets(df: pd.DataFrame) -> Dict[str, List[str]]:
    feature_sets: Dict[str, List[str]] = {}
    feature_sets["trend"] = build_feature_list(TREND_FEATURES, df.columns)

    meanrev_base = build_feature_list(MEANREV_FEATURES_REQUIRED, df.columns)
    meanrev_optional = [c for c in MEANREV_FEATURES_OPTIONAL if c in df.columns]
    if meanrev_optional:
        print(f"Mean-reversion optional features included: {meanrev_optional}")
    feature_sets["meanrev"] = meanrev_base + meanrev_optional

    meta_features = [c for c in META_FEATURE_CANDIDATES if c in df.columns]
    if not meta_features:
        raise ValueError("No meta features available in dataset.")
    feature_sets["meta"] = meta_features
    return feature_sets


def time_based_split(df: pd.DataFrame, time_col: str, test_fraction: float, random_state: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df_sorted = df.sort_values(time_col).reset_index(drop=True)
    split_idx = int(len(df_sorted) * (1 - test_fraction))
    train_df = df_sorted.iloc[:split_idx].copy()
    test_df = df_sorted.iloc[split_idx:].copy()
    train_df = train_df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)  # shuffle train only
    return train_df, test_df


def build_trend_model():
    if HAS_LGBM:
        params = sanitize_lgbm_params(
            {
                "n_estimators": 400,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "max_depth": -1,
                "random_state": RANDOM_STATE,
                "n_jobs": -1,
            }
        )
        return LGBMClassifier(**params)
    return RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def build_meanrev_model():
    if HAS_LGBM:
        params = sanitize_lgbm_params(
            {
                "n_estimators": 400,
                "learning_rate": 0.05,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "max_depth": -1,
                "min_child_samples": 30,
                "random_state": RANDOM_STATE,
                "n_jobs": -1,
            }
        )
        return LGBMClassifier(**params)
    return RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_leaf=4,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def build_meta_lgbm_model():
    if not HAS_LGBM:
        raise ValueError("LightGBM is required for meta_lgbm model.")
    params = sanitize_lgbm_params(
        {
            "n_estimators": 500,
            "learning_rate": 0.03,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "max_depth": -1,
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        }
    )
    return LGBMClassifier(**params)


def build_meta_logreg_model():
    return LogisticRegression(
        penalty="l2",
        C=1.0,
        solver="lbfgs",
        max_iter=200,
        n_jobs=-1,
    )


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
    preds = model.predict(X_test)
    metrics: Dict[str, float] = {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "f1": f1_score(y_test, preds, zero_division=0),
    }
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)[:, 1]
        try:
            metrics["roc_auc"] = roc_auc_score(y_test, proba)
        except ValueError:
            metrics["roc_auc"] = float("nan")
    else:
        metrics["roc_auc"] = float("nan")
    return metrics


def train_and_evaluate(
    df: pd.DataFrame, feature_sets: Dict[str, List[str]], time_col: str
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Tuple[object, List[str]]]]:
    train_df, test_df = time_based_split(df, time_col, TEST_FRACTION, RANDOM_STATE)

    results: Dict[str, Dict[str, float]] = {}

    # Model A: Trend
    trend_feats = feature_sets["trend"]
    trend_train = train_df.dropna(subset=trend_feats + [LABEL_COLUMN])
    trend_test = test_df.dropna(subset=trend_feats + [LABEL_COLUMN])
    model_trend = build_trend_model()
    model_trend.fit(trend_train[trend_feats], trend_train[LABEL_COLUMN])
    metrics_trend = evaluate_model(model_trend, trend_test[trend_feats], trend_test[LABEL_COLUMN])
    results["trend"] = metrics_trend
    print(f"[A_trend] Acc={metrics_trend['accuracy']:.4f} Prec={metrics_trend['precision']:.4f} "
          f"Rec={metrics_trend['recall']:.4f} F1={metrics_trend['f1']:.4f} ROC-AUC={metrics_trend['roc_auc']:.4f}")

    # Model B: Mean-reversion
    meanrev_feats = feature_sets["meanrev"]
    meanrev_train = train_df.dropna(subset=meanrev_feats + [LABEL_COLUMN])
    meanrev_test = test_df.dropna(subset=meanrev_feats + [LABEL_COLUMN])
    model_meanrev = build_meanrev_model()
    model_meanrev.fit(meanrev_train[meanrev_feats], meanrev_train[LABEL_COLUMN])
    metrics_meanrev = evaluate_model(model_meanrev, meanrev_test[meanrev_feats], meanrev_test[LABEL_COLUMN])
    results["meanrev"] = metrics_meanrev
    print(f"[B_meanrev] Acc={metrics_meanrev['accuracy']:.4f} Prec={metrics_meanrev['precision']:.4f} "
          f"Rec={metrics_meanrev['recall']:.4f} F1={metrics_meanrev['f1']:.4f} ROC-AUC={metrics_meanrev['roc_auc']:.4f}")

    # Model C: Meta LightGBM
    meta_feats = feature_sets["meta"]
    meta_train = train_df.dropna(subset=meta_feats + [LABEL_COLUMN])
    meta_test = test_df.dropna(subset=meta_feats + [LABEL_COLUMN])
    model_meta_lgbm = build_meta_lgbm_model()
    model_meta_lgbm.fit(meta_train[meta_feats], meta_train[LABEL_COLUMN])
    metrics_meta = evaluate_model(model_meta_lgbm, meta_test[meta_feats], meta_test[LABEL_COLUMN])
    results["meta_lgbm"] = metrics_meta
    print(f"[C_meta_lgbm] Acc={metrics_meta['accuracy']:.4f} Prec={metrics_meta['precision']:.4f} "
          f"Rec={metrics_meta['recall']:.4f} F1={metrics_meta['f1']:.4f} ROC-AUC={metrics_meta['roc_auc']:.4f}")

    # Model D: Meta Logistic Regression
    logreg_feats = meta_feats
    logreg_train = train_df.dropna(subset=logreg_feats + [LABEL_COLUMN])
    logreg_test = test_df.dropna(subset=logreg_feats + [LABEL_COLUMN])
    model_meta_logreg = build_meta_logreg_model()
    model_meta_logreg.fit(logreg_train[logreg_feats], logreg_train[LABEL_COLUMN])
    metrics_logreg = evaluate_model(model_meta_logreg, logreg_test[logreg_feats], logreg_test[LABEL_COLUMN])
    results["meta_logreg"] = metrics_logreg
    print(f"[D_meta_logreg] Acc={metrics_logreg['accuracy']:.4f} Prec={metrics_logreg['precision']:.4f} "
          f"Rec={metrics_logreg['recall']:.4f} F1={metrics_logreg['f1']:.4f} ROC-AUC={metrics_logreg['roc_auc']:.4f}")

    artifacts = {
        "trend": (model_trend, trend_feats),
        "meanrev": (model_meanrev, meanrev_feats),
        "meta_lgbm": (model_meta_lgbm, meta_feats),
        "meta_logreg": (model_meta_logreg, logreg_feats),
    }
    return results, artifacts


def save_artifacts(artifacts: Dict[str, Tuple[object, List[str]]]) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    save_map = {
        "trend": MODELS_DIR / "eurusd_trend.pkl",
        "meanrev": MODELS_DIR / "eurusd_meanrev.pkl",
        "meta_lgbm": MODELS_DIR / "eurusd_meta_lgbm.pkl",
        "meta_logreg": MODELS_DIR / "eurusd_meta_logreg.pkl",
    }
    for key, (model, features) in artifacts.items():
        path = save_map[key]
        joblib.dump({"model": model, "feature_names": features}, path)
        print(f"[ensemble_trainer] Saved {path.name} to {path}")


def main() -> None:
    csv_path = DATA_PATH
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    print(f"Loading dataset from {csv_path} with chunk size {CHUNK_SIZE} ...")
    df, time_col = stream_dataset(csv_path, CHUNK_SIZE)
    print(f"Total rows loaded: {len(df)}")

    feature_sets = prepare_feature_sets(df)
    results, artifacts = train_and_evaluate(df, feature_sets, time_col)
    save_artifacts(artifacts)

    print("\n=== Summary metrics ===")
    for name, m in results.items():
        print(f"[{name}] Acc={m['accuracy']:.4f} Prec={m['precision']:.4f} Rec={m['recall']:.4f} "
              f"F1={m['f1']:.4f} ROC-AUC={m['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
