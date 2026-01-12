from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

import config
from core.logging_utils import get_logger
from data_pipeline import feature_engineer
from lgbm_utils import sanitize_lgbm_params
from ml_models.feature_spec import FEATURE_COLUMNS

try:  # Optional extras
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover - optional dependency
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except Exception:  # pragma: no cover - optional dependency
    LGBMClassifier = None

_logger = get_logger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_REGISTRY = BASE_DIR / "model_registry.json"

# Default dataset locations for multi-timeframe training
DEFAULT_TF_DATASETS: Dict[str, str] = {
    "M1": str(BASE_DIR.parent / "data" / "history" / "EURUSD" / "EURUSD_M1_dataset_v2.csv"),
    "M5": str(BASE_DIR.parent / "data" / "history" / "EURUSD" / "EURUSD_M5_dataset_v2.csv"),
    "M15": str(BASE_DIR.parent / "data" / "history" / "EURUSD" / "EURUSD_M15_dataset_v2.csv"),
    "H1": str(BASE_DIR.parent / "data" / "history" / "EURUSD" / "EURUSD_H1_dataset_v2.csv"),
}


def _prepare_dataset(path: str) -> pd.DataFrame:
    from data_pipeline.data_fetcher import load_history_csv

    df = load_history_csv(path)
    if df.empty:
        raise ValueError(f"No data loaded from {path}")
    df_feat = feature_engineer.add_features(df)
    df_feat["target"] = (df_feat["close"].shift(-1) > df_feat["close"]).astype(int)
    df_feat = df_feat.iloc[:-1].copy()

    thresholds = config.get_regime_thresholds()
    vol_low = thresholds.get("vol_low", 0.0005)
    vol_high = thresholds.get("vol_high", 0.002)
    slope_up = thresholds.get("slope_up", 0.0)
    slope_down = thresholds.get("slope_down", 0.0)

    df_feat["slope_50"] = df_feat["sma_50"].diff()
    df_feat["vol_50"] = df_feat["return_1"].rolling(50).std()
    df_feat["regime"] = "range"
    df_feat.loc[df_feat["vol_50"] < vol_low, "regime"] = "low_vol"
    df_feat.loc[df_feat["vol_50"] > vol_high, "regime"] = "high_vol"
    df_feat.loc[df_feat["slope_50"] > slope_up, "regime"] = "trend_up"
    df_feat.loc[df_feat["slope_50"] < slope_down, "regime"] = "trend_down"

    df_feat.dropna(inplace=True)
    return df_feat


def _prepare_tf_dataset(path: str, feature_cols: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Prepare a dataset for a specific timeframe. If 'y' exists it is used; otherwise
    the next-bar direction is built from close prices.
    """
    df = pd.read_csv(path, parse_dates=["time"], low_memory=False)
    if "time" in df.columns:
        df = df.sort_values("time").reset_index(drop=True)

    if feature_cols is None:
        # Infer feature columns: use provided FEATURE_COLUMNS if available in df, otherwise compute via feature_engineer
        if set(FEATURE_COLUMNS).issubset(df.columns):
            feature_cols = FEATURE_COLUMNS
        else:
            if not {"open", "high", "low", "close"}.issubset(df.columns):
                raise ValueError(f"Dataset {path} missing OHLC columns and feature set could not be inferred.")
            df = feature_engineer.add_features(df)
            feature_cols = FEATURE_COLUMNS

    if "y" in df.columns:
        target = df["y"]
    else:
        if "close" not in df.columns:
            raise ValueError(f"Dataset {path} missing close column for target creation.")
        target = (df["close"].shift(-1) > df["close"]).astype(int)
        df["y"] = target

    df = df.dropna(subset=feature_cols + ["y"]).copy()
    df["target"] = df["y"].astype(int)
    return df


def _split_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(df)
    train_end = int(n * 0.7)
    valid_end = int(n * 0.85)
    train = df.iloc[:train_end]
    valid = df.iloc[train_end:valid_end]
    test = df.iloc[valid_end:]
    return train, valid, test


def _build_candidate_models(random_state: int = 42):
    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=random_state
        )
    }
    if XGBClassifier:
        models["xgboost"] = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.8,
            objective="binary:logistic",
            random_state=random_state,
            eval_metric="logloss",
        )
    if LGBMClassifier:
        params = sanitize_lgbm_params(
            {
                "n_estimators": 400,
                "max_depth": -1,
                "learning_rate": 0.05,
                "subsample": 0.9,
                "colsample_bytree": 0.8,
                "random_state": random_state,
            }
        )
        models["lightgbm"] = LGBMClassifier(**params)
    return models


def _select_and_train_model(train: pd.DataFrame, valid: pd.DataFrame) -> Tuple[str, object]:
    X_train, y_train = train[FEATURE_COLUMNS], train["target"]
    X_valid, y_valid = valid[FEATURE_COLUMNS], valid["target"]
    candidates = _build_candidate_models()
    best_name = None
    best_model = None
    best_acc = -np.inf
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_valid)
        acc = accuracy_score(y_valid, preds)
        _logger.info("Model %s validation accuracy: %.4f", name, acc)
        if acc > best_acc:
            best_acc = acc
            best_name = name
            best_model = model
    _logger.info("Selected model: %s", best_name)
    return best_name or "random_forest", best_model


def _evaluate_model(model, test: pd.DataFrame) -> Dict[str, float]:
    X_test, y_test = test[FEATURE_COLUMNS], test["target"]
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs > 0.5).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probs),
    }
    for k, v in metrics.items():
        _logger.info("Test %s: %.4f", k, v)
    return metrics


def _ensure_model_dir(path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def train_all_models() -> None:
    paths = config.get_model_paths()
    data_path = paths.get("EURUSD_M1_CSV") or "data/history/EURUSD_M1.csv"
    if not data_path:
        raise ValueError("EURUSD_M1_CSV path not set in config.")

    df = _prepare_dataset(data_path)
    train, valid, test = _split_data(df)
    _, main_model = _select_and_train_model(train, valid)
    _evaluate_model(main_model, test)

    main_path = paths.get("MAIN_MODEL_PATH", "models/ml_main.pkl")
    _ensure_model_dir(main_path)
    joblib.dump(main_model, main_path)
    _logger.info("Saved main model to %s", main_path)

    def _train_regime_specific(regime: str, path_key: str):
        subset = df[df["regime"] == regime]
        if len(subset) < 500:
            _logger.warning("Not enough data for %s regime model. Skipping.", regime)
            return None
        train_r, valid_r, test_r = _split_data(subset)
        _, model_r = _select_and_train_model(train_r, valid_r)
        _evaluate_model(model_r, test_r)
        model_path = paths.get(path_key)
        if model_path:
            _ensure_model_dir(model_path)
            joblib.dump(model_r, model_path)
            _logger.info("Saved %s model to %s", regime, model_path)
        return model_r

    _train_regime_specific("trend_up", "REGIME_UP_MODEL_PATH")
    _train_regime_specific("trend_down", "REGIME_DOWN_MODEL_PATH")


def _train_tf_models_for_dataset(tf: str, path: str, save_dir: Path) -> Optional[Dict[str, object]]:
    """
    Train LightGBM (preferred) and LogisticRegression models for a given timeframe dataset.
    Returns registry entry or None if training failed.
    """
    if not Path(path).exists():
        _logger.warning("Dataset for %s not found at %s", tf, path)
        return None

    df = _prepare_tf_dataset(path)
    feature_cols = FEATURE_COLUMNS if set(FEATURE_COLUMNS).issubset(df.columns) else [c for c in df.columns if c not in {"y", "target"}]

    X = df[feature_cols]
    y = df["target"] if "target" in df.columns else df["y"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False, stratify=None)

    # LightGBM or RF fallback
    if LGBMClassifier:
        params = sanitize_lgbm_params(
            {
                "n_estimators": 400,
                "learning_rate": 0.05,
                "subsample": 0.9,
                "colsample_bytree": 0.8,
                "random_state": 42,
            }
        )
        model_main = LGBMClassifier(**params)
    else:
        model_main = RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=42
        )

    model_main.fit(X_train, y_train)
    proba = model_main.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    _logger.info("[%s] Main model AUC: %.4f", tf, auc)

    # Logistic baseline
    model_logreg = LogisticRegression(max_iter=500, n_jobs=-1)
    model_logreg.fit(X_train, y_train)
    proba_lr = model_logreg.predict_proba(X_test)[:, 1]
    auc_lr = roc_auc_score(y_test, proba_lr)
    _logger.info("[%s] Logistic model AUC: %.4f", tf, auc_lr)

    save_dir.mkdir(parents=True, exist_ok=True)
    lgb_path = save_dir / f"eurusd_{tf.lower()}_meta_lgbm.pkl"
    lr_path = save_dir / f"eurusd_{tf.lower()}_meta_logreg.pkl"

    joblib.dump({"model": model_main, "feature_names": feature_cols, "timeframe": tf}, lgb_path)
    joblib.dump({"model": model_logreg, "feature_names": feature_cols, "timeframe": tf}, lr_path)
    _logger.info("[%s] Saved models to %s and %s", tf, lgb_path.name, lr_path.name)

    return {
        "timeframe": tf,
        "feature_names": feature_cols,
        "models": {
            "lgbm": {"path": str(lgb_path), "auc": auc},
            "logreg": {"path": str(lr_path), "auc": auc_lr},
        },
    }


def train_multitimeframe_models(tf_datasets: Optional[Dict[str, str]] = None) -> Dict[str, Dict]:
    """
    Train models for M1, M5, M15, H1 (if datasets exist) and write a JSON registry
    describing available timeframes, model paths, and feature names.
    """
    datasets = {**DEFAULT_TF_DATASETS, **(tf_datasets or {})}
    save_dir = BASE_DIR

    registry: Dict[str, Dict] = {}
    for tf, path in datasets.items():
        entry = _train_tf_models_for_dataset(tf, path, save_dir)
        if entry:
            registry[tf] = entry

    if registry:
        MODEL_REGISTRY.parent.mkdir(parents=True, exist_ok=True)
        with MODEL_REGISTRY.open("w", encoding="utf-8") as f:
            json.dump(registry, f, indent=2)
        _logger.info("Wrote model registry with %d timeframes to %s", len(registry), MODEL_REGISTRY)
    else:
        _logger.warning("No timeframe models were trained; registry not updated.")
    return registry


def load_model(path: str):
    if not path or not Path(path).exists():
        _logger.warning("Model path %s missing.", path)
        return None
    return joblib.load(path)


def predict_p_up(row: pd.Series, regime: str) -> float:
    paths = config.get_model_paths()
    regime_map = {
        "trend_up": paths.get("REGIME_UP_MODEL_PATH"),
        "trend_down": paths.get("REGIME_DOWN_MODEL_PATH"),
    }
    model_path = regime_map.get(regime, paths.get("MAIN_MODEL_PATH"))
    model = load_model(model_path)
    if model is None:
        return 0.5
    features = row[FEATURE_COLUMNS].values.reshape(1, -1)
    prob = model.predict_proba(features)[0, 1]
    return float(prob)


if __name__ == "__main__":
    train_all_models()
