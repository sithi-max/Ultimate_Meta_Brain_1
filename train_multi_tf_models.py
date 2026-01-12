from __future__ import annotations

"""
Train LightGBM/XGBoost classifiers per symbol and timeframe using shared feature spec + triple-barrier labels.
Saves calibrated models and metrics, and updates ml_models/model_registry.json.
"""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from ml_models.feature_spec import FEATURE_COLUMNS
from lgbm_utils import sanitize_lgbm_params

try:
    from lightgbm import LGBMClassifier

    HAS_LGBM = True
except Exception:  # pragma: no cover - optional dependency
    LGBMClassifier = None
    HAS_LGBM = False

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except Exception:  # pragma: no cover - optional dependency
    XGBClassifier = None
    HAS_XGB = False

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "ml_models"
REGISTRY_PATH = MODELS_DIR / "model_registry.json"

DEFAULT_SYMBOL = "EURUSD"
DEFAULT_TFS = ("M1", "M5", "M15", "H1")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_tf_dataset(symbol: str, tf: str, base_dir: Path) -> pd.DataFrame:
    symbol_upper = symbol.upper()
    tf_upper = tf.upper()
    if tf_upper == "M1":
        path = base_dir / "data" / "history" / symbol_upper / "m1_dataset.csv"
    else:
        path = base_dir / "data" / "history" / symbol_upper / f"{symbol_upper}_{tf_upper}_dataset.csv"
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found for {symbol_upper} {tf_upper}: {path}")
    df = pd.read_csv(path, parse_dates=["time"])
    if "label" not in df.columns:
        raise ValueError(f"Dataset {path} missing 'label' column.")
    return df


def _time_split(df: pd.DataFrame, train_frac: float = 0.6, val_frac: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_sorted = df.sort_values("time").reset_index(drop=True)
    n = len(df_sorted)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    train_df = df_sorted.iloc[:train_end]
    val_df = df_sorted.iloc[train_end:val_end]
    test_df = df_sorted.iloc[val_end:]
    return train_df, val_df, test_df


def _build_lgbm(params: Dict[str, float]) -> object:
    if not HAS_LGBM:
        raise ImportError("LightGBM not installed.")
    raw_params = {
        "n_estimators": int(params.get("n_estimators", 400)),
        "learning_rate": float(params.get("learning_rate", 0.05)),
        "max_depth": int(params.get("max_depth", -1)),
        "num_leaves": int(params.get("num_leaves", 64)),
        "subsample": float(params.get("subsample", 0.8)),
        "colsample_bytree": float(params.get("colsample_bytree", 0.8)),
        "min_child_samples": int(params.get("min_child_samples", 20)),
        "objective": "binary",
        "n_jobs": -1,
    }
    clean_params = sanitize_lgbm_params(raw_params)
    return LGBMClassifier(**clean_params)


def _build_xgb(params: Dict[str, float]) -> object:
    if not HAS_XGB:
        raise ImportError("XGBoost not installed.")
    return XGBClassifier(
        n_estimators=int(params.get("n_estimators", 400)),
        learning_rate=float(params.get("learning_rate", 0.05)),
        max_depth=int(params.get("max_depth", 6)),
        subsample=float(params.get("subsample", 0.8)),
        colsample_bytree=float(params.get("colsample_bytree", 0.8)),
        min_child_weight=float(params.get("min_child_weight", 1.0)),
        objective="binary:logistic",
        n_jobs=-1,
        eval_metric="logloss",
    )


def _random_params() -> Dict[str, float]:
    return {
        "n_estimators": random.choice([200, 300, 400, 600]),
        "learning_rate": random.choice([0.02, 0.03, 0.05, 0.08, 0.1]),
        "max_depth": random.choice([-1, 4, 6, 8, 10]),
        "num_leaves": random.choice([32, 64, 96, 128, 192]),
        "min_child_samples": random.choice([10, 20, 40, 60]),
        "subsample": random.choice([0.6, 0.75, 0.9, 1.0]),
        "colsample_bytree": random.choice([0.6, 0.75, 0.9, 1.0]),
    }


def _metrics(model, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
    preds = model.predict(X)
    res: Dict[str, float] = {
        "accuracy": accuracy_score(y, preds),
        "precision": precision_score(y, preds, zero_division=0),
        "recall": recall_score(y, preds, zero_division=0),
        "f1": f1_score(y, preds, zero_division=0),
    }
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(X)[:, 1]
        res["roc_auc"] = roc_auc_score(y, prob)
    else:
        res["roc_auc"] = float("nan")
    return res


def _hyperparameter_search(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_trials: int = 12,
    prefer_xgb: bool = False,
) -> Tuple[object, Dict[str, float]]:
    best_model = None
    best_score = -1.0
    best_params: Dict[str, float] = {}

    for i in range(n_trials):
        params = _random_params()
        try:
            model = _build_xgb(params) if prefer_xgb else _build_lgbm(params)
        except Exception as exc:
            print(f"[search] Skipping trial {i}: cannot build model ({exc})")
            continue

        model.fit(X_train, y_train)
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_val)[:, 1]
            score = roc_auc_score(y_val, proba)
        else:
            score = accuracy_score(y_val, model.predict(X_val))

        print(f"[search] Trial {i+1}/{n_trials} score={score:.4f} params={params}")
        if score > best_score:
            best_score = score
            best_model = model
            best_params = params

    if best_model is None:
        raise RuntimeError("Hyperparameter search failed to produce a model.")
    return best_model, best_params


def _calibrate(model, X_val: pd.DataFrame, y_val: pd.Series) -> object:
    try:
        calib = CalibratedClassifierCV(model, cv="prefit", method="sigmoid")
        calib.fit(X_val, y_val)
        return calib
    except Exception as exc:
        print(f"[calibration] Skipping calibration: {exc}")
        return model


def _save_metrics(path: Path, metrics: Dict[str, float], feature_list: List[str], timeframe: str, symbol: str) -> None:
    payload = {
        "symbol": symbol.upper(),
        "timeframe": timeframe.upper(),
        "metrics": metrics,
        "features": feature_list,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[metrics] Saved metrics -> {path}")


def _update_registry(symbol: str, tf_to_model: Dict[str, str]) -> None:
    registry = {}
    if REGISTRY_PATH.exists():
        with REGISTRY_PATH.open("r", encoding="utf-8") as f:
            registry = json.load(f) or {}
    sym_key = symbol.lower()
    entry = registry.get(sym_key, {})
    entry.update({tf: Path(path).name for tf, path in tf_to_model.items()})
    registry[sym_key] = entry
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REGISTRY_PATH.open("w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)
    print(f"[registry] Updated model registry for {sym_key} -> {REGISTRY_PATH}")


def _walk_forward_yearly(df: pd.DataFrame, features: List[str], base_params: Dict[str, float], prefer_xgb: bool) -> List[Dict[str, float]]:
    df["year"] = df["time"].dt.year
    years = sorted(df["year"].unique().tolist())
    results: List[Dict[str, float]] = []
    for yr in years[1:]:
        train_df = df[df["year"] < yr]
        test_df = df[df["year"] == yr]
        if len(train_df) < 500 or len(test_df) < 200:
            continue
        X_train, y_train = train_df[features], train_df["label"]
        X_test, y_test = test_df[features], test_df["label"]
        model = _build_xgb(base_params) if prefer_xgb else _build_lgbm(base_params)
        model.fit(X_train, y_train)
        res = _metrics(model, X_test, y_test)
        res["year"] = int(yr)
        results.append(res)
        print(f"[walk] {yr}: roc_auc={res['roc_auc']:.4f} f1={res['f1']:.4f}")
    return results


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------


def train_symbol_tf(symbol: str, tf: str, prefer_xgb: bool, walk_forward: bool, trials: int) -> Tuple[str, Dict[str, float]]:
    df = _load_tf_dataset(symbol, tf, BASE_DIR)
    if not set(FEATURE_COLUMNS).issubset(df.columns):
        missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
        raise ValueError(f"Dataset for {symbol} {tf} missing required features: {missing}")

    train_df, val_df, test_df = _time_split(df)
    X_train, y_train = train_df[FEATURE_COLUMNS], train_df["label"]
    X_val, y_val = val_df[FEATURE_COLUMNS], val_df["label"]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df["label"]

    base_model, best_params = _hyperparameter_search(X_train, y_train, X_val, y_val, n_trials=trials, prefer_xgb=prefer_xgb)
    calibrated = _calibrate(base_model, X_val, y_val)
    calibrated.fit(pd.concat([X_train, X_val]), pd.concat([y_train, y_val]))

    metrics_test = _metrics(calibrated, X_test, y_test)
    metrics_test["train_size"] = float(len(train_df))
    metrics_test["val_size"] = float(len(val_df))
    metrics_test["test_size"] = float(len(test_df))
    metrics_test["best_params"] = best_params

    if walk_forward:
        metrics_test["walk_forward"] = _walk_forward_yearly(df, FEATURE_COLUMNS, best_params, prefer_xgb)

    model_filename = f"{symbol.lower()}_{tf.lower()}_meta_lgbm.pkl"
    model_path = MODELS_DIR / model_filename
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": calibrated, "features": FEATURE_COLUMNS, "params": best_params}, model_path)
    print(f"[save] Saved model -> {model_path}")

    metrics_path = MODELS_DIR / f"{symbol.lower()}_{tf.lower()}_metrics.json"
    _save_metrics(metrics_path, metrics_test, FEATURE_COLUMNS, tf, symbol)

    return str(model_path), metrics_test


def main() -> None:
    parser = argparse.ArgumentParser(description="Train multi-timeframe models per symbol.")
    parser.add_argument("--symbol", type=str, default=DEFAULT_SYMBOL, help="Symbol to train, e.g., EURUSD")
    parser.add_argument("--timeframes", type=str, default="M1,M5,M15,H1", help="Comma-separated timeframes")
    parser.add_argument("--prefer-xgb", action="store_true", help="Use XGBoost instead of LightGBM if available")
    parser.add_argument("--trials", type=int, default=12, help="Random search trials per tf")
    parser.add_argument("--walk-forward", action="store_true", help="Run optional walk-forward evaluation")
    args = parser.parse_args()

    symbol = args.symbol.upper()
    tfs = [tf.strip().upper() for tf in args.timeframes.split(",") if tf.strip()]

    tf_to_model: Dict[str, str] = {}
    metrics_all: Dict[str, Dict[str, float]] = {}
    for tf in tfs:
        print(f"\n===== Training {symbol} {tf} =====")
        try:
            model_path, metrics = train_symbol_tf(symbol, tf, prefer_xgb=args.prefer_xgb, walk_forward=args.walk_forward, trials=args.trials)
            tf_to_model[tf.lower()] = model_path
            metrics_all[tf] = metrics
        except Exception as exc:
            print(f"[error] Failed to train {symbol} {tf}: {exc}")

    if tf_to_model:
        _update_registry(symbol, tf_to_model)
        print(f"[summary] Trained models: {tf_to_model}")
    else:
        print("[summary] No models trained.")

    summary_path = MODELS_DIR / f"{symbol.lower()}_metrics_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_all, f, indent=2)
    print(f"[summary] Metrics summary -> {summary_path}")


if __name__ == "__main__":
    main()
