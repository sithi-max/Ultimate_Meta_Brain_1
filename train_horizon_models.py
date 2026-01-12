"""
Train LightGBM/XGBoost horizon models using prebuilt OHLC parquet datasets.

Run:
    python train_horizon_models.py --symbols EURUSD,GBPUSD --timeframes h1,h6,d1,w1,mn1
"""

from __future__ import annotations

import argparse
import inspect
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight

from lgbm_utils import sanitize_lgbm_params
from features_mtf import SYMBOLS, add_common_features
from risk.risk_manager import pip_size

warnings.filterwarnings("ignore", category=UserWarning, message="^categorical_feature")
warnings.filterwarnings("ignore", category=UserWarning, message="^There are more than")

try:
    from lightgbm import LGBMClassifier

    HAS_LGBM = True
except Exception:  # pragma: no cover
    LGBMClassifier = None
    HAS_LGBM = False

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except Exception:  # pragma: no cover
    XGBClassifier = None
    HAS_XGB = False


BASE_DIR = Path(__file__).resolve().parent
MODEL_ROOT = BASE_DIR / "ml_models"
DEFAULT_DATA_ROOT = BASE_DIR / "data" / "processed"

TF_KEYS = ("h1", "h6", "d1", "w1", "mn1")

TARGET_RULES: Dict[str, Dict[str, float]] = {
    "h1": {"tp_pips": 30.0, "sl_pips": 20.0, "lookahead_bars": 6},
    "h6": {"tp_pips": 70.0, "sl_pips": 45.0, "lookahead_bars": 6},
    "d1": {"tp_pips": 120.0, "sl_pips": 80.0, "lookahead_bars": 5},
    "w1": {"tp_pips": 300.0, "sl_pips": 200.0, "lookahead_bars": 6},
    "mn1": {"tp_pips": 600.0, "sl_pips": 400.0, "lookahead_bars": 3},
}

MIN_ROWS_BY_TF: Dict[str, int] = {"h1": 5000, "h6": 1500, "d1": 600, "w1": 200, "mn1": 60}
MAX_NAN_RATIO = 0.30
MIN_FEATURES = 15
VAL_FRACTION = 0.20
_DATA_CACHE: Dict[Tuple[str, str, Path], Tuple[pd.DataFrame, Dict[str, Any]]] = {}

LGBM_DEFAULT_PARAMS: Dict[str, Any] = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 6,
    "num_leaves": 64,
    "min_child_samples": 60,
    "subsample": 0.85,
    "subsample_freq": 1,
    "colsample_bytree": 0.85,
    "reg_alpha": 0.1,
    "reg_lambda": 0.8,
    "objective": "binary",
    "class_weight": "balanced",
    "n_jobs": -1,
    "random_state": 42,
    "verbosity": -1,
}


def _target_config(tf: str) -> Dict[str, float]:
    tf_key = tf.lower()
    if tf_key not in TARGET_RULES:
        raise ValueError(f"Unsupported timeframe for labeling: {tf}")
    return TARGET_RULES[tf_key]


def _coverage_days(start: Any, end: Any) -> float:
    if start is None or end is None:
        return 0.0
    try:
        delta = end - start
        return float(delta.total_seconds() / 86_400)
    except Exception:
        return 0.0


def _ensure_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    idx = None
    if isinstance(work.index, pd.DatetimeIndex):
        idx = pd.to_datetime(work.index, utc=True, errors="coerce")
    else:
        for cand in ("time", "timestamp", "datetime", "date"):
            if cand in work.columns:
                idx = pd.to_datetime(work[cand], utc=True, errors="coerce")
                work = work.drop(columns=[cand])
                break
    if idx is None:
        raise ValueError("Dataset must include a datetime index or a time column.")

    work.index = idx
    work = work[~work.index.isna()].sort_index()
    work.index.name = "time"
    return work


def _ohlc_agg_dict(df: pd.DataFrame) -> Dict[str, str]:
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "tick_volume" in df.columns:
        agg["tick_volume"] = "sum"
    if "real_volume" in df.columns:
        agg["real_volume"] = "sum"
    if "spread" in df.columns:
        agg["spread"] = "mean"
    return agg


def load_tf_dataset(symbol: str, tf: str, data_root: Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    sym = symbol.upper()
    tf_key = tf.lower()
    base_root = Path(data_root)
    cache_key = (sym, tf_key, base_root.resolve())
    if cache_key in _DATA_CACHE:
        cached_df, cached_info = _DATA_CACHE[cache_key]
        print(
            f"[train_horizon] Reusing cached {sym} {tf_key.upper()} from {cached_info.get('path')} "
            f"rows={len(cached_df):,}"
        )
        return cached_df, cached_info

    if tf_key == "h1":
        file_path = base_root / sym / "h1.parquet"
        folder = base_root / sym / "h1"
        if file_path.exists():
            df = pd.read_parquet(file_path)
            source = str(file_path)
        elif folder.exists():
            parts = sorted(folder.glob("*.parquet"))
            if not parts:
                raise FileNotFoundError(f"No parquet parts found in {folder}")
            frames = [pd.read_parquet(p) for p in parts]
            df = pd.concat(frames, axis=0)
            source = f"{folder} ({len(parts)} parts)"
        else:
            raise FileNotFoundError(f"H1 parquet not found for {sym}: {file_path} or {folder}")

    elif tf_key == "h6":
        h1_df, h1_info = load_tf_dataset(sym, "h1", base_root)
        agg = _ohlc_agg_dict(h1_df)
        df = h1_df.resample("6h", label="right", closed="right").agg(agg)
        df = df.dropna(subset=["open", "close"])
        source = f"{h1_info.get('path', base_root / sym / 'h1')} -> 6H resample"

    elif tf_key in {"d1", "w1", "mn1"}:
        file_path = base_root / sym / tf_key / f"{sym}_{tf_key}.parquet"
        if not file_path.exists():
            raise FileNotFoundError(f"Dataset not found: {file_path}")
        df = pd.read_parquet(file_path)
        source = str(file_path)

    else:
        raise ValueError(f"Unsupported timeframe: {tf}")

    df = _ensure_datetime_index(df)
    required = {"open", "high", "low", "close"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing OHLC columns for {sym} {tf_key.upper()}: {missing}")
    if df.empty:
        raise ValueError(f"{sym} {tf_key.upper()} dataset is empty from {source}")

    start = df.index.min()
    end = df.index.max()
    info: Dict[str, Any] = {
        "path": source,
        "rows": len(df),
        "start": start,
        "end": end,
        "coverage_days": _coverage_days(start, end),
    }
    print(f"[train_horizon] Loaded {sym} {tf_key.upper()} from {source} rows={len(df):,} range={start} -> {end}")
    _DATA_CACHE[cache_key] = (df, info)
    return df, info


def _assert_min_rows(tf: str, tf_df: pd.DataFrame, info: Dict[str, Any]) -> None:
    min_rows = MIN_ROWS_BY_TF.get(tf.lower(), 0)
    if len(tf_df) >= min_rows:
        return

    coverage = float(info.get("coverage_days", 0.0) or 0.0)
    start = info.get("start")
    end = info.get("end")
    path = info.get("path")
    msg = (
        f"Need >= {min_rows} rows for {tf.upper()}, got {len(tf_df)} from {path}. "
        f"range={start}->{end} coverage_days={coverage:.1f}"
    )
    print(f"[train_horizon] {msg}")
    raise AssertionError(msg)


def _derive_pip_target(df: pd.DataFrame, symbol: str, tf: str) -> pd.Series:
    cfg = _target_config(tf)
    lookahead = int(cfg["lookahead_bars"])
    if lookahead <= 0:
        raise ValueError("lookahead_bars must be positive.")

    required = {"high", "low", "close"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing OHLC columns for target construction: {missing}")

    pip = pip_size(symbol)
    if pip <= 0:
        raise ValueError(f"Invalid pip size for {symbol}: {pip}")

    tp_move = cfg["tp_pips"] * pip
    sl_move = cfg["sl_pips"] * pip

    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    n = len(df)
    labels = np.full(n, np.nan, dtype=float)

    for i in range(n):
        entry = closes[i]
        tp_price = entry + tp_move
        sl_price = entry - sl_move

        for step in range(1, lookahead + 1):
            j = i + step
            if j >= n:
                break
            hi = highs[j]
            lo = lows[j]
            if not np.isfinite(hi) or not np.isfinite(lo):
                continue
            hit_tp = hi >= tp_price
            hit_sl = lo <= sl_price

            if hit_tp and hit_sl:
                labels[i] = np.nan
                break
            if hit_tp:
                labels[i] = 1.0
                break
            if hit_sl:
                labels[i] = 0.0
                break

    return pd.Series(labels, index=df.index, name="target")


def _clean_feature_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    drop_cols = {"time", "open", "high", "low", "close", "volume", "future_max", "future_min", "target"}
    numeric = df.select_dtypes(include=[np.number]).copy()
    numeric.replace([np.inf, -np.inf], np.nan, inplace=True)

    candidate_cols = [c for c in numeric.columns if c not in drop_cols]
    features = numeric[candidate_cols]
    if features.empty:
        return features, {"nan_ratio": 1.0, "dropped_nan_cols": candidate_cols, "constant_cols": []}

    nan_ratio_series = features.isna().mean()
    drop_nan_cols = list(nan_ratio_series[nan_ratio_series > MAX_NAN_RATIO].index)
    features = features.drop(columns=drop_nan_cols)

    nunique = features.nunique(dropna=True)
    const_cols = list(nunique[nunique <= 1].index)
    features = features.drop(columns=const_cols, errors="ignore")

    overall_nan = float(features.isna().sum().sum() / max(features.size, 1))
    medians = features.median()
    features = features.fillna(medians)

    stats = {
        "nan_ratio": overall_nan,
        "dropped_nan_cols": drop_nan_cols,
        "constant_cols": const_cols,
        "feature_count": features.shape[1],
    }
    return features, stats


def _time_series_split(
    X: pd.DataFrame, y: pd.Series, val_frac: float = VAL_FRACTION
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    split_idx = int(len(X) * (1 - val_frac))
    if split_idx <= 0 or split_idx >= len(X):
        raise ValueError("Invalid split index; not enough data to split.")
    return X.iloc[:split_idx], X.iloc[split_idx:], y.iloc[:split_idx], y.iloc[split_idx:]


def _compute_sample_weights(y: pd.Series) -> np.ndarray | None:
    counts = y.value_counts()
    if counts.empty or len(counts) < 2:
        return None
    total = len(y)
    majority_ratio = counts.max() / total
    if majority_ratio <= 0.70:
        return None
    classes = np.array([0, 1])
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y.to_numpy())
    weight_map = {cls: w for cls, w in zip(classes, weights)}
    return y.map(weight_map).to_numpy()


def _log_dataset_checks(symbol: str, tf: str, features: pd.DataFrame, y: pd.Series, stats: Dict[str, Any]) -> None:
    zero_count = int((y == 0).sum())
    one_count = int((y == 1).sum())
    total = len(y)
    pos_rate = one_count / total if total else 0.0
    print(
        f"[train_horizon] {symbol.upper()} {tf.upper()} rows={total:,} "
        f"features={features.shape[1]} nan_ratio={stats.get('nan_ratio', 0):.3f} "
        f"drop_nan={len(stats.get('dropped_nan_cols', []))} const={len(stats.get('constant_cols', []))} "
        f"target_dist 0:{zero_count} 1:{one_count} (pos_rate={pos_rate:.3f})"
    )


def _fail_fast_if_needed(tf: str, features: pd.DataFrame, y: pd.Series, stats: Dict[str, Any]) -> None:
    if features.shape[1] < MIN_FEATURES:
        raise ValueError(f"Not enough usable features ({features.shape[1]} < {MIN_FEATURES}).")
    nan_ratio = float(stats.get("nan_ratio", 0.0))
    if nan_ratio > MAX_NAN_RATIO:
        raise ValueError(f"NaN ratio too high after cleaning: {nan_ratio:.3f} (max {MAX_NAN_RATIO}).")
    classes = y.unique()
    if len(classes) < 2:
        raise ValueError("Target is constant; aborting training.")
    majority_ratio = y.value_counts().max() / len(y)
    if majority_ratio >= 0.98:
        raise ValueError(f"Extreme class imbalance detected (majority {majority_ratio:.3f}); aborting.")


def _build_model(prefer_xgb: bool = False):
    if prefer_xgb and HAS_XGB:
        return XGBClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=1.0,
            objective="binary:logistic",
            eval_metric="auc",
            n_jobs=-1,
        )
    if HAS_LGBM:
        params = sanitize_lgbm_params(LGBM_DEFAULT_PARAMS)
        return LGBMClassifier(**params)
    raise ImportError("Neither LightGBM nor XGBoost is available. Please install one of them.")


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


def _log_feature_importance(model: Any, feature_names: List[str]) -> None:
    if not hasattr(model, "feature_importances_"):
        return
    importances = pd.Series(model.feature_importances_, index=feature_names)
    top = importances.sort_values(ascending=False).head(15)
    print("[train_horizon] Top feature importances:")
    for name, val in top.items():
        print(f"    {name}: {val:.3f}")


def _fit_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    prefer_xgb: bool,
    sample_weight: np.ndarray | None,
) -> object:
    model = _build_model(prefer_xgb)
    fit_kwargs: Dict[str, Any] = {}
    has_val = len(X_val) > 0 and len(y_val) > 0

    if HAS_LGBM and isinstance(model, LGBMClassifier):
        if has_val:
            try:
                import lightgbm as lgb

                callbacks = [
                    lgb.early_stopping(stopping_rounds=75, first_metric_only=True, verbose=False),
                    lgb.log_evaluation(period=0),
                ]
                fit_kwargs = {"eval_set": [(X_val, y_val)], "eval_metric": "auc", "callbacks": callbacks}
            except Exception as exc:
                print(f"[train_horizon] Skipping LightGBM callbacks: {exc}")

    elif HAS_XGB and isinstance(model, XGBClassifier):
        if has_val:
            fit_kwargs = {"eval_set": [(X_val, y_val)], "eval_metric": "auc", "verbose": False}
            try:
                sig = inspect.signature(model.fit)
                params = sig.parameters

                if "early_stopping_rounds" in params:
                    fit_kwargs["early_stopping_rounds"] = 50

                elif "callbacks" in params:
                    try:
                        from xgboost.callback import EarlyStopping

                        fit_kwargs["callbacks"] = [EarlyStopping(rounds=50, save_best=True)]
                    except Exception:
                        print("[train_horizon] XGBoost callbacks unavailable; training without early stopping.")

                else:
                    print("[train_horizon] XGBoost early stopping not supported; continuing without it.")

            except Exception as exc:
                print(f"[train_horizon] Skipping XGBoost early stopping: {exc}")

    model.fit(X_train, y_train, sample_weight=sample_weight, **fit_kwargs)
    return model


def train_symbol_tf(symbol: str, tf: str, data_root: Path, prefer_xgb: bool = False) -> Dict[str, float]:
    sym = symbol.upper()
    tf_key = tf.lower()

    tf_df, info = load_tf_dataset(sym, tf_key, data_root)
    _assert_min_rows(tf_key, tf_df, info)

    with_feats = add_common_features(tf_df)
    target = _derive_pip_target(with_feats, sym, tf_key)

    with_feats = with_feats.copy()
    with_feats["target"] = target

    df_labeled = with_feats.dropna(subset=["target"]).copy()

    dropped_labels = len(with_feats) - len(df_labeled)
    if dropped_labels > 0:
        print(f"[train_horizon] Dropped {dropped_labels:,} rows with ambiguous/absent targets for {sym} {tf_key.upper()}")
    print(f"[train_horizon] {sym} {tf_key.upper()} labeled rows={len(df_labeled):,}")

    # ✅ SettingWithCopy-safe assignment
    df_labeled.loc[:, "target"] = df_labeled["target"].astype(int)

    # Make sure time is a normal column for downstream feature cleaning
    df_labeled = df_labeled.reset_index()

    features_df, feature_stats = _clean_feature_matrix(df_labeled)

    # y aligned to the exact same rows as features_df
    y = df_labeled.loc[features_df.index, "target"].astype(int)

    _log_dataset_checks(sym, tf_key, features_df, y, feature_stats)

    min_rows = MIN_ROWS_BY_TF.get(tf_key, 0)
    if len(y) < min_rows:
        short_msg = (
            f"After labeling {sym} {tf_key.upper()} has only {len(y)} rows (<{min_rows}). "
            f"range={info.get('start')}->{info.get('end')} coverage_days={info.get('coverage_days', 0.0):.1f}"
        )
        print(f"[train_horizon] {short_msg}")
        raise AssertionError(short_msg)

    _fail_fast_if_needed(tf_key, features_df, y, feature_stats)

    X_train, X_val, y_train, y_val = _time_series_split(features_df, y)

    sample_weight = _compute_sample_weights(y_train)
    if sample_weight is not None:
        print(f"[train_horizon] {sym} {tf_key.upper()} using class reweighting for imbalance >70/30")

    model = _fit_model(X_train, y_train, X_val, y_val, prefer_xgb, sample_weight=sample_weight)
    metrics = _metrics(model, X_val, y_val)

    artifact = {
        "model": model,
        "features": list(features_df.columns),
        "symbol": sym,
        "timeframe": tf_key,
        "metrics": metrics,
    }

    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    out_path = MODEL_ROOT / f"{sym}_{tf_key}_horizon_model.pkl"
    joblib.dump(artifact, out_path)

    _log_feature_importance(model, list(features_df.columns))
    print(
        f"[train_horizon] {sym} {tf_key.upper()}: "
        f"Acc={metrics.get('accuracy', 0):.3f}, ROC-AUC={metrics.get('roc_auc', 0):.3f} -> {out_path}"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train horizon models per symbol and timeframe.")
    parser.add_argument(
        "--symbols",
        type=str,
        default=",".join(SYMBOLS),
        help="Comma-separated symbols (default: majors set).",
    )
    parser.add_argument(
        "--timeframes",
        type=str,
        default="h1,h6,d1,w1,mn1",
        help="Comma-separated timeframes to train.",
    )
    parser.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT), help="Root of processed datasets.")
    parser.add_argument("--prefer-xgb", action="store_true", help="Use XGBoost instead of LightGBM if available.")
    args = parser.parse_args()

    syms: List[str] = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    tfs: List[str] = [t.strip().lower() for t in args.timeframes.split(",") if t.strip()]

    data_root = Path(args.data_root)
    if not data_root.is_absolute():
        data_root = (BASE_DIR / data_root).resolve()

    for sym in syms:
        for tf in tfs:
            if tf not in TF_KEYS:
                print(f"[train_horizon] Skipping unsupported timeframe '{tf}'")
                continue
            try:
                train_symbol_tf(sym, tf, data_root, prefer_xgb=args.prefer_xgb)
            except Exception as exc:
                print(f"[train_horizon] ERROR training {sym} {tf}: {exc}")


if __name__ == "__main__":
    main()
