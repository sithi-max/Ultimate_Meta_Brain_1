from __future__ import annotations

"""
Ensemble brain: loads trained models and combines their opinions into a final trading decision.
Supports:
    - Legacy single-timeframe ensemble (trend + mean-reversion + meta models)
    - Multi-timeframe meta models (M1/M5/M15/H1) via ml_models/model_registry.json
"""

import json
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

import config
from features_mtf import TIMEFRAME_RULES, add_common_features, ensure_datetime_index, resample_ohlc
from ml_models.feature_spec import (
    FEATURE_COLUMNS,
    align_features,
    build_feature_rows_from_tf_data,
)

warnings.filterwarnings("ignore", category=UserWarning, message=".*will be ignored.*LightGBM.*")
warnings.filterwarnings("ignore", category=UserWarning, message=".*is set=.* will be ignored.*")

try:  # Reduce noisy LightGBM stdout warnings from legacy artifacts
    import lightgbm as _lgbm  # type: ignore
    from lightgbm import basic as _lgbm_basic  # type: ignore

    def _lgbm_logger(msg: str) -> None:
        if "will be ignored" in msg:
            return
        if msg.strip():
            print(msg)

    _lgbm.register_logger(_lgbm_logger)  # type: ignore[attr-defined]
    _orig_log_warning = getattr(_lgbm_basic, "_log_warning", None)

    def _filtered_log_warning(msg: str) -> None:
        if isinstance(msg, str) and "will be ignored" in msg:
            return
        if _orig_log_warning:
            _orig_log_warning(msg)

    _lgbm_basic._log_warning = _filtered_log_warning  # type: ignore[attr-defined]
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "ml_models"
MODEL_REGISTRY = MODELS_DIR / "model_registry.json"

# Legacy ensemble file map
MODEL_FILES = {
    "trend": MODELS_DIR / "eurusd_trend.pkl",
    "meanrev": MODELS_DIR / "eurusd_meanrev.pkl",
    "meta_lgbm": MODELS_DIR / "eurusd_meta_lgbm.pkl",
    "meta_logreg": MODELS_DIR / "eurusd_meta_logreg.pkl",
}

_ENSEMBLE_CACHE: Dict[str, Dict[str, object]] | None = None
LOADED_MODELS: Dict[Tuple[str, str], Dict[str, object]] = {}
HORIZON_MODELS: Dict[Tuple[str, str], Dict[str, object]] = {}
_OPTIONAL_HORIZON_WARNED: set[Tuple[str, str]] = set()


# ---------------------------------------------------------------------------
# Legacy single-timeframe ensemble
# ---------------------------------------------------------------------------
def load_ensemble() -> Dict[str, Dict[str, object]]:
    """Load legacy ensemble models and feature lists. Caches after first call."""
    global _ENSEMBLE_CACHE
    if _ENSEMBLE_CACHE is not None:
        return _ENSEMBLE_CACHE

    ensemble: Dict[str, Dict[str, object]] = {}
    for key, path in MODEL_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Expected model artifact not found: {path}")
        payload = joblib.load(path)
        model = payload.get("model")
        features = payload.get("feature_names") or payload.get("features")
        if model is None or features is None:
            raise ValueError(f"Malformed model artifact at {path}: missing model or feature_names.")
        ensemble[key] = {"model": model, "features": list(features)}

    _ENSEMBLE_CACHE = ensemble
    return ensemble


def _extract_features(
    row: Mapping[str, object] | MutableMapping[str, object] | pd.Series,
    feature_names: List[str],
) -> np.ndarray:
    """Extract feature vector from a row/dict/Series in the specified order."""
    values = []
    for feat in feature_names:
        if isinstance(row, pd.Series):
            val = row.get(feat, 0.0)
        else:
            val = row.get(feat, 0.0)  # type: ignore[arg-type]
        if pd.isna(val):
            val = 0.0
        values.append(float(val))
    return np.asarray(values, dtype=float).reshape(1, -1)


def ensemble_decision(row: Mapping[str, object] | MutableMapping[str, object] | pd.Series) -> Dict[str, object]:
    """
    Given a single feature row, run all models and combine into one decision.
    Returns dict with direction, confidence, and per-model votes.
    """
    ensemble = load_ensemble()

    votes_detail: Dict[str, Dict[str, float | int]] = {}
    votes_sum = 0
    edges: List[float] = []

    for key, info in ensemble.items():
        model = info["model"]
        features = info["features"]  # type: ignore[assignment]
        X = _extract_features(row, features)  # type: ignore[arg-type]

        if hasattr(model, "predict_proba"):
            prob_up = float(model.predict_proba(X)[0, 1])
        else:
            # Fallback: use decision_function or predict as proxy
            if hasattr(model, "decision_function"):
                score = float(model.decision_function(X)[0])
                prob_up = 1 / (1 + np.exp(-score))
            else:
                prob_up = float(model.predict(X)[0])

        if prob_up > 0.55:
            vote = 1
            edge = prob_up - 0.5
            edges.append(edge)
        elif prob_up < 0.45:
            vote = -1
            edge = 0.5 - prob_up
            edges.append(edge)
        else:
            vote = 0

        votes_sum += vote
        votes_detail[key] = {"prob_up": prob_up, "vote": vote}

    if votes_sum >= 2:
        direction = "buy"
    elif votes_sum <= -2:
        direction = "sell"
    else:
        direction = "flat"

    confidence = float(np.mean(edges)) if edges else 0.0

    return {
        "direction": direction,
        "confidence": confidence,
        "votes": votes_detail,
    }


# ---------------------------------------------------------------------------
# Multi-timeframe meta models
# ---------------------------------------------------------------------------
def _read_registry(registry_path: Path | None = None) -> Dict[str, Dict[str, str]]:
    registry_file = registry_path or MODEL_REGISTRY
    if not registry_file.exists():
        print(f"[ensemble] Registry file not found at {registry_file}")
        return {}

    with registry_file.open("r", encoding="utf-8") as f:
        data = json.load(f) or {}
    return data


def _resolve_model_path(filename: str) -> Path:
    path = Path(filename)
    if not path.is_absolute():
        path = MODELS_DIR / filename
    return path


def _load_model_for_tf(symbol_lower: str, tf: str, filename: str) -> Optional[Dict[str, object]]:
    cache_key = (symbol_lower, tf)
    if cache_key in LOADED_MODELS:
        return LOADED_MODELS[cache_key]

    model_path = _resolve_model_path(filename)
    print(f"[ensemble] Attempting to load model for {symbol_lower} {tf} from {model_path}")
    if not model_path.exists():
        print(f"[ensemble] Model file missing: {model_path}")
        return None

    payload = joblib.load(model_path)
    if isinstance(payload, dict):
        model = payload.get("model") or payload.get("estimator")
        features = payload.get("features") or payload.get("feature_names")
    else:
        model = payload
        features = None

    if model is None or features is None:
        print(f"[ensemble] Malformed artifact at {model_path}: missing model or features.")
        return None

    artifact = {"model": model, "features": list(features)}
    LOADED_MODELS[cache_key] = artifact
    return artifact


def load_multi_timeframe_models(symbol: str = "EURUSD", registry_path: Path | None = None) -> Dict[str, Dict[str, object]]:
    """Load and cache timeframe-specific models for a symbol (registry key is symbol.lower())."""
    symbol_lower = symbol.lower()
    registry = _read_registry(registry_path)
    tf_entries = registry.get(symbol_lower, {})

    models: Dict[str, Dict[str, object]] = {}
    for tf in ("m1", "m5", "m15", "h1"):
        filename = tf_entries.get(tf)
        if not filename:
            print(f"[ensemble] Registry missing entry for {symbol_lower} tf={tf}")
            continue
        artifact = _load_model_for_tf(symbol_lower, tf, filename)
        if artifact:
            models[tf] = artifact
    return models


def _agg_map(columns: Iterable[str]) -> Dict[str, str]:
    agg: Dict[str, str] = {}
    for col in columns:
        lower = col.lower()
        if col == "target":
            agg[col] = "last"
        elif lower == "open":
            agg[col] = "first"
        elif lower == "high":
            agg[col] = "max"
        elif lower == "low":
            agg[col] = "min"
        elif lower == "close":
            agg[col] = "last"
        elif "volume" in lower:
            agg[col] = "sum"
        else:
            agg[col] = "last"
    return agg


def _prepare_m1_for_inference(m1_df: pd.DataFrame) -> pd.DataFrame:
    if "time" not in m1_df.columns and "timestamp" in m1_df.columns:
        m1_df = m1_df.rename(columns={"timestamp": "time"})

    if "time" in m1_df.columns:
        df = m1_df.copy()
        df["time"] = pd.to_datetime(df["time"])
        df = df.sort_values("time").set_index("time")
    elif isinstance(m1_df.index, pd.DatetimeIndex):
        df = m1_df.sort_index()
    else:
        raise ValueError("m1_df must include a 'time' column or have a DatetimeIndex.")

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()
    return df


def _build_tf_frames_from_m1(m1_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    base = _prepare_m1_for_inference(m1_df)
    if base.empty:
        return {}

    agg = _agg_map(base.columns)
    frames: Dict[str, pd.DataFrame] = {"m1": base}
    frames["m5"] = base.resample("5T").agg(agg).dropna()
    frames["m15"] = base.resample("15T").agg(agg).dropna()
    frames["h1"] = base.resample("1h").agg(agg).dropna()
    return frames


def _align_row_to_features(row: pd.Series, features: List[str]) -> pd.DataFrame:
    if features == FEATURE_COLUMNS:
        return align_features(row)
    row = row.copy()
    missing = [f for f in features if f not in row.index]
    if missing:
        print(f"[ensemble] Missing features for row -> filling zeros: {missing[:8]}{' ...' if len(missing) > 8 else ''}")
        for col in missing:
            row[col] = 0.0
    X = row[features].to_frame().T
    X = X.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return X


def _predict_from_tf_rows(
    symbol_lower: str,
    tf_rows: Dict[str, pd.Series],
    models: Dict[str, Dict[str, object]],
) -> Dict[str, object]:
    per_tf: Dict[str, Dict[str, object]] = {}
    prob_values: List[float] = []
    vote_values: List[int] = []
    conf_components: List[float] = []

    for tf, artifact in models.items():
        row = tf_rows.get(tf)
        if row is None:
            continue

        if not isinstance(row, pd.Series):
            row = pd.Series(row)

        features: List[str] = artifact.get("features", [])  # type: ignore[assignment]
        if not features:
            print(f"[ensemble] No features found in artifact for {symbol_lower} tf={tf}")
            continue

        X = _align_row_to_features(row, features)
        model = artifact.get("model")
        if model is None:
            print(f"[ensemble] Model missing in artifact for {symbol_lower} tf={tf}")
            continue

        if hasattr(model, "predict_proba"):
            prob_up = float(model.predict_proba(X)[0, 1])
        else:
            if hasattr(model, "decision_function"):
                score = float(model.decision_function(X)[0])
                prob_up = 1 / (1 + np.exp(-score))
            else:
                prob_up = float(model.predict(X)[0])

        vote = 1 if prob_up >= 0.5 else 0  # 1=buy, 0=sell
        per_tf[tf] = {"prob_up": prob_up, "vote": vote}
        prob_values.append(prob_up)
        vote_values.append(vote)
        conf_components.append(min(1.0, abs(prob_up - 0.5) * 2))
        print(f"[ensemble] TF={tf} prob_up={prob_up:.4f} vote={vote}")

    if not per_tf:
        return {"direction": "flat", "confidence": 0.0, "per_tf": {}}

    votes_up = sum(vote_values)
    votes_down = len(vote_values) - votes_up
    direction = "flat"
    if votes_up > votes_down:
        direction = "buy"
    elif votes_down > votes_up:
        direction = "sell"

    base_conf = float(np.mean(conf_components)) if conf_components else 0.0
    if direction != "flat" and len(vote_values) > 0:
        agreement = abs(votes_up - votes_down) / len(vote_values)
        confidence = float(min(1.0, 0.5 * base_conf + 0.5 * agreement))
    else:
        confidence = base_conf

    print(
        f"[ensemble] Aggregated direction={direction}, confidence={confidence:.4f}, "
        f"votes_up={votes_up} votes_down={votes_down} avg_prob={np.mean(prob_values) if prob_values else 0.0:.4f}"
    )

    return {
        "direction": direction,
        "confidence": float(confidence),
        "per_tf": per_tf,
    }


def _tf_rows_from_frames(tf_frames: Dict[str, pd.DataFrame]) -> Dict[str, pd.Series]:
    rows: Dict[str, pd.Series] = {}
    for tf, df in tf_frames.items():
        if df is None or getattr(df, "empty", True):
            continue
        tf_key = tf.lower()
        try:
            rows[tf_key] = df.iloc[-1]
        except Exception:
            rows[tf_key] = pd.Series(df)
    return rows


def generate_ml_multi_tf_signal(
    symbol: str,
    now_utc: datetime,
    m1_df: Optional[pd.DataFrame] = None,
    tf_data: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict[str, object]:
    """
    End-to-end ML brain: normalize symbol, build per-TF rows, and run the registry models.
    Degrades gracefully by returning a flat signal with zero confidence when data/models are missing.
    """
    symbol_clean = (symbol or "").strip().upper()
    symbol_lower = symbol_clean.lower()
    registry = _read_registry()
    base = {"symbol": symbol_clean, "direction": "flat", "confidence": 0.0, "per_tf": {}}

    if symbol_lower not in registry:
        print(f"[ensemble] No registry entry found for symbol={symbol_lower}.")
        return base

    models = load_multi_timeframe_models(symbol_clean, registry_path=MODEL_REGISTRY)
    if not models:
        print(f"[ensemble] No models could be loaded for symbol={symbol_lower}.")
        return base

    tf_frames: Dict[str, pd.DataFrame] = {}
    # Prefer explicit M1 feature frame
    tf_rows: Dict[str, pd.Series] = {}
    if tf_data:
        try:
            tf_rows = build_feature_rows_from_tf_data(tf_data, symbol=symbol_clean)
        except Exception as exc:
            print(f"[ensemble] Failed to build TF feature rows for {symbol_clean}: {exc}")
            tf_rows = {}
    elif m1_df is not None:
        try:
            tf_frames = _build_tf_frames_from_m1(m1_df)
            tf_rows = _tf_rows_from_frames(tf_frames)
        except Exception as exc:
            print(f"[ensemble] Failed to build TF rows from M1 for {symbol_clean}: {exc}")
            tf_rows = {}

    if not tf_rows:
        print(f"[ensemble] No feature rows provided for symbol={symbol_lower}.")
        return base

    result = _predict_from_tf_rows(symbol_lower, tf_rows, models)
    result["symbol"] = symbol_clean
    result["asof_utc"] = now_utc.isoformat()
    print(f"[ensemble] Final ML signal for {symbol_lower}: {result}")
    return result


def get_multi_tf_ml_signal(symbol: str, m1_df: pd.DataFrame) -> Dict[str, object]:
    """
    Build multi-timeframe predictions from M1 data using registry-based models.
    Returns:
        {
          "direction": "buy"/"sell"/"flat",
          "confidence": float between 0 and 1,
          "per_tf": {
            "m1": {"prob_up": float, "vote": 0/1},
            "m5": {...},
            "m15": {...},
            "h1": {...}
          }
        }
    """
    return generate_ml_multi_tf_signal(symbol=symbol, now_utc=datetime.utcnow(), m1_df=m1_df)


def ensemble_decision_multi(
    tf_to_feature_row: Dict[str, pd.DataFrame | Mapping[str, object]],
    symbol: str = "EURUSD",
) -> Dict[str, object]:
    """
    Compatibility wrapper: consume per-TF feature rows and use the new registry-based models.
    Args:
        tf_to_feature_row: mapping from TF label ("M1", "M5", "M15", "H1") to a one-row DataFrame or mapping.
        symbol: forex symbol (used to look up registry entry).
    """
    symbol_lower = symbol.lower()
    registry = _read_registry()
    print(f"[ensemble] Registry symbols: {list(registry.keys())}")

    if symbol_lower not in registry:
        print(f"[ensemble] No registry entry found for symbol={symbol_lower}.")
        return {"direction": "flat", "confidence": 0.0, "per_tf": {}}

    models = load_multi_timeframe_models(symbol, registry_path=MODEL_REGISTRY)
    if not models:
        print(f"[ensemble] No models could be loaded for symbol={symbol_lower}.")
        return {"direction": "flat", "confidence": 0.0, "per_tf": {}}

    tf_rows: Dict[str, pd.Series] = {}
    for tf_label, data in tf_to_feature_row.items():
        if data is None:
            continue
        tf = tf_label.lower()
        if isinstance(data, pd.DataFrame):
            if data.empty:
                continue
            tf_rows[tf] = data.iloc[-1]
        else:
            tf_rows[tf] = pd.Series(data)

    if not tf_rows:
        print(f"[ensemble] No feature rows provided for symbol={symbol_lower}.")
        return {"direction": "flat", "confidence": 0.0, "per_tf": {}}

    result = _predict_from_tf_rows(symbol_lower, tf_rows, models)
    print(f"[ensemble] Final ML signal for {symbol_lower} (compat): {result}")
    return result


def _load_last_row(csv_path: Path, chunk_size: int = 200_000) -> pd.Series:
    """Load only the last row of the CSV using chunked iteration."""
    last_chunk: pd.DataFrame | None = None
    for chunk in pd.read_csv(csv_path, chunksize=chunk_size, low_memory=False):
        last_chunk = chunk
    if last_chunk is None or last_chunk.empty:
        raise ValueError("Dataset is empty.")
    return last_chunk.iloc[-1]


# ---------------------------------------------------------------------------
# Multi-horizon (H1/H6/D1/W1) ensemble
# ---------------------------------------------------------------------------
def _horizon_model_path(symbol: str, tf: str) -> Path:
    return MODELS_DIR / f"{symbol.upper()}_{tf.lower()}_horizon_model.pkl"


def has_horizon_models(symbol: str, timeframes: Iterable[str] = ("h1", "h6", "d1")) -> bool:
    timeframes = tuple(tf.lower() for tf in timeframes)
    core = {"h1"}
    sym_upper = symbol.upper()
    missing_core = [tf for tf in timeframes if tf in core and not _horizon_model_path(symbol, tf).exists()]
    missing_optional = [tf for tf in timeframes if tf not in core and not _horizon_model_path(symbol, tf).exists()]
    if missing_core:
        print(f"[horizon] Missing required model(s) for {sym_upper}: {', '.join(sorted(missing_core))}")
        return False
    if missing_optional:
        for tf in sorted(missing_optional):
            key = (sym_upper, tf)
            if key in _OPTIONAL_HORIZON_WARNED:
                continue
            print(f"[horizon] Optional model absent for {sym_upper}: {tf}")
            _OPTIONAL_HORIZON_WARNED.add(key)
    return True


def _load_horizon_model(symbol: str, tf: str) -> Optional[Dict[str, object]]:
    cache_key = (symbol.lower(), tf.lower())
    if cache_key in HORIZON_MODELS:
        return HORIZON_MODELS[cache_key]

    path = _horizon_model_path(symbol, tf)
    if not path.exists():
        print(f"[horizon] Model file missing: {path}")
        return None

    payload = joblib.load(path)
    if isinstance(payload, dict):
        model = payload.get("model")
        features = payload.get("features")
    else:
        model = payload
        features = None

    if model is None or not features:
        print(f"[horizon] Malformed model artifact at {path}")
        return None

    artifact = {"model": model, "features": list(features)}
    HORIZON_MODELS[cache_key] = artifact
    return artifact


def _last_completed_row(df: pd.DataFrame, now_ts: pd.Timestamp) -> Optional[pd.Series]:
    if df is None or df.empty:
        return None
    if not isinstance(df.index, pd.DatetimeIndex):
        return None
    completed = df[df.index < now_ts]
    if completed.empty:
        return None
    return completed.iloc[-1]


def _predict_horizon(symbol: str, tf: str, row: pd.Series, artifact: Dict[str, object]) -> Optional[Dict[str, float]]:
    model = artifact.get("model")
    features: List[str] = artifact.get("features", [])  # type: ignore[assignment]
    if model is None or not features:
        return None

    series = row.copy()
    for feat in features:
        if feat not in series.index:
            series[feat] = 0.0
    X = series[features].to_frame().T
    X = X.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    if hasattr(model, "predict_proba"):
        prob_long = float(model.predict_proba(X)[0, 1])
    elif hasattr(model, "decision_function"):
        score = float(model.decision_function(X)[0])
        prob_long = 1 / (1 + np.exp(-score))
    else:
        pred = float(model.predict(X)[0])
        prob_long = max(0.0, min(1.0, pred))

    if prob_long > 0.55:
        vote = 1
    elif prob_long < 0.45:
        vote = -1
    else:
        vote = 0

    return {"prob_long": prob_long, "vote": vote}


def multi_horizon_signal(symbol: str, latest_m1_df: pd.DataFrame, now: datetime) -> Dict[str, object]:
    """
    Generate a multi-horizon trading signal using trained H1/H6/D1/W1 horizon models.

    Args:
        symbol: forex symbol (e.g., "EURUSD")
        latest_m1_df: recent M1 OHLC data
        now: current UTC datetime for trimming incomplete bars
    """
    base = {"direction": "flat", "confidence": 0.0, "per_tf": {}}
    if latest_m1_df is None or latest_m1_df.empty:
        print("[horizon] Empty M1 dataframe supplied.")
        return base

    tf_candidates = ("h1", "h6", "d1", "w1", "mn1")
    available_tfs = [tf for tf in tf_candidates if _horizon_model_path(symbol, tf).exists()]
    if "h1" not in available_tfs:
        print(f"[horizon] Missing required H1 model for {symbol.upper()}; skipping horizon signal.")
        return base
    h6_key = (symbol.upper(), "h6")
    d1_key = (symbol.upper(), "d1")
    if "h6" not in available_tfs and h6_key not in _OPTIONAL_HORIZON_WARNED:
        print(f"[horizon] Optional H6 model absent for {symbol.upper()}; continuing with available horizons.")
        _OPTIONAL_HORIZON_WARNED.add(h6_key)
    if "d1" not in available_tfs and d1_key not in _OPTIONAL_HORIZON_WARNED:
        print(f"[horizon] Optional D1 model absent for {symbol.upper()}; continuing with available horizons.")
        _OPTIONAL_HORIZON_WARNED.add(d1_key)

    try:
        m1 = ensure_datetime_index(latest_m1_df)
    except Exception as exc:
        print(f"[horizon] Failed to normalize M1 data: {exc}")
        return base

    now_ts = pd.Timestamp(now, tz="UTC") if not pd.Timestamp(now).tzinfo else pd.Timestamp(now).tz_convert("UTC")
    per_tf: Dict[str, Dict[str, float | int]] = {}
    votes: List[int] = []
    weights_sum = 0.0
    weighted_vote = 0.0
    weights = {"h1": 1.0, "h6": 1.15, "d1": 1.25, "w1": 1.35, "mn1": 1.5}
    tf_order: List[Tuple[str, str]] = []
    for tf_key in tf_candidates:
        if tf_key not in available_tfs:
            continue
        rule = TIMEFRAME_RULES.get(tf_key)
        if not rule:
            continue
        tf_order.append((tf_key, rule))

    for tf_key, rule in tf_order:
        try:
            frame = resample_ohlc(m1, rule)
            featured = add_common_features(frame)
        except Exception as exc:
            print(f"[horizon] Skipping {symbol} {tf_key.upper()}: {exc}")
            continue

        row = _last_completed_row(featured, now_ts)
        if row is None:
            print(f"[horizon] No completed candle for {symbol.upper()} {tf_key.upper()} before {now_ts}. Skipping this TF.")
            continue

        artifact = _load_horizon_model(symbol, tf_key)
        if artifact is None:
            continue

        pred = _predict_horizon(symbol, tf_key, row, artifact)
        if pred is None:
            continue

        per_tf[tf_key] = pred
        vote = int(pred["vote"])
        votes.append(vote)
        weight = weights.get(tf_key, 1.0)
        weights_sum += weight
        weighted_vote += vote * weight

    if not per_tf:
        return base

    up_votes = votes.count(1)
    down_votes = votes.count(-1)
    total_votes = len(votes)
    direction = "flat"
    if total_votes >= 4:
        if up_votes >= 3:
            direction = "buy"
        elif down_votes >= 3:
            direction = "sell"
    else:
        if up_votes > down_votes:
            direction = "buy"
        elif down_votes > up_votes:
            direction = "sell"

    confidence = abs(weighted_vote) / weights_sum if weights_sum else 0.0

    return {
        "symbol": symbol.upper(),
        "direction": direction,
        "confidence": float(confidence),
        "per_tf": per_tf,
    }


if __name__ == "__main__":
    # Minimal demo: try to load registry and run a single-tf legacy ensemble decision with zeros.
    try:
        registry = _read_registry()
        print(f"Registry symbols: {list(registry.keys())}")
    except Exception as exc:  # pragma: no cover - dev helper
        print(f"Could not read registry: {exc}")
