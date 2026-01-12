from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Any, Tuple, Optional

import pandas as pd

from config.symbols import BROKER_SUFFIX
from config import risk as RISK
from decision_engine.engine_v2 import DecisionEngineV2
from features.common_features import add_common_features, FEATURE_COLUMNS


TF_TAIL = {
    "m1":  6000,
    "m5":  3000,
    "m15": 2000,
    "m30": 1500,
    "h1":  1200,
    "h4":  1200,
    "d1":  1200,
    "w1":  2000,
    "mn1": 5000,
}

_ENGINE: Optional[DecisionEngineV2] = None


@dataclass
class DecisionOut:
    allow: bool
    direction: str          # "LONG" / "SHORT" / "NONE"
    score_gap: float
    reason: str
    meta: Dict[str, Any]


def _normalize_symbol_for_data(symbol: str) -> str:
    if BROKER_SUFFIX and symbol.endswith(BROKER_SUFFIX):
        return symbol[: -len(BROKER_SUFFIX)]
    return symbol


def _candidate_data_symbols(symbol: str) -> list[str]:
    core = _normalize_symbol_for_data(symbol)
    if core != symbol:
        return [symbol, core]
    return [symbol]


def _data_parquet_path(data_symbol: str, tf: str) -> str:
    return os.path.join("data", "processed", data_symbol, tf, "data.parquet")


def _load_tf_tail(symbol: str, tf: str) -> Tuple[pd.DataFrame, str]:
    last_err = None
    for data_symbol in _candidate_data_symbols(symbol):
        p = _data_parquet_path(data_symbol, tf)
        if not os.path.exists(p):
            last_err = FileNotFoundError(p)
            continue

        df = pd.read_parquet(p).sort_index()
        n = TF_TAIL.get(tf, 3000)
        if len(df) > n:
            df = df.iloc[-n:].copy()
        return df, data_symbol

    if last_err is not None:
        raise last_err
    raise FileNotFoundError(_data_parquet_path(symbol, tf))


def _last_x_from_df(df: pd.DataFrame) -> Tuple[Any, Any]:
    feat = add_common_features(df)
    X = feat[FEATURE_COLUMNS].dropna()
    if len(X) == 0:
        raise RuntimeError("No valid feature rows after dropna(). (Warmup too small or NaNs everywhere)")
    return X.iloc[-1].to_numpy(float), X.index[-1]


def _try_last_x(symbol: str, tf: str):
    try:
        df, data_symbol_used = _load_tf_tail(symbol, tf)
        x, ts = _last_x_from_df(df)
        return x, ts, df, data_symbol_used
    except FileNotFoundError:
        return None, None, None, None
    except Exception as e:
        raise RuntimeError(f"[{symbol}/{tf}] feature build failed: {e}") from e


def _get_col(df: pd.DataFrame, name: str) -> Optional[pd.Series]:
    if name in df.columns:
        return df[name]
    low = name.lower()
    for c in df.columns:
        if str(c).lower() == low:
            return df[c]
    return None


def _compute_atr_wilder(df: pd.DataFrame, period: int = 14) -> Optional[float]:
    high = _get_col(df, "high")
    low = _get_col(df, "low")
    close = _get_col(df, "close")
    if high is None or low is None or close is None:
        return None

    high = high.astype(float)
    low = low.astype(float)
    close = close.astype(float)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    if tr.dropna().shape[0] < period + 1:
        return None

    atr = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    last_atr = atr.dropna().iloc[-1]
    return float(last_atr)


def _get_engine() -> DecisionEngineV2:
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE

    model_paths = {
        "m1":  r"models/indicator_behavior/pooled/m1/model.joblib",
        "m5":  r"models/indicator_behavior/pooled/m5/model.joblib",
        "m15": r"models/indicator_behavior/pooled/m15/model.joblib",
        "h1":  r"models/indicator_behavior/pooled/h1/model.joblib",
        "h4":  r"models/indicator_behavior/pooled/h4/model.joblib",
        "d1":  r"models/indicator_behavior/pooled/d1/model.joblib",
    }

    w = getattr(RISK, "MTF_WEIGHTS", {}) or {}

    _ENGINE = DecisionEngineV2(
        model_paths=model_paths,

        w_m15=float(w.get("m15", 2.0)),
        w_h1=float(w.get("h1", 0.9)),
        w_h4=float(w.get("h4", 0.7)),
        w_d1=float(w.get("d1", 0.5)),
        w_m5=float(w.get("m5", 0.5)),
        w_m1=float(w.get("m1", 0.25)),

        min_gap=float(getattr(RISK, "MTF_MIN_GAP", 0.30)),
        min_m15_margin=float(getattr(RISK, "MTF_MIN_M15_MARGIN", 0.02)),
        m15_edge_min=float(getattr(RISK, "MTF_M15_EDGE_MIN", 0.15)),

        h1_flat_block=float(getattr(RISK, "MTF_H1_FLAT_BLOCK", 0.95)),
        micro_flat_veto=float(getattr(RISK, "MTF_MICRO_FLAT_VETO", 0.93)),
        micro_opp_veto=float(getattr(RISK, "MTF_MICRO_OPP_VETO", 0.70)),

        bias_strong=float(getattr(RISK, "MTF_BIAS_STRONG", 0.70)),
        h1_opp_veto=float(getattr(RISK, "MTF_H1_OPP_VETO", 0.97)),
        m15_override=float(getattr(RISK, "MTF_M15_OVERRIDE", 0.60)),

        h1_opp_soft=bool(getattr(RISK, "MTF_H1_OPP_SOFT", True)),
        h1_opp_gap_mult=float(getattr(RISK, "MTF_H1_OPP_GAP_MULT", 1.8)),
        h1_opp_gap_min=float(getattr(RISK, "MTF_H1_OPP_GAP_MIN", 0.60)),
    )
    return _ENGINE


def _infer_h1_regime(probs: Dict[str, Any]) -> Optional[str]:
    h1p = probs.get("h1")
    if not isinstance(h1p, dict) or not h1p:
        return None
    try:
        return max(h1p.items(), key=lambda kv: float(kv[1]))[0]
    except Exception:
        return None


def get_decision_for_symbol(symbol: str) -> DecisionOut:
    data_key_symbol = _normalize_symbol_for_data(symbol)

    # Required TFs: m15 and h1
    try:
        df_m15, used_sym_m15 = _load_tf_tail(symbol, "m15")
        x_m15, ts = _last_x_from_df(df_m15)
    except FileNotFoundError as e:
        return DecisionOut(
            False, "NONE", 0.0,
            f"MISSING_REQUIRED_TF_FILES (m15 missing). Looked for: {e}",
            {"symbol": symbol, "data_symbol": data_key_symbol}
        )
    except Exception as e:
        return DecisionOut(False, "NONE", 0.0, f"M15_FEATURE_BUILD_FAILED: {e}", {"symbol": symbol, "data_symbol": data_key_symbol})

    x_h1, _, _, used_sym_h1 = _try_last_x(symbol, "h1")
    if x_h1 is None:
        cand = _candidate_data_symbols(symbol)
        paths = [_data_parquet_path(s, "h1") for s in cand]
        return DecisionOut(
            False, "NONE", 0.0,
            f"MISSING_REQUIRED_TF_FILES (h1 missing). Expected one of: {paths}",
            {"symbol": symbol, "data_symbol": data_key_symbol}
        )

    # Optional TFs
    x_m5, _, _, _ = _try_last_x(symbol, "m5")
    x_m1, _, _, _ = _try_last_x(symbol, "m1")
    x_h4, _, _, _ = _try_last_x(symbol, "h4")
    x_d1, _, _, _ = _try_last_x(symbol, "d1")

    x_by_tf = {"m15": x_m15, "h1": x_h1}
    if x_m5 is not None:
        x_by_tf["m5"] = x_m5
    if x_m1 is not None:
        x_by_tf["m1"] = x_m1
    if x_h4 is not None:
        x_by_tf["h4"] = x_h4
    if x_d1 is not None:
        x_by_tf["d1"] = x_d1

    engine = _get_engine()

    extra_meta = {
        "broker_symbol": symbol,
        "data_symbol": data_key_symbol,
        "tfs_available": sorted(list(x_by_tf.keys())),
    }

    d = engine.decide(x_by_tf=x_by_tf, symbol=data_key_symbol, ts=ts, extra_meta=extra_meta)

    action = str(getattr(d, "action", "NO_TRADE")).upper()
    allowed = bool(getattr(d, "allowed", False))
    reason = str(getattr(d, "reason", ""))

    scores = getattr(d, "scores", {}) or {}
    gap = float(scores.get("gap", 0.0))

    direction = "NONE"
    if allowed and action in ("LONG", "SHORT"):
        direction = action

    close_s = _get_col(df_m15, "close")
    last_close = float(close_s.dropna().iloc[-1]) if close_s is not None and close_s.dropna().shape[0] else None
    last_atr = _compute_atr_wilder(df_m15, period=14)

    probs = getattr(d, "probs", {}) or {}
    h1_regime = _infer_h1_regime(probs)

    meta = {
        "ts": getattr(d, "ts", ts),
        "action": action,
        "allowed": allowed,
        "scores": scores,
        "probs": probs,
        "h1_regime": h1_regime,
        "price": last_close,
        "atr_m15": last_atr,
        "broker_symbol": symbol,
        "data_symbol": data_key_symbol,
    }

    # merge engine meta (includes contrib + tfs_used)
    try:
        em = getattr(d, "meta", None)
        if isinstance(em, dict):
            meta.update(em)
    except Exception:
        pass

    return DecisionOut(
        allow=allowed and direction != "NONE",
        direction=direction,
        score_gap=gap,
        reason=reason,
        meta=meta,
    )
