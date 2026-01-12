from __future__ import annotations

"""
Rule-based strategy engines for microstructure/scalper, multi-timeframe trend, and volatility/regime.
Designed to be robust and degrade safely when data is missing.
"""

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

import config
from risk.risk_manager import pip_size, pip_size_from_mt5, spread_glitch_threshold, spread_limit_bounds

LOG_PREFIX = "[strategy_engines]"
_SPREAD_LOGGED: set[str] = set()


def _safe_point(symbol_info: Optional[Any]) -> float:
    if symbol_info and hasattr(symbol_info, "point") and symbol_info.point:
        return float(symbol_info.point)
    return 0.0001  # sensible default for FX pairs like EURUSD


def _compute_atr(df: pd.DataFrame, window: int) -> float:
    if df is None or df.empty or window <= 1:
        return np.nan
    required = {"high", "low", "close"}
    if not required.issubset(set(df.columns)):
        return np.nan
    if len(df) < window + 1:
        return np.nan
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window, min_periods=window).mean()
    return float(atr.iloc[-1]) if not atr.empty else np.nan


def compute_atr(df: pd.DataFrame, window: int = 14) -> float:
    """Public wrapper for ATR computation."""
    return _compute_atr(df, window)


def compute_microstructure_features(
    m1_df: pd.DataFrame,
    symbol_info: Optional[Any] = None,
    symbol: Optional[str] = None,
    max_ticks_window: int = 60,
) -> Dict[str, float]:
    """
    Use the last N M1 bars to compute microstructure-like features.
    Returns defaults if insufficient data.
    """
    required_cols = {"high", "low", "close"}
    if m1_df is None or m1_df.empty or not required_cols.issubset(set(m1_df.columns)):
        return {
            "spread_points": np.nan,
            "tick_range_N": np.nan,
            "m1_atr_fast": np.nan,
            "m1_atr_slow": np.nan,
            "volatility_ratio": np.nan,
        }

    point = _safe_point(symbol_info)
    pip = pip_size_from_mt5(symbol_info) if symbol_info is not None else pip_size(symbol or "")
    symbol_upper = (symbol or "").upper()
    tail = m1_df.tail(max_ticks_window)
    has_spread = "spread" in tail.columns
    if has_spread:
        spread_price = float(np.nanmean(tail["spread"]))
    else:
        proxy = (tail["high"] - tail["low"]).abs() * 0.1  # rough proxy if spread missing
        spread_price = float(np.nanmean(proxy))
    spread_price = abs(spread_price)

    spread_points = float(spread_price / point) if point else np.nan
    spread_pips = float(spread_price / pip) if pip else np.nan
    if not (np.isfinite(spread_pips) and spread_pips > 0):
        spread_pips = np.nan
    glitch_cutoff = spread_glitch_threshold(symbol or "")
    if np.isfinite(spread_pips) and spread_pips > glitch_cutoff:
        spread_pips = np.nan

    tick_range_N = float((tail["high"].max() - tail["low"].min()) / point) if point else float(tail["high"].max() - tail["low"].min())
    m1_atr_fast = _compute_atr(tail, 14)
    m1_atr_slow = _compute_atr(tail, 50)
    if m1_atr_slow and not np.isnan(m1_atr_slow):
        volatility_ratio = float(m1_atr_fast / m1_atr_slow) if m1_atr_slow != 0 else np.nan
    else:
        volatility_ratio = np.nan

    feats = {
        "spread_points": spread_points,
        "spread_pips": spread_pips,
        "pip_size": pip,
        "point": point,
        "symbol": symbol_upper,
        "tick_range_N": tick_range_N,
        "m1_atr_fast": m1_atr_fast,
        "m1_atr_slow": m1_atr_slow,
        "volatility_ratio": volatility_ratio,
    }
    return feats


def microstructure_engine(
    micro_feats: Dict[str, float],
    symbol: Optional[str] = None,
    max_scalp_spread_pips: float = 2.0,
) -> Dict[str, Any]:
    """
    Decide if conditions favor scalping based on microstructure.
    """
    spread_pips = micro_feats.get("spread_pips", np.nan)
    spread_points = micro_feats.get("spread_points", np.nan)
    vol_ratio = micro_feats.get("volatility_ratio", np.nan)
    tick_range = micro_feats.get("tick_range_N", np.nan)
    pip = micro_feats.get("pip_size") or pip_size(symbol or "") if symbol else pip_size("")
    point = micro_feats.get("point", 0.0)
    base_low, base_high = spread_limit_bounds(symbol or "")
    if not (np.isfinite(spread_pips) and spread_pips > 0) and np.isfinite(spread_points) and pip and point:
        spread_pips = (spread_points * point / pip)
    if not (np.isfinite(spread_pips) and spread_pips > 0):
        spread_pips = np.nan

    # Baseline thresholds
    spread_limit_pips = max_scalp_spread_pips
    symbol_upper = (symbol or "").upper()
    if config.BALANCED_MODE:
        if symbol_upper == "EURUSD":
            spread_limit_pips = 1.5
        elif symbol_upper in {"GBPUSD", "USDJPY", "USDCHF"}:
            spread_limit_pips = 2.0
        else:
            spread_limit_pips = 2.0
    spread_limit_pips = min(base_high, max(base_low, spread_limit_pips))
    spread_ok = np.isfinite(spread_pips) and spread_pips <= spread_limit_pips

    vol_ok = np.isfinite(vol_ratio) and 0.4 <= vol_ratio <= 2.5
    range_ok = np.isfinite(tick_range) and tick_range > 3.0  # ~3 pips

    # Quality score blends the three components
    components = []
    if np.isfinite(spread_pips):
        components.append(max(0.0, min(1.0, (spread_limit_pips - spread_pips) / max(spread_limit_pips, 1e-6))))
    if np.isfinite(vol_ratio):
        components.append(max(0.0, min(1.0, 1 - abs(vol_ratio - 1.0))))  # best at vol_ratio ~1
    if np.isfinite(tick_range):
        components.append(max(0.0, min(1.0, tick_range / 6.0)))  # normalize by ~6 pips

    quality = float(np.mean(components)) if components else 0.0

    if config.BALANCED_MODE:
        quality_gate = 0.50
        if symbol_upper == "EURUSD":
            scalp_allowed = spread_ok and quality >= quality_gate and spread_pips <= spread_limit_pips
        else:
            scalp_allowed = spread_ok and quality >= quality_gate and (spread_pips <= spread_limit_pips if np.isfinite(spread_pips) else True)
        # Block extreme vol regimes
        if np.isfinite(vol_ratio) and (vol_ratio < 0.2 or vol_ratio > 3.5):
            scalp_allowed = False
    else:
        scalp_allowed = spread_ok and vol_ok and range_ok

    print(
        f"{LOG_PREFIX} Microstructure: spread={spread_pips:.4f}p, vol_ratio={vol_ratio:.3f}, "
        f"tick_range={tick_range:.3f}, quality={quality:.3f}, scalp_allowed={scalp_allowed}"
    )

    return {
        "scalp_allowed": bool(scalp_allowed),
        "quality": quality,
        "details": micro_feats,
    }


def compute_micro_brain(
    symbol: str,
    m1_df: Optional[pd.DataFrame],
    symbol_info: Optional[Any] = None,
    tick: Optional[Any] = None,
    max_ticks_window: int = 60,
) -> Dict[str, Any]:
    """
    Micro brain combining spread, short-term volatility, and ATR ratios.
    Returns a quality score [0,1] and a scalp_allowed gate.
    """
    micro_feats = compute_microstructure_features(m1_df, symbol_info, symbol, max_ticks_window)
    point = micro_feats.get("point") or _safe_point(symbol_info)
    pip = micro_feats.get("pip_size") or pip_size_from_mt5(symbol_info) or pip_size(symbol)
    base_low, base_high = spread_limit_bounds(symbol)

    spread_pips = micro_feats.get("spread_pips", np.nan)
    spread_points = micro_feats.get("spread_points", np.nan)
    if tick is not None and pip:
        bid_live = getattr(tick, "bid", np.nan)
        ask_live = getattr(tick, "ask", np.nan)
        live_spread_pips = ((ask_live - bid_live) / pip) if np.isfinite(bid_live) and np.isfinite(ask_live) else np.nan
        if np.isfinite(live_spread_pips) and live_spread_pips > 0:
            spread_pips = live_spread_pips
            if point:
                spread_points = (ask_live - bid_live) / point
                micro_feats["spread_points"] = spread_points
    if not (np.isfinite(spread_pips) and spread_pips > 0):
        spread_pips = (spread_points * point / pip) if pip and np.isfinite(spread_points) else np.nan
    glitch_cutoff = spread_glitch_threshold(symbol)
    if np.isfinite(spread_pips) and spread_pips > glitch_cutoff:
        micro_feats["spread_glitch"] = True
        spread_pips = np.nan
    tick_range_points = micro_feats.get("tick_range_N", np.nan)
    tick_range_pips = (tick_range_points * point / pip) if pip and np.isfinite(tick_range_points) else np.nan
    vol_ratio = micro_feats.get("volatility_ratio", np.nan)
    atr_fast = micro_feats.get("m1_atr_fast", np.nan)
    atr_slow = micro_feats.get("m1_atr_slow", np.nan)

    scalper_cfg = config.get_scalper_params()
    spread_limits = scalper_cfg.get("SCALPER_MAX_SPREAD_PIPS", {})
    cfg_limit = spread_limits.get(symbol.upper(), spread_limits.get("DEFAULT", base_high))
    spread_limit_pips = float(max(base_low, min(base_high, cfg_limit)))
    quality_gate = max(0.45, config.MICRO_MIN_QUALITY - 0.05)

    scores = []
    if np.isfinite(spread_pips):
        scores.append(max(0.0, min(1.0, (spread_limit_pips - spread_pips) / max(spread_limit_pips, 1e-6))))
    if np.isfinite(vol_ratio):
        scores.append(max(0.0, min(1.0, 1.0 - abs(vol_ratio - 1.0) * 0.6)))  # best near 1
    if np.isfinite(tick_range_pips):
        scores.append(max(0.0, min(1.0, tick_range_pips / 6.0)))
    quality = float(np.mean(scores)) if scores else 0.0

    spread_ok = np.isfinite(spread_pips) and spread_pips > 0 and spread_pips <= spread_limit_pips
    vol_ok = np.isfinite(vol_ratio) and 0.35 <= vol_ratio <= 3.0
    quality_ok = quality >= quality_gate
    scalp_allowed = bool(spread_ok and vol_ok and quality_ok)

    details = {
        "spread_points": spread_points,
        "spread_pips": spread_pips,
        "spread_limit_pips": spread_limit_pips,
        "spread_bounds": (base_low, base_high),
        "glitch_cutoff": glitch_cutoff,
        "spread_glitch": bool(micro_feats.get("spread_glitch", False)),
        "tick_range_N": tick_range_points,
        "tick_range_pips": tick_range_pips,
        "atr_m1_fast": atr_fast,
        "atr_m1_slow": atr_slow,
        "volatility_ratio": vol_ratio,
    }

    spread_fmt = spread_pips if np.isfinite(spread_pips) else float("nan")
    quality_fmt = quality if np.isfinite(quality) else 0.0
    glitch_flag = bool(micro_feats.get("spread_glitch", False))

    # One-time per symbol debug line to trace raw spread inputs
    sym_key = symbol.upper()
    if sym_key not in _SPREAD_LOGGED and tick is not None and symbol_info is not None:
        bid = getattr(tick, "bid", float("nan"))
        ask = getattr(tick, "ask", float("nan"))
        digits = getattr(symbol_info, "digits", None)
        dbg_pip = pip_size_from_mt5(symbol_info)
        raw_spread = (ask - bid) if (np.isfinite(ask) and np.isfinite(bid)) else float("nan")
        dbg_spread_pips = (raw_spread / dbg_pip) if dbg_pip else float("nan")
        print(
            f"{LOG_PREFIX} Spread debug {sym_key}: bid={bid} ask={ask} point={point} digits={digits} "
            f"pip_size={dbg_pip} spread_pips={dbg_spread_pips}"
        )
        _SPREAD_LOGGED.add(sym_key)

    print(
        f"{LOG_PREFIX} Micro brain: spread={spread_fmt:.3f}p (limit={spread_limit_pips:.3f}, glitch={glitch_flag}), "
        f"vol_ratio={vol_ratio if np.isfinite(vol_ratio) else float('nan'):.3f}, "
        f"quality={quality_fmt:.3f} (gate={quality_gate:.2f}), allowed={scalp_allowed}"
    )

    return {
        "scalp_allowed": scalp_allowed,
        "quality": quality,
        "details": details,
    }


def _ema(series: pd.Series, span: int) -> float:
    if series is None or series.empty:
        return np.nan
    return float(series.ewm(span=span, adjust=False).mean().iloc[-1])


def compute_trend_brain(
    symbol: str,
    h1_df: Optional[pd.DataFrame],
    d1_df: Optional[pd.DataFrame],
) -> Dict[str, Any]:
    """
    Trend brain using H1 and D1 EMAs plus slope -> strength in [0,1].
    """
    if h1_df is None or h1_df.empty:
        print(f"{LOG_PREFIX} Trend brain: missing H1 data for {symbol}.")
        return {"bias": "neutral", "strength": 0.0, "details": {"reason": "missing_h1"}}

    ema20_h1 = _ema(h1_df.get("close", pd.Series(dtype=float)), 20)
    ema50_h1 = _ema(h1_df.get("close", pd.Series(dtype=float)), 50)
    atr_h1 = _compute_atr(h1_df, 14)

    bias = "neutral"
    if np.isfinite(ema20_h1) and np.isfinite(ema50_h1):
        if ema20_h1 > ema50_h1:
            bias = "up"
        elif ema20_h1 < ema50_h1:
            bias = "down"

    ema_gap = ema20_h1 - ema50_h1 if np.isfinite(ema20_h1) and np.isfinite(ema50_h1) else 0.0
    gap_component = 0.0
    if np.isfinite(ema_gap):
        denom = atr_h1 if atr_h1 and np.isfinite(atr_h1) else max(abs(ema_gap), 1e-6)
        gap_component = max(0.0, min(1.0, abs(ema_gap) / denom))

    slope_component = 0.0
    if len(h1_df) >= 6:
        slope = float(h1_df["close"].iloc[-1] - h1_df["close"].iloc[-6])
        denom = atr_h1 if atr_h1 and np.isfinite(atr_h1) else max(abs(slope), 1e-6)
        slope_component = max(0.0, min(1.0, abs(slope) / denom))

    strength = min(1.0, 0.6 * gap_component + 0.4 * slope_component)
    if strength < 0.1:
        bias = "neutral"

    ema50_d1 = _ema(d1_df.get("close", pd.Series(dtype=float)), 50) if d1_df is not None and not d1_df.empty else np.nan
    details = {
        "ema20_h1": ema20_h1,
        "ema50_h1": ema50_h1,
        "ema50_d1": ema50_d1,
        "atr_h1": atr_h1,
        "ema_gap": ema_gap,
        "gap_component": gap_component,
        "slope_component": slope_component,
    }

    print(f"{LOG_PREFIX} Trend brain: bias={bias}, strength={strength:.3f}, details={details}")
    return {
        "bias": bias,
        "strength": float(strength),
        "details": details,
    }


def trend_engine(
    m1_df: pd.DataFrame,
    h1_df: pd.DataFrame,
    d1_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Determine higher-timeframe trend bias using H1 and D1.
    """
    if h1_df is None or h1_df.empty or d1_df is None or d1_df.empty:
        print(f"{LOG_PREFIX} Trend: insufficient H1/D1 data; returning neutral.")
        return {"bias": "neutral", "strength": 0.0, "details": {}}

    ema20_h1 = _ema(h1_df.get("close", pd.Series(dtype=float)), 20)
    ema50_h1 = _ema(h1_df.get("close", pd.Series(dtype=float)), 50)
    ema50_d1 = _ema(d1_df.get("close", pd.Series(dtype=float)), 50 if len(d1_df) >= 50 else 20)

    bias = "neutral"
    if np.isfinite(ema20_h1) and np.isfinite(ema50_h1) and np.isfinite(ema50_d1):
        if ema20_h1 > ema50_h1 and d1_df["close"].iloc[-1] > ema50_d1:
            bias = "up"
        elif ema20_h1 < ema50_h1 and d1_df["close"].iloc[-1] < ema50_d1:
            bias = "down"

    atr_h1 = _compute_atr(h1_df, 14)
    ema_diff = abs(ema20_h1 - ema50_h1) if np.isfinite(ema20_h1) and np.isfinite(ema50_h1) else 0.0
    if atr_h1 and np.isfinite(atr_h1) and atr_h1 > 0:
        strength = min(1.0, ema_diff / (2 * atr_h1))
    else:
        strength = min(1.0, ema_diff / 0.001) if ema_diff else 0.0  # fallback scaling

    details = {
        "ema20_h1": ema20_h1,
        "ema50_h1": ema50_h1,
        "ema50_d1": ema50_d1,
        "atr_h1": atr_h1,
    }

    print(f"{LOG_PREFIX} Trend: bias={bias}, strength={strength:.3f}, details={details}")

    return {
        "bias": bias,
        "strength": strength,
        "details": details,
    }


def regime_engine(
    m1_df: pd.DataFrame,
    h1_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Classify current market regime using ATR ratios.
    """
    atr_m1_14 = _compute_atr(m1_df, 14)
    atr_m1_50 = _compute_atr(m1_df, 50)
    atr_h1_14 = _compute_atr(h1_df, 14)
    atr_h1_50 = _compute_atr(h1_df, 50)

    vol_ratio_m1 = atr_m1_14 / atr_m1_50 if atr_m1_50 and np.isfinite(atr_m1_50) and atr_m1_50 != 0 else np.nan
    vol_ratio_h1 = atr_h1_14 / atr_h1_50 if atr_h1_50 and np.isfinite(atr_h1_50) and atr_h1_50 != 0 else np.nan

    regime = "normal"
    score = 0.7

    low_vol = (np.isfinite(vol_ratio_m1) and vol_ratio_m1 < 0.6) and (np.isfinite(vol_ratio_h1) and vol_ratio_h1 < 0.6)
    high_vol = (np.isfinite(vol_ratio_m1) and vol_ratio_m1 > 2.5) or (np.isfinite(vol_ratio_h1) and vol_ratio_h1 > 2.5)

    if low_vol:
        regime = "dead"
        score = 0.2
    elif high_vol:
        regime = "wild"
        score = 0.5
    else:
        regime = "normal"
        score = 0.8 if np.isfinite(vol_ratio_m1) and np.isfinite(vol_ratio_h1) else 0.6

    details = {
        "atr_m1_14": atr_m1_14,
        "atr_m1_50": atr_m1_50,
        "atr_h1_14": atr_h1_14,
        "atr_h1_50": atr_h1_50,
        "vol_ratio_m1": vol_ratio_m1,
        "vol_ratio_h1": vol_ratio_h1,
    }

    print(f"{LOG_PREFIX} Regime: regime={regime}, score={score:.3f}, details={details}")

    return {
        "regime": regime,
        "score": score,
        "details": details,
    }
