from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Union, Literal

import numpy as np
import pandas as pd


# =============================================================================
# Target configuration
# =============================================================================

ThresholdKind = Literal["return", "price"]  # return = fractional return, price = absolute price move


@dataclass
class TargetConfig:
    """
    Supervised target configuration.

    horizon:
      Number of bars ahead to measure movement. Example:
      - m5 horizon=10 => 50 minutes ahead
      - h1 horizon=6  => 6 hours ahead

    threshold:
      Can be:
        - float
        - dict: {"m5": 0.0007, "h1": 0.0015, "default": 0.0008}
        - dict: {"EURUSD": 0.0006, "GBPUSD": 0.0007, "default": 0.0008}
        - nested: {"EURUSD": {"m5": 0.0006, "default": 0.0008}, "default": {"m5": 0.0007}}
      See _pick_threshold().

    threshold_kind:
      - "return": threshold is a fractional return (e.g., 0.0008 = 0.08%)
      - "price": threshold is absolute price move (e.g., 0.0008 in EURUSD is 8 pips)

      ⚠️ Many forex people mean "price" when they write 0.0008.
      If you're unsure, start with threshold_kind="price" for FX majors.

    mode:
      - "cls3": 0=down, 1=flat, 2=up
      - "binary": 0/1 based on future movement > threshold
      - "reg": regression target (future movement)
    """
    horizon: int = 10
    threshold: Union[float, Dict[str, Any]] = 0.0008
    threshold_kind: ThresholdKind = "price"
    mode: Literal["cls3", "binary", "reg"] = "cls3"
    neutral_class: int = 1


def _to_cfg(cfg: Optional[Union[TargetConfig, Dict[str, Any]]]) -> TargetConfig:
    if cfg is None:
        return TargetConfig()
    if isinstance(cfg, TargetConfig):
        return cfg
    if isinstance(cfg, dict):
        base = TargetConfig()
        for k, v in cfg.items():
            if hasattr(base, k):
                setattr(base, k, v)
        return base
    return TargetConfig()


def _pick_threshold(cfg: TargetConfig, symbol: Optional[str], tf: Optional[str]) -> float:
    """
    Allow cfg.threshold to be:
      - float
      - dict like {"m5": 0.0007, "h1": 0.0015, "default": 0.0008}
      - dict like {"EURUSD": 0.0006, "default": 0.0008}
      - nested dict like {"EURUSD": {"m5": 0.0006, "default": 0.0008}, "default": {...}}
    """
    th = cfg.threshold

    if isinstance(th, (int, float)):
        return float(th)

    if isinstance(th, dict):
        s = (symbol or "").upper()
        t = (tf or "").lower()

        # nested: thresholds per symbol, possibly per tf
        if s in th and isinstance(th[s], dict):
            inner = th[s]
            if t in inner:
                return float(inner[t])
            if "default" in inner:
                return float(inner["default"])

        # symbol-level scalar
        if s in th and not isinstance(th[s], dict):
            return float(th[s])

        # tf-level scalar
        if t in th and not isinstance(th[t], dict):
            return float(th[t])

        # nested default
        if "default" in th and isinstance(th["default"], dict):
            inner = th["default"]
            if t in inner:
                return float(inner[t])
            if "default" in inner:
                return float(inner["default"])

        # scalar default
        if "default" in th and not isinstance(th["default"], dict):
            return float(th["default"])

    # fallback-safe
    return 0.0008


def _compute_future_move(
    close: pd.Series,
    horizon: int,
    threshold_kind: ThresholdKind,
) -> pd.Series:
    """
    Returns:
      - if threshold_kind=="return": future return (fwd-close)/close
      - if threshold_kind=="price": future price change (fwd-close)
    """
    fwd = close.shift(-horizon)
    if threshold_kind == "return":
        return (fwd - close) / close
    # "price"
    return fwd - close


# =============================================================================
# Public API
# =============================================================================

def derive_target(
    df: pd.DataFrame,
    horizon: int = 10,
    threshold: float = 0.0008,
    symbol: Optional[str] = None,
    tf: Optional[str] = None,
    cfg: Optional[Union[TargetConfig, Dict[str, Any]]] = None,
) -> pd.Series:
    """
    Derive supervised targets from OHLCV.

    Requires:
      - df["close"]

    Parameters precedence:
      - if cfg is provided, it overrides horizon/threshold/mode/threshold_kind
      - otherwise uses function args

    Returns:
      - cls3: 0=down, 1=flat, 2=up
      - binary: 0/1
      - reg: future move (float)
    """
    if "close" not in df.columns:
        raise ValueError("derive_target requires a 'close' column")

    cfg_obj = _to_cfg(cfg)

    # cfg overrides args if provided
    use_h = int(cfg_obj.horizon if cfg is not None else horizon)
    use_mode = str(cfg_obj.mode if cfg is not None else "cls3")
    use_kind: ThresholdKind = cfg_obj.threshold_kind if cfg is not None else "price"

    # threshold may come from cfg (including dict-based)
    if cfg is not None:
        use_th = float(_pick_threshold(cfg_obj, symbol=symbol, tf=tf))
    else:
        use_th = float(threshold)

    # clean close
    close = pd.to_numeric(df["close"], errors="coerce")
    move = _compute_future_move(close, horizon=use_h, threshold_kind=use_kind)

    # regression target
    if use_mode == "reg":
        out = move.astype("float32")
        out = out.where(move.notna(), np.nan)
        return out

    # binary target
    if use_mode == "binary":
        y = (move > use_th).astype("int8")
        y = y.where(move.notna(), np.nan)
        return y

    # cls3: down=0, flat=1, up=2
    y = pd.Series(np.full(len(df), cfg_obj.neutral_class, dtype=np.int8), index=df.index)
    y = y.where(move.notna(), np.nan)

    y = y.mask(move > use_th, 2)
    y = y.mask(move < -use_th, 0)
    return y


# =============================================================================
# Optional: lightweight validation helpers
# =============================================================================

def validate_target_distribution(y: pd.Series) -> Dict[str, float]:
    """
    Quick sanity check: returns class fractions for cls3/binary.
    Useful to confirm you didn't set threshold too high/low.
    """
    yy = y.dropna()
    if yy.empty:
        return {"samples": 0.0}

    vals, counts = np.unique(yy.astype(int), return_counts=True)
    total = float(counts.sum())
    out = {"samples": float(total)}
    for v, c in zip(vals, counts):
        out[f"class_{int(v)}"] = float(c) / total
    return out
