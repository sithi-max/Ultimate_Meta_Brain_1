from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

import yaml

_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"
_logger = logging.getLogger(__name__)
# ---------------------------------------------------------------------------
# Scalper defaults (can be overridden via config.yaml -> scalper section)
# ---------------------------------------------------------------------------
SCALPER_DEFAULTS: Dict[str, Any] = {
    "SCALPER_ENABLED": True,
    "SCALPER_MIN_CONF": 0.55,
    "SCALPER_MIN_QUALITY": 0.55,
    "SCALPER_MAX_SPREAD_PIPS": {
        "EURUSD": 0.3,
        "GBPUSD": 0.5,
        "USDJPY": 0.5,
        "USDCHF": 1.5,
    },
    "SCALPER_TP_PIPS": {
        "EURUSD": 0.8,
        "GBPUSD": 1.0,
        "USDJPY": 1.0,
        "USDCHF": 1.2,
    },
    "SCALPER_SL_PIPS": {
        "EURUSD": 1.3,
        "GBPUSD": 1.6,
        "USDJPY": 1.6,
        "USDCHF": 2.0,
    },
    "SCALPER_MAX_HOLD_SECONDS": 90,
}

# ---------------------------------------------------------------------------
# Swing defaults (can be overridden via config.yaml -> swing section)
# ---------------------------------------------------------------------------
SWING_DEFAULTS: Dict[str, Any] = {
    "SWING_ENABLED": True,
    "SWING_MIN_CONF": 0.60,
    "SWING_MIN_TREND_STRENGTH": 0.30,
    "SWING_MAX_HOLD_SECONDS": 6 * 3600,  # 6 hours
    "SWING_ATR_MULT_SL": {
        "EURUSD": 1.8,
        "GBPUSD": 2.0,
        "USDJPY": 2.0,
        "USDCHF": 2.2,
    },
    "SWING_ATR_MULT_TP": {
        "EURUSD": 3.0,
        "GBPUSD": 3.2,
        "USDJPY": 3.0,
        "USDCHF": 3.2,
    },
    "SWING_TRAIL_START_R": 1.0,
    "SWING_TRAIL_STEP_R": 0.7,
}

# ---------------------------------------------------------------------------
# Safety defaults (can be overridden via config.yaml -> safety section)
# ---------------------------------------------------------------------------
SAFETY_DEFAULTS: Dict[str, Any] = {
    "MAX_DAILY_LOSS_PCT": 0.05,  # 5% of starting equity
    "MAX_OPEN_RISK_PCT": 0.10,   # 10% of current equity
    "SAFETY_SPREAD_LIMIT_PIPS": {
        "EURUSD": 1.0,
        "GBPUSD": 1.5,
        "USDJPY": 1.5,
        "USDCHF": 2.5,
    },
}


def _load_config(path: Path = _CONFIG_PATH) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found at {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


_CONFIG: Dict[str, Any] = _load_config()

# ---------------------------------------------------------------------------
# Global trading style + thresholds (overridable via config.yaml)
# ---------------------------------------------------------------------------
TRADING_STYLE_MODE = str(_CONFIG.get("TRADING_STYLE_MODE", "balanced") or "balanced").lower()
ML_CONF_THRESHOLD_SCALP = float(_CONFIG.get("ML_CONF_THRESHOLD_SCALP", 0.62))
ML_CONF_THRESHOLD_SWING = float(_CONFIG.get("ML_CONF_THRESHOLD_SWING", 0.65))
MICRO_MIN_QUALITY = float(_CONFIG.get("MICRO_MIN_QUALITY", 0.60))
TREND_MIN_STRENGTH_SWING = float(_CONFIG.get("TREND_MIN_STRENGTH_SWING", 0.35))
MAX_TRADES_PER_HOUR_PER_SYMBOL = int(_CONFIG.get("MAX_TRADES_PER_HOUR_PER_SYMBOL", 10))
MAX_TRADES_PER_DAY_PER_SYMBOL = int(_CONFIG.get("MAX_TRADES_PER_DAY_PER_SYMBOL", 80))
DAILY_MAX_LOSS_PCT = float(_CONFIG.get("DAILY_MAX_LOSS_PCT", 3.0))
HARD_EQUITY_DRAWDOWN_PCT = float(_CONFIG.get("HARD_EQUITY_DRAWDOWN_PCT", 15.0))
USE_3_BRAIN_VOTING = bool(_CONFIG.get("USE_3_BRAIN_VOTING", True))

# Scalper profile
SCALP_TP_PIPS_BASE = float(_CONFIG.get("SCALP_TP_PIPS_BASE", 2.0))
SCALP_SL_PIPS_BASE = float(_CONFIG.get("SCALP_SL_PIPS_BASE", 1.5))
SCALP_MAX_HOLD_SECONDS = int(_CONFIG.get("SCALP_MAX_HOLD_SECONDS", 90))
SCALP_TRAIL_START_PIPS = float(_CONFIG.get("SCALP_TRAIL_START_PIPS", 1.0))
SCALP_TRAIL_STEP_PIPS = float(_CONFIG.get("SCALP_TRAIL_STEP_PIPS", 0.5))

# Swing profile
SWING_TP_R_MULTIPLIER = float(_CONFIG.get("SWING_TP_R_MULTIPLIER", 2.5))
SWING_SL_ATR_MULTIPLIER = float(_CONFIG.get("SWING_SL_ATR_MULTIPLIER", 1.0))
SWING_MAX_HOLD_SECONDS = int(_CONFIG.get("SWING_MAX_HOLD_SECONDS", 6 * 3600))
SWING_TRAIL_START_R = float(_CONFIG.get("SWING_TRAIL_START_R", 1.0))
SWING_TRAIL_STEP_R = float(_CONFIG.get("SWING_TRAIL_STEP_R", 0.5))

# Sessions / filters
SESSION_FILTERS_ENABLED = bool(_CONFIG.get("SESSION_FILTERS_ENABLED", True))
ALLOW_SCALP_IN_SESSIONS = list(_CONFIG.get("ALLOW_SCALP_IN_SESSIONS", ["LONDON", "NY_OVERLAP"]))
NEWS_FILTER_ENABLED = bool(_CONFIG.get("NEWS_FILTER_ENABLED", False))

# ---------------------------------------------------------------------------
# Behavior toggles (can be overridden via config.yaml)
# ---------------------------------------------------------------------------
BALANCED_MODE = bool(_CONFIG.get("BALANCED_MODE", True))
AGGRESSIVE_MODE = bool(_CONFIG.get("AGGRESSIVE_MODE", False))


def reload_config() -> Dict[str, Any]:
    global _CONFIG
    _CONFIG = _load_config()
    _logger.info("Configuration reloaded from %s", _CONFIG_PATH)
    return _CONFIG


def get_symbol_list() -> List[str]:
    return list(_CONFIG.get("symbols", []))


def get_model_paths() -> Dict[str, str]:
    return dict(_CONFIG.get("paths", {}))


def get_risk_params() -> Dict[str, Any]:
    return dict(_CONFIG.get("risk", {}))


def get_ensemble_params() -> Dict[str, Any]:
    return dict(_CONFIG.get("ensemble", {}))


def get_scalper_params() -> Dict[str, Any]:
    merged = dict(SCALPER_DEFAULTS)
    merged.update(_CONFIG.get("scalper", {}) or {})
    return merged


def get_swing_params() -> Dict[str, Any]:
    merged = dict(SWING_DEFAULTS)
    merged.update(_CONFIG.get("swing", {}) or {})
    return merged

def get_regime_thresholds() -> Dict[str, Any]:
    return dict(_CONFIG.get("regime_thresholds", {}))


def get_mt5_credentials() -> Dict[str, Any]:
    return dict(_CONFIG.get("mt5", {}))


def get_logging_config() -> Dict[str, Any]:
    return dict(_CONFIG.get("logging", {}))


def get_backtest_config() -> Dict[str, Any]:
    return dict(_CONFIG.get("backtest", {}))


def get_timeframe_config() -> Dict[str, Any]:
    return dict(_CONFIG.get("timeframes", {}))


def get_execution_config() -> Dict[str, Any]:
    return dict(_CONFIG.get("execution", {}))


def get_latency_profiles() -> Dict[str, Any]:
    return dict(_CONFIG.get("latency", {}))


def get_safety_params() -> Dict[str, Any]:
    merged = dict(SAFETY_DEFAULTS)
    merged.update(_CONFIG.get("safety", {}) or {})
    return merged
