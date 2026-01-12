"""
config package public API.

Important:
Some legacy engines import `import config` and expect helper functions like:
- get_scalper_params()
- get_swing_params()

Because you have a `config/` package folder, Python will import THIS package,
not a root-level config.py. So we expose those helpers here to keep everything working.
"""

from __future__ import annotations

from typing import Dict, Any

# Re-export common config modules (optional convenience)
from .mt5 import get_mt5_config  # noqa: F401
from .symbols import BROKER_SUFFIX  # noqa: F401


def get_scalper_params() -> Dict[str, Any]:
    """
    Default scalper settings.
    Keep conservative until you wire real scalper logic + validate it.
    """
    return {
        "min_confidence": 0.60,      # require stronger conviction
        "max_spread_atr": 0.10,      # optional if scalper uses spread/ATR checks
        "max_trades_per_session": 10 # optional guard
    }


def get_swing_params() -> Dict[str, Any]:
    """
    Default swing settings.
    Keep conservative until you wire real swing logic + validate it.
    """
    return {
        "min_confidence": 0.60,
        "min_hold_minutes": 30,      # optional guard
        "max_spread_atr": 0.12
    }
