# data_pipeline/mt5_connection.py
from __future__ import annotations

import os
from typing import Optional

try:
    import MetaTrader5 as mt5  # type: ignore
except Exception as e:
    mt5 = None  # type: ignore


_INITIALIZED = False


def ensure_mt5_initialized(
    *,
    terminal_path: Optional[str] = None,
    login: Optional[int] = None,
    password: Optional[str] = None,
    server: Optional[str] = None,
) -> bool:
    """
    Ensures MT5 is initialized exactly once.
    If terminal_path is provided, it will try to launch that terminal instance.
    Returns True if initialized, False otherwise.
    """
    global _INITIALIZED

    if mt5 is None:
        return False

    if _INITIALIZED:
        return True

    # Optional: allow env vars
    terminal_path = terminal_path or os.getenv("MT5_TERMINAL_PATH")
    if login is None and os.getenv("MT5_LOGIN"):
        try:
            login = int(os.getenv("MT5_LOGIN", "0"))
        except Exception:
            login = None
    password = password or os.getenv("MT5_PASSWORD")
    server = server or os.getenv("MT5_SERVER")

    # 1) initialize
    if terminal_path:
        ok = mt5.initialize(path=terminal_path, login=login, password=password, server=server)
    else:
        ok = mt5.initialize(login=login, password=password, server=server)

    if not ok:
        _INITIALIZED = False
        return False

    _INITIALIZED = True
    return True


def select_symbol(sym: str) -> bool:
    if mt5 is None:
        return False
    # Selecting symbol makes symbol_info/tick available if broker supports it
    try:
        return bool(mt5.symbol_select(sym, True))
    except Exception:
        return False


# This is what your meta_brain exec gate imports: from data_pipeline.mt5_connection import mt5
# It must exist.
# We keep it as the MetaTrader5 module itself.
# Initialization is handled by ensure_mt5_initialized().
