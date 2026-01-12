from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional, Tuple

_LOGGING_READY = False


def _safe_get_logging_config() -> Tuple[str, str]:
    """
    Try to load logging config from project config module(s).
    Priority:
      1) ENV: UMB_LOG_LEVEL, UMB_LOG_FILE
      2) config.app_config.get_logging_config()
      3) config.get_logging_config() (legacy)
      4) defaults
    Returns: (level_str, file_path)
    """
    # 1) Environment overrides
    env_level = os.getenv("UMB_LOG_LEVEL") or os.getenv("LOG_LEVEL")
    env_file = os.getenv("UMB_LOG_FILE") or os.getenv("LOG_FILE")
    if env_level and env_file:
        return str(env_level).upper(), str(env_file)

    # 2) Prefer config.app_config
    try:
        from config import app_config  # type: ignore

        if hasattr(app_config, "get_logging_config"):
            cfg = app_config.get_logging_config()  # expected dict-like
            lvl = str(cfg.get("level", "INFO")).upper()
            fp = str(cfg.get("file", "logs/app.log"))
            return lvl, fp
    except Exception:
        pass

    # 3) Legacy: config.get_logging_config
    try:
        import config  # type: ignore

        if hasattr(config, "get_logging_config"):
            cfg = config.get_logging_config()  # type: ignore
            lvl = str(cfg.get("level", "INFO")).upper()
            fp = str(cfg.get("file", "logs/app.log"))
            return lvl, fp
    except Exception:
        pass

    # 4) Default
    return "INFO", "logs/app.log"


def _resolve_logging_params() -> Tuple[int, Path]:
    level_str, file_path = _safe_get_logging_config()

    level_map = {
        "CRITICAL": logging.CRITICAL,
        "ERROR": logging.ERROR,
        "WARNING": logging.WARNING,
        "WARN": logging.WARNING,
        "INFO": logging.INFO,
        "DEBUG": logging.DEBUG,
    }
    lvl = level_map.get(level_str.upper(), logging.INFO)

    fp = Path(file_path)
    fp.parent.mkdir(parents=True, exist_ok=True)
    return lvl, fp


def setup_logging(force: bool = False) -> None:
    """
    Safe logging setup that will never crash app startup.
    """
    global _LOGGING_READY
    if _LOGGING_READY and not force:
        return

    lvl, file_path = _resolve_logging_params()

    root = logging.getLogger()
    root.setLevel(lvl)

    # Remove existing handlers (avoid duplicate logs if called multiple times)
    for h in list(root.handlers):
        root.removeHandler(h)

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    # Console
    sh = logging.StreamHandler()
    sh.setLevel(lvl)
    sh.setFormatter(fmt)
    root.addHandler(sh)

    # File
    try:
        fh = logging.FileHandler(file_path, encoding="utf-8")
        fh.setLevel(lvl)
        fh.setFormatter(fmt)
        root.addHandler(fh)
    except Exception:
        # If file handler fails (permissions etc.), keep console logging only
        pass

    _LOGGING_READY = True


def get_logger(name: str, level: Optional[int] = None) -> logging.Logger:
    """
    Project-wide logger getter.
    Ensures logging is configured once.
    """
    setup_logging()
    logger = logging.getLogger(name)
    if level is not None:
        logger.setLevel(level)
    return logger


# Configure on import, but safely (never crash import)
try:
    setup_logging()
except Exception:
    # Last-resort: minimal console config
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
