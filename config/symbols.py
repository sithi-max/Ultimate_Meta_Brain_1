from __future__ import annotations

from typing import List, Set

try:
    from core.logging_utils import get_logger
    LOGGER = get_logger(__name__)
except Exception:  # pragma: no cover
    import logging
    logging.basicConfig(level=logging.INFO)
    LOGGER = logging.getLogger(__name__)

# -------------------------------------------------------------------
# ✅ BACKWARD COMPAT
# Some older modules / config/__init__.py import BROKER_SUFFIX.
# Keep it here so imports never break.
# -------------------------------------------------------------------
# Examples: "m", ".r", "", etc.
BROKER_SUFFIX = "m"

# -------------------------------------------------------------------
# Fiat currency codes for FX detection
# -------------------------------------------------------------------
FIAT_CODES: Set[str] = {
    "USD","EUR","GBP","JPY","CHF","CAD","AUD","NZD",
    "SEK","NOK","DKK",
    "PLN","CZK","HUF","RON","BGN","HRK","RSD",
    "TRY","ZAR","MXN","BRL","ARS","CLP","COP","PEN",
    "CNH","CNY","HKD","SGD","THB","MYR","IDR","PHP","TWD","KRW","VND",
    "INR","PKR","BDT","LKR",
    "AED","SAR","QAR","KWD","BHD","OMR","JOD","ILS",
    "EGP","MAD","DZD","TND",
    "NGN","GHS","KES","UGX","TZS",
    "GEL","AMD","AZN",
    "ISK",
}

MAJORS: List[str] = [
    "EURUSD",
    "GBPUSD",
    "USDJPY",
    "USDCHF",
    "USDCAD",
    "AUDUSD",
    "NZDUSD",
]

MINORS: List[str] = [
    "EURGBP",
    "EURJPY",
    "GBPJPY",
    "AUDJPY",
    "CADJPY",
    "CHFJPY",
    "EURAUD",
    "EURNZD",
    "EURCHF",
    "EURCAD",
    "GBPAUD",
    "GBPCAD",
    "GBPCHF",
    "GBPNZD",
    "AUDCAD",
    "AUDCHF",
    "AUDNZD",
    "NZDCAD",
    "NZDCHF",
    "NZDJPY",
    "CADCHF",
]


def _strip_suffix(sym: str) -> str:
    s = (sym or "").strip()
    if BROKER_SUFFIX and s.lower().endswith(BROKER_SUFFIX.lower()):
        return s[:-len(BROKER_SUFFIX)]
    return s


def _is_fx_pair_name(sym: str) -> bool:
    core = _strip_suffix(sym).upper()
    if len(core) != 6:
        return False
    base = core[:3]
    quote = core[3:]
    return base in FIAT_CODES and quote in FIAT_CODES and base != quote


def _with_suffix(core6: str) -> str:
    return f"{core6}{BROKER_SUFFIX}" if BROKER_SUFFIX else core6


def get_major_symbols(include_minors: bool = False) -> List[str]:
    """
    Returns your curated list of majors (and optionally minors) with the broker suffix added.
    """
    out = [_with_suffix(x) for x in MAJORS]
    if include_minors:
        out += [_with_suffix(x) for x in MINORS]

    # dedupe while preserving order
    out = list(dict.fromkeys(out))
    LOGGER.info("[symbols] majors=%d include_minors=%s", len(out), include_minors)
    return sorted(out)


def get_forex_symbols() -> List[str]:
    """
    Pull FX symbols from MT5 and filter to fiat pairs (deduped by core).
    """
    try:
        import MetaTrader5 as mt5
    except Exception:
        LOGGER.warning("MetaTrader5 package not available; returning empty forex list.")
        return []

    # best effort init (do not crash)
    try:
        mt5.initialize()
    except Exception:
        pass

    syms = mt5.symbols_get()
    if not syms:
        return []

    out: List[str] = []
    seen_core: Set[str] = set()

    for s in syms:
        name = getattr(s, "name", "") or ""
        if not name:
            continue
        if not _is_fx_pair_name(name):
            continue

        core = _strip_suffix(name).upper()
        if core in seen_core:
            continue

        seen_core.add(core)
        out.append(name)

    out.sort()
    LOGGER.info("[symbols] forex symbols=%d (deduped)", len(out))
    return out