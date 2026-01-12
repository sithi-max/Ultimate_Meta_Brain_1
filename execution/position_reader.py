from __future__ import annotations

from typing import Dict, List, Optional

from core.logging_utils import get_logger
from data_pipeline.mt5_connection import mt5

_logger = get_logger(__name__)


def get_open_positions(magic: Optional[int] = None) -> List[Dict]:
    if mt5 is None:
        _logger.error("MT5 not available for reading positions.")
        return []
    kwargs = {"group": "*"}
    if magic is not None:
        kwargs["magic"] = magic
    positions = mt5.positions_get(**kwargs)
    if positions is None:
        _logger.error("Failed to fetch positions: %s", mt5.last_error())
        return []
    result = []
    for p in positions:
        if magic is not None and p.magic != magic:
            continue
        result.append(
            {
                "ticket": p.ticket,
                "symbol": p.symbol,
                "volume": p.volume,
                "price_open": p.price_open,
                "sl": p.sl,
                "tp": p.tp,
                "profit": p.profit,
                "type": p.type,
            }
        )
    return result
