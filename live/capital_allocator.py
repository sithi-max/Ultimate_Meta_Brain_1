from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class CapitalConfig:
    # total risk per trade (fraction of equity)
    risk_per_trade: float = 0.003  # 0.3%

    # max simultaneous trades
    max_positions: int = 3

    # hard cap lots (safety)
    max_lot: float = 0.05

    # micro-lot default if you don't have SL distance calculation
    fallback_lot: float = 0.01


def allocate_orders(
    exec_ready_rows: List[Dict],
    *,
    equity_usd: float,
    cfg: CapitalConfig | None = None,
) -> List[Dict]:
    """
    Output: list of "order intents" with lot sizing.

    We keep it conservative:
    - cap number of trades
    - cap lots
    - if SL distance unknown, fallback to micro lot
    """
    cfg = cfg or CapitalConfig()

    # Limit number of trades
    rows = exec_ready_rows[: int(cfg.max_positions)]

    intents: List[Dict] = []
    for r in rows:
        sym = r["symbol"]

        # If later you compute SL pips properly, use risk-based lot.
        # For now: safe micro-lot.
        lot = float(cfg.fallback_lot)

        if lot > cfg.max_lot:
            lot = cfg.max_lot

        intents.append(
            {
                "symbol": sym,
                "lot": lot,
                "note": f"fallback_lot={cfg.fallback_lot} cap={cfg.max_lot}",
            }
        )

    return intents
