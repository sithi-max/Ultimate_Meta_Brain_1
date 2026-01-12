from __future__ import annotations

import csv
from pathlib import Path

from core.logging_utils import get_logger

_logger = get_logger(__name__)


def log_equity(timestamp, equity: float, balance: float, free_margin: float) -> None:
    path = Path("logs/equity.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["timestamp", "equity", "balance", "free_margin"])
        writer.writerow([timestamp, equity, balance, free_margin])
    _logger.info("Logged equity snapshot: equity=%.2f balance=%.2f", equity, balance)
