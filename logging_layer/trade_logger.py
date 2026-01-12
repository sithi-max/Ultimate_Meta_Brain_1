from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from core.logging_utils import get_logger

_logger = get_logger(__name__)

TRADE_COLUMNS: List[str] = [
    "timestamp",
    "symbol",
    "direction",
    "lot",
    "entry_price",
    "sl",
    "tp",
    "exit_price",
    "pnl",
    "regime",
    "brain_votes",
    "final_confidence",
]

DECISION_COLUMNS: List[str] = [
    "timestamp",
    "symbol",
    "timeframe",
    "direction",
    "confidence",
    "profile",
    "should_trade",
    "reasons",
]

EXECUTION_COLUMNS: List[str] = [
    "timestamp",
    "symbol",
    "direction",
    "lot",
    "price",
    "sl",
    "tp",
    "profile",
    "magic",
    "result_retcode",
    "comment",
]


def _append_row(path: Path, columns: List[str], payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    row = [payload.get(col, "") for col in columns]
    with path.open("a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(columns)
        writer.writerow(row)


def log_trade(trade_info: Dict) -> None:
    _append_row(Path("logs/trades.csv"), TRADE_COLUMNS, trade_info)
    _logger.info("Logged trade: %s", trade_info.get("symbol"))


def log_decision(decision: Dict) -> None:
    payload = {
        "timestamp": datetime.utcnow().isoformat(),
        "symbol": decision.get("symbol"),
        "timeframe": decision.get("tf") or decision.get("timeframe"),
        "direction": decision.get("direction"),
        "confidence": decision.get("final_score") or decision.get("confidence"),
        "profile": decision.get("profile"),
        "should_trade": decision.get("should_trade"),
        "reasons": decision.get("reasons"),
    }
    _append_row(Path("logs/decisions.csv"), DECISION_COLUMNS, payload)


def log_execution(order_result, context_dict: Optional[Dict] = None) -> None:
    ctx = context_dict or {}
    payload = {
        "timestamp": datetime.utcnow().isoformat(),
        "symbol": ctx.get("symbol"),
        "direction": ctx.get("direction"),
        "lot": ctx.get("lot"),
        "price": ctx.get("price"),
        "sl": ctx.get("sl"),
        "tp": ctx.get("tp"),
        "profile": ctx.get("profile"),
        "magic": ctx.get("magic"),
        "result_retcode": getattr(order_result, "retcode", ""),
        "comment": getattr(order_result, "comment", ctx.get("comment", "")),
    }
    _append_row(Path("logs/executions.csv"), EXECUTION_COLUMNS, payload)
