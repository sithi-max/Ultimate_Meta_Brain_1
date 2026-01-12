from __future__ import annotations

import csv
import os
from datetime import datetime, timezone
from typing import Any, Dict, List


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_attribution_row(
    *,
    path: str = "journal/pnl_attribution.csv",
    row: Dict[str, Any],
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)

    header = [
        "ts_utc",
        "symbol",
        "ticket",
        "direction",
        "lot",
        "entry_price",
        "exit_price",
        "pnl_usd",
        "decision_reason",
        "votes_brief",
        "meta_json",
    ]

    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        if not exists:
            w.writeheader()
        out = dict(row)
        out.setdefault("ts_utc", _utc_now_iso())
        w.writerow({k: out.get(k, "") for k in header})
