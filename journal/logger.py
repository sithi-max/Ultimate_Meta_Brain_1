from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from typing import Dict, Any

LOG_DIR = "journal"
LOG_FILE = os.path.join(LOG_DIR, "events.csv")

FIELDNAMES = [
    "ts_utc",
    "event_type",        # DECISION / BLOCKED / OPENED / CLOSED / ERROR / etc
    "symbol",
    "direction",         # LONG / SHORT / NONE
    "allow",             # True/False
    "score_gap",
    "reason",
    "usd_exposure",
    "daily_loss",
    "trades_today_symbol",
    "trades_today_total",
    # ✅ NEW: structured debug fields (safe strings in CSV)
    "counts_json",
    "votes_brief",
    "meta_json",
]

def _ensure_dir():
    os.makedirs(LOG_DIR, exist_ok=True)

def _to_csv_value(v: Any) -> str:
    if v is None:
        return ""
    # Keep primitives as-is
    if isinstance(v, (str, int, float, bool)):
        return str(v)
    # Serialize dict/list/etc
    try:
        return json.dumps(v, ensure_ascii=False, default=str)
    except Exception:
        return str(v)

def log_event(row: Dict[str, Any]) -> None:
    _ensure_dir()
    row = dict(row)
    row["ts_utc"] = datetime.now(timezone.utc).isoformat()

    # Ensure all fields exist (avoid CSV column drift)
    for k in FIELDNAMES:
        row.setdefault(k, "")

    new_file = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if new_file:
            w.writeheader()

        out = {k: _to_csv_value(row.get(k, "")) for k in FIELDNAMES}
        w.writerow(out)
