from __future__ import annotations

"""
Minimal dashboard API (FastAPI) to inspect recent decisions/executions.
Run with: uvicorn live.dashboard:app --reload
"""

from pathlib import Path
from typing import List

import pandas as pd

try:
    from fastapi import FastAPI
except Exception:  # pragma: no cover - optional dependency
    FastAPI = None
    app = None
else:
    app = FastAPI(title="Ultimate Meta Brain Dashboard", version="0.1")


LOG_DIR = Path("logs")


def _tail_csv(path: Path, n: int = 50) -> List[dict]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    if df.empty:
        return []
    return df.tail(n).to_dict(orient="records")


if FastAPI:

    @app.get("/decisions")
    def get_decisions(limit: int = 50):
        return {"items": _tail_csv(LOG_DIR / "decisions.csv", n=limit)}

    @app.get("/executions")
    def get_executions(limit: int = 50):
        return {"items": _tail_csv(LOG_DIR / "executions.csv", n=limit)}

    @app.get("/")
    def root():
        return {"status": "ok", "decisions_path": str(LOG_DIR / "decisions.csv")}

