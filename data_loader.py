from __future__ import annotations

"""
Robust CSV loader utilities for M1 OHLC data.
Handles delimiter/column/time detection and reports diagnostics.
"""

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

DELIMITER_CANDIDATES = [",", ";", "\t"]
TIME_CANDIDATES = ["time", "Time", "datetime", "Datetime", "date", "Date", "timestamp", "Timestamp"]
VOLUME_CANDIDATES = ["volume", "tick_volume", "tickvolume", "vol", "ticks"]
OHLC_KEYS = ("open", "high", "low", "close")


def detect_delimiter(path: Path, sample_bytes: int = 65_536) -> str:
    """
    Use csv.Sniffer to detect the delimiter, falling back to a small set of candidates.
    """
    delim: Optional[str] = None
    try:
        with open(path, "r", newline="") as f:
            sample = f.read(sample_bytes)
        if sample:
            dialect = csv.Sniffer().sniff(sample, delimiters=DELIMITER_CANDIDATES)
            delim = dialect.delimiter
    except Exception:
        delim = None

    if delim:
        return delim

    for cand in DELIMITER_CANDIDATES:
        try:
            pd.read_csv(path, sep=cand, nrows=10)
            return cand
        except Exception:
            continue
    return ","


def detect_time_column(columns: List[str]) -> Optional[str]:
    lower_map = {c.lower(): c for c in columns}
    for cand in TIME_CANDIDATES:
        actual = lower_map.get(cand.lower())
        if actual:
            return actual
    return None


def detect_price_schema(columns: List[str]) -> Optional[Dict[str, Any]]:
    """
    Identify whether the CSV provides OHLC, bid/ask, or close-only data.
    Returns a schema dict with a `kind` key in {"ohlc", "bidask", "close"}.
    """
    lower_map = {c.lower(): c for c in columns}
    if all(key in lower_map for key in OHLC_KEYS):
        return {"kind": "ohlc", "mapping": {k: lower_map[k] for k in OHLC_KEYS}}

    if "bid" in lower_map and "ask" in lower_map:
        return {"kind": "bidask", "mapping": {"bid": lower_map["bid"], "ask": lower_map["ask"]}}

    if "close" in lower_map:
        return {"kind": "close", "mapping": {"close": lower_map["close"]}}

    return None


def detect_volume_column(columns: List[str]) -> Optional[str]:
    lower_map = {c.lower(): c for c in columns}
    for cand in VOLUME_CANDIDATES:
        actual = lower_map.get(cand.lower())
        if actual:
            return actual
    return None


def _parse_time_column(raw: pd.Series) -> Tuple[pd.Series, float]:
    """
    Parse timestamps from a raw column supporting string formats and unix seconds/ms.
    Returns the parsed Series and the valid ratio (non-NaT fraction).
    """
    numeric = pd.to_numeric(raw, errors="coerce")
    numeric_ratio = float(numeric.notna().mean())

    parsed: Optional[pd.Series] = None
    valid_ratio: float = 0.0

    if numeric_ratio >= 0.8:
        median = float(numeric.dropna().median()) if numeric.dropna().size else np.nan
        unit = "ms" if np.isfinite(median) and median > 1e11 else "s"
        parsed_num = pd.to_datetime(numeric, unit=unit, errors="coerce", utc=True)
        parsed = parsed_num
        valid_ratio = float(parsed_num.notna().mean())
    else:
        parsed_candidates = []
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y.%m.%d %H:%M:%S", None):
            candidate = pd.to_datetime(raw, format=fmt, errors="coerce", utc=True)
            parsed_candidates.append(candidate)
        parsed = max(parsed_candidates, key=lambda s: s.notna().sum())
        valid_ratio = float(parsed.notna().mean())

    if parsed is None:
        parsed = pd.to_datetime(raw, errors="coerce", utc=True)
        valid_ratio = float(parsed.notna().mean())

    return parsed, valid_ratio


def _ensure_ohlc(df: pd.DataFrame, schema: Dict[str, Any]) -> Tuple[pd.DataFrame, Optional[str]]:
    """
    Normalize price columns into open/high/low/close.
    Returns df and an optional warning string when fallbacks are used.
    """
    warning: Optional[str] = None
    kind = schema["kind"]
    mapping = schema["mapping"]
    work = df.copy()

    if kind == "ohlc":
        rename_map = {v: k for k, v in mapping.items()}
        work = work.rename(columns=rename_map)
    elif kind == "bidask":
        work = work.rename(columns={mapping["bid"]: "bid", mapping["ask"]: "ask"})
        work["close"] = (work["bid"] + work["ask"]) * 0.5
        for col in ("open", "high", "low"):
            work[col] = work["close"]
        work.drop(columns=["bid", "ask"], inplace=True)
        warning = "[data_loader] Only bid/ask found; using mid as open/high/low/close."
    elif kind == "close":
        work = work.rename(columns={mapping["close"]: "close"})
        for col in ("open", "high", "low"):
            work[col] = work["close"]
        warning = "[data_loader] Only close column found; duplicating into open/high/low/close."
    else:
        raise ValueError(f"Unsupported price schema kind: {kind}")

    float_cols = [c for c in work.columns if c != "time"]
    for col in float_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")
        if work[col].dtype.kind == "f":
            work[col] = work[col].astype("float32")
    return work, warning


def load_m1_csv(path: Path | str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Load an M1 CSV with robust delimiter/column detection and time parsing.
    Returns the normalized DataFrame (columns: time, open, high, low, close[, volume])
    and a diagnostics dict with size_mb, rows, valid_time_ratio, start, end.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"M1 CSV not found: {path}")

    size_mb = path.stat().st_size / (1024 * 1024)
    delimiter = detect_delimiter(path)

    sample = pd.read_csv(path, nrows=2000, sep=delimiter, engine="python")
    time_col = detect_time_column(list(sample.columns))
    schema = detect_price_schema(list(sample.columns))
    volume_col = detect_volume_column(list(sample.columns))
    if time_col is None or schema is None:
        raise ValueError(f"Could not detect time/price columns in {path.name}. Found columns: {list(sample.columns)}")

    usecols = {time_col, *schema["mapping"].values()}
    if volume_col:
        usecols.add(volume_col)
    usecols_list = list(usecols)
    dtype_map = {col: "float32" for col in usecols_list if col != time_col}

    df = pd.read_csv(path, sep=delimiter, usecols=usecols_list, dtype=dtype_map, low_memory=False)
    df = df.rename(columns={volume_col: "volume"} if volume_col else {})

    parsed_time, valid_ratio = _parse_time_column(df[time_col])
    df = df.drop(columns=[time_col])
    df.insert(0, "time", parsed_time)

    df, warning = _ensure_ohlc(df, schema)
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df.dropna(subset=["time"])
    df = df.sort_values("time")
    df = df.drop_duplicates(subset=["time"])

    start = df["time"].iloc[0] if not df.empty else None
    end = df["time"].iloc[-1] if not df.empty else None
    info = {
        "path": path,
        "delimiter": delimiter,
        "size_mb": size_mb,
        "rows": len(df),
        "valid_time_ratio": valid_ratio,
        "start": start,
        "end": end,
    }

    print(
        f"[data_loader] Loaded {path.name} ({size_mb:.1f} MB) rows={len(df):,} "
        f"valid_time_ratio={valid_ratio:.3f} span={start} -> {end}"
    )
    if warning:
        print(warning)

    return df, info
