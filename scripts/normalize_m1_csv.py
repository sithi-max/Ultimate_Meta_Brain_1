from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# ---- column aliases ----
TIME_ALIASES = [
    "time", "timestamp", "datetime", "date",
    "Time", "TIME",
    "Time (EET)", "Time (UTC)", "Time (GMT)",
]

DATE_ALIASES = ["date", "day", "<date>"]
CLOCK_ALIASES = ["clock", "hour", "time_str", "t", "<time>"]

OPEN_ALIASES = ["open", "bidopen", "<open>", "Open"]
HIGH_ALIASES = ["high", "bidhigh", "<high>", "High"]
LOW_ALIASES = ["low", "bidlow", "<low>", "Low"]
CLOSE_ALIASES = ["close", "bidclose", "<close>", "Close"]
VOL_ALIASES = ["volume", "vol", "tickvol", "tick_volume", "real_volume", "<vol>", "Volume", "Volume "]


def _find_col(cols: Sequence[str], aliases: Sequence[str]) -> Optional[str]:
    lower_map = {c.lower().strip(): c for c in cols}
    for a in aliases:
        key = a.lower().strip()
        if key in lower_map:
            return lower_map[key]
    return None


def _detect_delimiter(path: Path) -> str:
    """
    Detect delimiter once using the header line.
    Default to comma if unsure.
    """
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            line = f.readline()
    except Exception:
        return ","

    # Simple heuristic: choose the delimiter with highest count
    candidates = [",", ";", "\t", "|"]
    counts = {d: line.count(d) for d in candidates}
    best = max(counts.items(), key=lambda kv: kv[1])[0]
    return best if counts[best] > 0 else ","


def _sniff_read(path: Path, sep: str, nrows: int = 5) -> pd.DataFrame:
    return pd.read_csv(path, nrows=nrows, sep=sep, engine="python")


def _parse_time_series(s: pd.Series) -> pd.Series:
    """
    Robust timestamp parser for formats like:
      2003.05.05 00:00:00
      2003-05-05 00:00:00
    Returns timezone-aware UTC timestamps.
    """
    s = s.astype(str).str.strip()

    # Convert "YYYY.MM.DD" -> "YYYY-MM-DD" ONLY on the date dots
    # (safe enough for your Exness/MT exports)
    s = s.str.replace(".", "-", regex=False)

    # Try strict format first for speed + reliability
    t = pd.to_datetime(s, errors="coerce", format="%Y-%m-%d %H:%M:%S")

    # Fallback generic parse if needed
    bad = float(t.isna().mean())
    if bad > 0.01:
        t2 = pd.to_datetime(s, errors="coerce")
        # keep whichever parses more
        if t2.notna().sum() > t.notna().sum():
            t = t2

    # Make tz-aware UTC
    if getattr(t.dt, "tz", None) is None:
        t = t.dt.tz_localize("UTC")
    else:
        t = t.dt.tz_convert("UTC")
    return t


def _parse_time(df: pd.DataFrame) -> pd.Series:
    cols = list(df.columns)

    time_col = _find_col(cols, TIME_ALIASES)
    if time_col:
        return _parse_time_series(df[time_col])

    date_col = _find_col(cols, DATE_ALIASES)
    clock_col = _find_col(cols, CLOCK_ALIASES)
    if date_col and clock_col:
        combo = df[date_col].astype(str) + " " + df[clock_col].astype(str)
        return _parse_time_series(combo)

    return pd.to_datetime(pd.Series([None] * len(df)), errors="coerce")


def _to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(
        s.astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )


def _safe_float32(s: pd.Series) -> pd.Series:
    # Convert numeric to float32, keep NaN
    return pd.to_numeric(s, errors="coerce").astype("float32")


def normalize_symbol(symbol: str, chunk_size: int = 500_000, history_root: Optional[Path] = None) -> Path:
    symbol = symbol.upper()
    project_root = Path(__file__).resolve().parents[1]
    history_root = history_root or (project_root / "data" / "history")
    m1_dir = history_root / symbol / "m1"

    if not m1_dir.exists():
        raise FileNotFoundError(f"Missing folder: {m1_dir}")

    csvs = sorted(m1_dir.glob("*.csv"), key=lambda p: p.stat().st_size, reverse=True)
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in {m1_dir}")

    src = csvs[0]
    sep = _detect_delimiter(src)

    print(f"[norm] Using file: {src} ({src.stat().st_size/1024/1024:.2f} MB) sep='{sep}'")

    head = _sniff_read(src, sep=sep, nrows=5)
    cols = list(head.columns)

    c_open = _find_col(cols, OPEN_ALIASES)
    c_high = _find_col(cols, HIGH_ALIASES)
    c_low = _find_col(cols, LOW_ALIASES)
    c_close = _find_col(cols, CLOSE_ALIASES)
    c_vol = _find_col(cols, VOL_ALIASES)

    if not (c_open and c_high and c_low and c_close):
        raise ValueError(f"Missing OHLC columns. Columns={cols}")

    # IMPORTANT: write to a temp file first, then replace <SYMBOL>_m1.csv
    out_final = m1_dir / f"{symbol}_m1.csv"
    out_tmp = m1_dir / f"{symbol}_m1.tmp.csv"
    backup = m1_dir / f"{symbol}_m1.backup.csv"

    total_in = 0
    total_out = 0
    first_write = True

    reader = pd.read_csv(
        src,
        sep=sep,                # <-- fixed delimiter (NO sep=None randomness)
        engine="python",
        chunksize=chunk_size,
        low_memory=True,
        on_bad_lines="skip",
    )

    for chunk in reader:
        total_in += len(chunk)

        t = _parse_time(chunk)
        o = _to_num(chunk[c_open])
        h = _to_num(chunk[c_high])
        l = _to_num(chunk[c_low])
        c = _to_num(chunk[c_close])

        out = pd.DataFrame({"time": t, "open": o, "high": h, "low": l, "close": c})

        if c_vol and c_vol in chunk.columns:
            out["volume"] = _to_num(chunk[c_vol]).fillna(0)
        else:
            out["volume"] = 0.0

        # filter invalid rows
        out = out.dropna(subset=["time", "open", "high", "low", "close"])
        out = out[out["high"] >= out["low"]]

        if out.empty:
            continue

        # reduce memory footprint
        out["open"] = _safe_float32(out["open"])
        out["high"] = _safe_float32(out["high"])
        out["low"] = _safe_float32(out["low"])
        out["close"] = _safe_float32(out["close"])
        out["volume"] = _safe_float32(out["volume"]).fillna(0.0)

        # keep time sorted inside chunk (global sort is too expensive)
        out = out.sort_values("time")

        out.to_csv(out_tmp, index=False, mode="w" if first_write else "a", header=first_write)
        first_write = False
        total_out += len(out)

        if total_in % (chunk_size * 5) == 0:
            print(f"[norm] processed {total_in:,} rows -> kept {total_out:,}")

    if total_out == 0:
        raise ValueError(f"No valid rows produced for {symbol}. Time parsing or schema is wrong.")

    # Replace final file safely
    # If out_final exists, back it up, then replace
    if out_final.exists():
        try:
            shutil.copy2(out_final, backup)
            print(f"[norm] Backup created: {backup}")
        except Exception as e:
            print(f"[norm] Warning: could not create backup: {e}")

    shutil.move(str(out_tmp), str(out_final))
    print(f"[norm] OK {symbol}: wrote {total_out:,} rows -> {out_final}")
    return out_final


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", type=str, required=True)
    ap.add_argument("--chunk-size", type=int, default=500_000)
    args = ap.parse_args()

    normalize_symbol(args.symbol, args.chunk_size)


if __name__ == "__main__":
    main()
