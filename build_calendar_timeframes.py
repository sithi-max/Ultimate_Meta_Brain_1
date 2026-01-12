# build_calendar_timeframes.py
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import pyarrow as pa
    import pyarrow.parquet as pq

    HAS_PARQUET = True
except Exception:  # pragma: no cover - optional dependency
    pa = None
    pq = None
    HAS_PARQUET = False


ROOT = Path(__file__).resolve().parent
IN_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "data" / "processed"


def _ohlc_agg_dict(df: pd.DataFrame) -> Dict[str, str]:
    agg = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
    }
    if "volume" in df.columns:
        agg["volume"] = "sum"
    if "spread" in df.columns:
        agg["spread"] = "mean"
    return agg


def _pick_time_column(df: pd.DataFrame) -> Optional[str]:
    lower = {c.lower(): c for c in df.columns}
    for cand in ("time", "datetime"):
        if cand in lower:
            return lower[cand]
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    return None


def _coerce_time(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, utc=True, errors="coerce")

    coerced = pd.to_datetime(series, utc=True, errors="coerce")
    if coerced.notna().any():
        return coerced

    numeric = pd.to_numeric(series, errors="coerce")
    max_val = numeric.max(skipna=True)
    if np.isnan(max_val):
        return coerced

    if max_val < 1e6:
        return pd.to_datetime(numeric, unit="D", origin="unix", utc=True, errors="coerce")
    if max_val < 1e12:
        return pd.to_datetime(numeric, unit="s", utc=True, errors="coerce")
    return pd.to_datetime(numeric, unit="ms", utc=True, errors="coerce")


def _ensure_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    time_col = _pick_time_column(work)
    raw_time = work[time_col] if time_col else pd.Series(work.index, index=work.index)
    dt_index = _coerce_time(raw_time)
    mask = dt_index.notna()
    if time_col and time_col in work.columns:
        work = work.drop(columns=[time_col])
    work = work.loc[mask].copy()
    dt_index = dt_index.loc[mask]
    work.index = dt_index
    work.index.name = "time"
    work = work.sort_index()
    if work.empty:
        raise ValueError("No valid datetime rows after parsing time column/index.")
    return work


def _ensure_float_columns(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    for col in ("open", "high", "low", "close"):
        if col in work.columns:
            work[col] = work[col].astype(np.float32)
    if "volume" in work.columns:
        work["volume"] = work["volume"].astype(np.float64)  # keep precision for summing
    return work


def _load_h1(symbol: str) -> Tuple[pd.DataFrame, str]:
    sym = symbol.upper().strip()
    file_path = IN_DIR / sym / "h1.parquet"
    folder_path = IN_DIR / sym / "h1"

    if file_path.exists():
        df = pd.read_parquet(file_path)
        return df, str(file_path)

    if folder_path.exists():
        parts = sorted(folder_path.glob("*.parquet"))
        if parts:
            frames = [pd.read_parquet(p) for p in parts]
            df = pd.concat(frames, axis=0)
            return df, f"{folder_path} ({len(parts)} parts)"
        try:
            df = pd.read_parquet(folder_path)
            return df, str(folder_path)
        except Exception:
            pass

    raise FileNotFoundError(f"H1 parquet not found for {sym}: {file_path} or {folder_path}")


def _write_frame(out_file: Path, frame: pd.DataFrame) -> None:
    if HAS_PARQUET:
        frame.to_parquet(out_file, engine="pyarrow")
    else:
        csv_path = out_file.with_suffix(".csv.gz")
        frame.to_csv(csv_path, index=True, compression="gzip")
        print(f"[cal] WARNING: pyarrow not installed; wrote CSV.gz instead of parquet for {out_file}")


def _group_daily(df: pd.DataFrame, agg: Dict[str, str]) -> pd.DataFrame:
    work = df.copy()
    work["date"] = work.index.floor("D")
    grouped = work.groupby("date", sort=True).agg(agg)
    grouped.index.name = "time"
    return grouped


def _group_weekly(df: pd.DataFrame, agg: Dict[str, str]) -> pd.DataFrame:
    work = df.copy()
    iso = work.index.isocalendar()
    work["iso_year"] = iso.year
    work["iso_week"] = iso.week
    grouped = work.groupby(["iso_year", "iso_week"], sort=True).agg(agg)
    grouped["time"] = pd.to_datetime(grouped.index.map(lambda t: f"{int(t[0])}-W{int(t[1])}-1"), utc=True, format="%G-W%V-%u")
    grouped = grouped.reset_index(drop=True).set_index("time")
    grouped.index.name = "time"
    return grouped


def _group_monthly(df: pd.DataFrame, agg: Dict[str, str]) -> pd.DataFrame:
    work = df.copy()
    work["month_start"] = work.index.to_period("M").dt.to_timestamp("MS")
    grouped = work.groupby("month_start", sort=True).agg(agg)
    grouped.index.name = "time"
    return grouped


def build_calendar_for_symbol(symbol: str) -> None:
    symbol = symbol.upper().strip()

    df_raw, source = _load_h1(symbol)
    print(f"[cal] Loading H1 for {symbol} from {source} ... rows={len(df_raw):,}")

    df = _ensure_datetime_index(df_raw)
    df = _ensure_float_columns(df)

    req = {"open", "high", "low", "close"}
    missing = req - set(df.columns)
    if missing:
        raise ValueError(f"H1 data missing columns: {missing}. Found: {list(df.columns)}")

    start, end = df.index.min(), df.index.max()
    print(f"[cal] Parsed time for {symbol}: {start} -> {end}")

    agg = _ohlc_agg_dict(df)

    builders = {
        "d1": _group_daily,
        "w1": _group_weekly,
        "mn1": _group_monthly,
    }

    for tf_name, func in builders.items():
        out_folder = OUT_DIR / symbol / tf_name
        out_folder.mkdir(parents=True, exist_ok=True)

        out = func(df, agg)
        out = out.dropna(subset=["open", "high", "low", "close"])
        out = _ensure_float_columns(out)

        out_file = out_folder / f"{symbol}_{tf_name}.parquet"
        _write_frame(out_file, out)
        print(f"[cal] {symbol} {tf_name} -> {out_file} rows={len(out):,}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", type=str, default="EURUSD", help="Symbols comma- or space-separated (e.g., EURUSD,GBPUSD)")
    args = ap.parse_args()

    raw_syms = args.symbols.strip()
    sym_parts = [s.strip() for s in raw_syms.split(",")]
    if len(sym_parts) == 1 and " " in sym_parts[0]:
        sym_parts = [s.strip() for s in sym_parts[0].split()]
    symbols = [s.upper() for s in sym_parts if s]
    print(f"[cal] Parsed symbols: {symbols}")

    for sym in symbols:
        try:
            build_calendar_for_symbol(sym)
        except Exception as e:
            print(f"[cal] ERROR {sym}: {e}")


if __name__ == "__main__":
    main()
