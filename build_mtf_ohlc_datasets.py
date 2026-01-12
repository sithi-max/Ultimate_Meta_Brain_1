# build_mtf_ohlc_datasets.py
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

THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parents[1] if THIS_FILE.parent.name == "scripts" else THIS_FILE.parent
HISTORY_DIR = ROOT / "data" / "history"
OUT_DIR = ROOT / "data" / "processed"

# Chunk-safe fixed timeframes only
FIXED_TFS = {
    "m5": "5min",
    "m15": "15min",
    "h1": "1h",
    "h6": "6h",
}


def _standardize_cols(df: pd.DataFrame) -> pd.DataFrame:
    ren = {c: c.strip().lower() for c in df.columns}
    df = df.rename(columns=ren)
    if "time" not in df.columns:
        raise ValueError("Normalized M1 CSV must include 'time' column.")
    # ensure OHLC naming is consistent
    for c in ["open", "high", "low", "close"]:
        if c not in df.columns and c.upper() in df.columns:
            df = df.rename(columns={c.upper(): c})
    if "volume" not in df.columns:
        for v in ["tick_volume", "vol"]:
            if v in df.columns:
                df = df.rename(columns={v: "volume"})
                break
    return df


def _ensure_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["time"] = pd.to_datetime(work["time"], utc=True, errors="coerce")
    work = work.dropna(subset=["time"]).sort_values("time")
    work = work.set_index("time")
    return work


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


def _resample_fixed_with_carry(
    df: pd.DataFrame,
    rule: str,
    carry: Optional[pd.DataFrame],
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """
    Resample df to rule using right-closed bins. Drops the last (possibly partial) bin
    and returns it as carry.
    """
    if carry is not None and len(carry) > 0:
        df = pd.concat([carry, df], axis=0)

    if df.empty:
        return df, carry

    # Ensure monotonic
    df = df.sort_index()

    agg = _ohlc_agg_dict(df)
    # Resample
    res = df.resample(rule, label="right", closed="right").agg(agg)

    # Drop bins that are not fully complete in this chunk
    max_ts = df.index.max()
    cutoff = max_ts.floor(rule)  # last fully complete right-label
    res_complete = res[res.index <= cutoff].dropna(subset=["open", "high", "low", "close"])

    # Carry rows after cutoff (they belong to the next, incomplete bin)
    carry_next = df[df.index > cutoff]
    if carry_next.empty:
        carry_next = None

    return res_complete, carry_next


def build_fixed_timeframes_for_symbol(symbol: str, chunk_size: int, history_root: Path = HISTORY_DIR) -> None:
    symbol = symbol.upper().strip()
    history_root = Path(history_root)
    in_path = history_root / symbol / "m1" / f"{symbol}_m1.csv"
    if not in_path.exists():
        raise FileNotFoundError(f"M1 file missing for {symbol}: {in_path}")

    print(f"[mtf] Processing {symbol} from {in_path} with chunk_size={chunk_size:,}...")

    out_base = OUT_DIR / symbol
    out_base.mkdir(parents=True, exist_ok=True)

    out_paths: Dict[str, Path] = {}
    for tf in FIXED_TFS.keys():
        ext = ".parquet" if HAS_PARQUET else ".csv.gz"
        out_paths[tf] = out_base / f"{tf}{ext}"
        # clear previous
        out_paths[tf].unlink(missing_ok=True)

    carries: Dict[str, Optional[pd.DataFrame]] = {tf: None for tf in FIXED_TFS.keys()}
    writers: Dict[str, Optional[object]] = {tf: None for tf in FIXED_TFS.keys()}
    total_rows = 0
    tf_counts: Dict[str, int] = {tf: 0 for tf in FIXED_TFS.keys()}
    tf_start: Dict[str, Optional[pd.Timestamp]] = {tf: None for tf in FIXED_TFS.keys()}
    tf_end: Dict[str, Optional[pd.Timestamp]] = {tf: None for tf in FIXED_TFS.keys()}

    for chunk in pd.read_csv(in_path, chunksize=chunk_size):
        total_rows += len(chunk)
        chunk = _standardize_cols(chunk)
        chunk = _ensure_datetime_index(chunk)

        for tf, rule in FIXED_TFS.items():
            out_frame, carries[tf] = _resample_fixed_with_carry(chunk, rule, carries[tf])
            if out_frame.empty:
                continue
            out_frame = out_frame.astype({"open": np.float32, "high": np.float32, "low": np.float32, "close": np.float32}, copy=False)
            if "volume" in out_frame.columns:
                out_frame["volume"] = out_frame["volume"].astype(np.float32)
            tf_counts[tf] += len(out_frame)
            if tf_start[tf] is None:
                tf_start[tf] = out_frame.index.min()
            tf_end[tf] = out_frame.index.max()

            if HAS_PARQUET:
                table = pa.Table.from_pandas(out_frame, preserve_index=True)
                if writers[tf] is None:
                    writers[tf] = pq.ParquetWriter(out_paths[tf], table.schema)
                writers[tf].write_table(table)
            else:
                mode = "w" if not out_paths[tf].exists() else "a"
                out_frame.to_csv(out_paths[tf], mode=mode, header=not out_paths[tf].exists(), compression="infer")

    # flush carries
    for tf, rule in FIXED_TFS.items():
        if carries[tf] is not None and not carries[tf].empty:
            out_frame, _ = _resample_fixed_with_carry(carries[tf], rule, None)
            out_frame = out_frame.astype({"open": np.float32, "high": np.float32, "low": np.float32, "close": np.float32}, copy=False)
            if "volume" in out_frame.columns:
                out_frame["volume"] = out_frame["volume"].astype(np.float32)
            if not out_frame.empty:
                tf_counts[tf] += len(out_frame)
                if tf_start[tf] is None:
                    tf_start[tf] = out_frame.index.min()
                tf_end[tf] = out_frame.index.max()
                if HAS_PARQUET:
                    table = pa.Table.from_pandas(out_frame, preserve_index=True)
                    if writers[tf] is None:
                        writers[tf] = pq.ParquetWriter(out_paths[tf], table.schema)
                    writers[tf].write_table(table)
                else:
                    mode = "w" if not out_paths[tf].exists() else "a"
                    out_frame.to_csv(out_paths[tf], mode=mode, header=not out_paths[tf].exists(), compression="infer")

    # close writers
    if HAS_PARQUET:
        for tf, writer in writers.items():
            if writer is not None:
                writer.close()

    for tf in FIXED_TFS.keys():
        start = tf_start[tf]
        end = tf_end[tf]
        size_mb = out_paths[tf].stat().st_size / (1024 * 1024) if out_paths[tf].exists() else 0.0
        print(f"[mtf] {symbol} {tf} rows={tf_counts[tf]:,} range={start} -> {end} file={out_paths[tf]} ({size_mb:.2f} MB)")

    h1_start = tf_start["h1"]
    h1_end = tf_end["h1"]
    span_years = ((h1_end - h1_start).days / 365.0) if h1_start and h1_end else 0
    h1_size_mb = out_paths["h1"].stat().st_size / (1024 * 1024) if out_paths["h1"].exists() else 0.0
    if h1_size_mb < 5 or span_years < 3:
        raise AssertionError(
            f"H1 output looks truncated for {symbol}: size={h1_size_mb:.2f}MB span_years={span_years:.2f}. "
            f"Likely time parsing failed."
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", type=str, default="EURUSD", help="Symbols comma- or space-separated")
    ap.add_argument("--chunk-size", type=int, default=500_000, help="CSV chunk size")
    ap.add_argument("--history-root", type=str, default=str(HISTORY_DIR), help="Root folder containing symbol subfolders")
    args = ap.parse_args()

    raw_syms = args.symbols.strip()
    sym_parts = [s.strip() for s in raw_syms.split(",")]
    if len(sym_parts) == 1 and " " in sym_parts[0]:
        sym_parts = [s.strip() for s in sym_parts[0].split()]
    symbols = [s.upper() for s in sym_parts if s]
    if not HAS_PARQUET:
        print("[mtf] WARNING: pyarrow not installed; writing CSV.gz outputs.")

    history_root = Path(args.history_root)
    if not history_root.is_absolute():
        history_root = (ROOT / history_root).resolve()

    for sym in symbols:
        try:
            build_fixed_timeframes_for_symbol(sym, args.chunk_size, history_root=history_root)
        except Exception as e:
            print(f"[mtf] ERROR {sym}: {e}")


if __name__ == "__main__":
    main()
