from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


# Target MT5-like timeframes
TF_RULES = {
    "m5":  "5min",
    "m15": "15min",
    "m30": "30min",
    "h1":  "1h",
    "h4":  "4h", 
    "d1":  "1D",
    # Week: MT5 week is typically Monday-start for FX brokers.
    # We resample to "W-MON" and label bars at the right edge (end of period).
    "w1":  "W-MON",
    # Month: MT5 MN1 is a calendar month. Use month start boundaries and label at right edge.
    "mn1": "MS",
}


def _ensure_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Expected parquet index to be DatetimeIndex. Re-save your parquet with datetime index.")
    # Ensure sorted, no duplicates
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df


def _resample_ohlcv(df_m1: pd.DataFrame, rule: str) -> pd.DataFrame:
    """
    Resample OHLCV with MT5-style bar timestamping:
    - closed='right', label='right' => bar time is the END of the interval.
    """
    ohlc = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }

    rs = df_m1.resample(rule, closed="right", label="right").agg(ohlc)

    # Drop empty/incomplete bars
    rs = rs.dropna(subset=["open", "high", "low", "close"])

    # Optional: drop bars where open/high/low/close are NaN (already handled), volume can be 0
    return rs


def build_symbol(symbol_dir: Path, tfs: list[str], overwrite: bool) -> None:
    m1_path = symbol_dir / "m1" / "data.parquet"
    if not m1_path.exists():
        print(f"[skip] {symbol_dir.name}: missing {m1_path}")
        return

    df = pd.read_parquet(m1_path)
    df = _ensure_datetime_index(df)

    # Basic column sanity
    need = {"open", "high", "low", "close", "volume"}
    if not need.issubset(set(df.columns)):
        raise ValueError(f"{symbol_dir.name} m1 parquet missing columns. Have={df.columns.tolist()}")

    for tf in tfs:
        if tf == "m1":
            continue
        out_path = symbol_dir / tf / "data.parquet"
        if out_path.exists() and not overwrite:
            print(f"[keep] {symbol_dir.name}/{tf} exists")
            continue

        rule = TF_RULES[tf]
        out_df = _resample_ohlcv(df, rule)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_parquet(out_path)

        print(f"[made] {symbol_dir.name}/{tf} -> bars={len(out_df):,} saved={out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="data/processed", help="root folder containing SYMBOL/tf/data.parquet")
    ap.add_argument("--symbols", type=str, default="ALL", help="comma list like EURUSD,GBPUSD or ALL")
    ap.add_argument("--tfs", type=str, default="m5,m15,m30,h1,h4,d1,w1,mn1",
                    help="comma list from: m5,m15,m30,h1,h4,d1,w1,mn1")
    ap.add_argument("--overwrite", action="store_true", help="overwrite existing parquet files")
    args = ap.parse_args()

    root = Path(args.root)
    if not root.exists():
        raise FileNotFoundError(f"Missing root: {root}")

    tfs = [x.strip().lower() for x in args.tfs.split(",") if x.strip()]
    for tf in tfs:
        if tf not in TF_RULES:
            raise ValueError(f"Unknown tf={tf}. Allowed={list(TF_RULES.keys())}")

    if args.symbols.strip().upper() == "ALL":
        symbols = [p for p in root.iterdir() if p.is_dir()]
    else:
        syms = [x.strip().upper() for x in args.symbols.split(",") if x.strip()]
        symbols = [root / s for s in syms]

    for sym_dir in symbols:
        if not sym_dir.exists():
            print(f"[skip] missing symbol dir: {sym_dir}")
            continue
        build_symbol(sym_dir, tfs, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
