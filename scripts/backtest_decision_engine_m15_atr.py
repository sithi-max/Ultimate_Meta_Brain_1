# scripts/backtest_decision_engine_m15_atr.py
# CLEAN, STABLE version for your repo

import argparse
import os
from typing import List, Dict, Any

import numpy as np
import pandas as pd

from features.common_features import add_common_features, FEATURE_COLUMNS
from decision_engine.engine import DecisionEngine
from decision_engine.config import DecisionThresholds, ModelPaths


def pip_value(symbol: str) -> float:
    return 0.01 if "JPY" in symbol.upper() else 0.0001


def load_parquet(symbol: str, tf: str) -> pd.DataFrame:
    base = os.path.join("data", "processed", symbol, tf)
    fp = os.path.join(base, "data.parquet")
    if not os.path.exists(fp):
        raise FileNotFoundError(fp)
    df = pd.read_parquet(fp).sort_index()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df


def trend_ok(m15: pd.DataFrame, i: int) -> bool:
    # requires i>=1
    if i < 1:
        return False
    ema20 = float(m15["ema20"].iloc[i])
    ema50 = float(m15["ema50"].iloc[i])
    ema50_prev = float(m15["ema50"].iloc[i - 1])
    return (ema20 > ema50) and (ema50 > ema50_prev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", required=True)
    ap.add_argument("--bars", type=int, default=50000)

    ap.add_argument("--spread_pips", type=float, default=1.2)
    ap.add_argument("--slippage_pips", type=float, default=0.2)

    ap.add_argument("--use_trend_filter", action="store_true")

    ap.add_argument("--m15_diff_long", type=float, default=0.02)
    ap.add_argument("--min_class_margin", type=float, default=0.03)

    ap.add_argument("--sl_atr", type=float, default=1.0)
    ap.add_argument("--tp_atr", type=float, default=1.2)
    ap.add_argument("--max_hold_bars", type=int, default=80)

    args = ap.parse_args()

    symbol = args.symbol.upper()
    pip = pip_value(symbol)

    spread = args.spread_pips * pip
    slip = args.slippage_pips * pip

    # Load
    m15 = load_parquet(symbol, "m15")
    h1  = load_parquet(symbol, "h1")

    m15 = add_common_features(m15).dropna(subset=FEATURE_COLUMNS + ["atr_14", "ema20", "ema50"])
    h1  = add_common_features(h1).dropna(subset=FEATURE_COLUMNS + ["atr_14"])

    m15 = m15.iloc[-args.bars:]

    # Engine
    paths = ModelPaths(
        indicator_m15="models/indicator_brain/indicator_brain_m15_h10_th0.0006_CAL_sigmoid.joblib",
        indicator_h1 ="models/indicator_brain/indicator_brain_h1_h10_th0.0024_BEST.joblib",
    )

    thr = DecisionThresholds(
        m15_diff_long=args.m15_diff_long,
        m15_diff_short=0.999,
        min_class_margin=args.min_class_margin,
        m15_flat_block=0.36,
        m15_flat_must_not_be_top=True,
        h1_atr_percentile_floor=0.60,
    )

    engine = DecisionEngine(paths=paths, thr=thr)

    trades: List[Dict[str, Any]] = []

    in_pos = False
    entry_i = None
    entry_price = None
    sl_price = None
    tp_price = None

    h1_index = h1.index

    for i in range(len(m15) - 1):
        ts = m15.index[i]

        # Exit handling
        if in_pos:
            hi = float(m15["high"].iloc[i])
            lo = float(m15["low"].iloc[i])

            if lo <= sl_price:
                exit_price = sl_price - slip
                pnl = (exit_price - entry_price) / pip
                trades[-1].update({"exit_ts": ts, "exit_price": exit_price, "pnl_pips": pnl})
                in_pos = False
                continue

            if hi >= tp_price:
                exit_price = tp_price - slip
                pnl = (exit_price - entry_price) / pip
                trades[-1].update({"exit_ts": ts, "exit_price": exit_price, "pnl_pips": pnl})
                in_pos = False
                continue

            if i - entry_i >= args.max_hold_bars:
                exit_price = float(m15["close"].iloc[i]) - slip
                pnl = (exit_price - entry_price) / pip
                trades[-1].update({"exit_ts": ts, "exit_price": exit_price, "pnl_pips": pnl})
                in_pos = False
                continue

            continue

        # Entry filters
        if args.use_trend_filter and (not trend_ok(m15, i)):
            continue

        # Align H1 row
        pos = h1_index.searchsorted(ts, side="right") - 1
        if pos < 0:
            continue

        x_m15 = m15.iloc[i][FEATURE_COLUMNS].to_numpy(float)
        x_h1  = h1.iloc[pos][FEATURE_COLUMNS].to_numpy(float)

        d = engine.decide(x_m15=x_m15, x_h1=x_h1, symbol=symbol, ts=ts)
        if d.action != "LONG":
            continue

        entry_open = float(m15["open"].iloc[i + 1])
        entry_price = entry_open + spread + slip

        atr = float(m15["atr_14"].iloc[i])
        sl_price = entry_price - args.sl_atr * atr
        tp_price = entry_price + args.tp_atr * atr

        entry_i = i + 1
        in_pos = True

        trades.append({
            "symbol": symbol,
            "side": "LONG",
            "entry_ts": m15.index[entry_i],
            "entry_price": entry_price,
            "sl_price": sl_price,
            "tp_price": tp_price,
        })

    df = pd.DataFrame(trades)
    if "pnl_pips" not in df:
        df["pnl_pips"] = np.nan

    closed = df.dropna(subset=["pnl_pips"])

    print("\n==== BACKTEST SUMMARY (ATR EXIT) ====")
    print("symbol:", symbol)
    print("bars:", len(m15))
    print("trades:", len(df))
    print("closed trades:", len(closed))

    if len(closed):
        wins = int((closed["pnl_pips"] > 0).sum())
        print(f"winrate: {wins/len(closed):.3f} ({wins}/{len(closed)})")
        print(f"avg pnl (pips): {closed['pnl_pips'].mean():.3f}")
        print(f"total pnl (pips): {closed['pnl_pips'].sum():.3f}")

    os.makedirs("reports", exist_ok=True)
    out = f"reports/backtest_decision_engine_{symbol}_m15_ATR_clean.csv"
    df.to_csv(out, index=False)
    print("Saved:", out)


if __name__ == "__main__":
    main()
