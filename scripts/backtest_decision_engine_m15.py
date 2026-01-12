# scripts/backtest_decision_engine_m15.py
from __future__ import annotations

import argparse
import math
import os
from dataclasses import asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from decision_engine.engine import DecisionEngine
from decision_engine.config import ModelPaths, DecisionThresholds
from features.common_features import add_common_features, FEATURE_COLUMNS


# ----------------------------
# helpers
# ----------------------------
def pip_size(symbol: str) -> float:
    # simple heuristic
    s = symbol.upper()
    return 0.01 if "JPY" in s else 0.0001


def price_to_pips(symbol: str, price_delta: float) -> float:
    return price_delta / pip_size(symbol)


def side_sign(side: str) -> int:
    return 1 if side == "LONG" else -1


def get_probs_from_decision(d) -> Tuple[Dict, Dict]:
    """
    Compatible with:
      - new Decision(action, allowed, reason, probs_m15, probs_h1, meta)
      - old Decision with .probs = {"m15":..., "h1":...}
    """
    if hasattr(d, "probs_m15") and hasattr(d, "probs_h1"):
        return getattr(d, "probs_m15") or {}, getattr(d, "probs_h1") or {}
    if hasattr(d, "probs"):
        p = getattr(d, "probs") or {}
        return p.get("m15", {}) or {}, p.get("h1", {}) or {}
    return {}, {}


def compute_atr(df: pd.DataFrame, lookback: int = 14, min_periods: int = 14) -> pd.Series:
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    prev_close = close.shift(1)

    tr1 = (high - low).abs()
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.rolling(lookback, min_periods=min_periods).mean()
    return atr


def build_engine(m15_path: str, h1_path: str, thr: DecisionThresholds) -> DecisionEngine:
    paths = ModelPaths(
        indicator_m15=m15_path,
        indicator_h1=h1_path,
    )
    return DecisionEngine(paths, thr)


def run_one(
    symbol: str,
    bars: int,
    horizon: int,
    side_mode: str,
    spread_pips: float,
    slippage_pips: float,
    atr_lookback: int,
    atr_min_periods: int,
    m15_path: str,
    h1_path: str,
    thr: DecisionThresholds,
) -> Tuple[pd.DataFrame, Dict]:
    # --- load data ---
    df_m15 = pd.read_parquet(fr"data\processed\{symbol}\m15\data.parquet").sort_index()
    df_h1 = pd.read_parquet(fr"data\processed\{symbol}\h1\data.parquet").sort_index()

    m15_feat = add_common_features(df_m15)
    h1_feat = add_common_features(df_h1)

    # align and slice
    X_m15 = m15_feat[FEATURE_COLUMNS].dropna()
    X_h1 = h1_feat[FEATURE_COLUMNS].dropna()

    if len(X_m15) < bars + horizon + 5:
        raise RuntimeError(f"Not enough M15 rows for bars={bars}, horizon={horizon}. Have {len(X_m15)}")

    X_m15 = X_m15.iloc[-bars:].copy()
    m15_feat = m15_feat.loc[X_m15.index].copy()

    # precompute ATR (M15)
    m15_feat["atr_m15"] = compute_atr(m15_feat, lookback=atr_lookback, min_periods=atr_min_periods)

    # build engine
    engine = build_engine(m15_path, h1_path, thr)

    # --- iterate ---
    trades: List[Dict] = []
    in_pos = False
    entry_i = None
    entry_price = None
    entry_side = None

    # costs model (simple)
    # - spread once at entry (half spread each side) OR you can treat full spread at entry; keep consistent:
    # We'll apply: entry cost = spread/2 + slippage/side, exit cost = spread/2 + slippage/side
    entry_cost_pips = spread_pips / 2.0 + slippage_pips
    exit_cost_pips = spread_pips / 2.0 + slippage_pips

    idx = X_m15.index
    closes = m15_feat["close"].astype(float).to_numpy()

    # for H1 lookup: pick latest H1 bar <= current M15 timestamp
    h1_index = X_h1.index

    for i in range(len(X_m15)):
        ts = idx[i]

        # close existing position by fixed horizon
        if in_pos and entry_i is not None and (i - entry_i) >= horizon:
            exit_price = closes[i]
            raw_pips = price_to_pips(symbol, (exit_price - entry_price) * side_sign(entry_side))
            pnl_pips = raw_pips - entry_cost_pips - exit_cost_pips

            trades.append(
                {
                    "ts_entry": idx[entry_i],
                    "ts_exit": ts,
                    "side": entry_side,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "horizon": horizon,
                    "raw_pips": raw_pips,
                    "pnl_pips": pnl_pips,
                }
            )
            in_pos = False
            entry_i = None
            entry_price = None
            entry_side = None

        # if in position, skip new entries
        if in_pos:
            continue

        # select H1 row
        h1_pos = h1_index.searchsorted(ts, side="right") - 1
        if h1_pos < 0:
            continue
        h1_ts = h1_index[h1_pos]
        x_h1 = X_h1.loc[h1_ts].to_numpy(dtype=float)

        x_m15 = X_m15.iloc[i].to_numpy(dtype=float)

        # optional meta: H1 ATR percentile proxy can be computed elsewhere;
        # here we only pass nothing (engine handles missing)
        d = engine.decide(x_m15, x_h1, symbol=symbol, ts=ts, extra_meta=None)

        if not getattr(d, "allowed", False):
            continue

        action = getattr(d, "action", "NO_TRADE")

        # enforce side_mode
        if side_mode == "LONG" and action != "LONG":
            continue
        if side_mode == "SHORT" and action != "SHORT":
            continue
        if side_mode == "BOTH" and action not in ("LONG", "SHORT"):
            continue

        # open position
        in_pos = True
        entry_i = i
        entry_price = closes[i]
        entry_side = action

        m15_p, h1_p = get_probs_from_decision(d)

        trades.append(
            {
                "ts_signal": ts,
                "action": action,
                "reason": getattr(d, "reason", ""),
                "m15_probs": m15_p,
                "h1_probs": h1_p,
            }
        )

    # build trades df:
    # We appended both "signal rows" and "closed rows" into the same list; separate them cleanly.
    signals = [t for t in trades if "ts_signal" in t]
    closes_list = [t for t in trades if "ts_exit" in t]

    signals_df = pd.DataFrame(signals)
    closed_df = pd.DataFrame(closes_list)

    # summary
    summary = {
        "symbol": symbol,
        "bars_used (m15)": bars,
        "horizon": horizon,
        "side_mode": side_mode,
        "spread_pips": spread_pips,
        "slippage_pips": slippage_pips,
        "trades": int(len(signals_df)),
        "closed trades": int(len(closed_df)),
    }

    if len(closed_df) > 0:
        wins = (closed_df["pnl_pips"] > 0).sum()
        summary["winrate"] = float(wins) / float(len(closed_df))
        summary["avg pnl (pips)"] = float(closed_df["pnl_pips"].mean())
        summary["median"] = float(closed_df["pnl_pips"].median())
        summary["total"] = float(closed_df["pnl_pips"].sum())

        # max drawdown in pips (equity curve)
        eq = closed_df["pnl_pips"].cumsum().to_numpy()
        peak = -1e18
        dd = 0.0
        dd_start = 0
        dd_end = 0
        peak_i = 0
        for j in range(len(eq)):
            if eq[j] > peak:
                peak = eq[j]
                peak_i = j
            cur_dd = eq[j] - peak
            if cur_dd < dd:
                dd = cur_dd
                dd_start = peak_i
                dd_end = j
        summary["max drawdown (pips)"] = float(dd)
        summary["dd_from_trade"] = int(dd_start)
        summary["dd_to_trade"] = int(dd_end)

    # merge outputs (keep signals & closed trades together for inspection)
    out = closed_df.copy()
    if len(out) == 0:
        out = pd.DataFrame(columns=["ts_entry", "ts_exit", "side", "entry_price", "exit_price", "horizon", "raw_pips", "pnl_pips"])

    return out, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="EURUSD")
    ap.add_argument("--bars", type=int, default=20000)
    ap.add_argument("--horizons", default="10,20,30")
    ap.add_argument("--side_mode", choices=["LONG", "SHORT", "BOTH"], default="BOTH")
    ap.add_argument("--spread_pips", type=float, default=1.2)
    ap.add_argument("--slippage_pips", type=float, default=0.2)

    ap.add_argument("--atr_lookback", type=int, default=14)
    ap.add_argument("--atr_min_periods", type=int, default=14)

    ap.add_argument("--m15_path", default=r"models/indicator_behavior/pooled/m15/model.joblib")
    ap.add_argument("--h1_path", default=r"models/indicator_behavior/pooled/h1/model.joblib")

    # ✅ NEW: thresholds you wanted to sweep
    ap.add_argument("--m15_diff_long", type=float, default=None)
    ap.add_argument("--m15_diff_short", type=float, default=None)
    ap.add_argument("--min_class_margin", type=float, default=None)
    ap.add_argument("--m15_flat_block", type=float, default=None)
    ap.add_argument("--h1_atr_percentile_floor", type=float, default=None)
    ap.add_argument("--cooldown_bars", type=int, default=None)

    args = ap.parse_args()

    horizons = [int(x.strip()) for x in args.horizons.split(",") if x.strip()]

    # build thresholds with overrides
    thr_kwargs = {}
    if args.m15_diff_long is not None:
        thr_kwargs["m15_diff_long"] = float(args.m15_diff_long)
    if args.m15_diff_short is not None:
        thr_kwargs["m15_diff_short"] = float(args.m15_diff_short)
    if args.min_class_margin is not None:
        thr_kwargs["min_class_margin"] = float(args.min_class_margin)
    if args.m15_flat_block is not None:
        thr_kwargs["m15_flat_block"] = float(args.m15_flat_block)
    if args.h1_atr_percentile_floor is not None:
        thr_kwargs["h1_atr_percentile_floor"] = float(args.h1_atr_percentile_floor)
    if args.cooldown_bars is not None:
        thr_kwargs["cooldown_bars"] = int(args.cooldown_bars)

    thr = DecisionThresholds(**thr_kwargs)

    for h in horizons:
        trades_df, summary = run_one(
            symbol=args.symbol,
            bars=args.bars,
            horizon=h,
            side_mode=args.side_mode,
            spread_pips=args.spread_pips,
            slippage_pips=args.slippage_pips,
            atr_lookback=args.atr_lookback,
            atr_min_periods=args.atr_min_periods,
            m15_path=args.m15_path,
            h1_path=args.h1_path,
            thr=thr,
        )

        print("\n==== BACKTEST SUMMARY ====")
        print(f"symbol: {summary['symbol']}")
        print(f"bars_used (m15): {summary['bars_used (m15)']}")
        print(f"side_mode: {summary['side_mode']}")
        print(f"horizon: {summary['horizon']}")
        print(f"costs: spread={summary['spread_pips']:.2f} pips | slippage={summary['slippage_pips']:.2f} pips/side")
        print(f"trades: {summary['trades']}")
        print(f"closed trades: {summary['closed trades']}")

        if summary["closed trades"] > 0:
            print(f"winrate: {summary['winrate']:.3f} ({int((trades_df['pnl_pips']>0).sum())}/{summary['closed trades']})")
            print(f"avg pnl (pips): {summary['avg pnl (pips)']:.3f} | median: {summary['median']:.3f} | total: {summary['total']:.3f}")
            if "max drawdown (pips)" in summary:
                print(f"max drawdown (pips): {summary['max drawdown (pips)']:.3f} (from trade {summary['dd_from_trade']} to {summary['dd_to_trade']})")

            print("\nby side:")
            print(trades_df.groupby("side")["pnl_pips"].agg(["count", "mean", "sum"]))

        out_path = f"reports/backtest_decision_engine_{args.symbol}_m15_side-{args.side_mode}_h{h}.csv"
        os.makedirs("reports", exist_ok=True)
        trades_df.to_csv(out_path, index=False)
        print(f"Saved trades: {out_path}")


if __name__ == "__main__":
    main()
