from __future__ import annotations

import argparse
from typing import Dict, Any, Optional, List, Tuple

import numpy as np
import pandas as pd

from features.common_features import add_common_features, FEATURE_COLUMNS
from decision_engine.engine import DecisionEngine
from decision_engine.config import DecisionThresholds, ModelPaths
from decision_engine.risk import RiskManager, RiskConfig


def pip_size_for_symbol(symbol: str) -> float:
    return 0.01 if "JPY" in symbol.upper() else 0.0001


def rolling_quantile_floor(series: pd.Series, lookback: int, q: float, min_periods: int) -> pd.Series:
    return series.rolling(lookback, min_periods=min_periods).quantile(q)


def ema_slope_filter(df: pd.DataFrame) -> pd.Series:
    """
    Simple regime filter:
    - requires EMA20 > EMA50 and EMA50 rising over last 8 bars
    This reduces chop/mean-reversion periods.
    """
    ema20 = df["ema20"]
    ema50 = df["ema50"]
    ema50_slope = ema50 - ema50.shift(8)
    return (ema20 > ema50) & (ema50_slope > 0)


def max_drawdown(equity: np.ndarray) -> Tuple[float, int, int]:
    peak = np.maximum.accumulate(equity)
    dd = equity - peak
    end = int(np.argmin(dd))
    start = int(np.argmax(equity[: end + 1])) if end >= 0 else 0
    return float(dd[end]), start, end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", type=str, default="EURUSD")
    ap.add_argument("--bars", type=int, default=50000)
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--side_mode", type=str, default="LONG", choices=["LONG"])  # risk version: LONG-only
    ap.add_argument("--spread_pips", type=float, default=1.2)
    ap.add_argument("--slippage_pips", type=float, default=0.2)

    ap.add_argument("--atr_lookback", type=int, default=200)
    ap.add_argument("--atr_min_periods", type=int, default=50)

    ap.add_argument("--cooldown_after_loss_bars", type=int, default=6)
    ap.add_argument("--daily_loss_limit_pips", type=float, default=40.0)

    ap.add_argument("--m15_diff_long", type=float, default=0.020)
    ap.add_argument("--min_class_margin", type=float, default=0.030)

    ap.add_argument("--m15_path", type=str, default=r"models/indicator_brain/indicator_brain_m15_h10_th0.0006_CAL_sigmoid.joblib")
    ap.add_argument("--h1_path", type=str, default=r"models/indicator_brain/indicator_brain_h1_h10_th0.0024_BEST.joblib")
    args = ap.parse_args()

    symbol = args.symbol.upper()
    pip = pip_size_for_symbol(symbol)
    spread = float(args.spread_pips) * pip
    slip = float(args.slippage_pips) * pip

    m15_fp = fr"data\processed\{symbol}\m15\data.parquet"
    h1_fp  = fr"data\processed\{symbol}\h1\data.parquet"

    m15 = pd.read_parquet(m15_fp).sort_index()
    h1  = pd.read_parquet(h1_fp).sort_index()

    m15f = add_common_features(m15.copy()).dropna(subset=FEATURE_COLUMNS + ["ema20", "ema50", "atr_14"])
    h1f  = add_common_features(h1.copy()).dropna(subset=FEATURE_COLUMNS + ["atr_14"])

    m15f = m15f.iloc[-args.bars:].copy()

    # Trend filter mask (regime)
    trend_ok = ema_slope_filter(m15f)

    # H1 ATR floor
    atr_floor = rolling_quantile_floor(h1f["atr_14"], lookback=args.atr_lookback, q=0.60, min_periods=args.atr_min_periods)

    thr = DecisionThresholds(
        m15_diff_long=float(args.m15_diff_long),
        m15_diff_short=0.999,               # disabled
        min_class_margin=float(args.min_class_margin),
        m15_flat_block=0.36,
        m15_flat_must_not_be_top=True,
        h1_atr_percentile_floor=0.60,
        cooldown_bars=0,
    )
    paths = ModelPaths(indicator_m15=args.m15_path, indicator_h1=args.h1_path)
    engine = DecisionEngine(paths=paths, thr=thr)

    risk = RiskManager(RiskConfig(
        cooldown_after_loss_bars=int(args.cooldown_after_loss_bars),
        daily_loss_limit_pips=float(args.daily_loss_limit_pips),
    ))

    idx = m15f.index
    opens = m15f["open"].to_numpy(float)
    X_m15 = m15f[FEATURE_COLUMNS].to_numpy(float)

    h1_index = h1f.index
    h1_X = h1f[FEATURE_COLUMNS].to_numpy(float)
    h1_atr = h1f["atr_14"]

    def get_h1_row(ts):
        pos = h1_index.searchsorted(ts, side="right") - 1
        if pos < 0:
            return None
        ts_h1 = h1_index[pos]
        atr_v = float(h1_atr.iloc[pos])
        floor_v = atr_floor.loc[ts_h1] if ts_h1 in atr_floor.index else np.nan
        if not np.isfinite(floor_v):
            return None
        return h1_X[pos], atr_v, float(floor_v)

    in_pos = False
    entry_i = -1
    entry_price = np.nan

    trades: List[Dict[str, Any]] = []
    equity_pips: List[float] = [0.0]

    for i in range(len(idx)):
        ts = idx[i]

        # Exit (fixed horizon)
        if in_pos:
            exit_i = entry_i + int(args.horizon)
            if i == exit_i and exit_i < len(opens):
                exit_open = float(opens[exit_i])
                exit_price = exit_open - slip  # LONG exit
                pnl = (exit_price - entry_price) / pip

                equity_pips.append(equity_pips[-1] + float(pnl))

                trades[-1].update({
                    "exit_ts": idx[exit_i],
                    "exit_open": exit_open,
                    "exit_price": float(exit_price),
                    "pnl_pips": float(pnl),
                    "hold_bars": int(args.horizon),
                })

                # Risk update
                risk.on_trade_close(i=exit_i, ts=idx[exit_i], pnl_pips=float(pnl))

                in_pos = False
                entry_i = -1
                entry_price = np.nan
            continue

        # Need next open
        if i + 1 >= len(opens):
            break

        # Risk gates
        ok, why = risk.can_trade(i=i, ts=ts)
        if not ok:
            equity_pips.append(equity_pips[-1])
            continue

        # Regime filter (trend)
        if not bool(trend_ok.iloc[i]):
            equity_pips.append(equity_pips[-1])
            continue

        # H1 vol gate
        h1_pack = get_h1_row(ts)
        if h1_pack is None:
            equity_pips.append(equity_pips[-1])
            continue

        x_h1, atr_v, floor_v = h1_pack
        if atr_v < floor_v:
            equity_pips.append(equity_pips[-1])
            continue

        d = engine.decide(x_m15=X_m15[i], x_h1=x_h1, symbol=symbol, ts=ts)
        equity_pips.append(equity_pips[-1])

        if d.action != "LONG":
            continue

        entry_open = float(opens[i + 1])
        entry_price = entry_open + spread + slip
        in_pos = True
        entry_i = i + 1

        trades.append({
            "symbol": symbol,
            "horizon": int(args.horizon),
            "side": "LONG",
            "signal_ts": ts,
            "entry_ts": idx[entry_i],
            "entry_open": entry_open,
            "entry_price": float(entry_price),
            "reason": d.reason,
            "m15_probs": d.probs.get("m15", {}),
            "h1_probs": d.probs.get("h1", {}),
            "atr_h1": float(atr_v),
            "atr_floor": float(floor_v),
            "risk_gate": why,
        })

    trades_df = pd.DataFrame(trades)
    closed = trades_df.dropna(subset=["pnl_pips"]).copy()
    equity = np.array(equity_pips, dtype=float)
    dd, dd_start, dd_end = max_drawdown(equity)

    print("\n==== BACKTEST SUMMARY (RISK+REGIME) ====")
    print("symbol:", symbol)
    print("bars_used (m15):", int(len(m15f)))
    print("horizon:", int(args.horizon))
    print(f"costs: spread={args.spread_pips:.2f} pips | slippage={args.slippage_pips:.2f} pips/side")
    print("risk: cooldown_after_loss_bars=", int(args.cooldown_after_loss_bars), "| daily_loss_limit_pips=", float(args.daily_loss_limit_pips))
    print("filters: trend_ok(ema20>ema50 & ema50 rising), h1 atr floor q=0.60")
    print("thresholds: m15_diff_long=", float(args.m15_diff_long), "| min_class_margin=", float(args.min_class_margin))
    print("trades:", int(len(trades_df)))
    print("closed trades:", int(len(closed)))

    if len(closed) > 0:
        wins = int((closed["pnl_pips"] > 0).sum())
        winrate = wins / len(closed)
        avg = float(closed["pnl_pips"].mean())
        med = float(closed["pnl_pips"].median())
        total = float(closed["pnl_pips"].sum())

        print(f"winrate: {winrate:.3f} ({wins}/{len(closed)})")
        print(f"avg pnl (pips): {avg:.3f} | median: {med:.3f} | total: {total:.3f}")
        print(f"max drawdown (pips): {dd:.3f} (from idx {dd_start} to {dd_end})")

    import os
    os.makedirs("reports", exist_ok=True)
    out_csv = fr"reports\backtest_decision_engine_{symbol}_m15_RISKREG_h{int(args.horizon)}.csv"
    trades_df.to_csv(out_csv, index=False)
    print("Saved trades:", out_csv)


if __name__ == "__main__":
    main()
