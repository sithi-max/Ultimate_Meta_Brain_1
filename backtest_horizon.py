"""
Simple sanity-check backtester for horizon models.

Run:
    python backtest_horizon.py --symbol EURUSD --tf h1
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd

from risk.risk_manager import atr_based_sl_tp

BASE_DIR = Path(__file__).resolve().parent


def _load_dataset(symbol: str, tf: str, dataset_path: Path | None = None) -> pd.DataFrame:
    if dataset_path is None:
        dataset_path = BASE_DIR / "data" / "mtf_datasets" / f"{symbol.upper()}_{tf.lower()}.parquet"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")
    df = pd.read_parquet(dataset_path)
    required = {"target", "future_max", "future_min", "close", "atr_14"}
    if not required.issubset(df.columns):
        missing = required.difference(df.columns)
        raise ValueError(f"Dataset {dataset_path} missing columns: {missing}")
    return df.sort_values("time").reset_index(drop=True)


def _load_model(symbol: str, tf: str, model_path: Path | None = None) -> Tuple[object, list[str]]:
    if model_path is None:
        model_path = BASE_DIR / "ml_models" / f"{symbol.upper()}_{tf.lower()}_horizon_model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")
    payload = joblib.load(model_path)
    if isinstance(payload, dict):
        model = payload.get("model")
        features = payload.get("features") or []
    else:
        model = payload
        features = []
    if model is None or not features:
        raise ValueError(f"Malformed model artifact at {model_path}")
    return model, list(features)


def _drawdown(equity_curve: list[float]) -> float:
    peak = equity_curve[0] if equity_curve else 1.0
    max_dd = 0.0
    for eq in equity_curve:
        peak = max(peak, eq)
        if peak > 0:
            dd = (peak - eq) / peak
            max_dd = max(max_dd, dd)
    return max_dd


def _simulate_trades(
    df: pd.DataFrame,
    model,
    features: list[str],
    tf: str,
    prob_threshold: float,
    long_only: bool,
    risk_per_trade: float,
) -> Dict[str, float]:
    trades = 0
    wins = 0
    r_values: list[float] = []
    equity = 1.0
    equity_curve = [equity]

    prob = model.predict_proba(df[features])[:, 1] if hasattr(model, "predict_proba") else model.predict(df[features])

    for idx, row in df.iterrows():
        p_long = prob[idx]
        direction = None
        if p_long >= prob_threshold:
            direction = "long"
        elif not long_only and p_long <= (1 - prob_threshold):
            direction = "short"
        if direction is None:
            continue

        atr_val = float(row.get("atr_14", 0.0) or 0.0)
        sl_price, tp_price = atr_based_sl_tp(atr_val, tf)
        if sl_price <= 0 or tp_price <= 0:
            continue

        close = float(row["close"])
        future_max = float(row["future_max"])
        future_min = float(row["future_min"])

        if direction == "long":
            hit_tp = (future_max - close) >= tp_price
            hit_sl = (close - future_min) >= sl_price
        else:
            hit_tp = (close - future_min) >= tp_price
            hit_sl = (future_max - close) >= sl_price

        if hit_tp and not hit_sl:
            r_mult = tp_price / sl_price
            wins += 1
        elif hit_sl and not hit_tp:
            r_mult = -1.0
        else:
            r_mult = 0.0  # undecided/flat outcome within horizon

        trades += 1
        r_values.append(r_mult)
        equity *= 1 + r_mult * risk_per_trade
        equity_curve.append(equity)

    total_return = (equity - 1) * 100
    max_dd = _drawdown(equity_curve) * 100
    winrate = (wins / trades * 100) if trades else 0.0
    avg_r = float(np.mean(r_values)) if r_values else 0.0

    return {
        "trades": trades,
        "winrate_pct": winrate,
        "total_return_pct": total_return,
        "max_drawdown_pct": max_dd,
        "avg_r_multiple": avg_r,
    }


def run_backtest(symbol: str, tf: str, dataset_path: Path | None, model_path: Path | None, prob_threshold: float, long_only: bool, risk_per_trade: float) -> Dict[str, float]:
    df = _load_dataset(symbol, tf, dataset_path)
    model, features = _load_model(symbol, tf, model_path)

    split_idx = int(len(df) * 0.8)
    test_df = df.iloc[split_idx:].reset_index(drop=True)

    results = _simulate_trades(
        df=test_df,
        model=model,
        features=features,
        tf=tf,
        prob_threshold=prob_threshold,
        long_only=long_only,
        risk_per_trade=risk_per_trade,
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Simple backtest harness for horizon models.")
    parser.add_argument("--symbol", type=str, default="EURUSD", help="Symbol to backtest.")
    parser.add_argument("--tf", type=str, default="h1", help="Timeframe (h1, h6, d1, w1).")
    parser.add_argument("--dataset-path", type=str, default=None, help="Optional custom dataset path.")
    parser.add_argument("--model-path", type=str, default=None, help="Optional custom model path.")
    parser.add_argument("--prob-threshold", type=float, default=0.55, help="Probability threshold for entries.")
    parser.add_argument("--long-only", action="store_true", help="Force long-only trades.")
    parser.add_argument("--risk-per-trade", type=float, default=0.01, help="Risk per trade (fraction of equity).")
    args = parser.parse_args()

    try:
        results = run_backtest(
            symbol=args.symbol.upper(),
            tf=args.tf.lower(),
            dataset_path=Path(args.dataset_path) if args.dataset_path else None,
            model_path=Path(args.model_path) if args.model_path else None,
            prob_threshold=args.prob_threshold,
            long_only=args.long_only,
            risk_per_trade=args.risk_per_trade,
        )
    except Exception as exc:
        print(f"[backtest] ERROR: {exc}")
        return

    print(
        f"[backtest] {args.symbol.upper()} {args.tf.upper()} | trades={results['trades']} "
        f"winrate={results['winrate_pct']:.1f}% total_return={results['total_return_pct']:.2f}% "
        f"max_dd={results['max_drawdown_pct']:.2f}% avg_R={results['avg_r_multiple']:.3f}"
    )


if __name__ == "__main__":
    main()
