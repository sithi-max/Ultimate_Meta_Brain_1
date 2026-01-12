from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd

import config
from brains import brain_a_hybrid_scalper, brain_b_pure_ml, brain_c_risk_regime, brain_d_micro_scalper, brain_e_multistrat
from core.logging_utils import get_logger
from data_pipeline import feature_engineer, regime_detector
from data_pipeline.data_fetcher import load_history_csv
from ensemble.orchestrator import aggregate_signals
from risk import risk_manager
from risk.position_tracker import PositionTracker
from backtest import metrics

_logger = get_logger(__name__)


def _pnl_from_move(direction: str, entry: float, exit_price: float, lot: float, symbol: str) -> float:
    pip = risk_manager.pip_size(symbol)
    move_pips = (exit_price - entry) / pip
    signed_pips = move_pips if direction == "buy" else -move_pips
    return signed_pips * 10 * lot


def _update_positions(positions: List[Dict], bar: pd.Series, tracker: PositionTracker, equity: float, symbol: str, trades: List[Dict]) -> float:
    remaining = []
    pip = risk_manager.pip_size(symbol)
    for pos in positions:
        direction = pos["direction"]
        exit_price = None
        if direction == "buy":
            if bar["low"] <= pos["sl"]:
                exit_price = pos["sl"]
            elif bar["high"] >= pos["tp"]:
                exit_price = pos["tp"]
        else:
            if bar["high"] >= pos["sl"]:
                exit_price = pos["sl"]
            elif bar["low"] <= pos["tp"]:
                exit_price = pos["tp"]

        if exit_price is not None:
            pnl = _pnl_from_move(direction, pos["entry"], exit_price, pos["lot"], symbol)
            equity += pnl
            tracker.close_position(symbol, pnl)
            trades.append(
                {
                    "timestamp": bar["time"],
                    "symbol": symbol,
                    "direction": direction,
                    "lot": pos["lot"],
                    "entry_price": pos["entry"],
                    "sl": pos["sl"],
                    "tp": pos["tp"],
                    "exit_price": exit_price,
                    "pnl": pnl,
                    "regime": pos.get("regime", ""),
                    "brain_votes": pos.get("supporting_brains", []),
                    "final_confidence": pos.get("confidence", 0.0),
                }
            )
        else:
            remaining.append(pos)
    positions.clear()
    positions.extend(remaining)
    return equity


def run_backtest(symbol: str = "EURUSD"):
    cfg = config.get_backtest_config()
    data_path = config.get_model_paths().get("EURUSD_M1_CSV", "data/history/EURUSD_M1.csv")
    df_raw = load_history_csv(data_path)
    if df_raw.empty:
        _logger.error("No data for backtest. Please place history at %s", data_path)
        return
    df_feat = feature_engineer.add_features(df_raw)
    if df_feat.empty:
        _logger.error("Feature generation produced empty frame.")
        return

    initial_balance = cfg.get("initial_balance", 10000.0)
    equity = initial_balance
    tracker = PositionTracker()
    positions: List[Dict] = []
    trades: List[Dict] = []
    equity_curve = []
    ensemble_cfg = config.get_ensemble_params()
    risk_cfg = config.get_risk_params()
    scalper_cfg = config.get_scalper_params()
    tp_pips = scalper_cfg.get("TP_PIPS_SCALPER_A", 3.0)
    sl_pips = scalper_cfg.get("SL_PIPS_SCALPER_A", 3.0)

    start_idx = 60  # ensure indicators warm
    for idx in range(start_idx, len(df_feat) - 1):
        bar = df_feat.iloc[idx]
        equity = _update_positions(positions, bar, tracker, equity, symbol, trades)

        df_slice = df_feat.iloc[: idx + 1]
        regime = regime_detector.detect_regime(df_slice)
        market_state = {
            "symbol": symbol,
            "df": df_slice,
            "regime": regime,
            "account_equity": equity,
            "spread_points": cfg.get("slippage_pips", 0.2),
            "tick_value": None,
            "daily_pl_pct": tracker.get_daily_pl_pct(initial_balance, equity),
            "total_open_risk_pct": tracker.get_total_open_risk_pct(equity),
            "consecutive_losses": tracker.get_consecutive_losses(),
        }

        signals = [
            brain_a_hybrid_scalper.generate_signal(market_state),
            brain_b_pure_ml.generate_signal(market_state),
            brain_c_risk_regime.generate_signal(market_state),
            brain_d_micro_scalper.generate_signal(market_state),
            brain_e_multistrat.generate_signal(market_state),
        ]

        final = aggregate_signals(signals, ensemble_cfg)
        can_open, reason = risk_manager.can_open_new_trade(
            equity,
            market_state["daily_pl_pct"],
            market_state["total_open_risk_pct"],
            market_state["consecutive_losses"],
            risk_cfg,
        )

        if final["direction"] != "flat" and can_open:
            lot = risk_manager.compute_lot(symbol, equity, sl_pips, risk_cfg.get("RISK_PER_TRADE"))
            entry_price = bar["close"]
            pip = risk_manager.pip_size(symbol)
            if final["direction"] == "buy":
                sl_price = entry_price - sl_pips * pip
                tp_price = entry_price + tp_pips * pip
            else:
                sl_price = entry_price + sl_pips * pip
                tp_price = entry_price - tp_pips * pip
            position = {
                "symbol": symbol,
                "direction": final["direction"],
                "entry": entry_price,
                "sl": sl_price,
                "tp": tp_price,
                "lot": lot,
                "regime": regime,
                "supporting_brains": final.get("supporting_brains", []),
                "confidence": final.get("confidence", 0.0),
            }
            positions.append(position)
            tracker.register_new_position(symbol, risk_cfg.get("RISK_PER_TRADE", 0.01))
        elif not can_open:
            _logger.debug("Skipping trade due to risk guard: %s", reason)

        equity_curve.append({"time": bar["time"], "equity": equity})

    equity_series = pd.Series([e["equity"] for e in equity_curve])
    mdd = metrics.max_drawdown(equity_series)
    trades_df = pd.DataFrame(trades)
    pf = metrics.profit_factor(trades_df) if not trades_df.empty else 0.0
    wr = metrics.win_rate(trades_df) if not trades_df.empty else 0.0

    _logger.info("Backtest completed. Trades=%d, MDD=%.2f%%, ProfitFactor=%.2f, WinRate=%.2f%%", len(trades), mdd * 100, pf, wr * 100)

    Path("logs").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(equity_curve).to_csv("logs/backtest_equity_EURUSD.csv", index=False)
    trades_df.to_csv("logs/backtest_trades_EURUSD.csv", index=False)


if __name__ == "__main__":
    run_backtest()
