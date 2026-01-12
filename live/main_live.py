from __future__ import annotations

import math
import time
from typing import Dict, List

import config
import pandas as pd
from brains import brain_a_hybrid_scalper, brain_b_pure_ml, brain_c_risk_regime, brain_d_micro_scalper, brain_e_multistrat
from core.logging_utils import get_logger
from data_pipeline import feature_engineer, regime_detector
from data_pipeline.data_fetcher import fetch_live_ohlc
from data_pipeline.mt5_connection import ensure_initialized, initialize_mt5, shutdown_mt5, mt5
from ensemble_brain import ensemble_decision
from ensemble.orchestrator import aggregate_signals
from execution import trade_executor
from logging_layer import equity_logger, trade_logger
from meta_decision_engine import decide_trade
from risk import risk_manager
from risk.position_tracker import PositionTracker
from strategy_engines import (
    compute_microstructure_features,
    microstructure_engine,
    regime_engine,
    trend_engine,
)

_logger = get_logger(__name__)


def _init_mt5() -> bool:
    creds = config.get_mt5_credentials()
    if not ensure_initialized(creds.get("login"), creds.get("password"), creds.get("server")):
        return initialize_mt5(creds.get("login"), creds.get("password"), creds.get("server"))
    return True


def _build_signals(market_state: Dict) -> List[Dict]:
    return [
        brain_a_hybrid_scalper.generate_signal(market_state),
        brain_b_pure_ml.generate_signal(market_state),
        brain_c_risk_regime.generate_signal(market_state),
        brain_d_micro_scalper.generate_signal(market_state),
        brain_e_multistrat.generate_signal(market_state),
    ]


def _log_equity(account_info) -> None:
    if account_info:
        equity_logger.log_equity(time.time(), account_info.equity, account_info.balance, account_info.margin_free)


def _fetch_market_state(symbol: str, timeframe: int, bars: int, equity: float, equity_start: float, tracker: PositionTracker) -> Dict:
    df_live = fetch_live_ohlc(symbol, timeframe, bars) or pd.DataFrame()
    df_feat = feature_engineer.add_features(df_live) if not df_live.empty else pd.DataFrame()
    h1_df = fetch_live_ohlc(symbol, 60, max(120, bars // 4)) or pd.DataFrame()  # 60-minute bars
    d1_df = fetch_live_ohlc(symbol, 1440, 120) or pd.DataFrame()  # daily bars
    regime = regime_detector.detect_regime(df_feat) if not df_feat.empty else {}
    spread = 0.0
    tick_value = None
    symbol_info = None
    if mt5:
        tick = mt5.symbol_info_tick(symbol)
        symbol_info = mt5.symbol_info(symbol)
        pip_val = risk_manager.pip_size_from_mt5(symbol_info) if symbol_info else risk_manager.pip_size(symbol)
        if tick and pip_val:
            spread = abs(tick.ask - tick.bid) / pip_val
        else:
            spread = float("nan")
        if not (spread > 0 and math.isfinite(spread)):
            spread = float("inf")
        if symbol_info:
            tick_value = symbol_info.trade_tick_value
    market_state = {
        "symbol": symbol,
        "df": df_feat,
        "m1_df": df_live,
        "h1_df": h1_df,
        "d1_df": d1_df,
        "regime": regime,
        "account_equity": equity,
        "spread_points": spread,
        "tick_value": tick_value,
        "symbol_info": symbol_info,
        "daily_pl_pct": tracker.get_daily_pl_pct(equity_start, equity),
        "total_open_risk_pct": tracker.get_total_open_risk_pct(equity),
        "consecutive_losses": tracker.get_consecutive_losses(),
    }
    return market_state


def live_loop(poll_interval: int = 15, bars: int = 400) -> None:
    symbols = config.get_symbol_list()
    timeframe = config.get_timeframe_config().get("primary_live", 1)
    ensemble_cfg = config.get_ensemble_params()
    risk_cfg = config.get_risk_params()
    scalper_cfg = config.get_scalper_params()
    tracker = PositionTracker()

    if not _init_mt5():
        _logger.error("Could not initialize MT5. Exiting.")
        return

    equity_start = None
    try:
        while True:
            account_info = mt5.account_info() if mt5 else None
            equity = account_info.equity if account_info else 0.0
            if equity_start is None and account_info:
                equity_start = account_info.equity

            for symbol in symbols:
                market_state = _fetch_market_state(symbol, timeframe, bars, equity, equity_start or equity, tracker)
                df_feat = market_state.get("df", pd.DataFrame())
                if df_feat.empty:
                    continue
                # Legacy brains (kept for compatibility/logging)
                signals = _build_signals(market_state)
                final = aggregate_signals(signals, ensemble_cfg)

                # New ensemble + rule-based engines
                feature_row = df_feat.iloc[-1]
                try:
                    ml_signal = ensemble_decision(feature_row)
                except Exception as exc:
                    _logger.error("ensemble_decision failed: %s", exc)
                    ml_signal = {"direction": "flat", "confidence": 0.0, "votes": {}}

                micro_feats = compute_microstructure_features(
                    market_state.get("m1_df", df_feat), market_state.get("symbol_info"), symbol
                )
                micro_sig = microstructure_engine(micro_feats, symbol=symbol)
                trend_sig = trend_engine(
                    market_state.get("m1_df", df_feat),
                    market_state.get("h1_df", pd.DataFrame()),
                    market_state.get("d1_df", pd.DataFrame()),
                )
                regime_sig = regime_engine(
                    market_state.get("m1_df", df_feat),
                    market_state.get("h1_df", pd.DataFrame()),
                )

                decision = decide_trade(
                    symbol=symbol,
                    tf="M1",
                    ml_signal=ml_signal,
                    micro_sig=micro_sig,
                    trend_sig=trend_sig,
                    regime_sig=regime_sig,
                )

                daily_pl_pct = tracker.get_daily_pl_pct(equity_start or equity, equity)
                total_risk = tracker.get_total_open_risk_pct(equity)
                can_open, reason = risk_manager.can_open_new_trade(
                    equity, daily_pl_pct, total_risk, tracker.get_consecutive_losses(), risk_cfg
                )
                if decision.get("should_trade") and decision.get("direction") in {"buy", "sell"} and can_open:
                    direction = decision["direction"]
                    trade_type = decision.get("trade_type", "scalp")
                    if trade_type == "intraday":
                        tp_pips = scalper_cfg.get("TP_PIPS_INTRADAY", scalper_cfg.get("TP_PIPS_SCALPER_A", 5.0))
                        sl_pips = scalper_cfg.get("SL_PIPS_INTRADAY", scalper_cfg.get("SL_PIPS_SCALPER_A", 5.0))
                    else:
                        tp_pips = scalper_cfg.get("TP_PIPS_SCALPER_A", 3.0)
                        sl_pips = scalper_cfg.get("SL_PIPS_SCALPER_A", 3.0)
                    lot = risk_manager.compute_lot(symbol, equity, sl_pips, risk_cfg.get("RISK_PER_TRADE"))
                    result = trade_executor.send_market_order(symbol, direction, lot, tp_pips, sl_pips, magic=0, deviation=10)
                    if result and hasattr(result, "order"):
                        entry_price = result.price if hasattr(result, "price") else None
                        trade_logger.log_trade(
                            {
                                "timestamp": time.time(),
                                "symbol": symbol,
                                "direction": direction,
                                "lot": lot,
                                "entry_price": entry_price,
                                "sl": None,
                                "tp": None,
                                "exit_price": "",
                                "pnl": "",
                                "regime": market_state.get("regime"),
                                "brain_votes": final.get("supporting_brains", []),
                                "final_confidence": decision.get("final_score", 0.0),
                                "meta_reasons": decision.get("reasons", {}),
                            }
                        )
                        tracker.register_new_position(symbol, risk_cfg.get("RISK_PER_TRADE", 0.01))
                elif not can_open:
                    _logger.info("Risk veto: %s", reason)
                else:
                    _logger.info("No trade for %s: decision=%s", symbol, decision)
            _log_equity(account_info)
            time.sleep(poll_interval)
    except KeyboardInterrupt:
        _logger.info("Stopping live loop.")
    finally:
        shutdown_mt5()


if __name__ == "__main__":
    live_loop()
