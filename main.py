import time
from datetime import datetime
from typing import Any, Dict, Optional

import MetaTrader5 as mt5
import numpy as np
import pandas as pd

import config
from ensemble_brain import has_horizon_models, multi_horizon_signal
from features_mtf import resample_ohlc
from meta_decision_engine import meta_decide
from exit_manager import evaluate_open_positions
from execution.trade_executor import apply_exit_actions, send_market_order, send_partial_close
from execution.trailing_stops import update_trailing_stops
from logging_layer.trade_logger import log_decision, log_execution
from risk.vol_position_sizing import compute_lot_size
from risk.risk_manager import (
    atr_based_sl_tp,
    horizon_risk_caps,
    pip_size,
    pip_size_from_mt5,
    spread_glitch_threshold,
    spread_limit_bounds,
)
from risk.safety import check_safety as guardrails_check, register_trade_event, reset_daily_stats
from strategy_engines import compute_micro_brain, compute_trend_brain, compute_atr

# ------------------------------------------------------
# CONFIG
# ------------------------------------------------------

EXEC_CFG = config.get_execution_config()
RISK_CFG = config.get_risk_params()
SAFETY_CFG = config.get_safety_params()

SYMBOLS = config.get_symbol_list() or ["EURUSD"]
DRY_RUN = EXEC_CFG.get("DRY_RUN", True)
POLL_INTERVAL_SECONDS = EXEC_CFG.get("POLL_INTERVAL_SECONDS", 10)
MAX_SLIPPAGE_POINTS = EXEC_CFG.get("MAX_SLIPPAGE_POINTS", 20)
SPREAD_LIMITS = EXEC_CFG.get("SYMBOL_SPREAD_LIMITS", {})
MAGIC_NUMBERS = EXEC_CFG.get("MAGIC_NUMBERS", {"scalp": 7001, "intraday": 7002, "swing": 7003})
HORIZON_CONF_THRESHOLD = EXEC_CFG.get("HORIZON_CONF_THRESHOLD", 0.50)
HORIZON_M1_BARS = EXEC_CFG.get("HORIZON_M1_BARS", 90_000)

SAFETY_STATS: Dict[str, Any] = {}


# ------------------------------------------------------
# MT5 INIT / DATA HELPERS
# ------------------------------------------------------

def init_mt5() -> None:
    """Initialize connection to MetaTrader 5."""
    print("[main] Initializing MT5...")
    if not mt5.initialize():
        raise RuntimeError(f"[main] MT5 initialize() failed, error code={mt5.last_error()}")
    print("[main] MT5 initialized successfully.")


def get_bars(symbol: str, timeframe: int, count: int = 500) -> pd.DataFrame | None:
    """Fetch 'count' bars from MT5 for given symbol/timeframe and return as DataFrame."""
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
    if rates is None:
        print(f"[main] ERROR: copy_rates_from_pos failed for {symbol}, tf={timeframe}, err={mt5.last_error()}")
        return None

    df = pd.DataFrame(rates)
    if df.empty:
        print(f"[main] WARNING: no rates for {symbol}, tf={timeframe}")
        return None

    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df


def get_recent_m1(symbol: str, now_utc: datetime, count: int) -> pd.DataFrame | None:
    """
    Fetch recent M1 bars using MT5 and normalize columns.
    This can be a large request (e.g., 90k bars for ~3 months of data).
    """
    rates = mt5.copy_rates_from(symbol, mt5.TIMEFRAME_M1, now_utc, count)
    if rates is None:
        print(f"[main] ERROR: copy_rates_from failed for {symbol}, tf=M1, err={mt5.last_error()}")
        return None
    df = pd.DataFrame(rates)
    if df.empty:
        print(f"[main] WARNING: empty M1 data for {symbol}")
        return None
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    if "tick_volume" in df.columns and "volume" not in df.columns:
        df = df.rename(columns={"tick_volume": "volume"})
    return df


def _add_realtime_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute a lightweight feature set aligned with the v2 dataset spec.
    """
    if "time" in df.columns:
        df = df.sort_values("time")

    # Normalize common column names to match training dataset
    if "volume" not in df.columns and "tick_volume" in df.columns:
        df["volume"] = df["tick_volume"]
    if "spread_mean" not in df.columns and "spread" in df.columns:
        df["spread_mean"] = df["spread"]

    df["ret_1"] = df["close"].pct_change(1)
    df["ret_5"] = df["close"].pct_change(5)
    df["ret_15"] = df["close"].pct_change(15)
    df["ret_3"] = df["close"].pct_change(3)
    df["vol_10"] = df["ret_1"].rolling(window=10, min_periods=5).std()
    df["vol_60"] = df["ret_1"].rolling(window=60, min_periods=20).std()

    df["rolling_high_10"] = df["high"].rolling(10, min_periods=5).max()
    df["rolling_low_10"] = df["low"].rolling(10, min_periods=5).min()
    df["rolling_range_10"] = df["rolling_high_10"] - df["rolling_low_10"]
    df["atr_14"] = compute_atr(df, 14)

    for span in (10, 20, 50):
        df[f"ema_{span}"] = df["close"].ewm(span=span, adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / (avg_loss + 1e-6)
    df["rsi_14"] = 100 - (100 / (1 + rs))

    if "spread_mean" in df.columns:
        df["spread_ma_10"] = df["spread_mean"].rolling(window=10, min_periods=5).mean()

    ema_fast = df["close"].ewm(span=12, adjust=False).mean()
    ema_slow = df["close"].ewm(span=26, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    df["macd_line"] = macd_line
    df["macd_signal"] = macd_signal
    df["macd_hist"] = macd_line - macd_signal

    df["hour"] = df["time"].dt.hour if "time" in df.columns else 0
    df["dayofweek"] = df["time"].dt.dayofweek if "time" in df.columns else 0
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["is_london"] = df["hour"].between(7, 16).astype(int) if "hour" in df.columns else 0
    df["is_ny"] = df["hour"].between(12, 21).astype(int) if "hour" in df.columns else 0

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()
    return df


def _compute_profile_atr(symbol: str, profile: str, tf_data: Dict[str, pd.DataFrame]) -> float:
    """Select a timeframe-specific ATR based on profile."""
    if profile == "scalp":
        base_df = tf_data.get("M1")
    elif profile == "intraday":
        base_df = tf_data.get("M15") or tf_data.get("M5")
    else:
        base_df = tf_data.get("H1") or tf_data.get("M15")
    if base_df is None:
        return 0.0
    return compute_atr(base_df, 14)


def _resample_from_m1(m1_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Build higher timeframe OHLC frames from M1 data for downstream brains.
    """
    frames: Dict[str, pd.DataFrame] = {"M1": m1_df}
    tf_rules = {"H1": "1h", "H6": "6h", "D1": "1D", "W1": "1W", "MN1": "MS"}
    for tf_label, rule in tf_rules.items():
        try:
            res = resample_ohlc(m1_df, rule)
        except Exception as exc:
            print(f"[main] Skipping TF build {tf_label}: {exc}")
            continue
        if res is None or res.empty:
            print(f"[main] No data after resample for {tf_label}; skipping.")
            continue
        frames[tf_label] = res
    return frames


def _profile_from_votes(per_tf: Dict[str, Dict[str, float | int]], direction: str) -> str:
    """
    Infer a trade profile (intraday vs swing) from horizon TF votes.
    """
    if direction == "flat" or not per_tf:
        return "none"
    votes = {k: per_tf.get(k, {}).get("vote") for k in ("h1", "h6", "d1", "w1")}
    d_vote = votes.get("d1")
    w_vote = votes.get("w1")
    h_votes = [v for v in (votes.get("h1"), votes.get("h6")) if v is not None]

    if d_vote is not None and w_vote is not None and d_vote == w_vote != 0:
        return "swing"
    if h_votes and all(v == h_votes[0] != 0 for v in h_votes):
        return "intraday"
    return "intraday"


def _sl_tp_from_atr(symbol: str, atr_value: float, execution_tf: str) -> tuple[float, float]:
    """
    Convert ATR-based SL/TP (price units) into pips for the execution timeframe.
    """
    sl_price, tp_price = atr_based_sl_tp(atr_value, execution_tf)
    pip = pip_size(symbol)
    if pip <= 0:
        return 0.0, 0.0
    return sl_price / pip, tp_price / pip


def _maybe_partial_exit(symbol: str, profile: str, atr_value: float, stop_loss_pips: float | None = None) -> None:
    """Partial exit helper: close 50% once profit reaches ~1R."""
    if DRY_RUN or mt5 is None or atr_value <= 0:
        return
    magic = MAGIC_NUMBERS.get(profile, 0)
    positions = mt5.positions_get(symbol=symbol)
    if not positions:
        return
    pip = pip_size(symbol)
    if pip <= 0:
        return
    threshold_pips = stop_loss_pips if stop_loss_pips and stop_loss_pips > 0 else (atr_value / pip)
    threshold_pips = max(threshold_pips, atr_value / pip)
    for pos in positions:
        if pos.magic != magic:
            continue
        profit_pips = (pos.price_current - pos.price_open) / pip if pos.type == mt5.POSITION_TYPE_BUY else (pos.price_open - pos.price_current) / pip
        if profit_pips >= threshold_pips:
            close_lot = max(0.01, round(pos.volume * 0.5, 2))
            send_partial_close(pos.ticket, close_lot, deviation=MAX_SLIPPAGE_POINTS)


def _log_skip(symbol: str, reason: str, **details: Any) -> None:
    parts = []
    for key, val in details.items():
        if isinstance(val, (int, float, np.floating)):
            parts.append(f"{key}={val:.3f}")
        else:
            parts.append(f"{key}={val}")
    suffix = f" | {' '.join(parts)}" if parts else ""
    print(f"[skip] {symbol} {reason}{suffix}")


def _resolve_spread_limit_pips(symbol: str, point: float, pip: float) -> float:
    low, high = spread_limit_bounds(symbol)
    cfg_limit = SPREAD_LIMITS.get(symbol)
    cfg_pips = None
    if cfg_limit is not None:
        # Config values are interpreted in pips
        cfg_pips = float(cfg_limit)
    limit = high
    if cfg_pips is not None:
        # Clamp config to a realistic window so mis-configured limits don't over-filter or under-filter.
        limit = min(high, max(low, float(cfg_pips)))
    return float(limit)


# ------------------------------------------------------
# PER-SYMBOL PROCESSING
# ------------------------------------------------------

def process_symbol(
    symbol: str,
    starting_equity: float,
    realized_pnl_today: float,
    open_risk_total: float,
    now_utc: datetime,
    safety_stats: Dict[str, Any],
    dry_run_override: Optional[bool] = None,
    verbose: bool = False,
) -> tuple[bool, Dict[str, Any]]:
    """
    Run one full decision cycle for a single symbol and return (kill_switch, updated_safety_stats).
    """
    print(f"\n[main] --- Processing symbol: {symbol} ---")
    local_dry_run = DRY_RUN if dry_run_override is None else dry_run_override

    if not has_horizon_models(symbol, ("h1", "h6", "d1", "w1", "mn1")):
        _log_skip(symbol, "missing_h1_model")
        return False, safety_stats

    # --------- Load data ---------
    m1_df = get_recent_m1(symbol, now_utc, HORIZON_M1_BARS)
    if m1_df is None or m1_df.empty:
        _log_skip(symbol, "no_m1_data")
        return False, safety_stats
    tf_data = _resample_from_m1(m1_df)
    h1_df = tf_data.get("H1")
    if h1_df is None or h1_df.empty:
        _log_skip(symbol, "missing_h1_frame")
        return False, safety_stats
    d1_df = tf_data.get("D1")  # optional for trend/swing

    equity = getattr(mt5.account_info(), "equity", starting_equity) if mt5 else starting_equity
    symbol_info = mt5.symbol_info(symbol)
    tick = mt5.symbol_info_tick(symbol) if mt5 else None

    pip_live = pip_size_from_mt5(symbol_info) or pip_size(symbol)
    point_live = getattr(symbol_info, "point", 0.0) if symbol_info else 0.0
    spread_pips_live = np.nan
    bid = getattr(tick, "bid", np.nan) if tick is not None else np.nan
    ask = getattr(tick, "ask", np.nan) if tick is not None else np.nan
    if pip_live and np.isfinite(bid) and np.isfinite(ask):
        spread_pips_live = (ask - bid) / pip_live
    if not (np.isfinite(spread_pips_live) and spread_pips_live > 0):
        _log_skip(symbol, "invalid_spread", bid=bid, ask=ask, pip=pip_live)
        return False, safety_stats

    spread_limit_pips = _resolve_spread_limit_pips(symbol, point_live, pip_live)
    glitch_cutoff = max(spread_glitch_threshold(symbol), spread_limit_pips * 4.0)
    if spread_pips_live > glitch_cutoff:
        _log_skip(symbol, "spread_glitch", spread_pips=spread_pips_live, cutoff=glitch_cutoff)
        return False, safety_stats
    if spread_pips_live > spread_limit_pips:
        _log_skip(symbol, "spread_too_wide", spread_pips=spread_pips_live, limit_pips=spread_limit_pips)
        return False, safety_stats

    # --------- ML brain (multi-horizon models) ---------
    ml_signal = {"direction": "flat", "confidence": 0.0, "per_tf": {}}
    try:
        ml_signal = multi_horizon_signal(symbol=symbol, latest_m1_df=m1_df, now=now_utc)
    except Exception as exc:
        print(f"[main] Error computing horizon signal for {symbol}: {exc}")

    # --------- Trend + Micro brains ---------
    trend_brain = compute_trend_brain(symbol, h1_df, d1_df)
    micro_brain = compute_micro_brain(symbol, tf_data.get("M1"), symbol_info, tick)

    # --------- Meta decision ---------
    decision = meta_decide(
        symbol=symbol,
        ml_signal=ml_signal,
        trend_brain=trend_brain,
        micro_brain=micro_brain,
        now_utc=now_utc,
    )
    horizon_profile = _profile_from_votes(ml_signal.get("per_tf", {}), ml_signal.get("direction", "flat"))
    if horizon_profile != "none":
        decision["profile"] = horizon_profile
        decision["tf"] = "H1" if horizon_profile == "intraday" else "D1"
    decision.setdefault("reasons", {})["horizon_profile"] = horizon_profile
    decision["reasons"]["horizon_conf"] = ml_signal.get("confidence", 0.0)
    decision["reasons"]["horizon_conf_target"] = HORIZON_CONF_THRESHOLD
    decision["reasons"]["horizon_conf_weak"] = bool(float(ml_signal.get("confidence", 0.0) or 0.0) < HORIZON_CONF_THRESHOLD)
    log_decision(decision)

    if verbose:
        print(f"[brain] ML: {ml_signal}")
        print(f"[brain] Trend: {trend_brain}")
        print(f"[brain] Micro: {micro_brain}")
        print(f"[decision] Meta: {decision}")

    summary_result = "NO_TRADE"

    if decision.get("should_trade"):
        open_info = {
            "start_equity": starting_equity,
            "day_start_equity": safety_stats.get("day_start_equity", starting_equity),
            "realized_pnl_today": realized_pnl_today,
            "open_risk": open_risk_total,
        }
        safety = guardrails_check(
            symbol=symbol,
            equity_now=equity,
            config_module=config,
            now_utc=now_utc,
            open_positions_info=open_info,
            today_stats=safety_stats,
        )
        safety_stats = safety.get("stats", safety_stats)
        if safety.get("kill_switch"):
            print("[safety] KILL SWITCH ACTIVATED. Halting new trades.")
            return True, safety_stats
        if not safety.get("allow_new_trades", True):
            decision["should_trade"] = False
            decision.setdefault("reasons", {})["safety"] = safety.get("reason")
            summary_result = f"BLOCKED_BY_SAFETY:{safety.get('reason')}"
        else:
            profile = decision.get("profile", "intraday")
            execution_tf = "H1" if profile == "intraday" else "D1"
            atr_source = h1_df if execution_tf == "H1" else d1_df
            atr_val = compute_atr(atr_source, 14)
            stop_loss_pips, take_profit_pips = _sl_tp_from_atr(symbol, atr_val, execution_tf)
            if stop_loss_pips <= 0:
                stop_loss_pips = float(decision.get("sl_pips", 0.0) or 0.0)
            if take_profit_pips <= 0:
                take_profit_pips = float(decision.get("tp_pips", 0.0) or 0.0)
            caps = horizon_risk_caps(symbol, execution_tf.lower(), RISK_CFG)

            if equity and caps.get("max_open_risk_pct"):
                open_risk_pct = open_risk_total / equity if equity else 0.0
                if open_risk_pct >= caps["max_open_risk_pct"]:
                    print(f"[risk] Skipping {symbol}: open risk {open_risk_pct:.3f} >= cap {caps['max_open_risk_pct']:.3f}")
                    return False, safety_stats

            open_positions = []
            if mt5:
                try:
                    open_positions = mt5.positions_get(symbol=symbol) or []
                except Exception:
                    open_positions = []
            if open_positions and len(open_positions) >= caps.get("max_concurrent", 6):
                print(f"[risk] Skipping {symbol}: open positions {len(open_positions)} >= cap {caps.get('max_concurrent')}")
                return False, safety_stats

            lot = compute_lot_size(
                symbol=symbol,
                equity=equity,
                risk_per_trade=min(RISK_CFG.get("RISK_PER_TRADE", 0.01), caps.get("max_risk_per_trade", 0.01)),
                stop_loss_pips=stop_loss_pips,
                max_leverage=RISK_CFG.get("MAX_LEVERAGE", 30.0),
            )

            magic = MAGIC_NUMBERS.get(profile, 0)
            comment = f"UBR:{profile}"

            if local_dry_run:
                print(
                    f"[main] DRY_RUN TRADE: {symbol} {decision.get('direction')} "
                    f"profile={profile} lot={lot:.2f} tp={take_profit_pips:.1f} sl={stop_loss_pips:.1f}"
                )
                safety_stats = register_trade_event(symbol, now_utc, safety_stats)
                summary_result = "DRY_RUN"
            else:
                result = send_market_order(
                    symbol=symbol,
                    direction=decision.get("direction"),
                    lot=lot,
                    tp_pips=take_profit_pips,
                    sl_pips=stop_loss_pips,
                    magic=magic,
                    deviation=MAX_SLIPPAGE_POINTS,
                    comment=comment,
                )
                if result:
                    ctx = {
                        "symbol": symbol,
                        "direction": decision.get("direction"),
                        "lot": lot,
                        "price": getattr(result, "price", None),
                        "sl": getattr(result, "sl", None),
                        "tp": getattr(result, "tp", None),
                        "profile": profile,
                        "magic": magic,
                        "comment": comment,
                    }
                    log_execution(result, ctx)
                    safety_stats = register_trade_event(symbol, now_utc, safety_stats)
                    summary_result = "ORDER_SENT"
                else:
                    summary_result = "ORDER_FAILED"

            # Partial exits + trailing stops
            _maybe_partial_exit(symbol, profile, atr_val, stop_loss_pips)
            update_trailing_stops(symbol, magic, atr=atr_val)

    if summary_result == "NO_TRADE" and decision.get("reasons", {}).get("reject"):
        summary_result = f"NO_TRADE:{decision['reasons'].get('reject')}"

    votes_info = decision.get("reasons", {}).get("votes", {})
    print(
        f"[cycle] {symbol} | profile={decision.get('profile')} | dir={decision.get('direction')} | "
        f"h_conf={ml_signal.get('confidence', 0):.2f} | trend={trend_brain.get('strength', 0):.2f} | "
        f"micro={micro_brain.get('quality', 0):.2f} | votes={votes_info} | "
        f"score={decision.get('final_score', 0):.2f} | result={summary_result}"
    )

    return False, safety_stats


# ------------------------------------------------------
# MAIN LOOP
# ------------------------------------------------------

def run_single_cycle(symbol: str = "EURUSD", dry_run: bool = True, verbose: bool = True) -> None:
    """
    Quick dry-run helper: runs one cycle, prints brains + decisions, and does not place trades.
    """
    now_utc = datetime.utcnow()
    mt5_ready = False
    try:
        init_mt5()
        mt5_ready = True
    except Exception as exc:
        print(f"[single_cycle] MT5 init failed: {exc}")

    if not mt5_ready:
        print("[single_cycle] Cannot run cycle without MT5 connection.")
        return

    equity = getattr(mt5.account_info(), "equity", 10_000.0)
    stats: Dict[str, Any] = reset_daily_stats(now_utc, {}, equity)

    try:
        kill, updated_stats = process_symbol(
            symbol=symbol,
            starting_equity=equity,
            realized_pnl_today=0.0,
            open_risk_total=0.0,
            now_utc=now_utc,
            safety_stats=stats,
            dry_run_override=dry_run,
            verbose=verbose,
        )
        print(f"[single_cycle] kill_switch={kill}, safety_stats={updated_stats}")
    except Exception as exc:
        print(f"[single_cycle] Error running single cycle for {symbol}: {exc}")
    finally:
        if mt5_ready:
            try:
                mt5.shutdown()
            except Exception:
                pass


def main_loop() -> None:
    global SAFETY_STATS
    init_mt5()
    starting_equity = getattr(mt5.account_info(), "equity", 10_000.0) if mt5 else 10_000.0

    try:
        while True:
            now_utc = datetime.utcnow()
            print("\n==========================================")
            print(f"[main] New cycle at {now_utc.isoformat()} (UTC)")
            print("==========================================")

            all_exit_actions = []
            account_equity = getattr(mt5.account_info(), "equity", starting_equity) if mt5 else starting_equity
            realized_pnl_today = 0.0
            if mt5:
                try:
                    midnight = now_utc.replace(hour=0, minute=0, second=0, microsecond=0)
                    # MT5 history_deals_get uses server time; this is a simple approximation
                    history = mt5.history_deals_get(midnight, now_utc)
                    if history:
                        realized_pnl_today = sum(getattr(deal, "profit", 0.0) for deal in history)
                except Exception:
                    realized_pnl_today = 0.0

            open_risk_total = 0.0
            if mt5:
                try:
                    positions = mt5.positions_get()
                    if positions:
                        for pos in positions:
                            pip = pip_size(pos.symbol)
                            if pip <= 0 or pos.sl in (None, 0):
                                continue
                            dist_pips = abs(pos.price_open - pos.sl) / pip
                            pip_value_per_lot = 10.0
                            open_risk_total += dist_pips * pos.volume * pip_value_per_lot
                except Exception:
                    open_risk_total = 0.0

            kill_switch_triggered = False
            for symbol in SYMBOLS:
                try:
                    kill, SAFETY_STATS = process_symbol(
                        symbol=symbol,
                        starting_equity=starting_equity,
                        realized_pnl_today=realized_pnl_today,
                        open_risk_total=open_risk_total,
                        now_utc=now_utc,
                        safety_stats=SAFETY_STATS,
                    )
                    if kill:
                        kill_switch_triggered = True
                        break
                    try:
                        exit_actions = evaluate_open_positions(
                            symbol=symbol,
                            now=now_utc,
                            equity=account_equity,
                            config=config,
                        )
                        if exit_actions:
                            print(f"[exit] Proposed actions for {symbol}: {exit_actions}")
                            all_exit_actions.extend(exit_actions)
                    except Exception as exc:  # pragma: no cover - guardrail
                        print(f"[exit] Error evaluating exits for {symbol}: {exc}")
                except Exception as exc:  # pragma: no cover - guardrail
                    print(f"[main] Error processing {symbol}: {exc}")

            if kill_switch_triggered:
                print("[main] Kill switch triggered. Skipping new trades for remaining symbols.")

            if all_exit_actions:
                if DRY_RUN:
                    print("[exit] DRY_RUN active; exit actions not applied.")
                else:
                    try:
                        apply_exit_actions(all_exit_actions)
                    except Exception as exc:
                        print(f"[exit] Error applying exit actions: {exc}")

            print(f"[main] Sleeping {POLL_INTERVAL_SECONDS} seconds...\n")
            time.sleep(POLL_INTERVAL_SECONDS)

    finally:
        print("[main] Shutting down MT5...")
        mt5.shutdown()
        print("[main] MT5 shutdown complete.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ultimate_Meta_Brain runner")
    parser.add_argument("--single-cycle", action="store_true", help="Run one dry-run cycle for a symbol.")
    parser.add_argument("--symbol", type=str, default="EURUSD", help="Symbol to process in single-cycle mode.")
    parser.add_argument("--live", action="store_true", help="Allow live orders in single-cycle mode (default dry-run).")
    args = parser.parse_args()

    if args.single_cycle:
        run_single_cycle(symbol=args.symbol.upper(), dry_run=not args.live, verbose=True)
    else:
        main_loop()
