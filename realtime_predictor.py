from __future__ import annotations

"""
Realtime predictor for EURUSD ticks.
- Streams live ticks from MetaTrader 5
- Builds the same feature set used during training
- Loads the saved model and produces predictions with confidence
"""

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import MetaTrader5 as mt5

from tick_loader import resample_ohlc, resample_ohlcv

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "ml_models" / "eurusd_tick_model.pkl"
SYMBOL = "EURUSD"
BUFFER_SECONDS = 3600  # keep last hour of ticks in memory
POLL_INTERVAL = 1.0    # seconds between polls
LABEL_HORIZON_SECONDS = 10  # used only to mirror training feature history length


def init_mt5() -> None:
    if not mt5.initialize():
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")


def shutdown_mt5() -> None:
    mt5.shutdown()


def fetch_ticks(symbol: str, start: datetime, count: int = 200000) -> pd.DataFrame:
    ticks = mt5.copy_ticks_from(symbol, start, count, mt5.COPY_TICKS_ALL)
    if ticks is None or len(ticks) == 0:
        return pd.DataFrame(columns=["timestamp", "bid", "ask", "volume", "mid", "spread"])
    df = pd.DataFrame(ticks)
    df["timestamp"] = pd.to_datetime(df["time_msc"], unit="ms", utc=True)
    df = df[["timestamp", "bid", "ask", "volume"]]
    df["mid"] = ((df["bid"] + df["ask"]) * 0.5).astype("float32")
    df["spread"] = (df["ask"] - df["bid"]).astype("float32")
    return df


def engineer_microstructure(ticks: pd.DataFrame) -> pd.DataFrame:
    if ticks.empty:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="timestamp"))

    df = ticks.copy()
    df["mid_change"] = df["mid"].diff()
    direction = np.sign(df["mid_change"]).fillna(0.0).astype("float32")
    df["buy_volume"] = df["volume"].where(direction > 0, 0.0)
    df["sell_volume"] = df["volume"].where(direction < 0, 0.0)

    micro = df.resample("1s").agg(
        {
            "spread": ["mean", "median", "max"],
            "volume": "sum",
            "buy_volume": "sum",
            "sell_volume": "sum",
        }
    )
    micro.columns = [
        "spread_mean",
        "spread_median",
        "spread_max",
        "tick_volume",
        "buy_volume",
        "sell_volume",
    ]
    denom = micro["buy_volume"] + micro["sell_volume"] + 1e-6
    micro["quote_imbalance"] = (micro["buy_volume"] - micro["sell_volume"]) / denom
    return micro.astype("float32")


def merge_asof_features(base: pd.DataFrame, frame: pd.DataFrame, prefix: str) -> pd.DataFrame:
    if frame.empty:
        for col in (f"{prefix}_return", f"{prefix}_volume"):
            base[col] = np.nan
        return base

    tmp = frame.copy()
    tmp[f"{prefix}_return"] = tmp["close"].pct_change()
    tmp[f"{prefix}_volume"] = tmp["volume"]
    tmp = tmp[[f"{prefix}_return", f"{prefix}_volume"]].reset_index()

    merged = pd.merge_asof(
        base.reset_index(),
        tmp,
        on="timestamp",
        direction="backward",
    )
    merged.set_index("timestamp", inplace=True)
    return merged


def build_features(ticks: pd.DataFrame) -> pd.DataFrame:
    if ticks.empty:
        return pd.DataFrame()

    ticks = ticks.set_index("timestamp").sort_index()

    ohlc_1s = resample_ohlc(ticks, "1s")
    ohlcv_1m = resample_ohlcv(ticks, "1min")
    ohlcv_5m = resample_ohlcv(ticks, "5min")

    base = ohlc_1s.copy()
    micro = engineer_microstructure(ticks)
    base = base.join(micro, how="left")

    base["ret_1s"] = base["close"].pct_change(1)
    base["ret_5s"] = base["close"].pct_change(5)
    base["ret_15s"] = base["close"].pct_change(15)

    base["vol_10s"] = base["ret_1s"].rolling(window=10, min_periods=5).std()
    base["vol_30s"] = base["ret_1s"].rolling(window=30, min_periods=10).std()

    base["velocity"] = base["close"].diff()
    base["acceleration"] = base["velocity"].diff()

    for span in (10, 20, 50):
        base[f"ema_{span}"] = base["close"].ewm(span=span, adjust=False).mean()

    ema_fast = base["close"].ewm(span=12, adjust=False).mean()
    ema_slow = base["close"].ewm(span=26, adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    base["macd"] = macd
    base["macd_signal"] = macd_signal
    base["macd_hist"] = macd - macd_signal

    delta = base["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / (avg_loss + 1e-6)
    base["rsi_14"] = 100 - (100 / (1 + rs))

    base = merge_asof_features(base, ohlcv_1m, prefix="m1")
    base = merge_asof_features(base, ohlcv_5m, prefix="m5")

    base = base.replace([np.inf, -np.inf], np.nan)
    base.ffill(inplace=True)
    base.dropna(inplace=True)
    base = base.astype("float32", errors="ignore")
    return base


def align_features(latest_row: pd.Series, feature_names: List[str]) -> pd.DataFrame:
    row = latest_row.copy()
    for col in feature_names:
        if col not in row.index:
            row[col] = 0.0
    row = row[feature_names]
    return pd.DataFrame([row.values], columns=feature_names)


def load_model(model_path: Path = MODEL_PATH) -> Tuple[object, List[str]]:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at {model_path}. Train and save the model first."
        )
    artifact = joblib.load(model_path)
    if isinstance(artifact, dict):
        model = artifact.get("model", artifact)
        feature_names = artifact.get("features")
    else:
        model = artifact
        feature_names = None
    if feature_names is None:
        raise ValueError("Model artifact missing feature list.")
    return model, feature_names


def main() -> None:
    init_mt5()
    model, feature_names = load_model()

    buffer_start = datetime.now(timezone.utc) - timedelta(seconds=BUFFER_SECONDS)
    ticks_buffer = fetch_ticks(SYMBOL, buffer_start)
    if ticks_buffer.empty:
        print("No initial ticks received; waiting for data...")
    last_time_msc = int(ticks_buffer["timestamp"].iloc[-1].timestamp() * 1000) if not ticks_buffer.empty else 0

    try:
        while True:
            since = datetime.now(timezone.utc) - timedelta(seconds=5)
            new_ticks = fetch_ticks(SYMBOL, since)
            if not new_ticks.empty:
                new_ticks = new_ticks[new_ticks["timestamp"].astype(np.int64) > last_time_msc * 1_000_000]
                if not new_ticks.empty:
                    ticks_buffer = pd.concat([ticks_buffer, new_ticks], axis=0)
                    last_time_msc = int(new_ticks["timestamp"].iloc[-1].timestamp() * 1000)

            cutoff = datetime.now(timezone.utc) - timedelta(seconds=BUFFER_SECONDS)
            ticks_buffer = ticks_buffer[ticks_buffer["timestamp"] >= cutoff]

            features = build_features(ticks_buffer)
            if not features.empty:
                latest = features.iloc[-1]
                X = align_features(latest, feature_names)

                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(X)[0, 1]
                else:
                    proba = float(model.predict(X)[0])
                pred = int(proba >= 0.5)

                current_spread = float(ticks_buffer["spread"].iloc[-1]) if not ticks_buffer.empty else float("nan")
                imbalance = float(features["quote_imbalance"].iloc[-1]) if "quote_imbalance" in features.columns else float("nan")

                print(
                    f"{datetime.utcnow().isoformat()} | pred={pred} prob={proba:.4f} "
                    f"spread={current_spread:.5f} imbalance={imbalance:.4f}"
                )
            else:
                print(f"{datetime.utcnow().isoformat()} | waiting for sufficient data...")

            time.sleep(POLL_INTERVAL)
    except KeyboardInterrupt:
        print("Stopping realtime predictor.")
    finally:
        shutdown_mt5()


if __name__ == "__main__":
    main()
