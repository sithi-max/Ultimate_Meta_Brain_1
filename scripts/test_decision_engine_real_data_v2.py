# scripts/test_decision_engine_real_data_v2.py
import os
import pandas as pd

from decision_engine.engine_v2 import DecisionEngineV2
from features.common_features import add_common_features, FEATURE_COLUMNS


# How many bars to load per TF (enough warmup for RSI/ATR/EMA etc.)
TF_TAIL = {
    "m1":  6000,
    "m5":  3000,
    "m15": 2000,
    "m30": 1500,
    "h1":  1200,
    "h4":  1200,
    "d1":  1200,
    "w1":  2000,
    "mn1": 5000,
}


def load_tf_tail(symbol: str, tf: str) -> pd.DataFrame:
    p = rf"data\processed\{symbol}\{tf}\data.parquet"
    if not os.path.exists(p):
        raise FileNotFoundError(p)

    # Read parquet, then tail() to avoid huge feature computation
    df = pd.read_parquet(p).sort_index()

    n = TF_TAIL.get(tf, 3000)
    if len(df) > n:
        df = df.iloc[-n:].copy()

    return df


def last_x_from_df(df: pd.DataFrame):
    feat = add_common_features(df)
    X = feat[FEATURE_COLUMNS].dropna()
    if len(X) == 0:
        raise RuntimeError("No valid feature rows after dropna(). (Warmup too small or NaNs everywhere)")
    return X.iloc[-1].to_numpy(float), X.index[-1]


def try_last_x(symbol: str, tf: str):
    try:
        df = load_tf_tail(symbol, tf)
        return last_x_from_df(df)
    except FileNotFoundError:
        return None, None
    except Exception as e:
        raise RuntimeError(f"[{symbol}/{tf}] feature build failed: {e}") from e


def main(symbol="EURUSD"):
    # Required TFs
    x_m15, ts = try_last_x(symbol, "m15")
    x_h1, _   = try_last_x(symbol, "h1")

    if x_m15 is None or x_h1 is None:
        raise RuntimeError("Missing required TF parquet(s). Need at least m15 and h1.")

    # Optional TFs (safe)
    x_m5, _ = try_last_x(symbol, "m5")
    x_m1, _ = try_last_x(symbol, "m1")
    x_h4, _ = try_last_x(symbol, "h4")
    x_d1, _ = try_last_x(symbol, "d1")

    x_by_tf = {"m15": x_m15, "h1": x_h1}
    if x_m5 is not None: x_by_tf["m5"] = x_m5
    if x_m1 is not None: x_by_tf["m1"] = x_m1
    if x_h4 is not None: x_by_tf["h4"] = x_h4
    if x_d1 is not None: x_by_tf["d1"] = x_d1

    model_paths = {
        "m1":  r"models/indicator_behavior/pooled/m1/model.joblib",
        "m5":  r"models/indicator_behavior/pooled/m5/model.joblib",
        "m15": r"models/indicator_behavior/pooled/m15/model.joblib",
        "h1":  r"models/indicator_behavior/pooled/h1/model.joblib",
        "h4":  r"models/indicator_behavior/pooled/h4/model.joblib",
        "d1":  r"models/indicator_behavior/pooled/d1/model.joblib",
    }

    engine = DecisionEngineV2(
        model_paths=model_paths,
        micro_flat_veto=0.93,
        micro_opp_veto=0.70,
        min_gap=0.30,
        min_m15_margin=0.02,
        h1_flat_block=0.95,
    )

    d = engine.decide(x_by_tf=x_by_tf, symbol=symbol, ts=ts)

    print("TS:", ts)
    print("ACTION:", d.action, "| allowed:", d.allowed)
    print("REASON:", d.reason)
    print("SCORES:", d.scores)
    print("PROBS:")
    for tf, p in d.probs.items():
        print(" ", tf, p)


if __name__ == "__main__":
    main()
