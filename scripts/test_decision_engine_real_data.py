# scripts/test_decision_engine_real_data.py
import numpy as np
import pandas as pd
import joblib

from decision_engine.engine import DecisionEngine
from decision_engine.config import ModelPaths, DecisionThresholds
from features.common_features import add_common_features, FEATURE_COLUMNS


def _last_row_features(df: pd.DataFrame) -> np.ndarray:
    feat = add_common_features(df)[FEATURE_COLUMNS].dropna()
    if len(feat) == 0:
        raise RuntimeError("No valid feature rows after add_common_features().")
    return feat.iloc[-1].to_numpy(dtype=float)


def main():
    symbol = "EURUSD"

    # --- load M15 & H1 data (processed parquet) ---
    m15_path = fr"data\processed\{symbol}\m15\data.parquet"
    h1_path  = fr"data\processed\{symbol}\h1\data.parquet"

    df_m15 = pd.read_parquet(m15_path).sort_index()
    df_h1  = pd.read_parquet(h1_path).sort_index()

    x_m15 = _last_row_features(df_m15)
    x_h1  = _last_row_features(df_h1)

    print("FEATURE_COLUMNS:", FEATURE_COLUMNS)
    print("x_m15:", x_m15)
    print("x_h1 :", x_h1)

    # --- engine paths (pooled indicator_behavior models) ---
    paths = ModelPaths(
        indicator_m15=r"models/indicator_behavior/pooled/m15/model.joblib",
        indicator_h1=r"models/indicator_behavior/pooled/h1/model.joblib",
    )

    # --- thresholds: ONLY use fields that exist in DecisionThresholds() signature ---
    thr = DecisionThresholds(
        m15_diff_long=0.02,
        m15_diff_short=0.02,
        min_class_margin=0.03,
        m15_flat_block=0.36,
        m15_flat_must_not_be_top=True,
        h1_atr_percentile_floor=0.60,
        cooldown_bars=0,
    )

    engine = DecisionEngine(paths, thr)

    # Optional: provide atr percentile if your script computes it elsewhere.
    # For now we omit it, so only the engine's built-in H1 flat gate applies.
    decision = engine.decide(x_m15, x_h1, symbol=symbol, ts=df_m15.index[-1])

    print()
    print(f"ACTION: {decision.action} | allowed: {decision.allowed}")
    print("REASON:", decision.reason)
    print("M15:", decision.probs_m15)
    print("H1 :", decision.probs_h1)


if __name__ == "__main__":
    main()
