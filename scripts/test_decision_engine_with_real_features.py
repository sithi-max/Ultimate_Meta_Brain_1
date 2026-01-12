import os, sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
from decision_engine.engine import DecisionEngine
from decision_engine.config import ModelPaths, DecisionThresholds
from decision_engine.feature_adapter import row_from_df

# TODO 1: put your 9 feature column names IN ORDER (exact order used in training)
FEATURE_COLS = [
    # "feat1", "feat2", ...
]

# TODO 2: point to your prepared feature data files (parquet/csv) for M15 and H1
M15_FEATURE_FILE = r""  # e.g. r"data/features/EURUSD_m15.parquet"
H1_FEATURE_FILE  = r""  # e.g. r"data/features/EURUSD_h1.parquet"

def read_features(path: str) -> pd.DataFrame:
    if path.lower().endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path)

def main():
    paths = ModelPaths(
        indicator_m15="models/indicator_brain/indicator_brain_m15_h10_th0.0006_CAL_sigmoid.joblib",
        indicator_h1="models/indicator_brain/indicator_brain_h1_h10_th0.0024_BEST.joblib",
    )
    thr = DecisionThresholds(
        h1_flat_block=0.60,
        m15_up_long=0.55,
        m15_down_short=0.55,
        min_class_margin=0.05,
        cooldown_bars=0,
    )
    engine = DecisionEngine(paths, thr)

    df_m15 = read_features(M15_FEATURE_FILE)
    df_h1  = read_features(H1_FEATURE_FILE)

    x_m15 = row_from_df(df_m15, FEATURE_COLS)
    x_h1  = row_from_df(df_h1, FEATURE_COLS)

    d = engine.decide(x_m15, x_h1, symbol="TEST_SYMBOL", ts=str(df_m15.index[-1]) if len(df_m15.index) else None)

    print("ACTION:", d.action, "| allowed:", d.allowed)
    print("REASON:", d.reason)
    print("M15:", d.probs["m15"])
    print("H1 :", d.probs["h1"])

if __name__ == "__main__":
    main()
