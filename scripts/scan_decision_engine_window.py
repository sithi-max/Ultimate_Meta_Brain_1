import os, sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
import numpy as np
from collections import Counter

from decision_engine.engine import DecisionEngine
from decision_engine.config import ModelPaths, DecisionThresholds
from features.common_features import FEATURE_COLUMNS, add_common_features


def load_price(path: str) -> pd.DataFrame:
    return pd.read_parquet(path).sort_index()


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    df = add_common_features(df)
    return df[FEATURE_COLUMNS].dropna()


def main():
    symbol = "EURUSD"
    N = 2000

    m15_path = rf"data\processed\{symbol}\m15\data.parquet"
    h1_path  = rf"data\processed\{symbol}\h1\data.parquet"

    paths = ModelPaths(
        indicator_m15="models/indicator_brain/indicator_brain_m15_h10_th0.0006_CAL_sigmoid.joblib",
        indicator_h1 ="models/indicator_brain/indicator_brain_h1_h10_th0.0024_BEST.joblib",
    )

    # ✅ NEW THRESHOLDS (relative rules)
    thr = DecisionThresholds(
    m15_diff_long=0.008,      # easier longs
    m15_diff_short=0.015,     # keep shorts stricter
    min_class_margin=0.02,
    m15_flat_block=0.36,
    m15_flat_must_not_be_top=True,
    h1_atr_percentile_floor=0.60,
    cooldown_bars=0,
)


    engine = DecisionEngine(paths, thr)

    m15 = load_price(m15_path)
    h1  = load_price(h1_path)

    f_m15 = compute_features(m15).iloc[-N:]
    f_h1  = compute_features(h1).sort_index()

    # rolling ATR floor on H1
    atr = f_h1["atr_14"].copy()
    atr_floor = atr.rolling(200, min_periods=50).quantile(thr.h1_atr_percentile_floor)

    actions = Counter()
    total = 0

    for ts, row_m15 in f_m15.iterrows():
        h1_slice = f_h1.loc[:ts]
        if len(h1_slice) == 0:
            continue

        row_h1 = h1_slice.iloc[-1]
        ts_h1 = h1_slice.index[-1]

        floor = atr_floor.loc[ts_h1] if ts_h1 in atr_floor.index else np.nan
        if not np.isfinite(floor):
            continue

        # VOL GATE
        if float(row_h1["atr_14"]) < float(floor):
            actions["BLOCK_VOL"] += 1
            total += 1
            continue

        d = engine.decide(
            row_m15.to_numpy(dtype=float),
            row_h1.to_numpy(dtype=float),
            symbol=symbol,
            ts=str(ts),
        )
        actions[d.action] += 1
        total += 1

    print("==== ACTION COUNTS (VOL-GATED) ====")
    for k, v in actions.most_common():
        print(f"{k:10s}: {v:6d}  ({v/total:.1%})")
    print("TOTAL:", total)


if __name__ == "__main__":
    main()
