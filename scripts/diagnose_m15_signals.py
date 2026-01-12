import os, sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
import numpy as np
from collections import Counter

import joblib
from features.common_features import FEATURE_COLUMNS, add_common_features


def main():
    symbol = "EURUSD"
    N = 2000

    m15_path = rf"data\processed\{symbol}\m15\data.parquet"
    df = pd.read_parquet(m15_path).sort_index()
    feat = add_common_features(df)
    feat = feat[FEATURE_COLUMNS].dropna().iloc[-N:]

    model = joblib.load(r"models/indicator_brain/indicator_brain_m15_h10_th0.0006_CAL_sigmoid.joblib")
    proba = model.predict_proba(feat.to_numpy(dtype=float))  # columns [0,1,2]

    p_down = proba[:,0]
    p_flat = proba[:,1]
    p_up   = proba[:,2]

    print("M15 proba stats:")
    print("  p_up   min/mean/max:", float(p_up.min()), float(p_up.mean()), float(p_up.max()))
    print("  p_down min/mean/max:", float(p_down.min()), float(p_down.mean()), float(p_down.max()))
    print("  p_flat min/mean/max:", float(p_flat.min()), float(p_flat.mean()), float(p_flat.max()))

    # How often do we cross candidate thresholds?
    for t in [0.55, 0.52, 0.50, 0.48, 0.45]:
        up_hits = int((p_up >= t).sum())
        down_hits = int((p_down >= t).sum())
        print(f"\nThreshold {t:.2f}: up_hits={up_hits} down_hits={down_hits}")

    # Margin stats
    sorted_p = np.sort(proba, axis=1)
    margin = sorted_p[:,-1] - sorted_p[:,-2]
    print("\nMargin stats:")
    print("  min/mean/max:", float(margin.min()), float(margin.mean()), float(margin.max()))
    for m in [0.05, 0.03, 0.02, 0.01, 0.0]:
        print(f"  margin >= {m:.2f}: {(margin>=m).mean():.1%}")

    # Top 10 strongest UP and DOWN
    up_idx = np.argsort(-p_up)[:10]
    down_idx = np.argsort(-p_down)[:10]

    print("\nTop 10 UP candidates:")
    for i in up_idx:
        print(feat.index[i], "p_up=%.3f p_flat=%.3f p_down=%.3f" % (p_up[i], p_flat[i], p_down[i]))

    print("\nTop 10 DOWN candidates:")
    for i in down_idx:
        print(feat.index[i], "p_down=%.3f p_flat=%.3f p_up=%.3f" % (p_down[i], p_flat[i], p_up[i]))


if __name__ == "__main__":
    main()
