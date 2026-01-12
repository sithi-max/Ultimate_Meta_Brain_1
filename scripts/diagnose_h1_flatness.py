import os, sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
import joblib

from features.common_features import add_common_features, FEATURE_COLUMNS

# Match your H1 model config
H1_THRESHOLD = 0.0024
H1_HORIZON = 10

def main():
    symbol = "EURUSD"
    N_M15 = 2000  # same window you scanned
    m15_path = rf"data\processed\{symbol}\m15\data.parquet"
    h1_path  = rf"data\processed\{symbol}\h1\data.parquet"

    # Load price
    m15 = pd.read_parquet(m15_path).sort_index()
    h1  = pd.read_parquet(h1_path).sort_index()

    # Find the time window used by the scan (last N_M15 M15 bars)
    m15_tail = m15.iloc[-N_M15:]
    t0 = m15_tail.index[0]
    t1 = m15_tail.index[-1]

    # Slice H1 to the same calendar window (+ a bit forward for horizon)
    h1_win = h1.loc[t0:t1].copy()

    print("Window:")
    print("  M15:", t0, "->", t1, "bars=", len(m15_tail))
    print("  H1 :", h1_win.index.min(), "->", h1_win.index.max(), "bars=", len(h1_win))

    # Compute empirical future move stats on H1 for the window
    close = h1_win["close"]
    fut = close.shift(-H1_HORIZON)
    ret_fwd = (fut / close) - 1.0

    flat_mask = ret_fwd.abs() < H1_THRESHOLD
    valid = ret_fwd.notna()

    flat_rate = float(flat_mask[valid].mean()) if valid.any() else float("nan")
    big_move_rate = 1.0 - flat_rate if valid.any() else float("nan")

    print("\nEmpirical H1 next-%d-bar move stats (threshold=%.4f):" % (H1_HORIZON, H1_THRESHOLD))
    print("  valid rows:", int(valid.sum()))
    print("  FLAT rate :", flat_rate)
    print("  NON-FLAT  :", big_move_rate)
    if valid.any():
        q = ret_fwd[valid].abs().quantile([0.5, 0.75, 0.9, 0.95, 0.99])
        print("  |ret| quantiles:")
        print(q.to_string())

    # Now run H1 model probs over the same H1 window features
    model_h1 = joblib.load(r"models/indicator_brain/indicator_brain_h1_h10_th0.0024_BEST.joblib")

    feat_h1 = add_common_features(h1_win.copy())
    feat_h1 = feat_h1[FEATURE_COLUMNS].dropna()

    if len(feat_h1) == 0:
        raise RuntimeError("No valid H1 feature rows after dropna()")

    proba = model_h1.predict_proba(feat_h1.to_numpy(dtype=float))
    # columns already match [0,1,2]
    p_flat = proba[:, 1]
    p_up   = proba[:, 2]
    p_down = proba[:, 0]

    print("\nH1 model probability stats on this window:")
    print("  p_flat min/mean/max:", float(p_flat.min()), float(p_flat.mean()), float(p_flat.max()))
    print("  p_up   min/mean/max:", float(p_up.min()), float(p_up.mean()), float(p_up.max()))
    print("  p_down min/mean/max:", float(p_down.min()), float(p_down.mean()), float(p_down.max()))

    # Show the 10 least-flat moments (best chance to trade)
    idx = np.argsort(p_flat)[:10]
    print("\nLowest p_flat samples (top 10 opportunities):")
    for i in idx:
        ts = feat_h1.index[i]
        print(ts, "p_down=%.3f p_flat=%.3f p_up=%.3f" % (p_down[i], p_flat[i], p_up[i]))

if __name__ == "__main__":
    main()
