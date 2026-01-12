import os
import sys

# --- FIX: ensure project root is importable ---
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
from decision_engine.engine import DecisionEngine
from decision_engine.config import ModelPaths, DecisionThresholds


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

    # dummy features (replace later with real features)
    x_m15 = np.zeros(9, dtype=float)
    x_h1 = np.zeros(9, dtype=float)

    d = engine.decide(x_m15, x_h1, symbol="EURUSD", ts="SMOKE_TEST")

    print("ACTION:", d.action, "| allowed:", d.allowed)
    print("REASON:", d.reason)
    print("PROBS :", d.probs)


if __name__ == "__main__":
    main()
