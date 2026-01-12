from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from joblib import dump, load

from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, log_loss
from sklearn.base import clone


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--tf", required=True, help="m1/m5/m15/h1...")
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--threshold", type=float, default=0.0008)
    p.add_argument("--model_dir", type=str, default="models/indicator_brain")
    p.add_argument("--val_npz", type=str, required=True)
    p.add_argument("--test_npz", type=str, required=True)
    p.add_argument("--method", type=str, default="sigmoid", choices=["sigmoid", "isotonic"])
    return p.parse_args()


def load_npz(path: str):
    z = np.load(path)
    return z["X"].astype("float32"), z["y"].astype("int8")


def main():
    args = parse_args()
    tf = args.tf.lower()
    model_dir = Path(args.model_dir)

    # Prefer BEST model
    best = model_dir / f"indicator_brain_{tf}_h{args.horizon}_th{args.threshold}_BEST.joblib"
    last = model_dir / f"indicator_brain_{tf}_h{args.horizon}_th{args.threshold}.joblib"
    base_path = best if best.exists() else last

    if not base_path.exists():
        raise SystemExit(f"Base model not found:\n{best}\n{last}")

    print(f"[load] base model -> {base_path}")
    base = load(base_path)

    Xv, yv = load_npz(args.val_npz)
    Xt, yt = load_npz(args.test_npz)

    print(f"[data] VAL {Xv.shape} | TEST {Xt.shape}")

    # IMPORTANT:
    # sklearn no longer supports cv='prefit'
    # We refit a CLONE of the base estimator inside the calibrator using VAL only
    base_clone = clone(base)

    cal = CalibratedClassifierCV(
        estimator=base_clone,
        method=args.method,
        cv=5,              # standard, supported
        n_jobs=-1,
    )

    print("[fit] calibrator on VAL...")
    cal.fit(Xv, yv)

    pv = cal.predict_proba(Xv)
    pt = cal.predict_proba(Xt)

    val_ll = log_loss(yv, pv, labels=[0, 1, 2])
    test_ll = log_loss(yt, pt, labels=[0, 1, 2])

    print(f"[logloss] VAL={val_ll:.6f} | TEST={test_ll:.6f}")

    print("\n[VAL] report")
    print(classification_report(yv, cal.predict(Xv), labels=[0,1,2], zero_division=0))

    print("[TEST] report")
    print(classification_report(yt, cal.predict(Xt), labels=[0,1,2], zero_division=0))

    out = model_dir / f"indicator_brain_{tf}_h{args.horizon}_th{args.threshold}_CAL_{args.method}.joblib"
    dump(cal, out)
    print(f"\n[save] calibrated model -> {out}")


if __name__ == "__main__":
    main()
