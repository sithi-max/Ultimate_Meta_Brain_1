import argparse, joblib, numpy as np, pandas as pd
from pathlib import Path
from features.common_features import add_common_features, FEATURE_COLUMNS

def make_labels(df_feat: pd.DataFrame, horizon: int, threshold: float) -> np.ndarray:
    c = df_feat["close"].astype("float64")
    f = c.shift(-horizon)
    ret = (f / c) - 1.0
    y = np.full(len(df_feat), -1, dtype=np.int64)
    y[ret >= threshold] = 2
    y[ret <= -threshold] = 0
    y[(np.abs(ret) < threshold)] = 1
    return y

def safe_predict_proba(model, X: np.ndarray) -> np.ndarray:
    P = model.predict_proba(X)
    # If anything goes NaN/Inf, repair by row-normalization (and fallback to uniform if needed)
    P = np.asarray(P, dtype=np.float64)
    bad = ~np.isfinite(P).all(axis=1)
    if bad.any():
        P[bad] = np.nan
    row_sum = np.nansum(P, axis=1, keepdims=True)
    zero = (row_sum <= 0) | (~np.isfinite(row_sum))
    # normalize safe rows
    ok = ~zero[:, 0]
    P[ok] = P[ok] / row_sum[ok]
    # fallback rows -> uniform
    if zero.any():
        P[zero[:, 0]] = 1.0 / P.shape[1]
    return P.astype(np.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="EURUSD")
    ap.add_argument("--tf", required=True)
    ap.add_argument("--horizon", type=int, required=True)
    ap.add_argument("--threshold", type=float, required=True)
    ap.add_argument("--bars", type=int, default=500000)
    ap.add_argument("--val_frac", type=float, default=0.5)
    ap.add_argument("--min_samples", type=int, default=200)   # FIX: allow w1/mn1
    args = ap.parse_args()

    tf = args.tf.lower()

    model_path = Path("models/indicator_behavior/pooled") / tf / "model.joblib"
    obj = joblib.load(model_path)
    model = obj["model"]

    df_path = Path("data/processed") / args.symbol / tf / "data.parquet"
    df = pd.read_parquet(df_path).sort_index()
    df = df.tail(args.bars).copy()

    feat = add_common_features(df)
    Xdf = feat[FEATURE_COLUMNS].astype("float32")
    y = make_labels(feat, args.horizon, args.threshold)

    # FIX: filter finite (not just notna)
    Xnp = Xdf.to_numpy()
    valid = np.isfinite(Xnp).all(axis=1) & (y >= 0)

    X = Xnp[valid].astype("float32")
    y = y[valid].astype(np.int64)

    n = len(y)
    if n < args.min_samples:
        raise RuntimeError(f"Too few valid samples: {n} (<{args.min_samples}). Try --bars bigger or lower horizon.")

    split = int(n * args.val_frac)
    X_val, y_val = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]

    P_val  = safe_predict_proba(model, X_val)
    P_test = safe_predict_proba(model, X_test)

    out_dir = Path("data/calibration_npz/pooled")
    out_dir.mkdir(parents=True, exist_ok=True)

    val_path  = out_dir / f"{tf}_val_h{args.horizon}_th{args.threshold}.npz"
    test_path = out_dir / f"{tf}_test_h{args.horizon}_th{args.threshold}.npz"

    np.savez(val_path,  X=X_val,  y=y_val,  P=P_val)
    np.savez(test_path, X=X_test, y=y_test, P=P_test)

    print("saved:")
    print(val_path)
    print(test_path)
    print(f"stats: tf={tf} valid={n} val={len(y_val)} test={len(y_test)}")

if __name__ == "__main__":
    main()
