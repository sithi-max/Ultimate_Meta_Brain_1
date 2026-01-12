import argparse
from pathlib import Path
import numpy as np

NPZ_DIR = Path("data/calibration_npz/pooled")
OUT_DIR = Path("models/indicator_behavior/pooled_calibration")  # saves per-tf temperature


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=1, keepdims=True)
    ez = np.exp(z)
    s = ez / np.sum(ez, axis=1, keepdims=True)
    return s


def nll_from_probs(P: np.ndarray, y: np.ndarray) -> float:
    eps = 1e-12
    p = np.clip(P[np.arange(len(y)), y], eps, 1.0)
    return float(-np.mean(np.log(p)))


def apply_temperature(P: np.ndarray, T: float) -> np.ndarray:
    # Convert probs to logits-ish, temperature scale, back to probs
    eps = 1e-12
    logits = np.log(np.clip(P, eps, 1.0))
    logits = logits / max(T, 1e-6)
    return softmax(logits)


def fit_temperature(P_val: np.ndarray, y_val: np.ndarray) -> float:
    # Robust grid search on log(T)
    # Typical good range: 0.5 to 10
    Ts = np.exp(np.linspace(np.log(0.5), np.log(10.0), 80))
    best_T, best_nll = 1.0, 1e18

    for T in Ts:
        Pc = apply_temperature(P_val, float(T))
        nll = nll_from_probs(Pc, y_val)
        if nll < best_nll:
            best_nll = nll
            best_T = float(T)

    return best_T


def load_npz(path: Path):
    z = np.load(path, allow_pickle=False)
    y = z["y"].astype(int)
    P = z["P"].astype(np.float64)

    # sanitize
    rs = P.sum(axis=1, keepdims=True)
    bad = ~np.isfinite(P).all(axis=1) | ~np.isfinite(rs[:, 0]) | (rs[:, 0] <= 0)
    if bad.any():
        P[bad] = 1.0 / P.shape[1]
        rs = P.sum(axis=1, keepdims=True)

    P = P / rs
    return y, P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", required=True, help="m1,m5,m15,m30,h1,h4,d1,w1,mn1")
    ap.add_argument("--horizon", required=True, type=int)
    ap.add_argument("--threshold", required=True, type=float)
    ap.add_argument("--min_samples", type=int, default=200, help="allow small TFs like mn1/w1")
    args = ap.parse_args()

    tf = args.tf.lower()
    h = args.horizon
    th = args.threshold

    val_path = NPZ_DIR / f"{tf}_val_h{h}_th{th}.npz"
    test_path = NPZ_DIR / f"{tf}_test_h{h}_th{th}.npz"

    if not val_path.exists() or not test_path.exists():
        raise FileNotFoundError(f"Missing NPZs: {val_path} / {test_path}")

    yv, Pv = load_npz(val_path)
    yt, Pt = load_npz(test_path)

    if len(yv) < args.min_samples:
        raise RuntimeError(f"Too few VAL samples for calibration: {len(yv)} (<{args.min_samples})")

    base_val_nll = nll_from_probs(Pv, yv)
    base_test_nll = nll_from_probs(Pt, yt)

    T = fit_temperature(Pv, yv)

    cal_val_nll = nll_from_probs(apply_temperature(Pv, T), yv)
    cal_test_nll = nll_from_probs(apply_temperature(Pt, T), yt)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{tf}_h{h}_th{th}_temp.npy"
    np.save(out, np.array([T], dtype=np.float64))

    print(f"[TF={tf}] saved temperature -> {out}")
    print(f"  base NLL: val={base_val_nll:.4f} test={base_test_nll:.4f}")
    print(f"  temp={T:.4f}")
    print(f"  cal  NLL: val={cal_val_nll:.4f} test={cal_test_nll:.4f}")


if __name__ == "__main__":
    main()
