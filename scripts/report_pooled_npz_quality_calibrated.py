import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, accuracy_score

NPZ_DIR = Path("data/calibration_npz/pooled")
CAL_DIR = Path("models/indicator_behavior/pooled_calibration")
OUT_CSV = Path("reports/pooled_npz_quality_report_CAL.csv")


def parse_name(name: str):
    m = re.match(r"^(?P<tf>[^_]+)_(?P<split>val|test)_h(?P<h>\d+)_th(?P<th>[\d.]+)\.npz$", name)
    if not m:
        return None
    d = m.groupdict()
    d["h"] = int(d["h"])
    d["th"] = float(d["th"])
    return d


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=1, keepdims=True)
    ez = np.exp(z)
    return ez / np.sum(ez, axis=1, keepdims=True)


def apply_temperature(P: np.ndarray, T: float) -> np.ndarray:
    eps = 1e-12
    logits = np.log(np.clip(P, eps, 1.0))
    logits = logits / max(T, 1e-6)
    return softmax(logits)


def load_npz(path: Path):
    z = np.load(path, allow_pickle=False)
    y = z["y"].astype(int)
    P = z["P"].astype(np.float64)
    rs = P.sum(axis=1, keepdims=True)
    bad = ~np.isfinite(P).all(axis=1) | ~np.isfinite(rs[:, 0]) | (rs[:, 0] <= 0)
    if bad.any():
        P[bad] = 1.0 / P.shape[1]
        rs = P.sum(axis=1, keepdims=True)
    P = P / rs
    return y, P


def metrics(P: np.ndarray, y: np.ndarray):
    pred = P.argmax(axis=1)
    acc = float(accuracy_score(y, pred))
    ll = float(log_loss(y, P, labels=[0, 1, 2]))
    return acc, ll


def main():
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    files = sorted(NPZ_DIR.glob("*.npz"))
    meta = [parse_name(f.name) for f in files]

    pairs = {}
    for f, m in zip(files, meta):
        if m is None:
            continue
        key = (m["tf"], m["h"], m["th"])
        pairs.setdefault(key, {})[m["split"]] = f

    rows = []
    print("\n==== POOLED NPZ QUALITY REPORT (CALIBRATED) ====\n")
    for (tf, h, th), d in sorted(pairs.items(), key=lambda x: x[0][0]):
        if "val" not in d or "test" not in d:
            continue

        yv, Pv = load_npz(d["val"])
        yt, Pt = load_npz(d["test"])

        cal_path = CAL_DIR / f"{tf}_h{h}_th{th}_temp.npy"
        if cal_path.exists():
            T = float(np.load(cal_path)[0])
            Pv = apply_temperature(Pv, T)
            Pt = apply_temperature(Pt, T)
        else:
            T = None

        acc_v, ll_v = metrics(Pv, yv)
        acc_t, ll_t = metrics(Pt, yt)

        rows.append(dict(tf=tf, horizon=h, threshold=th, temp=T,
                         val_n=len(yv), test_n=len(yt),
                         val_acc=acc_v, val_logloss=ll_v,
                         test_acc=acc_t, test_logloss=ll_t))

        print(f"[{tf}] h={h} th={th} temp={T}")
        print(f"  VAL : acc={acc_v:.3f} logloss={ll_v:.3f}")
        print(f"  TEST: acc={acc_t:.3f} logloss={ll_t:.3f}\n")

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f"[SAVED] {OUT_CSV}\n")


if __name__ == "__main__":
    main()
