import re
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import log_loss, accuracy_score, confusion_matrix

NPZ_DIR = Path("data/calibration_npz/pooled")
OUT_CSV = Path("reports/pooled_npz_quality_report.csv")


def parse_name(name: str):
    # examples:
    # m15_val_h10_th0.0006.npz
    # w1_test_h6_th0.0024.npz
    m = re.match(r"^(?P<tf>[^_]+)_(?P<split>val|test)_h(?P<h>\d+)_th(?P<th>[\d.]+)\.npz$", name)
    if not m:
        return None
    d = m.groupdict()
    d["h"] = int(d["h"])
    d["th"] = float(d["th"])
    return d


def ece_score(P: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    # Expected Calibration Error on top-class confidence
    conf = P.max(axis=1)
    pred = P.argmax(axis=1)
    acc = (pred == y).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if not mask.any():
            continue
        bin_conf = conf[mask].mean()
        bin_acc = acc[mask].mean()
        ece += (mask.mean()) * abs(bin_acc - bin_conf)
    return float(ece)


def margin_stats(P: np.ndarray):
    # top1 - top2
    sortedP = np.sort(P, axis=1)
    margin = sortedP[:, -1] - sortedP[:, -2]
    return margin


def pick_diff_thresholds(P: np.ndarray, y: np.ndarray, target_precision: float = 0.55):
    """
    We define:
      diff_up   = p_up - p_down
      diff_down = p_down - p_up

    For LONG candidates: diff_up >= t
      precision_long = P(y==UP | signal) etc, but we measure true UP among signaled.
    Same for SHORT candidates: diff_down >= t.

    We choose a t that achieves >= target_precision if possible,
    otherwise choose best precision/coverage tradeoff.
    """
    p_down = P[:, 0]
    p_flat = P[:, 1]
    p_up = P[:, 2]

    diff_up = p_up - p_down
    diff_down = p_down - p_up

    def sweep(diff, positive_class):
        # candidate thresholds from percentiles to avoid brute forcing too much
        qs = [50, 60, 70, 75, 80, 85, 90, 92, 94, 95, 96, 97, 98, 99]
        cand = sorted(set([float(np.percentile(diff, q)) for q in qs] + [0.0, 0.01, 0.02, 0.03, 0.05, 0.06, 0.08, 0.10]))
        best = None

        for t in cand:
            sig = diff >= t
            k = int(sig.sum())
            if k < 50:  # too few signals -> unstable
                continue
            tp = int(((y == positive_class) & sig).sum())
            prec = tp / k if k else 0.0
            cov = k / len(y)

            row = dict(t=t, signals=k, coverage=cov, precision=prec)
            # prefer thresholds that meet target precision, then maximize signals
            if prec >= target_precision:
                if (best is None) or (row["precision"] > best["precision"]) or (row["precision"] == best["precision"] and row["signals"] > best["signals"]):
                    best = row

        # fallback: pick the best precision with reasonable coverage
        if best is None:
            fallback = None
            for t in cand:
                sig = diff >= t
                k = int(sig.sum())
                if k < 200:
                    continue
                tp = int(((y == positive_class) & sig).sum())
                prec = tp / k if k else 0.0
                cov = k / len(y)
                row = dict(t=t, signals=k, coverage=cov, precision=prec)
                if (fallback is None) or (row["precision"] > fallback["precision"]) or (row["precision"] == fallback["precision"] and row["coverage"] > fallback["coverage"]):
                    fallback = row
            best = fallback

        return best

    best_long = sweep(diff_up, positive_class=2)
    best_short = sweep(diff_down, positive_class=0)
    return best_long, best_short


def recommend_min_margin(P: np.ndarray, y: np.ndarray):
    pred = P.argmax(axis=1)
    m = margin_stats(P)
    correct = (pred == y)
    if correct.any():
        # choose something conservative: 25th percentile of margins among correct preds
        return float(np.percentile(m[correct], 25))
    return float(np.percentile(m, 75))


def load_npz(path: Path):
    z = np.load(path, allow_pickle=False)
    X = z["X"]
    y = z["y"].astype(int)
    P = z["P"].astype(np.float64)
    # ensure row-normalized
    rs = P.sum(axis=1, keepdims=True)
    bad = ~np.isfinite(P).all(axis=1) | (rs[:, 0] <= 0) | ~np.isfinite(rs[:, 0])
    if bad.any():
        P[bad] = 1.0 / P.shape[1]
        rs = P.sum(axis=1, keepdims=True)
    P = P / rs
    return X, y, P


def metrics_block(P: np.ndarray, y: np.ndarray):
    pred = P.argmax(axis=1)
    acc = float(accuracy_score(y, pred))
    ll = float(log_loss(y, P, labels=[0, 1, 2]))
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    ece = ece_score(P, y)
    return acc, ll, ece, cm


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
    print("\n==== POOLED NPZ QUALITY REPORT ====\n")
    for (tf, h, th), d in sorted(pairs.items(), key=lambda x: x[0][0]):
        if "val" not in d or "test" not in d:
            print(f"[skip] {tf} missing val/test")
            continue

        _, yv, Pv = load_npz(d["val"])
        _, yt, Pt = load_npz(d["test"])

        # distributions
        def dist(y):
            n = len(y)
            return (int((y == 0).sum()), int((y == 1).sum()), int((y == 2).sum()), n)

        dv0, dv1, dv2, nv = dist(yv)
        dt0, dt1, dt2, nt = dist(yt)

        acc_v, ll_v, ece_v, cm_v = metrics_block(Pv, yv)
        acc_t, ll_t, ece_t, cm_t = metrics_block(Pt, yt)

        best_long, best_short = pick_diff_thresholds(Pv, yv, target_precision=0.55)
        rec_margin = recommend_min_margin(Pv, yv)

        row = dict(
            tf=tf, horizon=h, threshold=th,

            val_n=nv, val_down=dv0, val_flat=dv1, val_up=dv2,
            test_n=nt, test_down=dt0, test_flat=dt1, test_up=dt2,

            val_acc=acc_v, val_logloss=ll_v, val_ece=ece_v,
            test_acc=acc_t, test_logloss=ll_t, test_ece=ece_t,

            # confusion matrices flattened
            val_cm=cm_v.tolist(),
            test_cm=cm_t.tolist(),

            # recommended gates (from VAL)
            rec_diff_long=(best_long["t"] if best_long else None),
            rec_diff_long_prec=(best_long["precision"] if best_long else None),
            rec_diff_long_signals=(best_long["signals"] if best_long else None),

            rec_diff_short=(best_short["t"] if best_short else None),
            rec_diff_short_prec=(best_short["precision"] if best_short else None),
            rec_diff_short_signals=(best_short["signals"] if best_short else None),

            rec_min_class_margin=rec_margin,
        )
        rows.append(row)

        print(f"[{tf}] h={h} th={th}")
        print(f"  VAL : n={nv} acc={acc_v:.3f} logloss={ll_v:.3f} ece={ece_v:.3f} | dist(d/f/u)=({dv0}/{dv1}/{dv2})")
        print(f"  TEST: n={nt} acc={acc_t:.3f} logloss={ll_t:.3f} ece={ece_t:.3f} | dist(d/f/u)=({dt0}/{dt1}/{dt2})")
        if best_long:
            print(f"  REC LONG : diff>= {best_long['t']:.4f} | prec={best_long['precision']:.3f} | signals={best_long['signals']}")
        else:
            print(f"  REC LONG : (not enough signals)")
        if best_short:
            print(f"  REC SHORT: diff>= {best_short['t']:.4f} | prec={best_short['precision']:.3f} | signals={best_short['signals']}")
        else:
            print(f"  REC SHORT: (not enough signals)")
        print(f"  REC min_class_margin ~ {rec_margin:.4f}")
        print()

    df = pd.DataFrame(rows)

    # make CM columns readable
    df["val_cm00"] = df["val_cm"].apply(lambda x: x[0][0])
    df["val_cm01"] = df["val_cm"].apply(lambda x: x[0][1])
    df["val_cm02"] = df["val_cm"].apply(lambda x: x[0][2])
    df["val_cm10"] = df["val_cm"].apply(lambda x: x[1][0])
    df["val_cm11"] = df["val_cm"].apply(lambda x: x[1][1])
    df["val_cm12"] = df["val_cm"].apply(lambda x: x[1][2])
    df["val_cm20"] = df["val_cm"].apply(lambda x: x[2][0])
    df["val_cm21"] = df["val_cm"].apply(lambda x: x[2][1])
    df["val_cm22"] = df["val_cm"].apply(lambda x: x[2][2])

    df["test_cm00"] = df["test_cm"].apply(lambda x: x[0][0])
    df["test_cm01"] = df["test_cm"].apply(lambda x: x[0][1])
    df["test_cm02"] = df["test_cm"].apply(lambda x: x[0][2])
    df["test_cm10"] = df["test_cm"].apply(lambda x: x[1][0])
    df["test_cm11"] = df["test_cm"].apply(lambda x: x[1][1])
    df["test_cm12"] = df["test_cm"].apply(lambda x: x[1][2])
    df["test_cm20"] = df["test_cm"].apply(lambda x: x[2][0])
    df["test_cm21"] = df["test_cm"].apply(lambda x: x[2][1])
    df["test_cm22"] = df["test_cm"].apply(lambda x: x[2][2])

    # drop list fields after expanding
    df = df.drop(columns=["val_cm", "test_cm"])

    df.to_csv(OUT_CSV, index=False)
    print(f"\n[SAVED] {OUT_CSV}\n")


if __name__ == "__main__":
    main()
