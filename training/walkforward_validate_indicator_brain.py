from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, List

import numpy as np
import pandas as pd
from joblib import dump

from features.common_features import add_common_features, FEATURE_COLUMNS
from labeling.targets import derive_target

try:
    import pyarrow.parquet as pq  # type: ignore
    HAS_PYARROW = True
except Exception:
    HAS_PYARROW = False

from sklearn.linear_model import SGDClassifier
from sklearn.metrics import confusion_matrix
from sklearn.utils.class_weight import compute_class_weight


DEFAULT_SYMBOLS = ["GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "NZDUSD", "USDCAD", "EURUSD"]
DEFAULT_DATA_ROOT = Path("data/processed")
DEFAULT_MODEL_DIR = Path("models/indicator_brain")

# How much history we need to compute indicators safely across chunks
FEATURE_LOOKBACK_BUFFER = 300
# Target needs future bars for shift(-horizon)
TARGET_FUTURE_BUFFER_MULT = 2


@dataclass
class SplitCounts:
    train: int
    val: int
    test: int


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--tf", required=True, help="m1/m5/m15/h1/d1/w1/mn1")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch_rows", type=int, default=50_000)
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--threshold", type=float, default=0.0008)
    p.add_argument("--data_root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--model_dir", type=str, default=str(DEFAULT_MODEL_DIR))
    p.add_argument("--symbols", type=str, default=",".join(DEFAULT_SYMBOLS))
    p.add_argument("--exclude", type=str, default="", help="comma symbols to exclude")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train_frac", type=float, default=0.50)
    p.add_argument("--val_frac", type=float, default=0.25)
    p.add_argument("--test_frac", type=float, default=0.25)

    # Calibration dataset export
    p.add_argument("--save_npz", action="store_true", help="Save pooled VAL/TEST datasets to npz for calibration")
    p.add_argument("--npz_dir", type=str, default="data/calibration_npz")

    return p.parse_args()


def symbol_path(data_root: Path, sym: str, tf: str) -> Path:
    return data_root / sym.upper() / tf.lower() / "data.parquet"


def ensure_time_index(df: pd.DataFrame) -> pd.DataFrame:
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
        df = df.dropna(subset=["time"]).set_index("time")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Data must have a DatetimeIndex or a 'time' column")
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df.sort_index()


def get_num_rows_parquet(path: Path) -> int:
    if HAS_PYARROW:
        pf = pq.ParquetFile(path)
        return int(pf.metadata.num_rows)
    df = pd.read_parquet(path, columns=["close"])
    return int(len(df))


def compute_split_counts(n: int, train_frac: float, val_frac: float, test_frac: float) -> SplitCounts:
    s = train_frac + val_frac + test_frac
    train_frac, val_frac, test_frac = train_frac / s, val_frac / s, test_frac / s
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    n_test = n - n_train - n_val
    return SplitCounts(n_train, n_val, n_test)


def iter_parquet_batches(path: Path, batch_rows: int):
    """
    Robust parquet reader:
    iterate row-groups explicitly, then slice each into batch_rows.
    Covers the whole file deterministically.
    """
    if not HAS_PYARROW:
        yield pd.read_parquet(path)
        return

    pf = pq.ParquetFile(path)
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg).to_pandas()
        if len(df) == 0:
            continue
        for start in range(0, len(df), batch_rows):
            yield df.iloc[start:start + batch_rows].copy()


def build_model(seed: int, class_weight: Optional[Dict[int, float]]) -> SGDClassifier:
    return SGDClassifier(
        loss="log_loss",
        alpha=1e-5,
        penalty="l2",
        learning_rate="optimal",
        random_state=seed,
        class_weight=class_weight,
        average=True,
    )


def estimate_class_weight_from_sample(y_sample: np.ndarray) -> Dict[int, float]:
    classes = np.array([0, 1, 2], dtype=int)
    w = compute_class_weight(class_weight="balanced", classes=classes, y=y_sample)
    return {int(c): float(wi) for c, wi in zip(classes, w)}


def update_confusion(cm: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    cm += confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    return cm


def confusion_stats(cm: np.ndarray):
    total = int(cm.sum())
    if total == 0:
        return None

    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0).astype(float) - tp
    fn = cm.sum(axis=1).astype(float) - tp

    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) != 0)
    rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) != 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) != 0)

    acc = float(tp.sum() / total)
    macro_f1 = float(f1.mean())
    per_class = {
        0: {"p": float(prec[0]), "r": float(rec[0]), "f1": float(f1[0]), "supp": int(cm.sum(axis=1)[0])},
        1: {"p": float(prec[1]), "r": float(rec[1]), "f1": float(f1[1]), "supp": int(cm.sum(axis=1)[1])},
        2: {"p": float(prec[2]), "r": float(rec[2]), "f1": float(f1[2]), "supp": int(cm.sum(axis=1)[2])},
    }
    return acc, macro_f1, per_class


def _raw_cols_for_buffer(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep buffer RAW only (prevents feature stacking bugs).
    """
    base = []
    for c in ["open", "high", "low", "close", "volume", "tick_volume", "spread", "symbol"]:
        if c in df.columns:
            base.append(c)
    return df[base].copy()


def safe_dropna(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    need = list(FEATURE_COLUMNS) + ["target"]
    df = df.dropna(subset=need)
    df = df[df["target"].isin([0, 1, 2])]
    if len(df) > horizon:
        return df.iloc[:-horizon]
    return df.iloc[0:0]


def stream_symbol_labeled_features(
    path: Path,
    sym: str,
    tf: str,
    horizon: int,
    threshold: float,
    batch_rows: int,
):
    """
    Streaming generator:
      - keep RAW buffer (OHLCV + optional spread) only
      - compute features/targets fresh on (buf_raw + chunk_raw)
      - emit all but last future_keep rows
      - keep tail (lookback + future_keep) RAW for next step
    """
    buf_raw = pd.DataFrame()

    future_keep = max(horizon * TARGET_FUTURE_BUFFER_MULT, horizon + 5)
    keep = FEATURE_LOOKBACK_BUFFER + future_keep

    for chunk in iter_parquet_batches(path, batch_rows):
        if chunk is None or len(chunk) == 0:
            continue

        chunk = ensure_time_index(chunk)
        chunk["symbol"] = sym.upper()
        chunk_raw = _raw_cols_for_buffer(chunk)

        combined_raw = pd.concat([buf_raw, chunk_raw], axis=0, ignore_index=False).sort_index()

        combined = add_common_features(combined_raw.copy())
        combined["target"] = derive_target(
            combined,
            horizon=horizon,
            threshold=threshold,
            symbol=sym.upper(),
            tf=tf.lower(),
        )

        if len(combined) <= keep + 10:
            buf_raw = combined_raw.tail(keep).copy()
            continue

        emit = combined.iloc[:-future_keep].copy()
        emit = emit.iloc[FEATURE_LOOKBACK_BUFFER:].copy()
        emit = safe_dropna(emit, horizon=horizon)

        buf_raw = combined_raw.tail(keep).copy()

        if len(emit) > 0:
            yield emit

    # flush
    if len(buf_raw) > 0:
        combined = add_common_features(buf_raw.copy())
        combined["target"] = derive_target(
            combined, horizon=horizon, threshold=threshold, symbol=sym.upper(), tf=tf.lower()
        )
        combined = combined.iloc[:-future_keep].copy() if len(combined) > future_keep else combined.iloc[0:0]
        combined = safe_dropna(combined, horizon=horizon)
        if len(combined) > 0:
            yield combined


def _th_tag(th: float) -> str:
    # safe filename tag (0.0006 -> 0p0006)
    return str(th).replace(".", "p")


def _pool_append(
    X_list: List[np.ndarray],
    y_list: List[np.ndarray],
    X_chunk: np.ndarray,
    y_chunk: np.ndarray,
    cap: int,
) -> int:
    cur = sum(a.shape[0] for a in X_list) if X_list else 0
    if cur >= cap:
        return 0
    rem = cap - cur
    take = min(rem, X_chunk.shape[0])
    if take <= 0:
        return 0
    X_list.append(X_chunk[:take])
    y_list.append(y_chunk[:take])
    return int(take)


def main():
    args = parse_args()
    np.random.seed(args.seed)

    data_root = Path(args.data_root)
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    if args.exclude.strip():
        ex = {s.strip().upper() for s in args.exclude.split(",") if s.strip()}
        syms = [s for s in syms if s not in ex]

    tf = args.tf.lower()

    ok_syms = []
    for s in syms:
        p = symbol_path(data_root, s, tf)
        if p.exists():
            ok_syms.append(s)
        else:
            print(f"[skip] missing {s} {tf}: {p}")
    syms = ok_syms

    if not syms:
        raise SystemExit(f"No symbols found with TF={tf} under {data_root}")

    print(f"[info] TF={tf} symbols={syms}")

    # ---- sample class weights ----
    y_sample_list: List[np.ndarray] = []
    sample_cap = 300_000
    print("[sample] estimating class weights from streamed targets...")

    for sym in syms:
        p = symbol_path(data_root, sym, tf)
        stream = stream_symbol_labeled_features(p, sym, tf, args.horizon, args.threshold, args.batch_rows)
        for ch in stream:
            y_sample_list.append(ch["target"].astype("int8").to_numpy())
            if sum(len(a) for a in y_sample_list) >= sample_cap:
                break
        if sum(len(a) for a in y_sample_list) >= sample_cap:
            break

    y_sample = np.concatenate(y_sample_list) if y_sample_list else np.array([0, 1, 2], dtype=np.int8)
    class_weight = estimate_class_weight_from_sample(y_sample)
    print(f"[sample] class_weight={class_weight}")

    clf = build_model(seed=args.seed, class_weight=class_weight)
    classes = np.array([0, 1, 2], dtype=np.int8)

    # Save-best tracking
    best_macro_f1 = -1.0
    best_path: Optional[Path] = None

    # Calibration dataset export (pooled) - B mode: 1,000,000 each
    VAL_CAP = 1_000_000
    TEST_CAP = 1_000_000
    X_val_pool: List[np.ndarray] = []
    y_val_pool: List[np.ndarray] = []
    X_test_pool: List[np.ndarray] = []
    y_test_pool: List[np.ndarray] = []

    for epoch in range(args.epochs):
        print(f"\n========== EPOCH {epoch + 1}/{args.epochs} TF={tf} ==========")

        cm_val = np.zeros((3, 3), dtype=np.int64)
        cm_test = np.zeros((3, 3), dtype=np.int64)

        total_train = 0
        total_val = 0
        total_test = 0

        for sym in syms:
            p = symbol_path(data_root, sym, tf)
            raw_rows = get_num_rows_parquet(p)

            future_keep = max(args.horizon * TARGET_FUTURE_BUFFER_MULT, args.horizon + 5)

            # conservative usable estimate (avoids premature split issues)
            usable_est = max(0, raw_rows - (FEATURE_LOOKBACK_BUFFER + future_keep + 5000))

            counts = compute_split_counts(usable_est, args.train_frac, args.val_frac, args.test_frac)

            print(f"[symbol] {sym} raw_rows={raw_rows} usable_est={usable_est}")

            seen = 0
            fit_any = False

            stream = stream_symbol_labeled_features(p, sym, tf, args.horizon, args.threshold, args.batch_rows)

            for chunk in stream:
                if len(chunk) == 0:
                    continue

                start = 0
                while start < len(chunk):
                    # TRAIN
                    if seen < counts.train:
                        take = min(len(chunk) - start, counts.train - seen)
                        part = chunk.iloc[start:start + take]
                        X = part[FEATURE_COLUMNS].astype("float32").to_numpy()
                        y = part["target"].astype("int8").to_numpy()
                        clf.partial_fit(X, y, classes=classes)
                        fit_any = True
                        total_train += take
                        start += take
                        seen += take
                        continue

                    # VAL
                    if seen < counts.train + counts.val:
                        take = min(len(chunk) - start, counts.train + counts.val - seen)
                        part = chunk.iloc[start:start + take]
                        Xv = part[FEATURE_COLUMNS].astype("float32").to_numpy()
                        yv = part["target"].astype("int8").to_numpy()

                        # Save pooled calibration datasets on epoch 1 only
                        if args.save_npz and epoch == 0:
                            _pool_append(X_val_pool, y_val_pool, Xv, yv, cap=VAL_CAP)

                        pred = clf.predict(Xv)
                        cm_val = update_confusion(cm_val, yv, pred)
                        total_val += take
                        start += take
                        seen += take
                        continue

                    # TEST
                    part = chunk.iloc[start:]
                    Xt = part[FEATURE_COLUMNS].astype("float32").to_numpy()
                    yt = part["target"].astype("int8").to_numpy()

                    if args.save_npz and epoch == 0:
                        _pool_append(X_test_pool, y_test_pool, Xt, yt, cap=TEST_CAP)

                    pred = clf.predict(Xt)
                    cm_test = update_confusion(cm_test, yt, pred)
                    total_test += len(part)
                    seen += len(part)
                    break

            if not fit_any:
                print(f"[WARN] {sym} produced 0 train samples; check data/columns.")
            else:
                need_total = counts.train + counts.val + counts.test
                if seen < need_total:
                    print(f"[WARN] {sym} stream ended early: seen={seen} needed={need_total}")

        print(f"\n[split] pooled counts train={total_train} val={total_val} test={total_test}")

        print("\n[VAL] pooled confusion:")
        print(cm_val)
        vs = confusion_stats(cm_val)
        if vs is None:
            print("[VAL] No samples evaluated.")
        else:
            acc, macro_f1, pc = vs
            print(f"[VAL] acc={acc:.4f} macro_f1={macro_f1:.4f}")
            print(f"[VAL] DOWN p={pc[0]['p']:.4f} r={pc[0]['r']:.4f} f1={pc[0]['f1']:.4f} supp={pc[0]['supp']}")
            print(f"[VAL] FLAT p={pc[1]['p']:.4f} r={pc[1]['r']:.4f} f1={pc[1]['f1']:.4f} supp={pc[1]['supp']}")
            print(f"[VAL] UP   p={pc[2]['p']:.4f} r={pc[2]['r']:.4f} f1={pc[2]['f1']:.4f} supp={pc[2]['supp']}")

        print("\n[TEST] pooled confusion:")
        print(cm_test)
        ts = confusion_stats(cm_test)
        if ts is None:
            print("[TEST] No samples evaluated.")
        else:
            acc, macro_f1, pc = ts
            print(f"[TEST] acc={acc:.4f} macro_f1={macro_f1:.4f}")
            print(f"[TEST] DOWN p={pc[0]['p']:.4f} r={pc[0]['r']:.4f} f1={pc[0]['f1']:.4f} supp={pc[0]['supp']}")
            print(f"[TEST] FLAT p={pc[1]['p']:.4f} r={pc[1]['r']:.4f} f1={pc[1]['f1']:.4f} supp={pc[1]['supp']}")
            print(f"[TEST] UP   p={pc[2]['p']:.4f} r={pc[2]['r']:.4f} f1={pc[2]['f1']:.4f} supp={pc[2]['supp']}")

            # auto-save best epoch by TEST macro-F1
            if macro_f1 > best_macro_f1:
                best_macro_f1 = macro_f1
                best_path = model_dir / f"indicator_brain_{tf}_h{args.horizon}_th{args.threshold}_BEST.joblib"
                dump(clf, best_path)
                print(f"[save-best] macro_f1={best_macro_f1:.4f} -> {best_path}")

        # Save pooled calibration datasets after epoch 1 only
        if args.save_npz and epoch == 0:
            npz_dir = Path(args.npz_dir)
            npz_dir.mkdir(parents=True, exist_ok=True)

            tag = _th_tag(args.threshold)
            val_path = npz_dir / f"{tf}_val_h{args.horizon}_th{tag}.npz"
            test_path = npz_dir / f"{tf}_test_h{args.horizon}_th{tag}.npz"

            if X_val_pool and y_val_pool:
                Xv_all = np.concatenate(X_val_pool, axis=0).astype("float32")
                yv_all = np.concatenate(y_val_pool, axis=0).astype("int8")
                np.savez_compressed(val_path, X=Xv_all, y=yv_all)
                print(f"[npz] saved VAL -> {val_path}  shape={Xv_all.shape}")

            if X_test_pool and y_test_pool:
                Xt_all = np.concatenate(X_test_pool, axis=0).astype("float32")
                yt_all = np.concatenate(y_test_pool, axis=0).astype("int8")
                np.savez_compressed(test_path, X=Xt_all, y=yt_all)
                print(f"[npz] saved TEST -> {test_path}  shape={Xt_all.shape}")

    out = model_dir / f"indicator_brain_{tf}_h{args.horizon}_th{args.threshold}.joblib"
    dump(clf, out)
    print(f"\n[save] wrote -> {out}")
    if best_path is not None:
        print(f"[best] macro_f1={best_macro_f1:.4f} -> {best_path}")


if __name__ == "__main__":
    main()
