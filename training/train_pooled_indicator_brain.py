# training/train_pooled_indicator_brain.py
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier


# You already have these in your repo
from features.common_features import add_common_features, FEATURE_COLUMNS


CLASSES = np.array([0, 1, 2], dtype=np.int64)  # 0=down, 1=flat, 2=up


@dataclass
class TrainConfig:
    tf: str
    horizon: int
    threshold: float
    symbols: List[str]
    chunksize: int
    epoch_symbols: int
    min_valid_rows: int
    min_total_samples: int
    seed: int
    out_dir: Path
    data_root: Path


def _tf_default_min_valid_rows(tf: str) -> int:
    tf = tf.lower()
    # High TFs have few bars. Requiring 2000 makes training impossible.
    if tf == "mn1":
        return 120
    if tf == "w1":
        return 500
    if tf in ("d1", "h4"):
        return 1500
    return 2000


def _read_symbols_arg(symbols_arg: str, data_root: Path) -> List[str]:
    symbols_arg = symbols_arg.strip()
    if symbols_arg.upper() == "ALL":
        # ALL = all folders in data\processed
        syms = sorted([p.name for p in data_root.iterdir() if p.is_dir()])
        return syms
    return [s.strip().upper() for s in symbols_arg.split(",") if s.strip()]


def _symbol_tf_path(data_root: Path, symbol: str, tf: str) -> Path:
    return data_root / symbol / tf.lower() / "data.parquet"


def _load_symbol_df(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    if not isinstance(df.index, pd.DatetimeIndex):
        # If your parquet has a normal index, try to detect a time column.
        # But in your repo it should already be a DatetimeIndex.
        pass
    df = df.sort_index()
    # Must contain OHLC
    need = {"open", "high", "low", "close"}
    if not need.issubset(set(df.columns)):
        return None
    return df


def _make_labels(df_feat: pd.DataFrame, horizon: int, threshold: float) -> pd.Series:
    """
    label:
      1 (flat) if abs(fwd_ret) < threshold
      2 (up)   if fwd_ret >= threshold
      0 (down) if fwd_ret <= -threshold
    """
    close = df_feat["close"].astype("float64")
    fwd = close.shift(-horizon)
    fwd_ret = (fwd / close) - 1.0

    y = pd.Series(np.nan, index=df_feat.index, dtype="float64")
    y.loc[fwd_ret >= threshold] = 2
    y.loc[fwd_ret <= -threshold] = 0
    y.loc[fwd_ret.abs() < threshold] = 1

    return y.astype("Int64")


def _iter_chunks(df: pd.DataFrame, chunksize: int) -> Iterable[pd.DataFrame]:
    n = len(df)
    for i in range(0, n, chunksize):
        yield df.iloc[i : i + chunksize]


def train_pooled(cfg: TrainConfig) -> dict:
    rng = np.random.default_rng(cfg.seed)

    # Model: fast + supports partial_fit + predict_proba with log_loss
    model = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-5,
        learning_rate="optimal",
        random_state=cfg.seed,
    )

    total_seen = 0
    trained_any = False

    symbols = cfg.symbols[:]
    rng.shuffle(symbols)

    for ep in range(1, cfg.epoch_symbols + 1):
        print(f"\n========== EPOCH {ep}/{cfg.epoch_symbols} TF={cfg.tf} ==========")
        for sym in symbols:
            p = _symbol_tf_path(cfg.data_root, sym, cfg.tf)
            df = _load_symbol_df(p)
            if df is None:
                print(f"[skip] Missing or invalid: {p}")
                continue

            print(f"[symbol] {sym}")

            # Add features
            df_feat = add_common_features(df)
            # Need the feature columns + close for labeling
            missing_feats = [c for c in FEATURE_COLUMNS if c not in df_feat.columns]
            if missing_feats:
                print(f"[skip] {sym}/{cfg.tf} missing feature cols: {missing_feats}")
                continue

            y_all = _make_labels(df_feat, cfg.horizon, cfg.threshold)

            # Valid rows = features notna + y notna
            X_all = df_feat[FEATURE_COLUMNS].astype("float32")
            valid = X_all.notna().all(axis=1) & y_all.notna()
            n_valid = int(valid.sum())

            if n_valid < cfg.min_valid_rows:
                print(f"[skip] {sym}/{cfg.tf} too few valid rows: {n_valid} (min={cfg.min_valid_rows})")
                continue

            # Chunked training to keep memory stable
            df_use = df_feat.loc[valid].copy()
            df_use["_y"] = y_all.loc[valid].astype("int64")

            for chunk in _iter_chunks(df_use, cfg.chunksize):
                X = chunk[FEATURE_COLUMNS].to_numpy(dtype=np.float32, copy=False)
                y = chunk["_y"].to_numpy(dtype=np.int64, copy=False)

                if not trained_any:
                    model.partial_fit(X, y, classes=CLASSES)
                    trained_any = True
                else:
                    model.partial_fit(X, y)

                total_seen += int(len(chunk))
                if total_seen % 1_000_000 < len(chunk):
                    print(f"[progress] seen={total_seen:,}")

    if total_seen < cfg.min_total_samples:
        raise RuntimeError(
            f"No training happened (total_seen={total_seen}). "
            f"Try lowering --min_valid_rows, lowering --horizon, or using more history/symbols."
        )

    out = {
        "model": model,
        "feature_columns": list(FEATURE_COLUMNS),
        "classes_012": [0, 1, 2],
        "tf": cfg.tf,
        "horizon": cfg.horizon,
        "threshold": cfg.threshold,
        "samples_seen": total_seen,
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", required=True, help="m1,m5,m15,m30,h1,h4,d1,w1,mn1")
    ap.add_argument("--horizon", type=int, required=True)
    ap.add_argument("--threshold", type=float, required=True)

    ap.add_argument("--symbols", default="ALL", help="ALL or comma list like EURUSD,GBPUSD")
    ap.add_argument("--chunksize", type=int, default=250_000)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--min_valid_rows", type=int, default=None,
                    help="Minimum valid rows per symbol. If omitted, picked by TF.")
    ap.add_argument("--min_total_samples", type=int, default=2000,
                    help="Minimum total samples across all symbols required to save.")

    ap.add_argument("--data_root", default=r"data\processed")
    ap.add_argument("--out_root", default=r"models\indicator_behavior\pooled")

    args = ap.parse_args()

    tf = args.tf.lower()
    data_root = Path(args.data_root)
    out_root = Path(args.out_root)

    symbols = _read_symbols_arg(args.symbols, data_root)

    min_valid_rows = args.min_valid_rows
    if min_valid_rows is None:
        min_valid_rows = _tf_default_min_valid_rows(tf)

    out_dir = out_root / tf
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = TrainConfig(
        tf=tf,
        horizon=args.horizon,
        threshold=args.threshold,
        symbols=symbols,
        chunksize=args.chunksize,
        epoch_symbols=args.epochs,
        min_valid_rows=min_valid_rows,
        min_total_samples=args.min_total_samples,
        seed=args.seed,
        out_dir=out_dir,
        data_root=data_root,
    )

    out = train_pooled(cfg)

    save_path = out_dir / "model.joblib"
    joblib.dump(out, save_path)

    print(f"\n[SAVED] {save_path} | samples_seen={out['samples_seen']:,}")


if __name__ == "__main__":
    main()
