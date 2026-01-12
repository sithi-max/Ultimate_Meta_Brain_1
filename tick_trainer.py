from __future__ import annotations

"""
Chunk-based walk-forward training pipeline for EURUSD M1 data.
Requirements:
- Never load the full dataset into memory; always stream via pandas.read_csv with chunks.
- Expanding-window walk-forward: train on all years < target_year, test on target_year.
- Supports LightGBM (preferred) with RandomForest fallback.
- Saves final production model to ml_models/eurusd_tick_model.pkl with feature names.
"""

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from lgbm_utils import sanitize_lgbm_params
try:  # LightGBM preferred if installed
    from lightgbm import LGBMClassifier

    HAS_LGBM = True
except Exception:  # pragma: no cover - optional dependency
    LGBMClassifier = None
    HAS_LGBM = False

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "history" / "EURUSD" / "EURUSD_M1_dataset_v2.csv"
MODEL_PATH = BASE_DIR / "ml_models" / "eurusd_tick_model.pkl"
DEFAULT_CHUNK_SIZE = 200_000

NEW_FEATURE_COLUMNS: List[str] = [
    "ret_1",
    "ret_3",
    "ret_5",
    "rolling_range_10",
    "atr_14",
    "close_lag_1",
    "close_lag_3",
    "close_lag_5",
    "hour_sin",
    "hour_cos",
    "is_london",
    "is_ny",
]

OPTIONAL_FEATURE_COLUMNS: List[str] = [
    "ema_10",
    "ema_20",
    "ema_50",
    "rsi_14",
    "macd_line",
    "macd_signal",
    "macd_hist",
]

# Artifact will store the actual feature names used (base + optional if present).
FEATURE_COLUMNS: List[str] = NEW_FEATURE_COLUMNS.copy()
LABEL_COLUMN = "y"


def detect_timestamp_column(columns: Iterable[str]) -> Optional[str]:
    """Find a timestamp-like column name."""
    candidate_keywords = ("timestamp", "datetime", "date", "time")
    for col in columns:
        low = col.lower()
        if any(low == kw or kw in low for kw in candidate_keywords):
            return col
    return None


def ensure_feature_columns(chunk_columns: Sequence[str]) -> List[str]:
    """Return available feature columns with optional extras; ensure required features exist."""
    available = [c for c in NEW_FEATURE_COLUMNS if c in chunk_columns]
    missing_required = [c for c in NEW_FEATURE_COLUMNS if c not in chunk_columns]
    optional_available = [c for c in OPTIONAL_FEATURE_COLUMNS if c in chunk_columns]

    if missing_required:
        raise ValueError(f"Missing required feature columns: {missing_required}")

    if optional_available:
        print(f"Optional features found and will be included: {optional_available}")

    return available + optional_available


def scan_years(csv_path: Path, chunk_size: int) -> Tuple[List[int], str]:
    """Scan dataset once to detect available years and timestamp column."""
    years: set[int] = set()
    timestamp_col: Optional[str] = None
    for idx, chunk in enumerate(pd.read_csv(csv_path, chunksize=chunk_size, low_memory=False)):
        if timestamp_col is None:
            timestamp_col = detect_timestamp_column(chunk.columns)
            if not timestamp_col:
                raise ValueError("No timestamp/datetime column found in dataset.")
        chunk[timestamp_col] = pd.to_datetime(chunk[timestamp_col], errors="coerce")
        chunk_years = chunk[timestamp_col].dt.year.dropna().astype(int).unique().tolist()
        years.update(chunk_years)
        print(f"[SCAN] Chunk {idx + 1}: found years {sorted(years)}")
        del chunk
    if not years:
        raise ValueError("No valid years detected in dataset.")
    return sorted(years), timestamp_col  # type: ignore[arg-type]


def collect_train_test_for_year(
    csv_path: Path,
    target_year: int,
    chunk_size: int,
    feature_cols: List[str],
    label_col: str,
    timestamp_col_hint: Optional[str],
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Stream dataset and collect train (< target_year) and test (== target_year) rows."""
    train_parts: List[pd.DataFrame] = []
    test_parts: List[pd.DataFrame] = []
    timestamp_col = timestamp_col_hint

    for idx, chunk in enumerate(pd.read_csv(csv_path, chunksize=chunk_size, low_memory=False)):
        if timestamp_col is None:
            timestamp_col = detect_timestamp_column(chunk.columns)
            if not timestamp_col:
                raise ValueError("Timestamp column not found while collecting train/test data.")
        if timestamp_col not in chunk.columns:
            raise ValueError(f"Timestamp column '{timestamp_col}' missing in chunk {idx + 1}.")

        chunk[timestamp_col] = pd.to_datetime(chunk[timestamp_col], errors="coerce")
        chunk = chunk.dropna(subset=[timestamp_col])
        chunk["__year__"] = chunk[timestamp_col].dt.year

        train_mask = chunk["__year__"] < target_year
        test_mask = chunk["__year__"] == target_year

        if train_mask.any():
            train_subset = chunk.loc[train_mask, feature_cols + [label_col]].copy()
            train_parts.append(train_subset)
        if test_mask.any():
            test_subset = chunk.loc[test_mask, feature_cols + [label_col]].copy()
            test_parts.append(test_subset)

        print(
            f"[{target_year}] Chunk {idx + 1}: train +{int(train_mask.sum())} rows, test +{int(test_mask.sum())} rows"
        )
        del chunk

    if not train_parts or not test_parts:
        return None, None

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)
    del train_parts, test_parts

    train_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    test_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    train_df.dropna(inplace=True)
    test_df.dropna(inplace=True)
    return train_df, test_df


def build_model() -> object:
    """Return preferred model (LightGBM) or RandomForest fallback."""
    if HAS_LGBM:
        print("Using LightGBMClassifier.")
        params = sanitize_lgbm_params(
            {
                "n_estimators": 400,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "max_depth": -1,
                "random_state": 42,
                "n_jobs": -1,
            }
        )
        return LGBMClassifier(**params)

    print("LightGBM not available; falling back to RandomForestClassifier.")
    return RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
    preds = model.predict(X_test)
    metrics: Dict[str, float] = {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "f1": f1_score(y_test, preds, zero_division=0),
    }

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)[:, 1]
        metrics["roc_auc"] = roc_auc_score(y_test, proba)
    else:
        metrics["roc_auc"] = float("nan")

    return metrics


def train_walk_forward(
    csv_path: Path,
    years: List[int],
    chunk_size: int,
    feature_cols: List[str],
    label_col: str,
    timestamp_col_hint: Optional[str],
) -> List[Dict[str, float]]:
    """Train and evaluate per target year using expanding window."""
    all_results: List[Dict[str, float]] = []
    for target_year in years:
        print(f"\n==== Target year {target_year}: training on < {target_year}, testing on {target_year} ====")
        train_df, test_df = collect_train_test_for_year(
            csv_path, target_year, chunk_size, feature_cols, label_col, timestamp_col_hint
        )

        if train_df is None or test_df is None or train_df.empty or test_df.empty:
            print(f"[{target_year}] Skipping: no training or testing data available after chunking.")
            continue

        X_train = train_df[feature_cols]
        y_train = train_df[label_col]
        X_test = test_df[feature_cols]
        y_test = test_df[label_col]

        model = build_model()
        print(f"[{target_year}] Training model on {len(train_df)} rows...")
        model.fit(X_train, y_train)

        metrics = evaluate_model(model, X_test, y_test)
        metrics.update({"train_size": float(len(train_df)), "test_size": float(len(test_df)), "year": target_year})

        print(f"[{target_year}] Train size={int(metrics['train_size'])} Test size={int(metrics['test_size'])}")
        print(
            f"[{target_year}] Acc={metrics['accuracy']:.4f} Prec={metrics['precision']:.4f} "
            f"Rec={metrics['recall']:.4f} F1={metrics['f1']:.4f} ROC-AUC={metrics['roc_auc']:.4f}"
        )

        all_results.append(metrics)

        del train_df, test_df, X_train, y_train, X_test, y_test, model
    return all_results


def summarize_results(results: List[Dict[str, float]]) -> None:
    if not results:
        print("No yearly results to summarize.")
        return

    print("\n==== Yearly metrics ====")
    for m in results:
        print(
            f"[{int(m['year'])}] Acc={m['accuracy']:.4f} Prec={m['precision']:.4f} Rec={m['recall']:.4f} "
            f"F1={m['f1']:.4f} ROC-AUC={m['roc_auc']:.4f} Train={int(m['train_size'])} Test={int(m['test_size'])}"
        )

    avg_acc = float(np.mean([m["accuracy"] for m in results]))
    avg_prec = float(np.mean([m["precision"] for m in results]))
    avg_rec = float(np.mean([m["recall"] for m in results]))
    avg_f1 = float(np.mean([m["f1"] for m in results]))
    avg_auc = float(np.nanmean([m["roc_auc"] for m in results]))

    print(
        f"\n==== Averages ====\nAcc={avg_acc:.4f} Prec={avg_prec:.4f} Rec={avg_rec:.4f} "
        f"F1={avg_f1:.4f} ROC-AUC={avg_auc:.4f}"
    )


def load_full_dataset_for_final_model(
    csv_path: Path,
    chunk_size: int,
    feature_cols: List[str],
    label_col: str,
    timestamp_col_hint: Optional[str],
) -> pd.DataFrame:
    """Load entire dataset in chunks for final model training."""
    parts: List[pd.DataFrame] = []
    timestamp_col = timestamp_col_hint
    for idx, chunk in enumerate(pd.read_csv(csv_path, chunksize=chunk_size, low_memory=False)):
        if timestamp_col is None:
            timestamp_col = detect_timestamp_column(chunk.columns)
            if not timestamp_col:
                raise ValueError("Timestamp column not found while loading full dataset.")
        if timestamp_col in chunk.columns:
            chunk[timestamp_col] = pd.to_datetime(chunk[timestamp_col], errors="coerce")

        keep_cols = [c for c in feature_cols + [label_col] if c in chunk.columns]
        subset = chunk[keep_cols].copy()
        subset.replace([np.inf, -np.inf], np.nan, inplace=True)
        subset.dropna(inplace=True)
        parts.append(subset)

        print(f"[FINAL] Chunk {idx + 1}: added {len(subset)} rows")
        del chunk

    if not parts:
        raise ValueError("No data available for final model training.")

    full_df = pd.concat(parts, ignore_index=True)
    del parts
    return full_df


def save_model(model, feature_names: List[str], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_names": feature_names}, output_path)
    print(f"Saved final model to {output_path}")


def determine_year_range(
    years_in_data: List[int], start_year: Optional[int], end_year: Optional[int], min_default: int = 2015, max_default: int = 2025
) -> List[int]:
    """Determine target years from dataset with optional overrides and defaults."""
    if not years_in_data:
        raise ValueError("No years detected in dataset to determine range.")

    data_min, data_max = min(years_in_data), max(years_in_data)
    start = start_year if start_year is not None else max(min_default, data_min)
    end = end_year if end_year is not None else min(max_default, data_max)
    if start > end:
        raise ValueError(f"Invalid year range: start_year={start}, end_year={end}")

    return [y for y in years_in_data if start <= y <= end]


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk-based walk-forward ML training for EURUSD M1 dataset.")
    parser.add_argument("--data-path", type=str, default=str(DATA_PATH), help="Path to EURUSD M1 CSV dataset.")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="Chunk size for streaming reads.")
    parser.add_argument("--start-year", type=int, default=None, help="Optional start year for walk-forward.")
    parser.add_argument("--end-year", type=int, default=None, help="Optional end year for walk-forward.")
    args = parser.parse_args()

    csv_path = Path(args.data_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    print(f"Dataset: {csv_path}")
    print(f"Chunk size: {args.chunk_size}")

    # Peek at the first chunk to detect columns
    first_chunk_iter = pd.read_csv(csv_path, chunksize=args.chunk_size, low_memory=False)
    try:
        first_chunk = next(first_chunk_iter)
    except StopIteration:
        raise ValueError("Dataset is empty; no chunks to read.")

    timestamp_col = detect_timestamp_column(first_chunk.columns)
    if not timestamp_col:
        raise ValueError("No timestamp/datetime column detected in dataset.")

    feature_cols = ensure_feature_columns(first_chunk.columns)
    if not feature_cols:
        raise ValueError("None of the required feature columns are present in the dataset.")

    if LABEL_COLUMN not in first_chunk.columns:
        raise ValueError(f"Label column '{LABEL_COLUMN}' not found in dataset.")

    del first_chunk, first_chunk_iter

    years_in_data, timestamp_col = scan_years(csv_path, args.chunk_size)
    target_years = determine_year_range(years_in_data, args.start_year, args.end_year)
    print(f"Target years for walk-forward: {target_years}")

    results = train_walk_forward(
        csv_path, target_years, args.chunk_size, feature_cols, LABEL_COLUMN, timestamp_col_hint=timestamp_col
    )
    summarize_results(results)

    print("\n==== Training final production model on full dataset (chunked) ====")
    full_df = load_full_dataset_for_final_model(
        csv_path, args.chunk_size, feature_cols, LABEL_COLUMN, timestamp_col_hint=timestamp_col
    )
    X_full = full_df[feature_cols]
    y_full = full_df[LABEL_COLUMN]

    final_model = build_model()
    final_model.fit(X_full, y_full)
    save_model(final_model, feature_cols, MODEL_PATH)


if __name__ == "__main__":
    main()
