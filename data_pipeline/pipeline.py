from __future__ import annotations

import hashlib
import json
import logging
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:  # Prefer project logger if available
    from core.logging_utils import get_logger as _get_logger

    LOGGER = _get_logger(__name__)
except Exception:  # pragma: no cover
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    LOGGER = logging.getLogger(__name__)

try:
    from risk.risk_manager import pip_size as _pip_size
except Exception:  # pragma: no cover
    def _pip_size(symbol: str) -> float:
        return 0.0001


PIPELINE_VERSION = "0.2.0"
DEFAULT_CHUNK_SIZE = 500_000

TF_RULES: Dict[str, str] = {
    "m1": "1min",
    "m5": "5min",
    "m15": "15min",
    "h1": "1h",
    "d1": "1D",
    "w1": "1W",
    "mn1": "1MS",
}

TIME_ALIASES = ("time", "timestamp", "datetime", "date", "time (eet)", "time(eet)", "time (utc)", "time(utc)")
OPEN_ALIASES = ("open", "bidopen", "askopen")
HIGH_ALIASES = ("high", "bidhigh", "askhigh")
LOW_ALIASES = ("low", "bidlow", "asklow")
CLOSE_ALIASES = ("close", "bidclose", "askclose")
BID_ALIASES = ("bid", "bidprice")
ASK_ALIASES = ("ask", "askprice")
SPREAD_ALIASES = ("spread", "spread_points", "spread_pips", "sprd")
VOLUME_ALIASES = ("volume", "tick_volume", "tickvolume", "vol", "ticks", "volume ")


# -----------------------------
# Helpers
# -----------------------------

def _strip(s: str) -> str:
    return s.strip()


def _match_column(columns: Sequence[str], aliases: Sequence[str]) -> Optional[str]:
    """
    Match a column name by aliases, ignoring whitespace and case.
    Returns the ORIGINAL column name as it appears in the CSV.
    """
    norm_to_original = {c.strip().lower(): c for c in columns}
    for a in aliases:
        key = a.strip().lower()
        if key in norm_to_original:
            return norm_to_original[key]
    return None


def _detect_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    cols = list(df.columns)
    return {
        "time": _match_column(cols, TIME_ALIASES),
        "open": _match_column(cols, OPEN_ALIASES),
        "high": _match_column(cols, HIGH_ALIASES),
        "low": _match_column(cols, LOW_ALIASES),
        "close": _match_column(cols, CLOSE_ALIASES),
        "bid": _match_column(cols, BID_ALIASES),
        "ask": _match_column(cols, ASK_ALIASES),
        "spread": _match_column(cols, SPREAD_ALIASES),
        "volume": _match_column(cols, VOLUME_ALIASES),
    }


def _guess_tz_hint(column_name: str | None) -> str:
    """
    Decide what timezone the source time column is in.
    Many MT5 exports use "Time (EET)".
    We'll interpret EET as UTC+02:00 (fixed offset).
    """
    if not column_name:
        return "UTC"
    name = column_name.strip().lower()
    if "eet" in name:
        # EET is UTC+2; Etc/GMT-2 means UTC+2 (yes it is inverted by convention)
        return "Etc/GMT-2"
    if "utc" in name:
        return "UTC"
    return "UTC"


def _parse_time_column(raw: pd.Series, tz_hint: str = "UTC") -> pd.Series:
    """
    Parse a time column into tz-aware UTC timestamps.
    Handles:
      - numeric epoch seconds/milliseconds
      - strings like '2022.01.03 00:00:00'
    """
    # Try numeric first
    numeric = pd.to_numeric(raw, errors="coerce")
    numeric_ratio = float(numeric.notna().mean())

    if numeric_ratio >= 0.8:
        median_val = float(numeric.dropna().median()) if numeric.dropna().size else np.nan
        unit = "ms" if np.isfinite(median_val) and median_val > 1e11 else "s"
        parsed = pd.to_datetime(numeric, errors="coerce", unit=unit, utc=True)
        return parsed

    # String parsing
    parsed = pd.to_datetime(raw, errors="coerce")

    # If naive, localize with tz_hint then convert to UTC
    # If already tz-aware, convert to UTC
    if isinstance(parsed, pd.Series):
        if getattr(parsed.dt, "tz", None) is None:
            try:
                parsed = parsed.dt.tz_localize(tz_hint, ambiguous="infer", nonexistent="shift_forward")
            except Exception:
                # fallback: localize as UTC if tz_hint fails
                parsed = parsed.dt.tz_localize("UTC")
        parsed = parsed.dt.tz_convert("UTC")
        return parsed

    # Defensive: should not happen
    return pd.to_datetime(raw, errors="coerce", utc=True)


def _best_time_column_guess(sample: pd.DataFrame) -> Tuple[Optional[str], float]:
    """
    If no obvious time column name found, guess the best column by parse success ratio.
    """
    best_col = None
    best_ratio = 0.0

    for c in sample.columns:
        # Skip obvious numeric price columns unless parsing shows it's actually datetime-like
        tz_hint = _guess_tz_hint(c)
        parsed = _parse_time_column(sample[c], tz_hint=tz_hint)
        ratio = float(parsed.notna().mean())

        if ratio > best_ratio:
            best_ratio = ratio
            best_col = c

    return best_col, best_ratio


def _normalize_spread(spread: pd.Series, symbol: str) -> pd.Series:
    """
    Normalize spread into price units.
    - If spreads look like pips/points counts (median >= 1), convert by pip size.
    - Else keep as-is (already price units).
    """
    spread_num = pd.to_numeric(spread, errors="coerce")
    if spread_num.dropna().empty:
        return spread_num

    median_val = float(spread_num.dropna().median())
    pip = _pip_size(symbol)

    if not np.isfinite(median_val):
        return spread_num

    if median_val >= 1.0:
        return spread_num * pip

    return spread_num


def _ensure_ohlc_columns(col_map: Dict[str, Optional[str]]) -> None:
    missing = [k for k in ("open", "high", "low", "close") if not col_map.get(k)]
    if missing:
        raise ValueError(f"Missing OHLC columns: {missing}. Detected map: {col_map}")
    # time can be guessed later; don't hard-fail here


def _hash_paths(paths: Iterable[Path]) -> str:
    hasher = hashlib.sha256()
    for path in sorted(paths):
        stat = path.stat()
        hasher.update(str(path).encode("utf-8"))
        hasher.update(str(stat.st_size).encode("utf-8"))
        hasher.update(str(int(stat.st_mtime)).encode("utf-8"))
    return hasher.hexdigest()


def compute_input_files_hash(paths: Iterable[Path]) -> str:
    """Public helper: hash file path, size, and mtime for reproducibility."""
    return _hash_paths(paths)


# -----------------------------
# Raw file listing
# -----------------------------

def list_raw_files(symbol: str, root: Path | str) -> List[Path]:
    sym = symbol.upper()
    raw_dir = Path(root) / sym / "m1" / "raw"

    candidates: List[Path] = []
    for pattern in ("*.csv", "*.CSV", "*.txt", "*.TXT"):
        candidates.extend(raw_dir.glob(pattern))

    if not candidates:
        raise FileNotFoundError(f"No raw M1 files found in {raw_dir}")

    # Skip obvious duplicate copies
    filtered: List[Path] = []
    for p in candidates:
        n = p.name.lower()
        if " - copy" in n or "(1)" in n or "(2)" in n or "copy of" in n:
            continue
        filtered.append(p)

    # Dedupe by (size, mtime, name.lower())
    seen = set()
    unique: List[Path] = []
    for p in sorted(filtered, key=lambda x: x.name):
        st = p.stat()
        key = (st.st_size, int(st.st_mtime), p.name.lower())
        if key in seen:
            continue
        seen.add(key)
        unique.append(p)

    return unique


# -----------------------------
# Loader
# -----------------------------

def _load_single_file(path: Path, symbol: str, stats: Dict[str, int], chunk_size: int) -> pd.DataFrame:
    LOGGER.info("[loader] reading %s", path.name)

    # Read a sample to detect columns
    sample = pd.read_csv(path, nrows=2000, low_memory=False)
    col_map = _detect_columns(sample)
    _ensure_ohlc_columns(col_map)

    # If time not detected by name, guess it
    if not col_map.get("time"):
        guess_col, ratio = _best_time_column_guess(sample)
        if guess_col and ratio >= 0.8:
            col_map["time"] = guess_col
            LOGGER.warning(
                "[loader] time column not detected by name; using best parse column=%s (ratio=%.2f)",
                guess_col, ratio
            )
        else:
            raise ValueError(f"Missing time column and could not guess reliably. Detected map: {col_map}")

    # IMPORTANT: headers may include trailing spaces (e.g., 'Volume ')
    # Use a callable usecols that matches by stripped name.
    wanted_stripped = set()
    for key in ("time", "open", "high", "low", "close", "volume", "bid", "ask", "spread"):
        if col_map.get(key):
            wanted_stripped.add(col_map[key].strip())

    def _usecols_callable(c: str) -> bool:
        return c.strip() in wanted_stripped

    # dtype map: we cannot rely on exact col names due to spaces; apply after rename
    frames: List[pd.DataFrame] = []

    reader = pd.read_csv(
        path,
        usecols=_usecols_callable,
        chunksize=chunk_size,
        low_memory=True,
        on_bad_lines="skip",
    )

    tz_hint = _guess_tz_hint(col_map["time"])

    for chunk in reader:
        # Strip whitespace in headers FIRST
        chunk.columns = [c.strip() for c in chunk.columns]

        # Rebuild effective col_map after stripping
        # (because original col_map values may contain spaces)
        effective_map = {k: (v.strip() if v else None) for k, v in col_map.items()}

        # Parse time
        time_col = effective_map["time"]
        time_parsed = _parse_time_column(chunk[time_col], tz_hint=tz_hint)
        chunk = chunk.assign(time=time_parsed)

        stats["invalid_time"] += int(chunk["time"].isna().sum())
        chunk = chunk.dropna(subset=["time"])

        # Rename OHLC to canonical names
        rename_map = {
            effective_map["open"]: "open",
            effective_map["high"]: "high",
            effective_map["low"]: "low",
            effective_map["close"]: "close",
        }

        if effective_map.get("volume") and effective_map["volume"] in chunk.columns:
            rename_map[effective_map["volume"]] = "volume"
        if effective_map.get("bid") and effective_map["bid"] in chunk.columns:
            rename_map[effective_map["bid"]] = "bid"
        if effective_map.get("ask") and effective_map["ask"] in chunk.columns:
            rename_map[effective_map["ask"]] = "ask"
        if effective_map.get("spread") and effective_map["spread"] in chunk.columns:
            rename_map[effective_map["spread"]] = "spread"

        chunk.rename(columns=rename_map, inplace=True)

        # Numeric enforcement
        for col in ("open", "high", "low", "close", "volume", "bid", "ask", "spread"):
            if col in chunk.columns:
                chunk[col] = pd.to_numeric(chunk[col], errors="coerce")

        if "volume" not in chunk.columns:
            chunk["volume"] = 0.0

        nan_mask = chunk[["open", "high", "low", "close"]].isna().any(axis=1)
        stats["non_numeric"] += int(nan_mask.sum())
        chunk = chunk.loc[~nan_mask]

        # Spread derivation
        if "bid" in chunk.columns and "ask" in chunk.columns:
            chunk["spread"] = chunk["ask"] - chunk["bid"]

        if "spread" in chunk.columns:
            chunk["spread"] = _normalize_spread(chunk["spread"], symbol)

        # Impossible candles
        bad_mask = (
            (chunk["high"] < chunk["low"])
            | (chunk["high"] < chunk[["open", "close"]].max(axis=1))
            | (chunk["low"] > chunk[["open", "close"]].min(axis=1))
        )
        stats["impossible_candle"] += int(bad_mask.sum())
        chunk = chunk.loc[~bad_mask]

        chunk.sort_values("time", inplace=True)

        # Memory friendly types
        for col in ("open", "high", "low", "close", "volume", "spread"):
            if col in chunk.columns:
                chunk[col] = chunk[col].astype("float32")

        keep_cols = ["time", "open", "high", "low", "close", "volume"]
        if "spread" in chunk.columns:
            keep_cols.append("spread")

        frames.append(chunk[keep_cols])

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


def load_m1(symbol: str, root: str | Path = "data/history", chunk_size: int = DEFAULT_CHUNK_SIZE) -> pd.DataFrame:
    """
    Load raw M1 CSVs for a symbol and return a cleaned DataFrame.
    Columns: open/high/low/close/volume[/spread], index is UTC tz-aware DatetimeIndex.
    """
    files = list_raw_files(symbol, Path(root))
    stats: Dict[str, int] = {
        "invalid_time": 0,
        "non_numeric": 0,
        "impossible_candle": 0,
        "duplicates": 0,
    }

    parts: List[pd.DataFrame] = []
    for p in files:
        dfp = _load_single_file(p, symbol, stats, chunk_size)
        if not dfp.empty:
            parts.append(dfp)

    if not parts:
        raise ValueError(f"No valid data produced for {symbol}")

    df = pd.concat(parts, ignore_index=True)
    df.sort_values("time", inplace=True)

    before_dupes = len(df)
    df = df.drop_duplicates(subset=["time"], keep="last")
    stats["duplicates"] = before_dupes - len(df)

    df.set_index("time", inplace=True)
    validate_time_index(df)
    validate_schema(df)

    file_hash = _hash_paths(files)
    df.attrs["input_files_hash"] = file_hash

    LOGGER.info(
        "[loader] %s -> %d rows (dropped: invalid_time=%d non_numeric=%d impossible=%d duplicates=%d)",
        symbol.upper(),
        len(df),
        stats["invalid_time"],
        stats["non_numeric"],
        stats["impossible_candle"],
        stats["duplicates"],
    )
    return df


# -----------------------------
# Validation
# -----------------------------

def validate_schema(df: pd.DataFrame) -> None:
    required = {"open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    numeric_cols = [c for c in required.union({"volume", "spread"}) if c in df.columns]
    for col in numeric_cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise TypeError(f"Column {col} must be numeric, found {df[col].dtype}")


def validate_time_index(df: pd.DataFrame) -> None:
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Index must be DatetimeIndex")
    if df.index.tz is None:
        raise ValueError("Index must be timezone-aware (UTC expected)")
    if not df.index.is_monotonic_increasing:
        raise ValueError("Index must be strictly increasing")
    if df.index.has_duplicates:
        raise ValueError("Index contains duplicates")


# -----------------------------
# Resampling (MTF)
# -----------------------------

def _resample(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    tf_key = tf.lower()
    if tf_key not in TF_RULES:
        raise ValueError(f"Unsupported timeframe: {tf}")
    rule = TF_RULES[tf_key]

    agg: Dict[str, str] = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    if "spread" in df.columns:
        agg["spread"] = "mean"

    resampled = df.resample(rule, label="right", closed="right").agg(agg)
    resampled.dropna(subset=["open", "close"], inplace=True)
    return resampled


def build_timeframes(df_m1: pd.DataFrame, tfs: Sequence[str] | None = None) -> Dict[str, pd.DataFrame]:
    if tfs is None:
        tfs = ["m5", "m15", "h1", "d1", "w1", "mn1"]

    validate_time_index(df_m1)
    validate_schema(df_m1)

    results: Dict[str, pd.DataFrame] = {}
    for tf in tfs:
        resampled = _resample(df_m1, tf)
        results[tf.lower()] = resampled
    return results


def validate_no_leakage_resample(df_m1: pd.DataFrame, df_tf: pd.DataFrame, tf: str) -> None:
    """
    Rebuild a random TF bar using only M1 rows <= bar-end timestamp and compare.
    If they mismatch, resample leaked future data or indexing is wrong.
    """
    if df_tf.empty:
        return

    tf_key = tf.lower()
    if tf_key not in TF_RULES:
        raise ValueError(f"Unsupported timeframe for leakage check: {tf_key}")

    pick_idx = random.randint(0, len(df_tf) - 1)
    ts = df_tf.index[pick_idx]

    truncated = df_m1.loc[df_m1.index <= ts]
    rebuilt = _resample(truncated, tf_key)

    if ts not in rebuilt.index:
        raise AssertionError(f"Rebuilt resample missing timestamp {ts} for timeframe {tf_key}")

    actual = df_tf.loc[ts]
    expected = rebuilt.loc[ts]

    for col in ["open", "high", "low", "close", "volume"]:
        if col in df_tf.columns:
            if not np.isclose(float(actual[col]), float(expected[col]), equal_nan=True):
                raise AssertionError(f"Leakage detected for {col} at {ts} ({tf_key})")

    if "spread" in df_tf.columns:
        if not np.isclose(float(actual["spread"]), float(expected["spread"]), equal_nan=True):
            raise AssertionError(f"Leakage detected for spread at {ts} ({tf_key})")


# -----------------------------
# Writing outputs
# -----------------------------

def _expected_count(df: pd.DataFrame, tf: str) -> int:
    tf_key = tf.lower()
    rule = TF_RULES.get(tf_key, "1min")
    idx = df.index
    if idx.empty:
        return 0
    expected_index = pd.date_range(start=idx[0], end=idx[-1], freq=rule, tz=idx.tz)
    return len(expected_index)


def _build_metadata(df: pd.DataFrame, tf: str, input_files_hash: str) -> Dict[str, object]:
    idx = df.index
    start = idx[0] if not idx.empty else None
    end = idx[-1] if not idx.empty else None
    expected = _expected_count(df, tf)
    missing_pct = 0.0
    if expected > 0:
        missing_pct = max(0.0, (expected - len(df)) / expected * 100.0)

    coverage_days = int(idx.normalize().nunique()) if not idx.empty else 0
    return {
        "timeframe": tf.lower(),
        "rows": int(len(df)),
        "start_time": start.isoformat() if start else None,
        "end_time": end.isoformat() if end else None,
        "missing_bar_pct": round(missing_pct, 4),
        "coverage_days": coverage_days,
        "pipeline_version": PIPELINE_VERSION,
        "input_files_hash": input_files_hash,
    }


def write_processed(
    symbol: str,
    tf: str,
    df: pd.DataFrame,
    out_root: str | Path = "data/processed",
    input_files_hash: Optional[str] = None,
) -> Path:
    sym = symbol.upper()
    tf_key = tf.lower()
    out_dir = Path(out_root) / sym / tf_key
    out_dir.mkdir(parents=True, exist_ok=True)

    base_path = out_dir / "data"

    use_parquet = False
    try:
        import pyarrow  # type: ignore  # noqa: F401

        use_parquet = True
    except Exception:
        use_parquet = False

    data_path = base_path.with_suffix(".parquet" if use_parquet else ".csv")
    if use_parquet:
        df.to_parquet(data_path, index=True)
    else:
        df.to_csv(data_path, index=True, date_format="%Y-%m-%d %H:%M:%S%z")

    hash_val = input_files_hash or df.attrs.get("input_files_hash", "")
    metadata = _build_metadata(df, tf_key, hash_val)
    meta_path = data_path.with_suffix(data_path.suffix + ".metadata.json")
    meta_path.write_text(json.dumps(metadata, indent=2))

    LOGGER.info("[writer] wrote %s %s -> %s", sym, tf_key, data_path)
    return data_path


def write_data_version(
    symbols: Sequence[str],
    tfs: Sequence[str],
    input_files_hash: str,
    out_root: str | Path = "data/processed",
) -> Path:
    payload = {
        "pipeline_version": PIPELINE_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "symbols": [s.upper() for s in symbols],
        "tfs": [tf.lower() for tf in tfs],
        "input_files_hash": input_files_hash,
    }
    out_path = Path(out_root) / "data_version.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    LOGGER.info("[writer] data_version.json updated at %s", out_path)
    return out_path
