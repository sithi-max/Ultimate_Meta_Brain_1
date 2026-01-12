from __future__ import annotations

"""
Tick data loader and resampling utilities for EURUSD tick history (2015-2025).
Loads CSV ticks efficiently, computes mid-price, resamples to OHLC/volume
frequencies, and labels future returns for machine learning workflows.
"""

import re
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

TICK_COLUMNS = ("timestamp", "bid", "ask", "volume")
TICK_DTYPES = {"bid": "float32", "ask": "float32", "volume": "float32"}
DEFAULT_HISTORY_ROOT = Path(__file__).resolve().parent / "data" / "history"
DEFAULT_PREFERRED_FILE: str | None = None


def _canon(col: str) -> str:
    """Normalize column names for matching."""
    return re.sub(r"[^a-z0-9]+", "", col.lower())


TS_ALIASES = {"timestamp", "time", "timeutc", "timeeet", "datetime"}
BID_ALIASES = {"bid"}
ASK_ALIASES = {"ask"}
VOL_ALIASES = {"volume", "tickvolume", "tickvol"}
ASKVOL_ALIASES = {"askvolume", "askvol", "asksize"}
BIDVOL_ALIASES = {"bidvolume", "bidvol", "bidsize"}


def _as_timestamp(value: Optional[Union[str, pd.Timestamp]]) -> Optional[pd.Timestamp]:
    if value is None:
        return None
    ts = pd.to_datetime(value, utc=True)
    if isinstance(ts, pd.DatetimeIndex):
        ts = ts[0]
    return ts


_FILE_RANGE_REGEX = re.compile(r"(\d{4}\.\d{2}\.\d{2})_(\d{4}\.\d{2}\.\d{2})")


def _file_overlaps_range(
    path: Path,
    start_ts: Optional[pd.Timestamp],
    end_ts: Optional[pd.Timestamp],
) -> bool:
    match = _FILE_RANGE_REGEX.search(path.name)
    if not match:
        return True
    file_start = pd.to_datetime(match.group(1), format="%Y.%m.%d", utc=True)
    file_end = pd.to_datetime(match.group(2), format="%Y.%m.%d", utc=True)
    if start_ts is not None and file_end < start_ts:
        return False
    if end_ts is not None and file_start > end_ts:
        return False
    return True


def _resolve_tick_paths(
    symbol: str,
    data_dir: Union[str, Path] = DEFAULT_HISTORY_ROOT,
    preferred_filename: Optional[str] = DEFAULT_PREFERRED_FILE,
    use_preferred: bool = True,
) -> List[Path]:
    base_dir = Path(data_dir).expanduser()
    symbol_dir = base_dir / symbol.upper() / "ticks"
    if not symbol_dir.exists():
        raise FileNotFoundError(f"Tick directory not found: {symbol_dir}")

    if use_preferred and preferred_filename:
        preferred_path = symbol_dir / preferred_filename
        if preferred_path.exists():
            return [preferred_path]

    if use_preferred:
        expected_path = symbol_dir / f"{symbol.upper()}_ticks_2015_2025.csv"
        if expected_path.exists():
            return [expected_path]

    candidates: List[Path] = []
    for pattern in (f"{symbol.upper()}_Ticks_*.csv", f"{symbol.upper()}_ticks_*.csv", "*.csv"):
        for path in sorted(symbol_dir.glob(pattern)):
            if path not in candidates:
                candidates.append(path)

    if not candidates:
        raise FileNotFoundError(f"No tick CSV files found under {symbol_dir}")

    return candidates


def _detect_column_mapping(path: Path) -> Dict[str, Optional[str]]:
    header = pd.read_csv(path, nrows=0)
    cols = list(header.columns)

    def find(alias_set: set) -> Optional[str]:
        for col in cols:
            if _canon(col) in alias_set:
                return col
        return None

    ts_col = find(TS_ALIASES)
    bid_col = find(BID_ALIASES)
    ask_col = find(ASK_ALIASES)
    vol_col = find(VOL_ALIASES)
    ask_vol_col = find(ASKVOL_ALIASES)
    bid_vol_col = find(BIDVOL_ALIASES)

    if not ts_col or not bid_col or not ask_col:
        raise ValueError(f"Required columns not found in {path.name}: timestamp/bid/ask missing.")

    return {
        "timestamp": ts_col,
        "bid": bid_col,
        "ask": ask_col,
        "volume": vol_col,
        "ask_volume": ask_vol_col,
        "bid_volume": bid_vol_col,
    }


def _empty_tick_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=["bid", "ask", "volume", "mid"],
        index=pd.DatetimeIndex([], name="timestamp"),
        dtype="float32",
    )


def _finalize_chunk(
    chunk: pd.DataFrame,
    start_ts: Optional[pd.Timestamp],
    end_ts: Optional[pd.Timestamp],
) -> pd.DataFrame:
    if chunk.empty:
        return chunk

    chunk["timestamp"] = pd.to_datetime(chunk["timestamp"], utc=True, errors="coerce")
    chunk.dropna(subset=["timestamp"], inplace=True)

    if start_ts is not None:
        chunk = chunk[chunk["timestamp"] >= start_ts]
    if end_ts is not None:
        chunk = chunk[chunk["timestamp"] <= end_ts]

    if chunk.empty:
        return chunk

    chunk["mid"] = ((chunk["bid"] + chunk["ask"]) * 0.5).astype("float32")
    chunk.set_index("timestamp", inplace=True)
    chunk.sort_index(inplace=True)
    return chunk


def _read_tick_file(
    path: Path,
    start_ts: Optional[pd.Timestamp],
    end_ts: Optional[pd.Timestamp],
    chunk_size: Optional[int],
) -> pd.DataFrame:
    col_map = _detect_column_mapping(path)

    usecols = [
        col_map["timestamp"],
        col_map["bid"],
        col_map["ask"],
        col_map.get("volume"),
        col_map.get("ask_volume"),
        col_map.get("bid_volume"),
    ]
    usecols = [c for c in usecols if c]

    dtype_map = {}
    for key in ("bid", "ask", "volume", "ask_volume", "bid_volume"):
        col = col_map.get(key)
        if col:
            dtype_map[col] = "float32"

    read_kwargs = dict(
        usecols=usecols,
        dtype=dtype_map,
        parse_dates=[col_map["timestamp"]],
        engine="c",
    )

    frames: List[pd.DataFrame] = []

    def rename_and_finalize(chunk: pd.DataFrame) -> pd.DataFrame:
        rename_map = {
            col_map["timestamp"]: "timestamp",
            col_map["bid"]: "bid",
            col_map["ask"]: "ask",
        }
        if col_map.get("volume"):
            rename_map[col_map["volume"]] = "volume"
        chunk.rename(columns=rename_map, inplace=True)

        if "volume" not in chunk.columns:
            ask_v = col_map.get("ask_volume")
            bid_v = col_map.get("bid_volume")
            if ask_v and bid_v and ask_v in chunk.columns and bid_v in chunk.columns:
                chunk["volume"] = (chunk[ask_v] + chunk[bid_v]).astype("float32")
            elif ask_v and ask_v in chunk.columns:
                chunk["volume"] = chunk[ask_v].astype("float32")
            elif bid_v and bid_v in chunk.columns:
                chunk["volume"] = chunk[bid_v].astype("float32")
            else:
                chunk["volume"] = np.nan

        drop_cols = []
        for extra_col in (col_map.get("ask_volume"), col_map.get("bid_volume")):
            if extra_col and extra_col in chunk.columns and extra_col != "volume":
                drop_cols.append(extra_col)
        if drop_cols:
            chunk.drop(columns=drop_cols, inplace=True, errors="ignore")

        return _finalize_chunk(chunk, start_ts, end_ts)

    if chunk_size is None:
        df = pd.read_csv(path, **read_kwargs)
        return rename_and_finalize(df)

    for chunk in pd.read_csv(path, chunksize=chunk_size, **read_kwargs):
        chunk = rename_and_finalize(chunk)
        if not chunk.empty:
            frames.append(chunk)

    if not frames:
        return _empty_tick_frame()

    return pd.concat(frames, axis=0)


def _build_frames_from_ticks(ticks: pd.DataFrame, label_horizon: str) -> Dict[str, pd.DataFrame]:
    ticks.sort_index(inplace=True)
    ticks = ticks.astype({"bid": "float32", "ask": "float32", "volume": "float32", "mid": "float32"})

    ohlc_1s = resample_ohlc(ticks, "1s")
    ohlcv_1m = label_future_returns(resample_ohlcv(ticks, "1min"), price_col="close", horizon=label_horizon)
    ohlcv_5m = label_future_returns(resample_ohlcv(ticks, "5min"), price_col="close", horizon=label_horizon)

    return {
        "ticks": ticks,
        "ohlc_1s": ohlc_1s,
        "ohlcv_1m": ohlcv_1m,
        "ohlcv_5m": ohlcv_5m,
    }


def resample_ohlc(
    ticks: pd.DataFrame, rule: str, price_col: str = "mid"
) -> pd.DataFrame:
    if ticks.empty:
        return pd.DataFrame(
            columns=["open", "high", "low", "close"],
            index=pd.DatetimeIndex([], name="timestamp"),
        )

    ohlc = ticks[price_col].resample(rule).ohlc()
    ohlc.dropna(inplace=True)
    return ohlc.astype("float32")


def resample_ohlcv(
    ticks: pd.DataFrame,
    rule: str,
    price_col: str = "mid",
    volume_col: str = "volume",
) -> pd.DataFrame:
    if ticks.empty:
        return pd.DataFrame(
            columns=["open", "high", "low", "close", "volume"],
            index=pd.DatetimeIndex([], name="timestamp"),
        )

    aggregated = ticks.resample(rule).agg(
        {price_col: ["first", "max", "min", "last"], volume_col: "sum"}
    )
    aggregated.columns = ["open", "high", "low", "close", "volume"]
    aggregated.dropna(subset=["open"], inplace=True)

    aggregated[["open", "high", "low", "close", "volume"]] = aggregated[
        ["open", "high", "low", "close", "volume"]
    ].astype("float32")
    return aggregated


def _infer_base_freq(index: pd.DatetimeIndex) -> Optional[pd.Timedelta]:
    freq = index.freq
    if freq is not None:
        try:
            return pd.to_timedelta(freq)
        except Exception:
            pass

    try:
        inferred = pd.infer_freq(index[:500])
        if inferred:
            return pd.to_timedelta(inferred)
    except Exception:
        pass

    if len(index) > 1:
        delta = index[1] - index[0]
        if isinstance(delta, pd.Timedelta):
            return delta

    return None


def label_future_returns(
    frame: pd.DataFrame,
    price_col: str = "close",
    horizon: Union[str, pd.Timedelta] = "5min",
    log_return: bool = True,
) -> pd.DataFrame:
    if frame.empty or price_col not in frame.columns:
        return frame

    df = frame.copy()
    horizon_delta = pd.to_timedelta(horizon)
    base_freq = _infer_base_freq(df.index)

    periods: Optional[int] = None
    if base_freq:
        periods = max(int(np.round(horizon_delta / base_freq)), 1)

    if periods is not None and periods > 0:
        future_price = df[price_col].shift(-periods)
    else:
        future_price = df[price_col].reindex(df.index + horizon_delta)

    ratio = future_price / df[price_col].replace(0, np.nan)
    df[f"future_return_{horizon}"] = (ratio - 1.0).astype("float32")

    if log_return:
        df[f"future_log_return_{horizon}"] = np.log(ratio).astype("float32")

    return df


def load_tick_data(
    symbol: str,
    start_date: Optional[Union[str, pd.Timestamp]] = None,
    end_date: Optional[Union[str, pd.Timestamp]] = None,
    data_dir: Union[str, Path] = DEFAULT_HISTORY_ROOT,
    preferred_filename: Optional[str] = DEFAULT_PREFERRED_FILE,
    chunk_size: Optional[int] = 1_000_000,
    label_horizon: str = "5min",
) -> Dict[str, pd.DataFrame]:
    start_ts = _as_timestamp(start_date)
    end_ts = _as_timestamp(end_date)
    paths = _resolve_tick_paths(
        symbol, data_dir=data_dir, preferred_filename=preferred_filename, use_preferred=True
    )

    tick_frames: List[pd.DataFrame] = []
    for path in paths:
        if not _file_overlaps_range(path, start_ts, end_ts):
            continue
        tick_frames.append(_read_tick_file(path, start_ts, end_ts, chunk_size))

    if not tick_frames:
        raise ValueError(f"No tick files for {symbol} within the requested date range.")

    ticks = pd.concat([frame for frame in tick_frames if not frame.empty], axis=0)
    if ticks.empty:
        raise ValueError(f"No ticks found for {symbol} in the specified date range.")

    return _build_frames_from_ticks(ticks, label_horizon=label_horizon)


def load_tick_file(
    path: Union[str, Path],
    start_date: Optional[Union[str, pd.Timestamp]] = None,
    end_date: Optional[Union[str, pd.Timestamp]] = None,
    chunk_size: Optional[int] = 1_000_000,
    label_horizon: str = "5min",
) -> Dict[str, pd.DataFrame]:
    start_ts = _as_timestamp(start_date)
    end_ts = _as_timestamp(end_date)
    tick_frame = _read_tick_file(Path(path), start_ts, end_ts, chunk_size)
    if tick_frame.empty:
        raise ValueError(f"No ticks found in {path} for the specified date range.")
    return _build_frames_from_ticks(tick_frame, label_horizon=label_horizon)


def list_tick_files(
    symbol: str,
    data_dir: Union[str, Path] = DEFAULT_HISTORY_ROOT,
    preferred_filename: Optional[str] = DEFAULT_PREFERRED_FILE,
    include_preferred: bool = True,
) -> List[Path]:
    paths = _resolve_tick_paths(
        symbol, data_dir=data_dir, preferred_filename=preferred_filename, use_preferred=False
    )
    if include_preferred and preferred_filename:
        preferred_path = Path(data_dir).expanduser() / symbol.upper() / "ticks" / preferred_filename
        if preferred_path.exists() and preferred_path not in paths:
            paths.insert(0, preferred_path)
    return paths


__all__ = [
    "load_tick_data",
    "load_tick_file",
    "list_tick_files",
    "resample_ohlc",
    "resample_ohlcv",
    "label_future_returns",
]
