from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Sequence

THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_pipeline.pipeline import (  # noqa: E402
    DEFAULT_CHUNK_SIZE,
    build_timeframes,
    compute_input_files_hash,
    list_raw_files,
    load_m1,
    validate_no_leakage_resample,
    write_data_version,
    write_processed,
)


def _parse_list(raw: str, upper: bool = True) -> List[str]:
    cleaned = raw.replace(",", " ").replace(";", " ")
    parts = [p.strip() for p in cleaned.split() if p.strip()]
    return [p.upper() if upper else p.lower() for p in parts]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build processed datasets from raw M1 history.")
    parser.add_argument(
        "--symbols",
        type=str,
        required=True,
        help="Symbols, e.g. EURUSD,GBPUSD",
    )
    parser.add_argument(
        "--tfs",
        type=str,
        default="m5,m15,h1,d1,w1,mn1",
        help="Timeframes to build, comma or space separated (e.g. m5,m15,h1,d1)",
    )
    parser.add_argument(
        "--history-root",
        type=str,
        default=str(PROJECT_ROOT / "data" / "history"),
        help="Root folder containing data/history/<SYMBOL>/m1/raw",
    )
    parser.add_argument(
        "--out-root",
        type=str,
        default=str(PROJECT_ROOT / "data" / "processed"),
        help="Output root for processed datasets",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="CSV chunk size for streaming raw M1 files",
    )

    args = parser.parse_args(argv)
    symbols = _parse_list(args.symbols, upper=True)
    tfs = _parse_list(args.tfs, upper=False)

    history_root = Path(args.history_root)
    if not history_root.is_absolute():
        history_root = (PROJECT_ROOT / history_root).resolve()

    out_root = Path(args.out_root)
    if not out_root.is_absolute():
        out_root = (PROJECT_ROOT / out_root).resolve()

    raw_files_all: List[Path] = []

    for sym in symbols:
        print(f"[build] Loading {sym} from {history_root}")
        raw_files = list_raw_files(sym, history_root)
        raw_files_all.extend(raw_files)

        df_m1 = load_m1(sym, root=history_root, chunk_size=args.chunk_size)
        write_processed(sym, "m1", df_m1, out_root=out_root)

        tf_dfs = build_timeframes(df_m1, tfs=tfs)
        for tf_code, df_tf in tf_dfs.items():
            validate_no_leakage_resample(df_m1, df_tf, tf=tf_code)
            write_processed(sym, tf_code, df_tf, out_root=out_root)

    combined_hash = compute_input_files_hash(raw_files_all)
    write_data_version(symbols, tfs, combined_hash, out_root=out_root)

    print(f"[build] Done. Outputs written under {out_root}")


if __name__ == "__main__":
    main()
