from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List


# ============================================================
# PROJECT ROOT RESOLUTION (CRITICAL FIX)
# ============================================================
THIS_FILE = Path(__file__).resolve()

if THIS_FILE.parent.name == "scripts":
    PROJECT_ROOT = THIS_FILE.parents[1]
else:
    PROJECT_ROOT = THIS_FILE.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# IMPORTS (AFTER PATH FIX)
# ============================================================
from build_calendar_timeframes import build_calendar_for_symbol  # noqa: E402
from build_mtf_ohlc_datasets import build_fixed_timeframes_for_symbol  # noqa: E402
from scripts.normalize_m1_csv import normalize_symbol  # noqa: E402


# ============================================================
# UTILITIES
# ============================================================
def parse_symbols(raw: str) -> List[str]:
    """
    Accepts:
      EURUSD,GBPUSD
      EURUSD GBPUSD
      EURUSD, GBPUSD USDJPY
    """
    raw = raw.replace(",", " ")
    return [s.strip().upper() for s in raw.split() if s.strip()]


def preflight_check(symbol: str, history_root: Path) -> Path:
    """
    Hard validation that M1 CSV exists.
    Prevents silent failures.
    """
    sym = symbol.upper()
    m1_dir = history_root / sym / "m1"

    print(f"[pipeline] Preflight {sym}: checking {m1_dir}")

    if not m1_dir.exists():
        raise FileNotFoundError(f"M1 folder not found: {m1_dir}")

    files = []
    for pat in ("*.csv", "*.CSV", "*.txt", "*.TXT"):
        files.extend(m1_dir.glob(pat))

    print(f"[pipeline] Preflight {sym}: matched files -> {[p.name for p in files]}")

    if not files:
        raise FileNotFoundError(f"No CSV files in {m1_dir}")

    best = max(files, key=lambda p: p.stat().st_size)

    print(
        f"[pipeline] Preflight {sym}: using {best.name} "
        f"({best.stat().st_size / 1024 / 1024:.2f} MB)"
    )

    return best


# ============================================================
# MAIN PIPELINE
# ============================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalize → Fixed TF → Calendar TF pipeline"
    )
    parser.add_argument(
        "--symbols",
        type=str,
        default="EURUSD",
        help="Symbols: EURUSD,GBPUSD or 'EURUSD GBPUSD'",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=500_000,
        help="CSV chunk size",
    )
    parser.add_argument(
        "--history-root",
        type=str,
        default=str(PROJECT_ROOT / "data" / "history"),
        help="Root folder containing symbol folders",
    )

    args = parser.parse_args()

    symbols = parse_symbols(args.symbols)

    history_root = Path(args.history_root)
    if not history_root.is_absolute():
        history_root = (PROJECT_ROOT / history_root).resolve()

    print(f"[pipeline] PROJECT_ROOT: {PROJECT_ROOT}")
    print(f"[pipeline] History root: {history_root}")
    print(f"[pipeline] Symbols: {symbols}")

    for sym in symbols:
        try:
            print(f"\n[pipeline] ===== START {sym} =====")

            # 1️⃣ Verify data
            preflight_check(sym, history_root)

            # 2️⃣ Normalize raw M1 CSV
            normalize_symbol(
                sym,
                chunk_size=args.chunk_size,
                history_root=history_root,
            )

            # 3️⃣ Build intraday fixed timeframes (M5, M15, H1)
            build_fixed_timeframes_for_symbol(
                sym,
                chunk_size=args.chunk_size,
                history_root=history_root,
            )

            # 4️⃣ Build calendar timeframes (D1, W1, MN1)
            build_calendar_for_symbol(sym)

            print(f"[pipeline] ===== DONE {sym} =====")

        except Exception as exc:
            print(f"[pipeline] ERROR {sym}: {exc}")


# ============================================================
if __name__ == "__main__":
    main()
