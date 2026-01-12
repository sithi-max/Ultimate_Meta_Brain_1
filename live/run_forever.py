from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from datetime import datetime, timezone

# Ensure imports work
THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for p in (str(PROJECT_ROOT), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from live.main_live_meta import run_once_async
from execution.trade_manager import TradeManager, TradeManagerConfig
from execution.exit_engine import ExitEngineConfig

# MT5 (best effort)
try:
    from data_pipeline.mt5_connection import mt5
except Exception:
    mt5 = None


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


async def main() -> int:
    print("=" * 60)
    print("UMB — RUN FOREVER LOOP")
    print(f"UTC: {_utc()}")
    print("=" * 60)

    # Exit Engine + Trade Manager configs
    exit_cfg = ExitEngineConfig(
        # You can tune these later
        time_decay_seconds=60 * 60,   # 1h
        time_decay_need_r=0.5,
        vol_shock_mult=2.5,
        mfe_min_r=3.0,
        mfe_dd_frac=0.50,
    )

    tm_cfg = TradeManagerConfig(
        magic=20260101,
        manage_every_seconds=3,
        atr_tf=15,
        atr_period=14,
        atr_sl_mult=2.0,
        min_sl_pips=10.0,
        set_initial_tp=False,     # ladder uses SL; keep TP optional
        max_positions_total=6,
        max_positions_per_currency=2,
        max_risk_per_currency_r=1.5,
    )

    tm = TradeManager(tm_cfg, exit_cfg)

    loop_seconds = int(os.environ.get("RUN_EVERY_SECONDS", "30"))

    while True:
        try:
            # 1) Run entry cycle
            await run_once_async()

            # 2) Manage exits/trailing SL
            if mt5 is None:
                print("[WARN] MT5 not available; exit manager skipped.")
            else:
                rep = tm.manage()
                if rep.get("skipped"):
                    pass
                else:
                    errs = rep.get("errors", [])
                    print(f"[TM] positions={rep.get('positions')} sl_updates={rep.get('sl_updates')} exits={rep.get('exits')}")
                    for e in errs[:5]:
                        print(f"[TM][ERR] {e}")

        except Exception as e:
            print(f"[RUN_FOREVER][EXC] {e}")

        await asyncio.sleep(loop_seconds)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))