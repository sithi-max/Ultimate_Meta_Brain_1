from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

# ---------------------------------------------------------
# Ensure imports work for src/ layout (adds PROJECT_ROOT and PROJECT_ROOT/src)
# ---------------------------------------------------------
THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parents[1]          # .../Ultimate_Meta_Brain/Ultimate_Meta_Brain
SRC_DIR = PROJECT_ROOT / "src"

for p in (str(PROJECT_ROOT), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)


def _import_meta_brain():
    """
    Your repo uses src/umb/meta_brain
    """
    from umb.meta_brain.schema import GoalSpec, BrainState
    from umb.meta_brain.orchestrator import run_orchestrator
    from umb.meta_brain.observability import Observability
    from umb.meta_brain.memory_vault import MemoryVault
    return GoalSpec, BrainState, run_orchestrator, Observability, MemoryVault


GoalSpec, BrainState, run_orchestrator, Observability, MemoryVault = _import_meta_brain()


def _import_live_adapter():
    from live.execution_adapter import ExecAdapterConfig, build_trade_plan, place_orders
    return ExecAdapterConfig, build_trade_plan, place_orders


ExecAdapterConfig, build_trade_plan, place_orders = _import_live_adapter()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _try_get_log_event_fn():
    try:
        from journal.logger import log_event
        return log_event
    except Exception:
        return None


def _extract_decisions_and_exec_gate(state: Any) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    decisions: List[Dict[str, Any]] = []
    exec_gate_rows: List[Dict[str, Any]] = []

    for n in state.graph.nodes.values():
        title = (n.title or "").lower()
        if title.startswith("decide trades"):
            decisions = (n.meta or {}).get("decisions", []) or []
        elif title.startswith("validate execution"):
            exec_gate_rows = (n.meta or {}).get("exec_gate", []) or []

    return decisions, exec_gate_rows


def _print_header():
    print("=" * 52)
    print("ULTIMATE META BRAIN — LIVE META RUN")
    print(f"UTC: {_utc_now()}")
    print("=" * 52)


def _print_plan(intents: List[Dict[str, Any]], blocks: Dict[str, str]) -> None:
    print("\n================= LIVE TRADE PLAN =================")
    if blocks:
        print("\nBLOCKED (session/memory/spread):")
        for sym, reason in sorted(blocks.items()):
            if sym:
                print(f"  - {sym}: {reason}")

    if not intents:
        print("\nNo order intents produced (SAFE).")
        print("===================================================\n")
        return

    print("\nINTENTS:")
    print("SYMBOL | DIR | LOT | GAP | NOTE")
    print("-" * 100)
    for it in intents:
        sym = it.get("symbol", "")
        direction = it.get("direction", "")
        lot = it.get("lot", "")
        gap = it.get("score_gap", "")
        note = (it.get("note", "") or "").replace("\n", " ").strip()
        if len(note) > 140:
            note = note[:140] + "..."
        print(f"{sym} | {direction} | {lot} | {gap} | {note}")
    print("-" * 100)
    print(f"Total intents: {len(intents)}")
    print("===================================================\n")


async def run_once_async() -> Dict[str, Any]:
    """
    One cycle:
      - run meta brain
      - build plan
      - place orders (DRY unless LIVE_TRADING=1)
    Returns structured info for run_forever loop.
    """
    _print_header()

    constraints = [
        "Must use a DAG scheduler (not a linear chain).",
        "Must enforce a reviewer gate that can BLOCK.",
        "Must compact state (no full-history dumping).",
    ]

    goal = GoalSpec(
        objective="Run meta_brain on all configured symbols, validate execution readiness, and produce a safe live trade plan.",
        constraints=constraints,
        must_not=[],
        success_criteria=[
            "Meta brain output passes reviewer gate",
            "Exec gate produces exec-ready rows",
            "Trade plan built with session + memory filters",
            "Orders are DRY_RUN unless LIVE_TRADING=1",
        ],
        domain="trading",
        project="Ultimate_Meta_Brain",
    )

    state = BrainState(goal=goal)

    log_event_fn = _try_get_log_event_fn()
    obs = Observability(log_event_fn=log_event_fn, enable_jsonl=True)
    vault = MemoryVault(path="journal/memory_vault.jsonl")

    final_text = await run_orchestrator(state, obs=obs, vault=vault)

    print("\n================= META_BRAIN OUTPUT =================\n")
    print(final_text)
    print("\n=====================================================\n")

    decisions, exec_gate_rows = _extract_decisions_and_exec_gate(state)

    cfg = ExecAdapterConfig(dry_run=(os.environ.get("LIVE_TRADING", "0") != "1"))

    intents, blocks = build_trade_plan(
        decisions=decisions,
        exec_gate_rows=exec_gate_rows,
        cfg=cfg,
    )

    _print_plan(intents, blocks)

    if os.environ.get("LIVE_TRADING", "0") == "1":
        print("[LIVE] Attempting to place orders (LIVE_TRADING=1).")

    results = place_orders(intents, cfg=cfg)

    print("================= EXECUTION RESULT =================")
    for r in results:
        sym = r.get("symbol", "")
        ok = bool(r.get("ok", False))
        dry = bool(r.get("dry_run", False))
        direction = r.get("direction", "")
        lot = r.get("lot", "")
        err = r.get("error", "")
        extra = ""
        if not dry and ok:
            extra = f" retcode={r.get('retcode')} order={r.get('order')} deal={r.get('deal')}"
        print(f"{sym} | ok={ok} | dry_run={dry} | dir={direction} | lot={lot} | {err}{extra}")
    print("====================================================\n")

    return {
        "intents": intents,
        "blocks": blocks,
        "results": results,
        "final_text": final_text,
    }


def main() -> int:
    asyncio.run(run_once_async())
    print("Log written to: journal/events.csv (if journal.logger.log_event exists)")
    print("Vault written to: journal/memory_vault.jsonl")
    print("Meta logs written to: runtime/meta_brain_logs/<run_id>.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())