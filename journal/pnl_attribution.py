from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, Optional


@dataclass
class PnLAttribution:
    ticket: int
    symbol: str
    pnl: float
    node_id: str
    agent_type: str
    meta: Dict[str, Any]


def build_attribution(*, ticket: int, symbol: str, pnl: float, decision_node_id: str, agent_type: str, meta: Dict[str, Any] | None = None) -> PnLAttribution:
    return PnLAttribution(
        ticket=int(ticket),
        symbol=str(symbol),
        pnl=float(pnl),
        node_id=str(decision_node_id),
        agent_type=str(agent_type),
        meta=meta or {},
    )


def attribution_to_row(a: PnLAttribution) -> Dict[str, Any]:
    return {
        "event_type": "PNL_ATTRIBUTION",
        "symbol": a.symbol,
        "direction": "",
        "allow": True,
        "score_gap": "",
        "reason": f"ticket={a.ticket} pnl={a.pnl:.2f} node={a.node_id} agent={a.agent_type}",
        "usd_exposure": "",
        "daily_loss": "",
        "trades_today_symbol": "",
        "trades_today_total": "",
        "counts_json": "",
        "votes_brief": "",
        "meta_json": {
            "ticket": a.ticket,
            "pnl": a.pnl,
            "node_id": a.node_id,
            "agent_type": a.agent_type,
            "meta": a.meta,
        },
    }
