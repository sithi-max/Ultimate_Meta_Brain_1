from __future__ import annotations

from typing import Dict, List

from core.logging_utils import get_logger

_logger = get_logger(__name__)


def aggregate_signals(signals: List[Dict], ensemble_cfg: Dict) -> Dict:
    min_votes = ensemble_cfg.get("MIN_VOTING_BRAINS", 3)
    min_conf = ensemble_cfg.get("MIN_CONFIDENCE_FOR_TRADE", 65.0)

    reasons = []
    veto_confidence = 80.0
    for sig in signals:
        if "Brain_C" in sig.get("name", "") and sig.get("direction") == "flat" and sig.get("confidence", 0) >= veto_confidence:
            reasons.append("risk_veto")
            return {"direction": "flat", "confidence": sig.get("confidence", 100.0), "supporting_brains": ["Brain_C"], "reasons": reasons}

    buy_signals = [s for s in signals if s.get("direction") == "buy" and "Brain_C" not in s.get("name", "")]
    sell_signals = [s for s in signals if s.get("direction") == "sell" and "Brain_C" not in s.get("name", "")]

    if len(buy_signals) >= min_votes and len(sell_signals) >= min_votes:
        reasons.append("conflict_buy_sell")
        return {"direction": "flat", "confidence": 0.0, "supporting_brains": [], "reasons": reasons}

    if len(buy_signals) >= min_votes:
        avg_conf = sum(s.get("confidence", 0) for s in buy_signals) / len(buy_signals)
        if avg_conf >= min_conf:
            return {
                "direction": "buy",
                "confidence": avg_conf,
                "supporting_brains": [s["name"] for s in buy_signals],
                "reasons": ["buy_votes"],
            }
        reasons.append("buy_confidence_low")

    if len(sell_signals) >= min_votes:
        avg_conf = sum(s.get("confidence", 0) for s in sell_signals) / len(sell_signals)
        if avg_conf >= min_conf:
            return {
                "direction": "sell",
                "confidence": avg_conf,
                "supporting_brains": [s["name"] for s in sell_signals],
                "reasons": ["sell_votes"],
            }
        reasons.append("sell_confidence_low")

    reasons.append("insufficient_votes")
    return {"direction": "flat", "confidence": 0.0, "supporting_brains": [], "reasons": reasons}
