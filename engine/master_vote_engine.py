from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from engine.decision_adapter import get_decision_for_symbol
from engine.voters.voter_b1_core import vote_b1_core
from engine.voters.voter_trend_bias import vote_trend_bias
from engine.voters.voter_micro_timing import vote_micro_timing
from engine.voters.voter_h1_regime import vote_h1_regime


@dataclass
class MasterDecision:
    allow: bool
    direction: str
    score_gap: float
    reason: str
    meta: Dict[str, Any]


DEFAULT_MIN_AGREE = 2
NO_TIE = True

ENABLE_OVERRIDE = True
OVERRIDE_MIN_GAP = 0.50
OVERRIDE_MIN_H1_CONF = 0.995
OVERRIDE_REQUIRE_ALL = True

# ✅ your requested rule
IGNORE_MICRO_IF_GAP_GE = 1.20


def _safe_vote(v: Any) -> Dict[str, Any]:
    if isinstance(v, dict):
        v = dict(v)
        v.setdefault("name", "UNKNOWN")
        v.setdefault("allow", False)
        v.setdefault("direction", "NONE")
        v.setdefault("confidence", 0.0)
        v.setdefault("reason", "")
        v.setdefault("meta", {})
        v["direction"] = str(v.get("direction", "NONE")).upper()
        v["allow"] = bool(v.get("allow", False))
        try:
            v["confidence"] = float(v.get("confidence", 0.0) or 0.0)
        except Exception:
            v["confidence"] = 0.0
        if not isinstance(v.get("meta"), dict):
            v["meta"] = {}
        return v

    return {"name": "UNKNOWN", "allow": False, "direction": "NONE", "confidence": 0.0, "reason": "BAD_VOTE_TYPE", "meta": {}}


def _opp_dir(d: str) -> str:
    d = (d or "NONE").upper()
    if d == "LONG":
        return "SHORT"
    if d == "SHORT":
        return "LONG"
    return "NONE"


def _votes_brief(votes: List[Dict[str, Any]]) -> str:
    parts = []
    for v in votes:
        name = str(v.get("name", "UNKNOWN"))
        allow = "Y" if v.get("allow") else "N"
        d = str(v.get("direction", "NONE"))
        conf = float(v.get("confidence", 0.0) or 0.0)
        reason = str(v.get("reason", "")).replace("\n", " ").strip()
        if len(reason) > 90:
            reason = reason[:90] + "..."
        parts.append(f"{name}:{allow}:{d}:{conf:.3f}:{reason}")
    return " | ".join(parts)


def decide_with_votes(symbol: str, min_agree: int = DEFAULT_MIN_AGREE, no_tie: bool = NO_TIE) -> MasterDecision:
    dec = get_decision_for_symbol(symbol)

    base_gap = float(
        getattr(dec, "score_gap", None)
        or getattr(dec, "gap", None)
        or 0.0
    )

    votes: List[Dict[str, Any]] = []
    voter_fns = (
        lambda: vote_b1_core(dec),
        lambda: vote_trend_bias(dec),
        lambda: vote_micro_timing(dec),
        lambda: vote_h1_regime(dec),
    )

    for fn in voter_fns:
        try:
            votes.append(_safe_vote(fn()))
        except Exception as e:
            votes.append(_safe_vote({"name": "VOTER_ERROR", "allow": False, "direction": "NONE", "confidence": 0.0, "reason": f"VOTER_ERROR: {e}", "meta": {}}))

    b1 = next((v for v in votes if v.get("name") == "B1_CORE"), None)
    trend = next((v for v in votes if v.get("name") == "TREND_BIAS"), None)
    micro = next((v for v in votes if v.get("name") == "MICRO_TIMING"), None)
    h1 = next((v for v in votes if v.get("name") == "H1_REGIME"), None)

    b1_allow = bool(b1 and b1.get("allow"))
    b1_dir = (b1 or {}).get("direction", "NONE")
    b1_gap = float((b1 or {}).get("meta", {}).get("score_gap", base_gap) or base_gap)

    ignore_micro = (b1_gap >= IGNORE_MICRO_IF_GAP_GE)

    meta_common = {
        "symbol": symbol,
        "votes": votes,
        "votes_brief": _votes_brief(votes),
        "min_agree": int(min_agree),
        "ignore_micro": ignore_micro,
        "cfg": {
            "DEFAULT_MIN_AGREE": DEFAULT_MIN_AGREE,
            "NO_TIE": NO_TIE,
            "IGNORE_MICRO_IF_GAP_GE": IGNORE_MICRO_IF_GAP_GE,
            "ENABLE_OVERRIDE": ENABLE_OVERRIDE,
            "OVERRIDE_MIN_GAP": OVERRIDE_MIN_GAP,
            "OVERRIDE_MIN_H1_CONF": OVERRIDE_MIN_H1_CONF,
            "OVERRIDE_REQUIRE_ALL": OVERRIDE_REQUIRE_ALL,
        },
    }

    # ---------- B1 ALLOWS ----------
    if b1_allow and b1_dir in ("LONG", "SHORT"):
        confirms = [
            v for v in votes
            if v.get("name") != "B1_CORE"
            and v.get("allow")
            and v.get("direction") in ("LONG", "SHORT")
        ]

        # if ignore_micro, treat MICRO_TIMING as informational: remove from confirm/veto counts
        if ignore_micro:
            confirms = [v for v in confirms if v.get("name") != "MICRO_TIMING"]

        agree_votes = [v for v in confirms if v.get("direction") == b1_dir]
        opp_votes = [v for v in confirms if v.get("direction") == _opp_dir(b1_dir)]

        agree_n = len(agree_votes)
        opp_n = len(opp_votes)

        counts = {"AGREE": agree_n, "OPP": opp_n, "DIR": b1_dir}

        # veto only if not in high-gap ignore_micro mode
        if (not ignore_micro) and opp_n > 0 and agree_n < min_agree:
            return MasterDecision(False, "NONE", 0.0, f"CONFIRM_OPP_VETO base={b1_dir} agree={agree_n} opp={opp_n} need>={min_agree}", {**meta_common, "counts": counts})

        if no_tie and agree_n == opp_n and agree_n > 0:
            return MasterDecision(False, "NONE", 0.0, f"CONFIRM_TIE base={b1_dir} agree={agree_n} opp={opp_n}", {**meta_common, "counts": counts})

        if agree_n < min_agree:
            return MasterDecision(False, "NONE", 0.0, f"CONFIRM_FAIL base={b1_dir} need>={min_agree} got={agree_n} opp={opp_n}", {**meta_common, "counts": counts})

        return MasterDecision(True, b1_dir, b1_gap, f"PASS: B1 + confirms agree={agree_n} opp={opp_n} ignore_micro={ignore_micro}", {**meta_common, "counts": counts})

    # ---------- B1 BLOCKS: override ----------
    if ENABLE_OVERRIDE and h1 and trend and micro:
        h1_ok = (
            bool(h1.get("allow"))
            and h1.get("direction") in ("LONG", "SHORT")
            and float(h1.get("confidence", 0.0) or 0.0) >= OVERRIDE_MIN_H1_CONF
        )

        if h1_ok and b1_gap >= OVERRIDE_MIN_GAP:
            dir_target = h1.get("direction")
            trend_ok = bool(trend.get("allow")) and trend.get("direction") == dir_target

            # if gap is huge, micro is not required for override
            if b1_gap >= IGNORE_MICRO_IF_GAP_GE:
                micro_ok = True
            else:
                micro_ok = bool(micro.get("allow")) and micro.get("direction") == dir_target

            if (not OVERRIDE_REQUIRE_ALL) or (trend_ok and micro_ok):
                return MasterDecision(
                    True,
                    dir_target,
                    b1_gap,
                    f"OVERRIDE_PASS: B1 near-miss gap={b1_gap:.3f} and confirmations align ({dir_target})",
                    {**meta_common, "override": True, "override_checks": {"h1_ok": h1_ok, "trend_ok": trend_ok, "micro_ok": micro_ok}},
                )

    return MasterDecision(False, "NONE", 0.0, f"B1_GATE_FAIL: {(b1 or {}).get('reason','NO_B1_VOTE')}", meta_common)


def decide_with_vote(symbol: str, min_agree: int = DEFAULT_MIN_AGREE, no_tie: bool = NO_TIE) -> MasterDecision:
    return decide_with_votes(symbol, min_agree=min_agree, no_tie=no_tie)
