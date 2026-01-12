from __future__ import annotations

from src.umb.meta_brain.orchestrator import run
from src.umb.meta_brain.schema import GoalSpec


def test_acceptance_constraints_echo():
    goal = GoalSpec(
        objective="test",
        constraints=["Must enforce reviewer gate", "Must use DAG scheduler"],
        must_not=[],
        success_criteria=[],
    )
    out = run(goal)
    assert "Key constraints" in out
    assert "Must enforce reviewer gate" in out


def test_conflict_injection_is_detected_by_must_not():
    goal = GoalSpec(
        objective="test",
        constraints=["Must do X"],
        must_not=["do X"],  # conflicting on purpose
        success_criteria=[],
    )
    out = run(goal)
    assert out.startswith("[REVIEW:ReviewVerdict.STOP]") or "VIOLATES_MUST_NOT" in out
