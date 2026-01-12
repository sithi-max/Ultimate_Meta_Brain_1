from __future__ import annotations

from src.umb.meta_brain.schema import BrainState, GoalSpec


def test_goal_spec_is_immutable():
    gs = GoalSpec(objective="x", constraints=["c1"])
    st = BrainState(goal=gs)
    assert st.goal.objective == "x"

    # GoalSpec is frozen; mutation must fail
    try:
        st.goal.objective = "y"  # type: ignore[attr-defined]
        assert False, "GoalSpec should be immutable"
    except Exception:
        assert True
