"""AAA 2027 Digital Human Pipeline — autonomous evaluation, orchestration, and certification harness."""

from __future__ import annotations

from moppet.aaa2027.state import (
    GOAL_DEPS,
    GOAL_ORDER,
    GOAL_TITLES,
    GoalRecord,
    RoadmapState,
    compute_pipeline_fingerprint,
    load_state,
    save_state_atomic,
    write_goal_report,
)

__all__ = [
    "GOAL_DEPS",
    "GOAL_ORDER",
    "GOAL_TITLES",
    "GoalRecord",
    "RoadmapState",
    "compute_pipeline_fingerprint",
    "load_state",
    "save_state_atomic",
    "write_goal_report",
]
