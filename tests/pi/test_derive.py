"""The derivation ladder of from-db.ts, case by case."""

from __future__ import annotations

from typing import Any

from gsd_langgraph.pi.derive import derive_position
from gsd_langgraph.pi.state import Gate, Milestone, PiRows, Slice, apply_ops, gate_key, patch, put, set_meta


def test_no_milestones() -> None:
    pos = derive_position(PiRows())
    assert pos.phase == "pre-planning" and pos.next_action == "No milestones found. Run /gsd to create one."


def test_milestone_without_slices_and_draft() -> None:
    rows = apply_ops(PiRows(), [put("milestones", "M001", Milestone(id="M001"))])
    assert derive_position(rows).phase == "pre-planning"
    rows = apply_ops(
        rows,
        [
            put(
                "artifacts",
                "M001/CONTEXT-DRAFT",
                {"milestone_id": "M001", "artifact_type": "CONTEXT-DRAFT", "path": "x", "content": "draft"},
            )
        ],
    )
    assert derive_position(rows).phase == "needs-discussion"


def test_ladder(rows_with: Any) -> None:
    rows = rows_with(tasks=0)
    assert derive_position(rows).phase == "planning"
    rows = apply_ops(rows, [patch("slices", "M001/S01", is_sketch=True)])
    assert derive_position(rows).phase == "refining"
    rows = rows_with(tasks=2)
    pos = derive_position(rows)
    assert (pos.phase, pos.task) == ("executing", "T01")
    gated = apply_ops(
        rows,
        [
            put(
                "gates",
                gate_key("M001", "S01", "Q3"),
                Gate(milestone_id="M001", slice_id="S01", gate_id="Q3"),
            )
        ],
    )
    assert derive_position(gated).phase == "evaluating-gates"
    q8 = apply_ops(
        rows,
        [
            put(
                "gates",
                gate_key("M001", "S01", "Q8"),
                Gate(milestone_id="M001", slice_id="S01", gate_id="Q8"),
            )
        ],
    )
    assert derive_position(q8).phase == "executing"  # Q8 belongs to complete-slice and never blocks execution
    blocker = apply_ops(rows, [patch("tasks", "M001/S01/T01", status="complete", blocker_discovered=True)])
    assert derive_position(blocker).phase == "replanning-slice"
    replanned = apply_ops(blocker, [patch("slices", "M001/S01", replan_history=[{"blockerTaskId": "T01"}])])
    assert derive_position(replanned).phase == "executing"
    surface = apply_ops(
        rows,
        [
            patch(
                "tasks",
                "M001/S01/T01",
                status="complete",
                blocker_discovered=True,
                blocker_source="out-of-surface-tool",
            )
        ],
    )
    assert derive_position(surface).phase == "escalating-task"
    esc = apply_ops(
        rows,
        [patch("tasks", "M001/S01/T01", status="complete", escalation={"question": "q", "pending": True})],
    )
    assert derive_position(esc).phase == "escalating-task"
    done = rows_with(tasks=2, task_done=[True, True])
    assert derive_position(done).phase == "summarizing"


def test_milestone_end(rows_with: Any) -> None:
    rows = rows_with(tasks=1, task_done=[True], slice_done=True)
    assert derive_position(rows).phase == "validating-milestone"
    for verdict, phase in (
        ("needs-attention", "blocked"),
        ("needs-remediation", "blocked"),
        ("pass", "completing-milestone"),
    ):
        v = apply_ops(rows, [patch("milestones", "M001", validation={"verdict": verdict})])
        assert derive_position(v).phase == phase
    closed = apply_ops(
        rows, [patch("milestones", "M001", closed=True, status="complete", validation={"verdict": "pass"})]
    )
    assert derive_position(closed).phase == "complete"


def test_dependencies_between_slices_and_milestones(rows_with: Any) -> None:
    rows = apply_ops(
        rows_with(tasks=0),
        [
            put("slices", "M001/S02", Slice(milestone_id="M001", id="S02", depends=["S03"])),
            put("slices", "M001/S03", Slice(milestone_id="M001", id="S03", depends=["S02"])),
            set_meta("slice_order/M001", ["S02", "S03", "S01"]),
        ],
    )
    assert derive_position(rows).slice == "S01"
    two = apply_ops(
        PiRows(),
        [
            put("milestones", "M001", Milestone(id="M001", depends_on=["M002"])),
            put("milestones", "M002", Milestone(id="M002", depends_on=["M001"])),
        ],
    )
    assert derive_position(two).phase == "blocked"
