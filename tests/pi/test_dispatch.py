"""The dispatch table: first match in upstream's order, the projection heal, the closeout preflight, `complete`."""

from __future__ import annotations

from typing import Any

from gsd_langgraph.config import PiConfig
from gsd_langgraph.pi.derive import derive_position
from gsd_langgraph.pi.dispatch import (
    RULES,
    Dispatch,
    DispatchContext,
    Heal,
    Skip,
    Stop,
    closeout_preflight,
    dispatch,
)
from gsd_langgraph.pi.render import write_projection
from gsd_langgraph.pi.state import Gate, Milestone, Override, PiRows, apply_ops, gate_key, patch, put
from gsd_langgraph.testing import git_init


async def decide(rows: PiRows, ws: Any, config: PiConfig | None = None) -> Any:
    return await dispatch(DispatchContext(derive_position(rows), rows, config or PiConfig(), ws))


def test_rule_order_is_upstreams() -> None:
    names = [n for n, _ in RULES]
    order = [
        "escalating-task",
        "rewrite-docs",
        "commit repair",
        "summarizing",
        "run-uat",
        "reassess-roadmap",
        "needs-discussion",
        "workflow-preferences",
        "discuss-project",
        "discuss-requirements",
        "research-project",
        "pre-planning (no context)",
        "pre-planning (no research)",
        "pre-planning (has research)",
        "require_slice_discussion",
        "parallel-research-slices",
        "planning (no research) → research-slice",
        "refining",
        "planning → plan-slice",
        "plan-slice / refine-slice",
        "gate-evaluate",
        "replan-slice",
        "replan-task",
        "remediation-task",
        "reactive-execute",
        "render missing plan projection",
        "executing → execute-task",
        "validate-milestone",
        "completing-milestone",
        "complete → stop",
    ]
    positions = [next(i for i, n in enumerate(names) if fragment in n) for fragment in order]
    assert positions == sorted(positions)


async def test_pre_planning_chain(ws: Any) -> None:
    rows = apply_ops(PiRows(), [put("milestones", "M001", Milestone(id="M001", title="Hi"))])
    d = await decide(rows, ws)
    assert isinstance(d, Dispatch) and d.unit.unit_type == "discuss-milestone"
    rows = apply_ops(
        rows,
        [
            put(
                "artifacts",
                "M001/CONTEXT",
                {"milestone_id": "M001", "artifact_type": "CONTEXT", "path": "p", "content": "c"},
            )
        ],
    )
    d = await decide(rows, ws)
    assert d.unit.unit_type == "research-milestone"
    d = await decide(rows, ws, PiConfig.from_mapping({"phases": {"skip_research": True}}))
    assert d.unit.unit_type == "plan-milestone"


async def test_planning_research_and_gates(ws: Any, rows_with: Any) -> None:
    rows = rows_with(tasks=0)
    assert (await decide(rows, ws)).unit.unit_type == "research-slice"
    skip = PiConfig.from_mapping({"phases": {"skip_research": True}})
    assert (await decide(rows, ws, skip)).unit.unit_type == "plan-slice"
    gated = apply_ops(
        rows_with(tasks=1),
        [
            put(
                "gates",
                gate_key("M001", "S01", "Q3"),
                Gate(milestone_id="M001", slice_id="S01", gate_id="Q3"),
            )
        ],
    )
    d = await decide(gated, ws, skip)
    assert isinstance(d, Skip) and d.ops[0]["row"]["verdict"] == "omitted"  # gate evaluation off: omitted
    on = PiConfig.from_mapping({"gate_evaluation": {"enabled": True}})
    d = await decide(gated, ws, on)
    assert (
        isinstance(d, Dispatch) and d.unit.unit_type == "gate-evaluate" and d.unit.params["gates"] == ["Q3"]
    )


async def test_projection_heal_then_execute(ws: Any, rows_with: Any) -> None:
    rows = rows_with(tasks=1)
    d = await decide(rows, ws)
    assert isinstance(d, Heal) and (d.milestone, d.slice) == ("M001", "S01")
    await write_projection(ws, None, rows)
    d = await decide(rows, ws)
    assert isinstance(d, Dispatch) and d.unit.unit_type == "execute-task" and d.unit.task == "T01"


async def test_reactive_execute_selects_independent_ready_tasks(ws: Any, rows_with: Any) -> None:
    rows = rows_with(tasks=3)
    await write_projection(ws, None, rows)
    d = await decide(rows, ws)
    assert d.unit.unit_type == "reactive-execute" and d.unit.params["tasks"] == ["T01", "T02"]
    off = PiConfig.from_mapping({"reactive_execution": {"enabled": False}})
    assert (await decide(rows, ws, off)).unit.unit_type == "execute-task"


async def test_override_rewrite_gate_and_cap(ws: Any, rows_with: Any) -> None:
    rows = apply_ops(
        rows_with(tasks=1), [put("overrides", "OVR-001", Override(id="OVR-001", content="use sqlite"))]
    )
    d = await decide(rows, ws)
    assert d.unit.unit_type == "rewrite-docs"
    capped = apply_ops(rows, [{"op": "add", "table": "counters", "key": "rewrite:", "delta": 3}])
    d = await decide(capped, ws)
    assert isinstance(d, Skip) and d.ops[0]["fields"]["resolved"] is True


async def test_summarizing_validation_and_waiver(ws: Any, rows_with: Any) -> None:
    rows = rows_with(tasks=1, task_done=[True])
    assert (await decide(rows, ws)).unit.unit_type == "complete-slice"
    done = rows_with(tasks=1, task_done=[True], slice_done=True)
    assert (await decide(done, ws)).unit.unit_type == "validate-milestone"
    waived = await decide(done, ws, PiConfig.from_mapping({"phases": {"skip_milestone_validation": True}}))
    assert isinstance(waived, Skip)


async def test_complete_rule(ws: Any, rows_with: Any) -> None:
    rows = apply_ops(
        rows_with(tasks=1, task_done=[True], slice_done=True),
        [patch("milestones", "M001", validation={"verdict": "pass"})],
    )
    d = await decide(rows, ws)
    assert isinstance(d, Dispatch) and d.unit.unit_type == "complete-milestone"
    closed = apply_ops(rows, [patch("milestones", "M001", closed=True, status="complete")])
    d = await decide(closed, ws)
    assert isinstance(d, Stop) and d.final and d.reason == "All milestones complete."
    # closed but proof fails: a slice reopened after closure
    reopened = apply_ops(closed, [patch("slices", "M001/S01", status="pending")])
    pos = derive_position(reopened)
    d = await dispatch(
        DispatchContext(pos.model_copy(update={"phase": "complete"}), reopened, PiConfig(), ws)
    )
    assert isinstance(d, Stop) and "closeout proof failed" in d.reason


async def test_closeout_preflight(tmp_path: Any) -> None:
    from gsd_langgraph import LocalWorkspace

    root = tmp_path / "repo"
    root.mkdir()
    git_init(root)
    ws = LocalWorkspace(root)
    assert await closeout_preflight(ws, "M001") is None  # clean tree
    (root / "pending.txt").write_text("x")
    assert await closeout_preflight(ws, "M001") is None  # pending changes are committed
    assert (await ws.run("git status --porcelain")).stdout.strip() == ""
    assert (
        "pre-completion" in (await ws.run("git log -1 --format=%s")).stdout
        or "closeout" in (await ws.run("git log -1 --format=%s")).stdout
    )
    # an unmerged path stops the closeout
    await ws.run("git checkout -q -b other && echo a > c.txt && git add c.txt && git commit -qm a")
    await ws.run("git checkout -q - && echo b > c.txt && git add c.txt && git commit -qm b")
    await ws.run("git merge other -q")
    stop = await closeout_preflight(ws, "M001")
    assert isinstance(stop, Stop) and "unresolved Git conflicts detected in c.txt" in stop.reason


async def test_require_slice_discussion_stops_with_a_question(ws: Any, rows_with: Any) -> None:
    rows = rows_with(tasks=0)
    config = PiConfig.from_mapping({"phases": {"require_slice_discussion": True, "skip_research": True}})
    d = await decide(rows, ws, config)
    assert (
        isinstance(d, Stop)
        and d.question == "pi.slice_discussion"
        and "requires discussion before planning" in d.reason
    )
