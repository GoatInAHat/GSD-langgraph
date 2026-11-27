"""The tasks of reactive-execute: execute-task's points and the commit of each task's isolated work."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from gsd_langgraph import Contribution, Gate, GateVerdict, GitWorktreeFactory, HookRegistry
from gsd_langgraph.pi import build_unit_graph
from gsd_langgraph.pi.state import PiRows, UnitRequest
from gsd_langgraph.testing import says, tool_call

from .test_caller_calls import git, init_repo

RULE = "Every task names its tests."
FINDING = "acceptance: T02.txt must say T02 twice"
UNIT = UnitRequest(
    unit_type="reactive-execute",
    unit_id="M001/S01/reactive+T01,T02",
    milestone="M001",
    slice="S01",
    params={"tasks": ["T01", "T02"]},
)


def executor(messages: Any) -> Any:
    human = next(m for m in messages if getattr(m, "type", "") == "human")
    tid = "T01" if 'Execute Task T01 ("' in str(human.content) else "T02"
    results = sum(1 for m in messages if getattr(m, "type", "") == "tool")
    if results == 0:
        return tool_call("bash", command=f"echo {tid} > {tid}.txt")
    if results == 1:
        return tool_call(
            "gsd_task_complete",
            milestoneId="M001",
            sliceId="S01",
            taskId=tid,
            oneLiner=f"wrote {tid}.txt",
            narrative="n",
            verification="ok",
        )
    return says(f"Task {tid} closeout submitted.")


async def run(ws: Any, pictx: Any, rows: PiRows, hooks: HookRegistry) -> tuple[Any, dict[str, Any]]:
    ctx = pictx(ws, {"pi:execute-task": [executor] * 6}, hooks=hooks, workspaces=GitWorktreeFactory())
    graph = build_unit_graph("reactive-execute", checkpointer=InMemorySaver())
    cfg: Any = {"configurable": {"thread_id": "rx"}}
    await graph.ainvoke({"rows": rows, "unit": UNIT}, cfg, context=ctx)
    return ctx, (await graph.aget_state(cfg)).values


async def test_each_task_has_execute_tasks_points_and_its_work_survives_integration(
    ws: Any, pictx: Any, rows_with: Any
) -> None:
    init_repo(ws.root)
    seen: list[tuple[str, str, bool]] = []

    async def acceptance(hook_input: Any, runtime: Any) -> GateVerdict:
        unit = hook_input.state["unit"]
        root = Path(runtime.context.workspace.root)
        seen.append((unit.task, root.name, (root / f"{unit.task}.txt").exists()))
        return GateVerdict("pass")

    hooks = (
        HookRegistry.empty()
        .register("unit:execute-task:pre", Contribution(name="rule", into="pi:execute-task", text=RULE))
        .register("unit:execute-task:post", Gate(name="acceptance", check=acceptance))
    )
    ctx, out = await run(ws, pictx, rows_with(tasks=2), hooks)
    assert sorted(seen) == [("T01", "M001-S01-T01", True), ("T02", "M001-S01-T02", True)]
    systems = [str(call[0].content) for call in ctx.models.for_role("pi:execute-task").calls]
    assert systems and all(RULE in s for s in systems)
    assert (ws.root / "T01.txt").read_text() == "T01\n" and (ws.root / "T02.txt").read_text() == "T02\n"
    subjects = git(ws.root, "log", "--format=%s").splitlines()
    assert "feat: wrote T01.txt" in subjects and "feat: wrote T02.txt" in subjects
    assert all(t.done for t in out["rows"].slice_tasks("M001", "S01"))
    assert out["unit_outcome"]["failed"] == [] and "blocked" not in out["unit_outcome"]


async def test_a_retry_gate_sends_one_task_back_and_its_work_is_kept(
    ws: Any, pictx: Any, rows_with: Any
) -> None:
    init_repo(ws.root)

    async def acceptance(hook_input: Any, runtime: Any) -> GateVerdict:
        if hook_input.state["unit"].task == "T02":
            return GateVerdict("block", FINDING, {"retry": True})
        return GateVerdict("pass")

    hooks = HookRegistry.empty().register("unit:execute-task:post", Gate(name="acceptance", check=acceptance))
    _ctx, out = await run(ws, pictx, rows_with(tasks=2), hooks)
    rows: PiRows = out["rows"]
    assert rows.tasks["M001/S01/T01"].done and rows.tasks["M001/S01/T02"].status == "pending"
    assert rows.meta["retry/execute-task/M001/S01"] == "T02"
    assert rows.meta["retry/verification/M001/S01/T02"] == {"failureContext": FINDING, "attempt": 1}
    assert rows.counters["verification_retries:M001/S01/T02"] == 1
    assert out["unit_outcome"]["failed"] == [] and "blocked" not in out["unit_outcome"]
    assert (ws.root / "T02.txt").exists()


async def test_a_gate_without_retry_on_a_task_pauses_the_loop_after_the_integration(
    ws: Any, pictx: Any, rows_with: Any
) -> None:
    init_repo(ws.root)

    async def manual(hook_input: Any, runtime: Any) -> GateVerdict:
        return (
            GateVerdict("block", "manual review")
            if hook_input.state["unit"].task == "T01"
            else GateVerdict("pass")
        )

    hooks = HookRegistry.empty().register("unit:execute-task:post", Gate(name="manual", check=manual))
    _ctx, out = await run(ws, pictx, rows_with(tasks=2), hooks)
    assert out["unit_outcome"]["blocked"]["message"] == "manual review"
    assert (ws.root / "T01.txt").exists() and (ws.root / "T02.txt").exists()


async def test_a_refused_commit_sends_the_task_back_with_the_hooks_output(
    ws: Any, pictx: Any, rows_with: Any
) -> None:
    init_repo(ws.root)
    hook = ws.root / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\necho 'lint failed: trailing space' >&2\nexit 1\n")
    hook.chmod(0o755)
    _ctx, out = await run(ws, pictx, rows_with(tasks=2), HookRegistry.empty())
    rows: PiRows = out["rows"]
    for tid in ("T01", "T02"):
        assert rows.tasks[f"M001/S01/{tid}"].status == "pending"
        context = rows.meta[f"retry/verification/M001/S01/{tid}"]["failureContext"]
        assert context.startswith("Git commit failed after task verification.") and "lint failed" in context
        assert rows.counters[f"git_commit_retries:M001/S01/{tid}"] == 1
    assert out["unit_outcome"]["failed"] == []
    assert "gsd/M001-S01-T01" not in git(ws.root, "branch", "--list")
