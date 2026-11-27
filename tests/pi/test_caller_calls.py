"""The calls a caller of the gsd-pi edition makes: the unit commit, a further milestone, re-validation, park."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from gsd_langgraph import Gate, GateVerdict, HookRegistry, LocalWorkspace
from gsd_langgraph.pi import (
    CALLER_RETRY_UNITS,
    LIFECYCLE_ONLY_UNITS,
    build_auto_graph,
    commit_unit_work,
    derive_position,
    milestone_complete,
    milestone_order,
    park_milestone,
    unit_commit_message,
    unpark_milestone,
    validation_verdict,
)
from gsd_langgraph.pi.state import PiRows, UnitRequest, apply_ops, patch
from gsd_langgraph.serde import serializer
from gsd_langgraph.testing import says, tool_call

from .test_auto_whole import CONFIG, SPEC, scripts

SPEC2 = "Add a second greeting that writes bye.txt."
FINDING = "acceptance: hello.txt must end with a newline"
LONG = {"recursion_limit": 10_000}


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout


def init_repo(root: Path) -> None:
    for args in (("init", "-q"), ("config", "user.email", "t@example.com"), ("config", "user.name", "t")):
        git(root, *args)
    (root / "README.md").write_text("x\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "init")


def renamed(script: dict[str, list[Any]], old: str, new: str) -> dict[str, list[Any]]:
    def swap(value: Any) -> Any:
        if isinstance(value, str):
            return value.replace(old, new)
        if isinstance(value, list):
            return [swap(v) for v in value]
        if isinstance(value, dict):
            return {k: swap(v) for k, v in value.items()}
        return value

    def turn(message: AIMessage) -> AIMessage:
        if message.tool_calls:
            call = message.tool_calls[0]
            return tool_call(call["name"], **swap(call["args"]))
        return says(swap(str(message.content)))

    return {role: [turn(m) for m in turns] for role, turns in script.items()}


def joined(*parts: dict[str, list[Any]]) -> dict[str, list[Any]]:
    return {role: [t for part in parts for t in part.get(role, [])] for role in {r for p in parts for r in p}}


def thread(name: str) -> Any:
    return {"configurable": {"thread_id": name}, **LONG}


def test_the_commit_message_of_a_unit_is_the_loops(rows_with: Any) -> None:
    rows = rows_with(tasks=1, task_done=[True])
    plan = UnitRequest(unit_type="plan-slice", unit_id="M001/S01", milestone="M001", slice="S01")
    other = UnitRequest(unit_type="rewrite-docs", unit_id="M001", milestone="M001")
    assert unit_commit_message(rows, other) == "chore: auto-commit after rewrite-docs\n\nGSD-Unit: M001"
    task = UnitRequest(
        unit_type="execute-task", unit_id="M001/S01/T01", milestone="M001", slice="S01", task="T01"
    )
    assert unit_commit_message(rows, task).startswith("feat: task 1\n\n")
    assert unit_commit_message(rows, task).endswith("GSD-Task: S01/T01")
    assert "plan-slice" in LIFECYCLE_ONLY_UNITS and "execute-task" not in LIFECYCLE_ONLY_UNITS
    assert plan.unit_type in LIFECYCLE_ONLY_UNITS


async def test_commit_unit_work_commits_nothing_without_git_or_for_a_lifecycle_unit(
    tmp_path: Path, rows_with: Any
) -> None:
    rows = rows_with(tasks=1, task_done=[True])
    task = UnitRequest(
        unit_type="execute-task", unit_id="M001/S01/T01", milestone="M001", slice="S01", task="T01"
    )
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "a.txt").write_text("a\n")
    assert await commit_unit_work(task, rows, _NoGit(LocalWorkspace(plain))) is None
    repo = tmp_path / "repo"
    repo.mkdir()
    init_repo(repo)
    (repo / "a.txt").write_text("a\n")
    plan = UnitRequest(unit_type="plan-slice", unit_id="M001/S01", milestone="M001", slice="S01")
    assert await commit_unit_work(plan, rows, LocalWorkspace(repo)) is None
    sha = await commit_unit_work(task, rows, LocalWorkspace(repo))
    assert sha and git(repo, "log", "-1", "--format=%H").strip().startswith(sha[:7])
    assert await commit_unit_work(task, rows, LocalWorkspace(repo)) is None


class _NoGit:
    """A workspace with only the core methods."""

    def __init__(self, inner: LocalWorkspace) -> None:
        self._inner = inner

    @property
    def id(self) -> str:
        return self._inner.id

    async def read_text(self, path: str) -> str:
        return await self._inner.read_text(path)

    async def write_text(self, path: str, content: str) -> None:
        await self._inner.write_text(path, content)

    async def exists(self, path: str) -> bool:
        return await self._inner.exists(path)

    async def glob(self, pattern: str) -> list[str]:
        return await self._inner.glob(pattern)

    async def remove(self, path: str) -> None:
        await self._inner.remove(path)

    async def run(self, command: str, **kw: Any) -> Any:
        return await self._inner.run(command, **kw)


async def test_a_gate_commits_the_units_work_with_the_loops_message_and_judges_it(
    ws: Any, pictx: Any
) -> None:
    init_repo(ws.root)
    seen: list[tuple[str | None, str, str]] = []

    async def acceptance(hook_input: Any, runtime: Any) -> GateVerdict:
        state = hook_input.state
        sha = await commit_unit_work(
            state["unit"], state["rows"], runtime.context.workspace, runtime.context.prompts
        )
        seen.append(
            (
                sha,
                git(ws.root, "status", "--porcelain", "--", "hello.txt"),
                git(ws.root, "log", "-1", "--format=%s"),
            )
        )
        return GateVerdict("pass")

    hooks = HookRegistry.default().register(
        "unit:execute-task:post", Gate(name="acceptance", check=acceptance)
    )
    ctx = pictx(ws, scripts(), pi_config=CONFIG, hooks=hooks)
    graph = build_auto_graph(checkpointer=InMemorySaver(serde=serializer()))
    out = await graph.ainvoke({"spec": SPEC}, thread("commit"), context=ctx, durability="sync")
    assert out["stopped_reason"] == "All milestones complete."
    [(sha, status, subject)] = seen
    assert sha and status == "" and subject.strip() == "feat: wrote hello.txt"
    assert git(ws.root, "log", "--format=%s").splitlines().count("feat: wrote hello.txt") == 1


async def test_a_further_milestone_starts_from_a_specification(ws: Any, pictx: Any) -> None:
    ctx = pictx(ws, joined(scripts(), renamed(scripts(), "M001", "M002")), pi_config=CONFIG)
    graph = build_auto_graph(checkpointer=InMemorySaver(serde=serializer()))
    cfg = thread("further")
    out = await graph.ainvoke({"spec": SPEC}, cfg, context=ctx, durability="sync")
    assert out["stopped_reason"] == "All milestones complete."
    out = await graph.ainvoke({"spec": SPEC2, "new_milestone": True}, cfg, context=ctx, durability="sync")
    assert out["stopped_reason"] == "All milestones complete."
    rows: PiRows = out["rows"]
    assert [m.id for m in milestone_order(rows)] == ["M001", "M002"]
    assert all(milestone_complete(m) for m in rows.milestones.values())
    turns = len(scripts()["pi:discuss-headless"])
    second = str(ctx.models.for_role("pi:discuss-headless").calls[turns][1].content)
    assert SPEC2 in second and SPEC not in second and "M002" in second
    for role, model in ctx.models.roles.items():
        assert model.remaining == 0, role
    out = await graph.ainvoke({"captures": []}, cfg, context=ctx, durability="sync")
    assert out["stopped_reason"] == "All milestones complete." and set(out["rows"].milestones) == {
        "M001",
        "M002",
    }
    with pytest.raises(ValueError, match="new_milestone needs"):
        await graph.ainvoke({"new_milestone": True}, cfg, context=ctx, durability="sync")


async def test_the_owners_re_validation_reads_the_lowered_validation_with_the_finding(
    ws: Any, pictx: Any
) -> None:
    verdicts = [GateVerdict("block", FINDING, {"retry": True})]

    async def acceptance(hook_input: Any, runtime: Any) -> GateVerdict:
        return verdicts.pop(0) if verdicts else GateVerdict("pass")

    hooks = HookRegistry.default().register(
        "unit:validate-milestone:post", Gate(name="acceptance", check=acceptance)
    )
    script = scripts()
    script["pi:reviewer"] = script["pi:reviewer"] * 2
    script["pi:validate-milestone"] = script["pi:validate-milestone"] * 2
    ctx = pictx(ws, script, pi_config=CONFIG, hooks=hooks)
    graph = build_auto_graph(checkpointer=InMemorySaver(serde=serializer()))
    cfg = thread("revalidate")
    out = await graph.ainvoke({"spec": SPEC}, cfg, context=ctx, durability="sync")
    assert out["__interrupt__"][0].value["text"].startswith("Resolve M001 remediation before proceeding.")
    out = await graph.ainvoke({"validate_milestone": "M001"}, cfg, context=ctx, durability="sync")
    assert out["stopped_reason"] == "All milestones complete."
    synthesis = str(ctx.models.for_role("pi:validate-milestone").calls[-2][1].content)
    assert not synthesis.startswith("**VERIFICATION FAILED")
    assert "### Previous Validation (re-validation round 1)" in synthesis and FINDING in synthesis
    rows: PiRows = out["rows"]
    assert validation_verdict(rows.milestones["M001"]) == "pass"
    assert rows.meta.get("retry/unit/validate-milestone/M001") is None
    assert not rows.counters.get("verification_retries:M001")


async def test_re_validation_names_the_active_milestone_or_refuses_an_unknown_one(
    ws: Any, pictx: Any
) -> None:
    graph = build_auto_graph(checkpointer=InMemorySaver(serde=serializer()))
    ctx = pictx(ws, {}, pi_config=CONFIG)
    out = await graph.ainvoke({"validate_milestone": ""}, thread("none"), context=ctx, durability="sync")
    assert out["stopped_reason"] == "Cannot dispatch: no active milestone."
    with pytest.raises(ValueError, match="unknown milestone: M009"):
        await graph.ainvoke({"validate_milestone": "M009"}, thread("none"), context=ctx, durability="sync")


def test_park_and_unpark_a_milestone(rows_with: Any) -> None:
    rows = rows_with(tasks=1)
    parked = apply_ops(rows, park_milestone(rows, "M001", parked_at="2026-01-01T00:00:00Z"))
    m = parked.milestones["M001"]
    assert (m.parked, m.park_reason, m.parked_at) == (True, "Parked via /gsd park", "2026-01-01T00:00:00Z")
    position = derive_position(parked)
    assert position.next_action.startswith("All remaining milestones are parked (M001).")
    with pytest.raises(ValueError, match="already parked"):
        park_milestone(parked, "M001")
    with pytest.raises(ValueError, match="not found"):
        park_milestone(rows, "M009")
    closed = apply_ops(rows, [patch("milestones", "M001", closed=True)])
    with pytest.raises(ValueError, match="complete"):
        park_milestone(closed, "M001")
    back = apply_ops(parked, unpark_milestone(parked, "M001"))
    assert not back.milestones["M001"].parked and back.milestones["M001"].park_reason == ""
    with pytest.raises(ValueError, match="not parked"):
        unpark_milestone(back, "M001")


async def test_a_park_given_as_input_applies_to_the_threads_rows(ws: Any, pictx: Any, rows_with: Any) -> None:
    rows = rows_with(tasks=1, task_done=[True], slice_done=True)
    rows = apply_ops(rows, [patch("milestones", "M001", validation={"verdict": "needs-attention"})])
    graph = build_auto_graph(checkpointer=InMemorySaver(serde=serializer()))
    ctx = pictx(ws, {}, pi_config=CONFIG)
    cfg = thread("park")
    out = await graph.ainvoke({"rows": rows}, cfg, context=ctx, durability="sync")
    assert out["__interrupt__"][0].value["text"].startswith("Resolve M001 validation attention")
    out = await graph.ainvoke({"rows": park_milestone(rows, "M001")}, cfg, context=ctx, durability="sync")
    assert out["rows"].milestones["M001"].parked
    assert out["__interrupt__"][0].value["text"] == (
        "No dispatch rule matched phase pre-planning: All remaining milestones are parked (M001). "
        "Run /gsd unpark <id> or create a new milestone."
    )


def test_the_units_whose_retry_gate_is_honoured() -> None:
    assert frozenset({"execute-task", "validate-milestone"}) == CALLER_RETRY_UNITS
