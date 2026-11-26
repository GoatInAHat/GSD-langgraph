"""The execute stage: waves, isolation by key, executor routing, checkpoints, integration, gates, verification.

Every test runs without a network on scripted models.  Git tests use the ``git`` binary in a temporary
repository; the isolating factory is :class:`GitWorktreeFactory`.  The verify graph is a stub mounted
through :class:`ExecuteOverrides`.
"""

from __future__ import annotations

import asyncio
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypedDict

import pytest
from langchain_core.messages import AIMessage, BaseMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from gsd_langgraph import (
    AgentSpec,
    Gate,
    GateVerdict,
    GitWorktreeFactory,
    GSDConfig,
    GSDContext,
    HookRegistry,
    Limits,
    SharedWorkspaceFactory,
    StaticPolicy,
    Step,
)
from gsd_langgraph.core.execute import (
    CheckpointReached,
    CompletedTask,
    DecisionOption,
    ExecuteOverrides,
    ExecutePlanOverrides,
    ExecutorResult,
    PlanComplete,
    agent_skills_block,
    assemble_execution_context,
    build_execute_graph,
    build_execute_plan_graph,
    checkpoint_auto_rule,
    checkpoint_is_blocking_human,
    dispatch_wave,
    plan_commits,
    plan_subject_pattern,
    plan_uses_isolation,
    project_root_pin_block,
    render_executor_prompt,
    run_wave_hooks,
    worktree_branch_check_block,
)
from gsd_langgraph.core.state import PhaseRef, PlanRef
from gsd_langgraph.guards.middleware import GuardSet
from gsd_langgraph.interaction import Question
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.testing import (
    InjectedCrash,
    ScriptedChatModel,
    crash_after,
    git_init,
    returns,
    run_until_interrupt,
    says,
    scripted_models,
    tool_call,
    write_file,
)
from gsd_langgraph.workspace.local import LocalWorkspace

PHASE_DIR = ".planning/phases/01-foundation"

ROADMAP = """# Roadmap: Demo

## Phases

- [ ] **Phase 1: Foundation** - base

## Phase Details

### Phase 1: Foundation
**Goal**: Ship the base
**Depends on**: Nothing (first phase)
**Requirements**: [REQ-01, REQ-02]
**Success Criteria** (what must be TRUE):
  1. It runs
**Plans**: 3 plans

Plans:
- [ ] 01-01: first plan
- [ ] 01-02: second plan
- [ ] 01-03: third plan

## Progress

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Foundation | 0/3 | Planned | - |
"""

REQUIREMENTS = """# Requirements: Demo

## v1 Requirements

- [ ] **REQ-01**: One
- [ ] **REQ-02**: Two

## Traceability

| Requirement | Phase | Status |
|-------------|-------|--------|
| REQ-01 | Phase 1 | Pending |
| REQ-02 | Phase 1 | Pending |
"""

STATE = """---
gsd_state_version: '1.0'
status: executing
---

# Project State

## Current Position

Phase: 1 of 1 (Foundation)
Plan: 0 of 3
Status: Ready to execute
Last activity: 2026-01-01 — planned

Progress: [░░░░░░░░░░] 0%

## Session Continuity

Last session: 2026-01-01
Stopped at: Phase 1 planned
"""

PLAN = """---
phase: 01-foundation
plan: "{plan}"
type: execute
wave: {wave}
depends_on: {deps}
files_modified: {files}
autonomous: true
requirements: [REQ-01]
{extra}---

<objective>
Do the thing for {plan}
</objective>

<tasks>
<task type="auto">
  <name>Task one</name>
  <files>{first}</files>
  <action>x</action>
  <verify>
    <automated>true</automated>
    <fails_when>non-zero exit</fails_when>
  </verify>
  <done>done</done>
</task>
</tasks>
"""


def plan_text(plan: str, wave: int = 1, deps: str = "[]", files: str = "[a.txt]", extra: str = "") -> str:
    first = files.strip("[]").split(",")[0].strip()
    return PLAN.format(plan=plan, wave=wave, deps=deps, files=files, extra=extra, first=first)


def summary_text(plan: str, *, check: str = "PASSED", files: str = "a.txt") -> str:
    return (
        f"---\nphase: 01-foundation\nplan: {plan}\nstatus: complete\nkey-files:\n  created: [{files}]\n---\n\n"
        f"# Phase 1 Plan {plan}: Summary\n\n**It was built**\n\n## Deviations from Plan\n\nNone.\n\n## Self-Check: {check}\n"
    )


def sh(root: Path, command: str) -> str:
    done = subprocess.run(command, cwd=root, shell=True, check=True, capture_output=True, text=True)
    return done.stdout


def make_repo(
    tmp_path: Path, plans: Mapping[str, str] | None = None, extra: Mapping[str, str] | None = None
) -> LocalWorkspace:
    """A git repository holding the planning tree of a three-plan phase (01 and 02 in wave 1, 03 in wave 2)."""
    plans = plans or {
        "01": plan_text("01", files="[a.txt]"),
        "02": plan_text("02", files="[b.txt]"),
        "03": plan_text("03", wave=2, deps="[01, 02]", files="[c.txt]"),
    }
    files = {
        ".planning/PROJECT.md": "# Demo\n",
        ".planning/ROADMAP.md": ROADMAP,
        ".planning/REQUIREMENTS.md": REQUIREMENTS,
        ".planning/STATE.md": STATE,
        ".gitignore": "",
        **{f"{PHASE_DIR}/01-{p}-PLAN.md": text for p, text in plans.items()},
        **(extra or {}),
    }
    return git_init(tmp_path / "repo", files=files)


def config(**workflow: Any) -> GSDConfig:
    flat = {
        "workflow.test_command": "true",
        "workflow.build_command": "true",
        "workflow.agent_hint_routing": True,
    }
    flat.update({f"workflow.{k}": v for k, v in workflow.items()})
    return GSDConfig().with_values(flat)


class Events:
    """The order in which scripted executors start and end (to tell parallel from sequential)."""

    def __init__(self) -> None:
        self.log: list[tuple[str, str]] = []

    def start(self, plan: str) -> Any:
        def turn(messages: list[BaseMessage]) -> AIMessage:
            self.log.append(("start", plan))
            return _first_turn(plan)

        return turn

    def end(self, plan: str, result: Any) -> Any:
        def turn(messages: list[BaseMessage]) -> AIMessage:
            self.log.append(("end", plan))
            return returns(result)

        return turn


def _first_turn(plan: str) -> AIMessage:
    return tool_call(
        "Bash",
        command=f"echo {plan} >> work_{plan}.txt && git add -A && git commit -q -m 'feat(01-{plan}): work {plan}'",
    )


def executor_script(
    plan: str, events: Events | None = None, *, file: str | None = None, check: str = "PASSED"
) -> list[Any]:
    """An executor's run: a task commit, the SUMMARY, its commit, and the PLAN COMPLETE return."""
    summary = f"{PHASE_DIR}/01-{plan}-SUMMARY.md"
    done = PlanComplete(plan=f"01-{plan}", tasks="1/1", summary=summary, commits=["x"], duration="1 min")
    first: Any = events.start(plan) if events else _first_turn(plan)
    last: Any = events.end(plan, done) if events else returns(done)
    return [
        first,
        write_file(summary, summary_text(f"01-{plan}", check=check, files=file or f"work_{plan}.txt")),
        tool_call("Bash", command=f"git add -A && git commit -q -m 'docs(01-{plan}): complete plan'"),
        last,
    ]


def spec(role: str) -> AgentSpec:
    """A specialist executor: the executor's role text on its own scripted model."""
    return AgentSpec(role="core/agents/gsd-executor", result=ExecutorResult, model_role=role, into="executor")


def verify_stub(
    status: str = "passed", *, human_items: Sequence[Mapping[str, str]] = (), calls: list[Any] | None = None
) -> Any:
    """A verify graph stub: writes a VERIFICATION.md of ``status`` and returns the verify graph's output shape."""

    class S(TypedDict, total=False):
        phase: Any
        re_verification: bool
        status: str
        verification_path: str
        gaps: list[Any]
        human_items: list[Any]
        next_action: str

    async def node(state: S, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        if calls is not None:
            calls.append(dict(state))
        path = f"{PHASE_DIR}/01-VERIFICATION.md"
        await runtime.context.workspace.write_text(
            path,
            f"---\nphase: 01-foundation\nverified: 2026-01-01T00:00:00Z\nstatus: {status}\nscore: 1/1\n---\n\n# Verification\n",
        )
        return {
            "status": status,
            "verification_path": path,
            "gaps": [],
            "human_items": list(human_items),
            "next_action": "",
        }

    builder: StateGraph[Any, Any, Any, Any] = StateGraph(S, context_schema=GSDContext)
    builder.add_node("verify", node)
    builder.add_edge(START, "verify")
    builder.add_edge("verify", END)
    return builder.compile()


def transition_stub(calls: list[Any]) -> Any:
    class S(TypedDict, total=False):
        phase: Any
        post_completion: bool
        next_phase: str

    async def node(state: S) -> dict[str, Any]:
        calls.append(dict(state))
        return {"next_phase": "02"}

    builder: StateGraph[Any, Any, Any, Any] = StateGraph(S, context_schema=GSDContext)
    builder.add_node("transition", node)
    builder.add_edge(START, "transition")
    builder.add_edge("transition", END)
    return builder.compile()


def make_ctx(ws: LocalWorkspace, script: Mapping[str, Sequence[Any]] | None = None, **kw: Any) -> GSDContext:
    fields: dict[str, Any] = {
        "models": scripted_models(script or {}),
        "workspace": ws,
        "hooks": HookRegistry.empty(),
        "guards": GuardSet.none(),
        "limits": Limits(retry_initial_delay=0.0),
        "config": config(),
    }
    fields.update(kw)
    return GSDContext(**fields)


def execute_graph(**kw: Any) -> Any:
    kw.setdefault("checkpointer", InMemorySaver())
    kw.setdefault("overrides", ExecuteOverrides(verify=verify_stub("gaps_found")))
    return build_execute_graph(**kw)


def worktrees(tmp_path: Path) -> GitWorktreeFactory:
    return GitWorktreeFactory(worktrees_dir=tmp_path / "wt")


async def run(
    graph: Any, ctx: GSDContext, input: Mapping[str, Any], answers: Mapping[str, Any] | None = None
) -> Any:
    return await run_until_interrupt(graph, dict(input), ctx, answers or {})


# -- helpers of the scenarios ---------------------------------------------------------------------
def hint_plans(ws: LocalWorkspace, hints: Mapping[str, str]) -> None:
    """Route plans to specialist executors by ``agent_hint`` and commit the change."""
    for plan, hint in hints.items():
        path = ws.root / f"{PHASE_DIR}/01-{plan}-PLAN.md"
        path.write_text(path.read_text().replace("autonomous: true", f"autonomous: true\nagent_hint: {hint}"))
    sh(ws.root, "git add -A && git commit -q -m 'plans: agent hints'")


def three_executors(events: Events | None = None) -> dict[str, list[Any]]:
    return {
        "exec-a": executor_script("01", events),
        "exec-b": executor_script("02", events),
        "exec-c": executor_script("03", events),
    }


ALL_HINTS = {"exec-a", "exec-b", "exec-c"}


def routed(
    tmp_path: Path,
    *,
    factory: Any = None,
    events: Events | None = None,
    plans: Mapping[str, str] | None = None,
    **kw: Any,
) -> tuple[LocalWorkspace, GSDContext]:
    ws = make_repo(tmp_path, plans)
    hint_plans(
        ws,
        {"01": "exec-a", "02": "exec-b", "03": "exec-c"}
        if plans is None
        else {p: f"exec-{chr(96 + int(p))}" for p in plans},
    )
    script = three_executors(events)
    ctx = make_ctx(
        ws,
        script,
        workspaces=factory if factory is not None else worktrees(tmp_path),
        executors={h: spec(h) for h in ALL_HINTS},
        **kw,
    )
    return ws, ctx


def statuses(out: Mapping[str, Any]) -> dict[str, str]:
    return {pid: r.status for pid, r in out["results"].items()}


# -- waves and parallelism -----------------------------------------------------------------------
async def test_waves_in_order_and_plans_of_a_wave_in_parallel_with_worktrees(tmp_path: Path) -> None:
    events = Events()
    ws, ctx = routed(tmp_path, events=events)
    ctx.models.roles["exec-c"].script.insert(
        0,
        tool_call(
            "Bash",
            command=f"ls {PHASE_DIR} > seen.txt && git add -A && git commit -q -m 'feat(01-03): saw wave 1'",
        ),
    )
    # exec-c's first scripted turn replaces Events' recording turn: record the start of 03 by hand
    ctx.models.roles["exec-c"].script[1] = _first_turn_recording(events, "03")
    out = (await run(execute_graph(), ctx, {"phase": "1"})).output
    assert out["status"] == "gaps_found" and out["waves_done"] == 2
    assert statuses(out) == {"01-01": "complete", "01-02": "complete", "01-03": "complete"}
    log = events.log
    # parallel: both wave-1 executors started before either of them ended
    assert log.index(("start", "02")) < log.index(("end", "01"))
    assert log.index(("start", "01")) < log.index(("end", "02"))
    # waves in order: wave 2 started after both wave-1 executors ended
    assert log.index(("end", "01")) < log.index(("start", "03")) and log.index(("end", "02")) < log.index(
        ("start", "03")
    )
    # wave 2's executor worked in a worktree forked after wave 1 was merged
    seen = (ws.root / "seen.txt").read_text()
    assert "01-01-SUMMARY.md" in seen and "01-02-SUMMARY.md" in seen
    for plan in ("01", "02", "03"):
        assert (ws.root / f"{PHASE_DIR}/01-{plan}-SUMMARY.md").exists()
        assert await plan_commits(ws, f"01-{plan}")
    roadmap = (ws.root / ".planning/ROADMAP.md").read_text()
    assert "3/3" in roadmap


def _first_turn_recording(events: Events, plan: str) -> Any:
    def turn(messages: list[BaseMessage]) -> AIMessage:
        events.log.append(("start", plan))
        return _first_turn(plan)

    return turn


async def test_a_shared_workspace_runs_a_wave_one_plan_at_a_time(tmp_path: Path) -> None:
    events = Events()
    _ws, ctx = routed(tmp_path, events=events, factory=SharedWorkspaceFactory())
    ctx.models.roles["exec-c"].script[0] = _first_turn_recording(events, "03")
    out = (await run(execute_graph(), ctx, {"phase": "1"})).output
    assert statuses(out) == {"01-01": "complete", "01-02": "complete", "01-03": "complete"}
    log = events.log
    assert log.index(("end", "01")) < log.index(("start", "02")), log
    assert not (tmp_path / "wt").exists()


async def test_overlapping_files_modified_make_the_wave_sequential_even_with_worktrees(
    tmp_path: Path,
) -> None:
    plans = {
        "01": plan_text("01", files="[shared.txt]"),
        "02": plan_text("02", files="[shared.txt]"),
    }
    events = Events()
    ws = make_repo(tmp_path, plans)
    hint_plans(ws, {"01": "exec-a", "02": "exec-b"})
    ctx = make_ctx(
        ws,
        {"exec-a": executor_script("01", events), "exec-b": executor_script("02", events)},
        workspaces=worktrees(tmp_path),
        executors={h: spec(h) for h in ("exec-a", "exec-b")},
    )
    stream = []
    graph = execute_graph()
    out = None
    async for chunk in graph.astream(
        {"phase": "1"},
        {"configurable": {"thread_id": "t"}},
        context=ctx,
        stream_mode="custom",
        durability="sync",
    ):
        stream.append(chunk)
    out = (await graph.aget_state({"configurable": {"thread_id": "t"}})).values
    log = events.log
    assert log.index(("end", "01")) < log.index(("start", "02")), log
    assert any(c.get("kind") == "warning" and "overlap" in c.get("message", "") for c in stream)
    assert statuses(out) == {"01-01": "complete", "01-02": "complete"}


async def test_sends_carry_only_keys_never_a_workspace(tmp_path: Path) -> None:
    _ws, _ctx = routed(tmp_path)
    plans = {
        "01-01": PlanRef(id="01-01", path=f"{PHASE_DIR}/01-01-PLAN.md"),
        "01-02": PlanRef(id="01-02", path=f"{PHASE_DIR}/01-02-PLAN.md"),
    }
    state = {
        "phase": PhaseRef(number="01", dir=PHASE_DIR, name="Foundation"),
        "plans": plans,
        "wave_ids": ["01-01", "01-02"],
        "isolated": {"01-01": True, "01-02": True},
        "sequential": False,
    }
    sends = dispatch_wave(state)
    assert isinstance(sends, list) and [s.node for s in sends] == ["run_plan", "run_plan"]
    for send in sends:
        arg = send.arg
        assert arg["workspace_key"] == arg["plan"].id and isinstance(arg["workspace_key"], str)
        assert not any(hasattr(v, "run") and hasattr(v, "read_text") for v in arg.values())
    assert dispatch_wave({**state, "sequential": True}) == "seq_run"


# -- executor routing ------------------------------------------------------------------------------
async def test_agent_hint_routes_to_a_mapped_spec_or_graph_and_an_unmapped_hint_to_gsd_executor(
    tmp_path: Path,
) -> None:
    ws = make_repo(tmp_path)
    hint_plans(ws, {"01": "exec-a", "02": "my-graph", "03": "nobody"})
    seen: list[str] = []

    class S(TypedDict, total=False):
        phase: Any
        plan: Any
        workspace_key: str
        task: str
        result: Any

    async def graph_node(state: S, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        wsx = runtime.context.workspace
        seen.append(f"graph:{wsx.root.name}:{state['plan'].id}:{'<objective>' in state['task']}")
        summary = f"{PHASE_DIR}/01-02-SUMMARY.md"
        await wsx.write_text(summary, summary_text("01-02", files="g.txt"))
        await wsx.write_text("g.txt", "g\n")
        await wsx.run(
            "git add -A && git commit -q -m 'feat(01-02): graph work' && git commit -q --allow-empty -m 'docs(01-02): complete plan'"
        )
        return {"result": PlanComplete(plan="01-02")}

    gb: StateGraph[Any, Any, Any, Any] = StateGraph(S, context_schema=GSDContext)
    gb.add_node("run", graph_node)
    gb.add_edge(START, "run")
    gb.add_edge("run", END)
    events = Events()
    default_script = executor_script("03", events)
    ctx = make_ctx(
        ws,
        {"exec-a": executor_script("01", events), "gsd-executor": default_script},
        workspaces=worktrees(tmp_path),
        executors={"exec-a": spec("exec-a"), "my-graph": gb.compile()},
    )
    out = (await run(execute_graph(), ctx, {"phase": "1"})).output
    assert statuses(out) == {"01-01": "complete", "01-02": "complete", "01-03": "complete"}
    assert events.log.count(("start", "01")) == 1 and events.log.count(("start", "03")) == 1
    assert len(seen) == 1 and seen[0].startswith("graph:") and seen[0].endswith(":01-02:True")
    # the mapped graph ran inside the plan's worktree, not the project root
    assert "01-02" in seen[0] or ".worktrees" not in seen[0]
    default = ctx.models.default
    assert isinstance(default, ScriptedChatModel)
    gsd_exec = ctx.models.roles["gsd-executor"]
    assert gsd_exec.calls  # the unmapped hint ran gsd-executor


async def test_hint_routing_can_be_switched_off(tmp_path: Path) -> None:
    ws = make_repo(tmp_path, {"01": plan_text("01")})
    hint_plans(ws, {"01": "exec-a"})
    ctx = make_ctx(
        ws,
        {"exec-a": [], "gsd-executor": executor_script("01")},
        workspaces=worktrees(tmp_path),
        executors={"exec-a": spec("exec-a")},
        config=config(agent_hint_routing=False),
    )
    out = (await run(execute_graph(), ctx, {"phase": "1"})).output
    assert statuses(out) == {"01-01": "complete"}
    assert ctx.models.roles["exec-a"].calls == []


# -- the executor's commits ------------------------------------------------------------------------
async def test_the_executors_commits_land_on_its_branch_and_the_checks_find_them(tmp_path: Path) -> None:
    ws = make_repo(tmp_path, {"01": plan_text("01")})
    factory = worktrees(tmp_path)
    hint_plans(ws, {"01": "exec-a"})
    graph = build_execute_plan_graph(checkpointer=InMemorySaver())
    ctx = make_ctx(
        ws, {"exec-a": executor_script("01")}, workspaces=factory, executors={"exec-a": spec("exec-a")}
    )
    plan = PlanRef(id="01-01", path=f"{PHASE_DIR}/01-01-PLAN.md", agent_hint="exec-a")
    cfg = {"configurable": {"thread_id": "p"}}
    out = await graph.ainvoke(
        {"phase": "1", "plan": plan, "workspace_key": "01-01", "isolated": True},
        cfg,
        context=ctx,
        durability="sync",
    )
    assert out["status"] == "complete" and out["self_check"] == "passed"
    branch_log = sh(ws.root, f"git log --format=%s {factory.branch('01-01')}")
    assert "feat(01-01): work 01" in branch_log and "docs(01-01): complete plan" in branch_log
    # the project itself has not got them until the factory integrates
    assert not (ws.root / f"{PHASE_DIR}/01-01-SUMMARY.md").exists()
    wt = await factory.isolate(ws, "01-01")
    assert [s for _, s in (await plan_commits(wt, "01-01") or [])][-1].startswith("docs(01-01)") is False
    assert len(await plan_commits(wt, "01-01") or []) == 2
    assert (await plan_commits(ws, "01-01")) == []


def test_commit_subjects_are_matched_zero_pad_tolerant_and_anchored() -> None:
    pattern = plan_subject_pattern("03-01")
    for subject in ("feat(03-01): x", "docs(3-1): y", "test(03-01-api): z", "fix(03-01)!: w"):
        assert pattern.match(subject), subject
    for subject in ("feat(03-02): x", "chore: mentions (03-01) later", "feat(13-01): x", "feat(03-011): x"):
        assert not pattern.match(subject), subject
    decimal = plan_subject_pattern("03.1-02")
    assert decimal.match("feat(03.1-02): x") and not decimal.match("feat(031-02): x")


async def test_no_git_means_the_commit_probe_cannot_look(tmp_path: Path) -> None:
    plain = LocalWorkspace(tmp_path / "plain")
    assert await plan_commits(plain, "01-01") is None


# -- checkpoints -----------------------------------------------------------------------------------
def checkpoint_result(**kw: Any) -> CheckpointReached:
    fields: dict[str, Any] = {
        "type": "human-verify",
        "gate": "blocking",
        "plan": "01-01",
        "progress": "1/2",
        "completed_tasks": [CompletedTask(task="1", name="Task one", commit="abc1234", files="a.txt")],
        "current_task": "Task 2: Check the page",
        "status": "awaiting verification",
        "details": "Open http://localhost:3000 and look.",
        "awaiting": "Type approved or describe issues",
    }
    fields.update(kw)
    return CheckpointReached(**fields)


def checkpoint_executor(result: CheckpointReached) -> list[Any]:
    return [_first_turn("01"), returns(result)]


def continuation_script() -> list[Any]:
    summary = f"{PHASE_DIR}/01-01-SUMMARY.md"
    return [
        write_file(summary, summary_text("01-01")),
        tool_call("Bash", command="git add -A && git commit -q -m 'docs(01-01): complete plan'"),
        returns(
            PlanComplete(plan="01-01", tasks="2/2", summary=summary, commits=["abc", "def"], duration="2 min")
        ),
    ]


async def plan_run(
    tmp_path: Path,
    script: list[Any],
    *,
    mode: str | None = None,
    answers: Mapping[str, Any] | None = None,
    **ctx_kw: Any,
) -> tuple[Any, GSDContext, Any, Any]:
    ws = make_repo(tmp_path, {"01": plan_text("01")})
    ctx = make_ctx(ws, {"gsd-executor": script}, workspaces=SharedWorkspaceFactory(), **ctx_kw)
    graph = build_execute_plan_graph(checkpointer=InMemorySaver())
    plan = PlanRef(id="01-01", path=f"{PHASE_DIR}/01-01-PLAN.md")
    input: dict[str, Any] = {"phase": "1", "plan": plan, "workspace_key": "01-01", "isolated": False}
    if mode:
        input["mode"] = mode
    result = await run_until_interrupt(graph, input, ctx, answers or {}, thread_id="plan")
    snapshot = await graph.aget_state(result.config)
    return result, ctx, graph, snapshot


async def test_a_checkpoint_is_answered_and_the_continuation_gets_the_completed_tasks_table(
    tmp_path: Path,
) -> None:
    result, ctx, _, snap = await plan_run(
        tmp_path,
        [*checkpoint_executor(checkpoint_result()), *continuation_script()],
        answers={"core.execute.checkpoint": "approved"},
    )
    assert result.question_ids == ["core.execute.checkpoint"]
    assert result.output["status"] == "complete"
    model = ctx.models.roles["gsd-executor"]
    humans = [next(m for m in call if m.type == "human") for call in model.calls]
    first = humans[0]
    second = next(h for h in humans[1:] if "<completed_tasks>\n" in str(h.content))
    assert "<completed_tasks>\n" not in str(first.content)
    text = str(second.content)
    assert "| 1 | Task one | abc1234 | a.txt |" in text
    assert "Resume at task 2: Check the page" in text and "User response: approved" in text
    assert text.startswith(str(first.content).rstrip("\n")), (
        "the continuation is the spawn prompt followed by its glue"
    )
    answered = snap.values["answers"]
    assert answered[0].id == "core.execute.checkpoint" and answered[0].by == "person"


async def test_the_person_may_decline_a_checkpoint(tmp_path: Path) -> None:
    result, _, _, _ = await plan_run(
        tmp_path,
        checkpoint_executor(checkpoint_result()),
        answers={"core.execute.checkpoint": "Skip this plan"},
    )
    assert result.output["status"] == "checkpoint_declined"


@pytest.mark.parametrize(
    ("overrides", "auto", "expect"),
    [
        ({}, True, "approved"),
        (
            {
                "type": "decision",
                "auto_select": "option-b",
                "options": [DecisionOption(id="option-a"), DecisionOption(id="option-b")],
            },
            True,
            "option-b",
        ),
        ({"type": "decision", "options": [DecisionOption(id="option-a")]}, True, None),
        ({"type": "human-action"}, True, None),
        ({"gate": "blocking-human"}, True, None),
        (
            {
                "type": "decision",
                "gate": "blocking-human",
                "auto_select": "option-a",
                "options": [DecisionOption(id="option-a")],
            },
            True,
            None,
        ),
        ({"blocked_by": "Precondition not met: STRIPE_KEY is unset"}, True, None),
        ({"details": "Package verification required before install: left-pad"}, True, None),
        ({"details": "Package install failed — human verification required"}, True, None),
        ({}, False, None),
    ],
)
def test_auto_mode_rules_of_checkpoint_handling(
    overrides: dict[str, Any], auto: bool, expect: str | None
) -> None:
    result = checkpoint_result(**overrides)
    question = Question(
        id="core.execute.checkpoint",
        text="x",
        data={
            "type": result.type,
            "auto": auto,
            "auto_select": result.auto_select,
            "blocking_human": checkpoint_is_blocking_human(result),
        },
    )
    answer = checkpoint_auto_rule(question, {})
    assert (answer.choice if answer else None) == expect


async def test_auto_mode_approves_human_verify_without_asking_and_never_a_blocking_human_gate(
    tmp_path: Path,
) -> None:
    result, _, _, snap = await plan_run(
        tmp_path / "a", [*checkpoint_executor(checkpoint_result()), *continuation_script()], mode="auto"
    )
    assert result.question_ids == [] and result.output["status"] == "complete"
    record = snap.values["answers"][0]
    assert record.by == "rule" and record.choice == "approved"
    asked, _, _, _ = await plan_run(
        tmp_path / "b",
        [*checkpoint_executor(checkpoint_result(gate="blocking-human")), *continuation_script()],
        mode="auto",
        answers={"core.execute.checkpoint": "approved"},
    )
    assert asked.question_ids == ["core.execute.checkpoint"]


async def test_a_policy_may_answer_what_the_rules_leave(tmp_path: Path) -> None:
    result, _, _, snap = await plan_run(
        tmp_path,
        [*checkpoint_executor(checkpoint_result(type="human-action")), *continuation_script()],
        policy=StaticPolicy({"core.execute.checkpoint": "done"}),
    )
    assert result.question_ids == []
    assert snap.values["answers"][0].by == "policy"


async def test_a_failed_self_check_asks_and_the_person_may_continue_past_it(tmp_path: Path) -> None:
    summary = f"{PHASE_DIR}/01-01-SUMMARY.md"
    script = [
        _first_turn("01"),
        write_file(summary, summary_text("01-01", check="FAILED")),
        tool_call("Bash", command="git add -A && git commit -q -m 'docs(01-01): complete plan'"),
        returns(PlanComplete(plan="01-01", summary=summary)),
    ]
    result, _, _, _ = await plan_run(tmp_path, script, answers={"core.execute.plan_failed": "Continue"})
    assert result.question_ids == ["core.execute.plan_failed"]
    out = result.output
    assert out["status"] == "failed" and out["self_check"] == "failed"
    assert "Self-Check: FAILED" in out["outcome"].note


async def test_a_run_without_a_result_is_judged_by_the_disk_and_retried_fresh(tmp_path: Path) -> None:
    summary = f"{PHASE_DIR}/01-01-SUMMARY.md"
    script = [
        says("I give up"),  # a plain-text end: no PLAN COMPLETE, no SUMMARY, no commit
        _first_turn("01"),
        write_file(summary, summary_text("01-01", files="work_01.txt")),
        tool_call("Bash", command="git add -A && git commit -q -m 'docs(01-01): complete plan'"),
        says("done"),  # no marker, but both probes pass: complete
    ]
    result, ctx, _, _ = await plan_run(tmp_path, script, answers={"core.execute.plan_failed": "Retry plan"})
    assert result.question_ids == ["core.execute.plan_failed"]
    assert result.output["status"] == "complete"
    assert len(ctx.models.roles["gsd-executor"].calls) == 5


# -- integration, the post-merge gate, the spot-check -----------------------------------------------
def clash_script(plan: str, text: str) -> list[Any]:
    summary = f"{PHASE_DIR}/01-{plan}-SUMMARY.md"
    return [
        tool_call(
            "Bash",
            command=f"echo {text} > clash.txt && git add -A && git commit -q -m 'feat(01-{plan}): clash {text}'",
        ),
        write_file(summary, summary_text(f"01-{plan}", files="clash.txt")),
        tool_call("Bash", command=f"git add -A && git commit -q -m 'docs(01-{plan}): complete plan'"),
        returns(PlanComplete(plan=f"01-{plan}", summary=summary)),
    ]


async def test_an_integration_conflict_asks_and_the_spot_check_reports_the_unmerged_plan(
    tmp_path: Path,
) -> None:
    plans = {"01": plan_text("01", files="[a.txt]"), "02": plan_text("02", files="[b.txt]")}
    ws = make_repo(tmp_path, plans)
    hint_plans(ws, {"01": "exec-a", "02": "exec-b"})
    ctx = make_ctx(
        ws,
        {"exec-a": clash_script("01", "A"), "exec-b": clash_script("02", "B")},
        workspaces=worktrees(tmp_path),
        executors={"exec-a": spec("exec-a"), "exec-b": spec("exec-b")},
    )
    answers = {
        "core.execute.integration": "Inspect or discard the rejected worktree without merging",
        "core.execute.spot_check_failed": "Continue with remaining waves",
    }
    result = await run(execute_graph(), ctx, {"phase": "1"}, answers)
    assert result.question_ids == ["core.execute.integration", "core.execute.spot_check_failed"]
    out = result.output
    assert statuses(out) == {"01-01": "complete", "01-02": "failed"}
    assert "not merged" in out["results"]["01-02"].note
    assert (ws.root / "clash.txt").read_text().strip() == "A"  # the project kept the merged plan's work
    assert not (ws.root / f"{PHASE_DIR}/01-02-SUMMARY.md").exists()
    assert (tmp_path / "wt" / "01-02").exists()  # the rejected worktree is left for inspection


async def test_a_post_merge_failure_asks_and_continue_skips_the_tracking_update(tmp_path: Path) -> None:
    ws = make_repo(tmp_path, {"01": plan_text("01")})
    hint_plans(ws, {"01": "exec-a"})
    ctx = make_ctx(
        ws,
        {"exec-a": executor_script("01")},
        workspaces=worktrees(tmp_path),
        executors={"exec-a": spec("exec-a")},
        config=config(test_command="echo 'FAILED tests/test_x.py::test_y'; exit 1"),
    )
    result = await run(execute_graph(), ctx, {"phase": "1"}, {"core.execute.post_merge_failure": "Continue"})
    assert result.question_ids == ["core.execute.post_merge_failure"]
    payload = result.interrupts[0]
    assert "test_y" in payload["data"]["output"] and "Fix now (recommended)" in [
        o["label"] for o in payload["options"]
    ]
    assert next(o for o in payload["options"] if o["recommended"])["label"] == "Fix now (recommended)"
    assert (
        "0/3" in (ws.root / ".planning/ROADMAP.md").read_text()
    )  # plans stay in progress: no tracking update


async def test_fix_now_runs_the_fix_role_and_the_gate_runs_again(tmp_path: Path) -> None:
    ws = make_repo(tmp_path, {"01": plan_text("01")})
    hint_plans(ws, {"01": "exec-a"})
    fix = [
        tool_call(
            "Bash",
            command="touch fixed.flag && git add -A && git commit -q -m 'fix: resolve post-merge conflicts from wave 1'",
        ),
        says("fixed"),
    ]
    ctx = make_ctx(
        ws,
        {"exec-a": executor_script("01"), "post-merge-fix": fix},
        workspaces=worktrees(tmp_path),
        executors={"exec-a": spec("exec-a")},
        config=config(test_command="test -f fixed.flag || (echo 'missing fixed.flag'; exit 1)"),
    )
    result = await run(
        execute_graph(), ctx, {"phase": "1"}, {"core.execute.post_merge_failure": "Fix now (recommended)"}
    )
    assert result.question_ids == [
        "core.execute.post_merge_failure"
    ]  # the second gate run passed: no second question
    assert (ws.root / "fixed.flag").exists()
    calls = ctx.models.roles["post-merge-fix"].calls
    system, human = calls[0][0], calls[0][1]
    assert "diagnose failures (import conflicts, missing types" in str(system.content)
    assert "The orchestrator has assembled these inputs for you:" in str(
        human.content
    ) and "missing fixed.flag" in str(human.content)
    assert (
        "1/1 | Complete" in (ws.root / ".planning/ROADMAP.md").read_text()
    )  # the tracking update followed the passing gate


class DeleteSummaryOnce:
    """A step at ``execute:wave:post`` that removes the SUMMARY from the project once (a lost write)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.calls = 0

    async def __call__(self, hook_input: Any, runtime: Any) -> None:
        self.calls += 1
        if self.calls == 1:
            self.path.unlink(missing_ok=True)


async def test_a_spot_check_failure_asks_and_retry_plan_runs_the_executor_again(tmp_path: Path) -> None:
    ws = make_repo(tmp_path, {"01": plan_text("01")})
    hint_plans(ws, {"01": "exec-a"})
    summary = ws.root / f"{PHASE_DIR}/01-01-SUMMARY.md"
    step = DeleteSummaryOnce(summary)
    ctx = make_ctx(
        ws,
        {"exec-a": [*executor_script("01"), *executor_script("01")]},
        workspaces=SharedWorkspaceFactory(),
        executors={"exec-a": spec("exec-a")},
        hooks=HookRegistry.empty().register("execute:wave:post", Step(name="lose-summary", run=step)),
    )
    result = await run(execute_graph(), ctx, {"phase": "1"}, {"core.execute.spot_check_failed": "Retry plan"})
    assert result.question_ids == ["core.execute.spot_check_failed"]
    assert "no SUMMARY.md" in result.interrupts[0]["data"]["reasons"]
    assert statuses(result.output) == {"01-01": "complete"} and summary.exists()
    assert len(ctx.models.roles["exec-a"].calls) == 8  # the executor ran twice, in full


async def test_a_spot_check_failure_may_be_continued_past(tmp_path: Path) -> None:
    ws = make_repo(tmp_path, {"01": plan_text("01")})
    hint_plans(ws, {"01": "exec-a"})
    ctx = make_ctx(
        ws,
        {"exec-a": executor_script("01")},
        workspaces=SharedWorkspaceFactory(),
        executors={"exec-a": spec("exec-a")},
        hooks=HookRegistry.empty().register(
            "execute:wave:post",
            Step(name="lose-summary", run=DeleteSummaryOnce(ws.root / f"{PHASE_DIR}/01-01-SUMMARY.md")),
        ),
    )
    result = await run(
        execute_graph(),
        ctx,
        {"phase": "1"},
        {"core.execute.spot_check_failed": "Continue with remaining waves"},
    )
    assert result.question_ids == ["core.execute.spot_check_failed"]
    assert result.output["status"] == "gaps_found"  # the run went on to verification


async def test_a_model_call_limit_is_a_failed_run_judged_by_the_disk_and_stop_ends_the_run(
    tmp_path: Path,
) -> None:
    ws = make_repo(tmp_path, {"01": plan_text("01"), "02": plan_text("02", wave=2, deps="[01]")})
    ctx = make_ctx(
        ws,
        {"gsd-executor": executor_script("01")},
        workspaces=SharedWorkspaceFactory(),
        limits=Limits(retry_initial_delay=0.0, agent_model_calls=1),
    )
    result = await run(execute_graph(), ctx, {"phase": "1"}, {"core.execute.plan_failed": "Stop"})
    assert result.question_ids == ["core.execute.plan_failed"]
    assert "model_calls limit" in result.interrupts[0]["data"]["reasons"][0]
    assert result.output["status"] == "stopped"
    assert statuses(result.output) == {"01-01": "failed"}


async def test_two_executors_of_a_wave_that_hit_checkpoints_are_resumed_together_by_interrupt_id(
    tmp_path: Path,
) -> None:
    plans = {"01": plan_text("01", files="[a.txt]"), "02": plan_text("02", files="[b.txt]")}
    ws = make_repo(tmp_path, plans)
    hint_plans(ws, {"01": "exec-a", "02": "exec-b"})

    def script(plan: str) -> list[Any]:
        summary = f"{PHASE_DIR}/01-{plan}-SUMMARY.md"
        first = _first_turn(plan)
        checkpoint = checkpoint_result(plan=f"01-{plan}", type="human-action", current_task="Task 2: Log in")
        return [
            first,
            returns(checkpoint),
            write_file(summary, summary_text(f"01-{plan}", files=f"work_{plan}.txt")),
            tool_call("Bash", command=f"git add -A && git commit -q -m 'docs(01-{plan}): complete plan'"),
            returns(PlanComplete(plan=f"01-{plan}", summary=summary)),
        ]

    ctx = make_ctx(
        ws,
        {"exec-a": script("01"), "exec-b": script("02")},
        workspaces=worktrees(tmp_path),
        executors={"exec-a": spec("exec-a"), "exec-b": spec("exec-b")},
    )
    graph = execute_graph()
    result = await run(graph, ctx, {"phase": "1"}, {"core.execute.checkpoint": "done"})
    assert result.question_ids == ["core.execute.checkpoint", "core.execute.checkpoint"]
    recorded = (await graph.aget_state(result.config)).values["answers"]
    assert [a.id for a in recorded] == ["core.execute.checkpoint", "core.execute.checkpoint"]
    assert statuses(result.output) == {"01-01": "complete", "01-02": "complete"}
    assert {i["data"]["plan"] for i in result.interrupts} == {"01-01", "01-02"}


async def test_a_wave_filter_that_leaves_incomplete_plans_stops_before_verification(tmp_path: Path) -> None:
    ws = make_repo(tmp_path)
    hint_plans(ws, {"01": "exec-a", "02": "exec-b"})
    calls: list[Any] = []
    ctx = make_ctx(
        ws,
        {"exec-a": executor_script("01"), "exec-b": executor_script("02")},
        workspaces=SharedWorkspaceFactory(),
        executors={"exec-a": spec("exec-a"), "exec-b": spec("exec-b")},
    )
    graph = execute_graph(overrides=ExecuteOverrides(verify=verify_stub(calls=calls)))
    out = (await run(graph, ctx, {"phase": "1", "wave": 1})).output
    assert out["status"] == "partial" and "01-03" in out["reason"] and calls == []
    assert statuses(out) == {"01-01": "complete", "01-02": "complete"}


async def test_a_replacement_plan_graph_runs_in_place_of_the_default_one(tmp_path: Path) -> None:
    ws = make_repo(tmp_path, {"01": plan_text("01")})
    seen: list[dict[str, Any]] = []

    class S(TypedDict, total=False):
        phase: Any
        plan: Any
        workspace_key: str
        isolated: bool
        sequential: bool
        contributions: dict[str, list[str]]
        mode: str
        tdd: bool
        prior_summaries: list[str]
        plan_id: str
        status: str

    async def node(state: S) -> dict[str, Any]:
        seen.append(dict(state))
        return {"plan_id": state["plan"].id, "status": "complete"}

    gb: StateGraph[Any, Any, Any, Any] = StateGraph(S, context_schema=GSDContext)
    gb.add_node("only", node)
    gb.add_edge(START, "only")
    gb.add_edge("only", END)
    graph = execute_graph(
        overrides=ExecuteOverrides(execute_plan=gb.compile(), verify=verify_stub("gaps_found"))
    )
    answers = {"core.execute.spot_check_failed": "Continue with remaining waves"}  # the stub wrote no SUMMARY
    out = (
        await run(graph, make_ctx(ws, {}, workspaces=SharedWorkspaceFactory()), {"phase": "1"}, answers)
    ).output
    assert statuses(out) == {"01-01": "complete"}
    assert seen[0]["workspace_key"] == "01-01" and seen[0]["plan"].id == "01-01"


async def test_a_blocking_anti_pattern_of_a_handoff_is_asked_before_any_dispatch(tmp_path: Path) -> None:
    here = (
        "# Handoff\n\n## Critical Anti-Patterns\n\n| Pattern | Description | Severity | Prevention Mechanism |\n"
        "|---|---|---|---|\n| Skipping tests | it shipped broken | blocking | the verify step runs the suite |\n"
        "| Long names | cosmetic | advisory | none |\n"
    )
    ws = make_repo(tmp_path, {"01": plan_text("01")}, extra={f"{PHASE_DIR}/.continue-here.md": here})
    ctx = make_ctx(ws, {"gsd-executor": executor_script("01")}, workspaces=SharedWorkspaceFactory())
    answers = {"core.execute.blocking_antipattern": "It skipped tests; the verify step runs them."}
    result = await run(execute_graph(), ctx, {"phase": "1"}, answers)
    assert result.question_ids == ["core.execute.blocking_antipattern"]
    text = result.interrupts[0]["text"]
    assert (
        "MANDATORY — Check for blocking anti-patterns before any other work." in text
        and "Skipping tests" in text
    )
    assert "Long names" not in text
    assert statuses(result.output) == {"01-01": "complete"}


async def test_the_pre_wave_dependency_check_asks_about_a_broken_cross_plan_link(tmp_path: Path) -> None:
    must_haves = (
        "must_haves:\n  key_links:\n    - from: src/user.py\n      to: src/db.py\n"
        "      via: import\n      pattern: 'from db import connect'\n"
    )
    plans = {
        "01": plan_text("01", files="[src/db.py]"),
        "02": plan_text("02", wave=2, deps="[01]", files="[src/user.py]", extra=must_haves),
    }
    ws = make_repo(tmp_path, plans, extra={"src/user.py": "import os\n"})
    ctx = make_ctx(ws, {"gsd-executor": executor_script("01")}, workspaces=SharedWorkspaceFactory())
    result = await run(
        execute_graph(),
        ctx,
        {"phase": "1"},
        {"core.execute.wiring_gap": "Investigate and fix before continuing"},
    )
    assert result.question_ids == ["core.execute.wiring_gap"]
    assert (
        "## Cross-Plan Wiring Gap" in result.interrupts[0]["text"] and "01-02" in result.interrupts[0]["text"]
    )
    assert result.output["status"] == "stopped"


async def test_a_conflict_may_be_retried_in_a_fresh_worktree(tmp_path: Path) -> None:
    plans = {"01": plan_text("01", files="[a.txt]"), "02": plan_text("02", files="[b.txt]")}
    ws = make_repo(tmp_path, plans)
    hint_plans(ws, {"01": "exec-a", "02": "exec-b"})
    retry = [
        _first_turn("02"),
        *executor_script("02")[1:],
    ]
    ctx = make_ctx(
        ws,
        {"exec-a": clash_script("01", "A"), "exec-b": [*clash_script("02", "B"), *retry]},
        workspaces=worktrees(tmp_path),
        executors={"exec-a": spec("exec-a"), "exec-b": spec("exec-b")},
    )
    answers = {"core.execute.integration": "Re-attempt in a fresh, narrowly-scoped worktree"}
    result = await run(execute_graph(), ctx, {"phase": "1"}, answers)
    assert result.question_ids == ["core.execute.integration"]
    assert statuses(result.output) == {"01-01": "complete", "01-02": "complete"}
    assert (ws.root / f"{PHASE_DIR}/01-02-SUMMARY.md").exists()
    assert (
        ws.root / "clash.txt"
    ).read_text().strip() == "A"  # the first plan's work stayed; the clash was not redone


async def test_pre_commit_hooks_run_once_after_the_merge_when_the_project_opted_out_of_per_commit_hooks(
    tmp_path: Path,
) -> None:
    ws = make_repo(tmp_path, {"01": plan_text("01")})
    hint_plans(ws, {"01": "exec-a"})
    hook = ws.root / ".git/hooks/pre-commit"
    hook.write_text("#!/bin/sh\necho 'lint failed' >&2\nexit 1\n")
    hook.chmod(0o755)
    ctx = make_ctx(
        ws,
        {"exec-a": executor_script("01").copy()},
        workspaces=SharedWorkspaceFactory(),
        executors={"exec-a": spec("exec-a")},
        config=config(worktree_skip_hooks=True),
    )
    # the executor's own commits run with --no-verify here, so only the post-wave run sees the hook
    script = ctx.models.roles["exec-a"].script
    for i, turn in enumerate(script):
        if isinstance(turn, AIMessage) and turn.tool_calls and turn.tool_calls[0]["name"] == "Bash":
            args = dict(turn.tool_calls[0]["args"])
            args["command"] = args["command"].replace("git commit -q", "git commit -q --no-verify")
            script[i] = tool_call("Bash", **args)
    ws_state = sh(ws.root, "git --version")
    assert "git version" in ws_state
    result = await run(
        execute_graph(), ctx, {"phase": "1"}, {"core.execute.hooks_failed": "Continue to next wave"}
    )
    assert result.question_ids == ["core.execute.hooks_failed"]
    assert "lint failed" in result.interrupts[0]["data"]["output"]


async def test_a_pre_commit_hook_that_never_ends_is_stopped_at_the_command_timeout(tmp_path: Path) -> None:
    ws = make_repo(tmp_path)
    hook = ws.root / ".git/hooks/pre-commit"
    hook.write_text("#!/bin/sh\nsleep 60\n")
    hook.chmod(0o755)
    ctx = make_ctx(ws, {}, config=config(worktree_skip_hooks=True)).evolve(
        limits=Limits(retry_initial_delay=0.0, command_timeout=0.5)
    )
    out = await asyncio.wait_for(run_wave_hooks({"phase": "1"}, SimpleNamespace(context=ctx)), timeout=20)
    assert out["hook_failure"]


# -- resume after a crash ---------------------------------------------------------------------------
async def crash_scenario(
    tmp_path: Path, *, overlap: bool
) -> tuple[Any, Any, Any, Any, list[tuple[str, str]], Any]:
    files = ("[shared.txt]", "[shared.txt]") if overlap else ("[a.txt]", "[b.txt]")
    plans = {"01": plan_text("01", files=files[0]), "02": plan_text("02", files=files[1])}
    ws = make_repo(tmp_path, plans)
    hint_plans(ws, {"01": "exec-a", "02": "exec-b"})
    factory = worktrees(tmp_path)
    isolated: list[tuple[str, str]] = []
    real_isolate = factory.isolate

    async def recording_isolate(base: Any, key: str) -> Any:
        wt = await real_isolate(base, key)
        isolated.append((key, str(wt.root)))
        return wt

    factory.isolate = recording_isolate  # type: ignore[method-assign]
    ctx = make_ctx(
        ws,
        {"exec-a": executor_script("01"), "exec-b": executor_script("02")},
        workspaces=factory,
        executors={"exec-a": spec("exec-a"), "exec-b": spec("exec-b")},
    )
    crash_after(ctx.models.roles["exec-b"], 1)  # b's second model call, after its first task commit
    graph = execute_graph()
    cfg = {"configurable": {"thread_id": "crash"}, "recursion_limit": 10_000}
    with pytest.raises(InjectedCrash):
        await graph.ainvoke({"phase": "1"}, cfg, context=ctx, durability="sync")
    return ws, factory, ctx, graph, isolated, cfg


async def test_a_crash_after_the_first_plan_of_a_wave_resumes_without_rerunning_that_plan(
    tmp_path: Path,
) -> None:
    ws, factory, ctx, graph, isolated, cfg = await crash_scenario(tmp_path, overlap=True)
    a_calls = len(ctx.models.roles["exec-a"].calls)
    assert a_calls == 4  # plan a ran to its end before b started (the wave is sequential)
    b_calls = len(ctx.models.roles["exec-b"].calls)
    wt_b = factory.path(ws, "01-02")
    assert "feat(01-02): work 02" in sh(wt_b, "git log --format=%s")
    out = await graph.ainvoke(None, cfg, context=ctx, durability="sync")
    assert out["status"] == "gaps_found" and statuses(out) == {"01-01": "complete", "01-02": "complete"}
    # a's executor did not run again (its script is exhausted: another call would have raised)
    assert len(ctx.models.roles["exec-a"].calls) == a_calls
    # b resumed from its last completed step: the crashed call repeats once, then only the remaining turns
    assert len(ctx.models.roles["exec-b"].calls) == b_calls + 1 + 2
    # isolate returned the same worktree for a key every time, with b's first commit in it
    for key in ("01-01", "01-02"):
        assert len({path for k, path in isolated if k == key}) == 1
    assert sh(ws.root, "git log --format=%s").count("feat(01-02): work 02") == 1
    assert (ws.root / f"{PHASE_DIR}/01-02-SUMMARY.md").exists()


async def test_a_crash_in_a_parallel_wave_repeats_only_the_step_in_flight(tmp_path: Path) -> None:
    ws, _factory, ctx, graph, isolated, cfg = await crash_scenario(tmp_path, overlap=False)
    out = await graph.ainvoke(None, cfg, context=ctx, durability="sync")
    assert statuses(out) == {"01-01": "complete", "01-02": "complete"}
    # no completed step of a was repeated: it made exactly the calls of its script
    assert len(ctx.models.roles["exec-a"].calls) == 4
    assert len(ctx.models.roles["exec-b"].calls) == 4 + 1
    for key in ("01-01", "01-02"):
        assert len({path for k, path in isolated if k == key}) == 1
    assert sh(ws.root, "git log --format=%s").count("feat(01-02): work 02") == 1


# -- interactive mode -------------------------------------------------------------------------------
async def test_interactive_mode_runs_plans_inline_one_by_one_with_the_menu(tmp_path: Path) -> None:
    plans = {
        "01": plan_text("01", files="[a.txt]"),
        "02": plan_text("02", files="[b.txt]", wave=2, deps="[01]"),
    }
    ws = make_repo(tmp_path, plans)
    ctx = make_ctx(ws, {"gsd-executor": executor_script("01")}, workspaces=worktrees(tmp_path))
    picks = iter(["Execute", "Review first", "Skip"])

    def menu(question: Mapping[str, Any]) -> Any:
        return next(picks) if question["id"] == "core.execute.interactive_plan" else None

    answers = {"core.execute.interactive_plan": menu, "core.execute.interactive_review": "Skip"}
    result = await run(execute_graph(), ctx, {"phase": "1", "interactive": True}, answers)
    assert result.question_ids == [
        "core.execute.interactive_plan",
        "core.execute.interactive_plan",
        "core.execute.interactive_review",
    ]
    assert statuses(result.output) == {"01-01": "complete"}
    assert (ws.root / f"{PHASE_DIR}/01-01-SUMMARY.md").exists()
    assert not (tmp_path / "wt").exists()  # inline: no isolation


async def test_interactive_stop_ends_the_run_with_progress_saved(tmp_path: Path) -> None:
    ws = make_repo(tmp_path, {"01": plan_text("01")})
    ctx = make_ctx(ws, {}, workspaces=SharedWorkspaceFactory())
    result = await run(
        execute_graph(), ctx, {"phase": "1", "interactive": True}, {"core.execute.interactive_plan": "Stop"}
    )
    assert result.output["status"] == "stopped"


# -- discovery and gates ---------------------------------------------------------------------------
def summaries(*plans: str, status: str = "complete") -> dict[str, str]:
    return {
        f"{PHASE_DIR}/01-{p}-SUMMARY.md": f"---\nphase: 01-foundation\nplan: 01-{p}\nstatus: {status}\n---\n\n# S\n\n## Self-Check: PASSED\n"
        for p in plans
    }


def verification(status: str = "passed") -> dict[str, str]:
    return {
        f"{PHASE_DIR}/01-VERIFICATION.md": f"---\nphase: 01-foundation\nverified: 2026-01-01T00:00:00Z\nstatus: {status}\nscore: 1/1\n---\n\n# V\n"
    }


async def test_all_plans_summarized_without_a_verification_resumes_at_the_phase_gates(tmp_path: Path) -> None:
    ws = make_repo(tmp_path, extra=summaries("01", "02", "03"))
    calls: list[Any] = []
    ctx = make_ctx(ws, {})
    graph = execute_graph(overrides=ExecuteOverrides(verify=verify_stub("gaps_found", calls=calls)))
    out = (await run(graph, ctx, {"phase": "1"})).output
    assert len(calls) == 1 and out["status"] == "gaps_found"
    assert out["results"] == {}  # no executor ran


async def test_verified_and_marked_complete_is_finished_and_verified_but_unmarked_resumes_at_update_roadmap(
    tmp_path: Path,
) -> None:
    marked = ROADMAP.replace("- [ ] **Phase 1: Foundation**", "- [x] **Phase 1: Foundation**")
    done = make_repo(
        tmp_path / "a",
        extra={**summaries("01", "02", "03"), **verification(), ".planning/ROADMAP.md": marked},
    )
    calls: list[Any] = []
    out = (
        await run(
            execute_graph(overrides=ExecuteOverrides(verify=verify_stub(calls=calls))),
            make_ctx(done, {}),
            {"phase": "1"},
        )
    ).output
    assert out["status"] == "passed" and out["reason"] == "No matching incomplete plans" and not calls
    unmarked = make_repo(tmp_path / "b", extra={**summaries("01", "02", "03"), **verification()})
    out = (
        await run(
            execute_graph(overrides=ExecuteOverrides(verify=verify_stub(calls=calls))),
            make_ctx(unmarked, {}),
            {"phase": "1", "transition": False},
        )
    ).output
    assert out["status"] == "passed" and not calls
    assert "[x] **Phase 1: Foundation**" in (unmarked.root / ".planning/ROADMAP.md").read_text()


async def test_a_filter_with_nothing_left_stops_and_a_wave_filter_refuses_to_skip_earlier_waves(
    tmp_path: Path,
) -> None:
    ws = make_repo(tmp_path)
    ctx = make_ctx(ws, {})
    out = (await run(execute_graph(), ctx, {"phase": "1", "gaps_only": True})).output
    assert out["status"] == "stopped" and out["reason"] == "No matching incomplete plans"
    out = (await run(execute_graph(), ctx, {"phase": "1", "wave": 2})).output
    assert out["status"] == "blocked" and "earlier waves" in out["reason"]


async def test_a_halted_plan_blocks_its_dependents_and_the_phase_is_reported_stuck(tmp_path: Path) -> None:
    ws = make_repo(
        tmp_path,
        {"01": plan_text("01"), "02": plan_text("02", wave=2, deps="[01]")},
        extra=summaries("01", status="halted"),
    )
    out = (await run(execute_graph(), make_ctx(ws, {}), {"phase": "1"})).output
    assert out["status"] == "blocked" and out["reason"].startswith(
        "Phase stuck: 01-02 blocked by halted 01-01"
    )


async def test_duplicate_threat_ids_are_a_hard_stop_before_any_dispatch(tmp_path: Path) -> None:
    register = "\n<threat_model>\n| T-01-01 | Spoofing | login | mitigate | x |\n</threat_model>\n"
    plans = {"01": plan_text("01") + register, "02": plan_text("02") + register}
    ws = make_repo(tmp_path, plans)
    ctx = make_ctx(ws, {})
    out = (await run(execute_graph(), ctx, {"phase": "1"})).output
    assert (
        out["status"] == "blocked" and "THREAT ID DUPLICATES" in out["reason"] and "T-01-01" in out["reason"]
    )
    assert out.get("results", {}) == {}


async def test_the_safe_resume_gate_asks_before_spawning_over_commits_without_a_summary(
    tmp_path: Path,
) -> None:
    ws = make_repo(tmp_path, {"01": plan_text("01")})
    sh(ws.root, "echo x > w.txt && git add -A && git commit -q -m 'feat(01-01): half done'")
    close = await run(
        execute_graph(), make_ctx(ws, {}), {"phase": "1"}, {"core.execute.safe_resume": "close out manually"}
    )
    assert close.question_ids == ["core.execute.safe_resume"] and close.output["status"] == "blocked"
    skip = await run(
        execute_graph(), make_ctx(ws, {}), {"phase": "1"}, {"core.execute.safe_resume": "mark-and-skip"}
    )
    assert skip.output["status"] == "stopped" or skip.output["results"] == {}
    ctx = make_ctx(ws, {"gsd-executor": executor_script("01")}, workspaces=SharedWorkspaceFactory())
    again = await run(
        execute_graph(), ctx, {"phase": "1"}, {"core.execute.safe_resume": "re-execute from scratch"}
    )
    assert statuses(again.output) == {"01-01": "complete"}


async def test_a_plan_with_a_non_terminal_async_job_manifest_is_never_redispatched(tmp_path: Path) -> None:
    ws = make_repo(
        tmp_path,
        {"01": plan_text("01")},
        extra={".planning/async-jobs/job.json": '{"plan_id": "01-01", "status": "running"}'},
    )
    out = (await run(execute_graph(), make_ctx(ws, {}), {"phase": "1"})).output
    assert out["results"] == {} and out["status"] != "passed"


# -- verification routing --------------------------------------------------------------------------
async def test_passed_completes_the_phase_and_the_transition_flag_passes_through(tmp_path: Path) -> None:
    plans = {"01": plan_text("01")}
    for flag, expected in ((True, 1), (False, 0)):
        ws = make_repo(
            tmp_path / str(flag),
            plans,
            extra={".planning/todos/pending/fix-login.md": "---\nresolves_phase: 1\n---\n# Fix login\n"},
        )
        calls: list[Any] = []
        ctx = make_ctx(ws, {"gsd-executor": executor_script("01")}, workspaces=SharedWorkspaceFactory())
        graph = execute_graph(
            overrides=ExecuteOverrides(verify=verify_stub("passed"), transition=transition_stub(calls))
        )
        out = (await run(graph, ctx, {"phase": "1", "transition": flag})).output
        assert out["status"] == "passed"
        assert len(calls) == expected
        if flag:
            assert calls[0]["post_completion"] is True and out["next_phase"] == "02"
        roadmap = (ws.root / ".planning/ROADMAP.md").read_text()
        assert "[x] **Phase 1: Foundation**" in roadmap
        # a todo that resolves this phase is closed: moved to the completed directory
        assert not (ws.root / ".planning/todos/pending/fix-login.md").exists()
        assert (ws.root / ".planning/todos/completed/fix-login.md").exists()
        assert "docs(phase-01): complete phase execution" in sh(ws.root, "git log --format=%s")


async def test_human_needed_merges_the_items_into_the_uat_file_and_never_resets_it(tmp_path: Path) -> None:
    items = [{"description": "Open the page", "expected": "It renders"}]
    ws = make_repo(tmp_path, {"01": plan_text("01")})
    ctx = make_ctx(ws, {"gsd-executor": executor_script("01")}, workspaces=SharedWorkspaceFactory())
    graph = execute_graph(overrides=ExecuteOverrides(verify=verify_stub("human_needed", human_items=items)))
    out = (await run(graph, ctx, {"phase": "1"})).output
    assert out["status"] == "human_needed"
    uat = ws.root / f"{PHASE_DIR}/01-UAT.md"
    text = uat.read_text()
    assert "### 1. Open the page" in text and "result: [pending]" in text
    uat.write_text(text.replace("result: [pending]", "result: pass"))
    sh(ws.root, "git add -A && git commit -q -m 'uat result'")
    again = make_ctx(ws, {}, workspaces=SharedWorkspaceFactory())
    out = (await run(graph_with(items), again, {"phase": "1"})).output
    assert out["status"] == "human_needed"
    assert "result: pass" in uat.read_text() and uat.read_text().count("### 1. Open the page") == 1


def graph_with(items: Sequence[Mapping[str, str]]) -> Any:
    return execute_graph(overrides=ExecuteOverrides(verify=verify_stub("human_needed", human_items=items)))


async def test_gaps_found_reverts_the_phase_requirements_out_of_complete(tmp_path: Path) -> None:
    done = REQUIREMENTS.replace("- [ ] **REQ-01**", "- [x] **REQ-01**").replace(
        "| REQ-01 | Phase 1 | Pending |", "| REQ-01 | Phase 1 | Complete |"
    )
    ws = make_repo(tmp_path, {"01": plan_text("01")}, extra={".planning/REQUIREMENTS.md": done})
    ctx = make_ctx(ws, {"gsd-executor": executor_script("01")}, workspaces=SharedWorkspaceFactory())
    out = (await run(execute_graph(), ctx, {"phase": "1"})).output
    assert out["status"] == "gaps_found"
    requirements = (ws.root / ".planning/REQUIREMENTS.md").read_text()
    assert "- [ ] **REQ-01**" in requirements and "| REQ-01 | Phase 1 | Gaps Found |" in requirements


async def test_a_status_outside_the_closed_set_is_reported_with_its_next_action(tmp_path: Path) -> None:
    ws = make_repo(tmp_path, {"01": plan_text("01")})
    ctx = make_ctx(ws, {"gsd-executor": executor_script("01")}, workspaces=SharedWorkspaceFactory())
    graph = execute_graph(overrides=ExecuteOverrides(verify=verify_stub("unclear")))
    out = (await run(graph, ctx, {"phase": "1"})).output
    assert out["status"] == "blocked" and "unclear" in out["reason"]


# -- loop points -----------------------------------------------------------------------------------
async def test_hook_points_run_and_a_blocking_gate_stops_the_wave(tmp_path: Path) -> None:
    ran: list[str] = []

    async def pre_step(hook_input: Any, runtime: Any) -> None:
        ran.append(f"{hook_input.point}:{hook_input.phase}")

    async def deny(hook_input: Any, runtime: Any) -> GateVerdict:
        return GateVerdict("block", "caller's check failed")

    ws = make_repo(tmp_path, {"01": plan_text("01")})
    hooks = (
        HookRegistry.empty()
        .register("execute:pre", Step(name="a", run=pre_step))
        .register("execute:wave:pre", Step(name="b", run=pre_step))
        .register("execute:wave:post", Gate(name="deny", check=deny))
    )
    ctx = make_ctx(
        ws, {"gsd-executor": executor_script("01")}, workspaces=SharedWorkspaceFactory(), hooks=hooks
    )
    out = (await run(execute_graph(), ctx, {"phase": "1"})).output
    assert ran == ["execute:pre:01", "execute:wave:pre:01"]
    assert out["status"] == "blocked" and "caller's check failed" in out["reason"]


async def test_a_step_may_replace_the_post_merge_gate(tmp_path: Path) -> None:
    async def own_gate(hook_input: Any, runtime: Any) -> None:
        return None

    ws = make_repo(tmp_path, {"01": plan_text("01")})
    hooks = HookRegistry.empty().register(
        "execute:wave:pre", Step(name="own", run=own_gate, replaces="post_merge_gate")
    )
    ctx = make_ctx(
        ws,
        {"gsd-executor": executor_script("01")},
        workspaces=SharedWorkspaceFactory(),
        hooks=hooks,
        config=config(test_command="exit 1"),
    )
    result = await run(execute_graph(), ctx, {"phase": "1"})
    assert "core.execute.post_merge_failure" not in result.question_ids
    assert result.output["status"] == "gaps_found"


# -- cross-AI, branching, isolation decision --------------------------------------------------------
async def test_cross_ai_delegation_writes_the_summary_and_a_failure_offers_retry_skip_abort(
    tmp_path: Path,
) -> None:
    extra = "cross_ai: true\n"
    ws = make_repo(tmp_path / "ok", {"01": plan_text("01", extra=extra)})
    ctx = make_ctx(
        ws,
        {},
        workspaces=SharedWorkspaceFactory(),
        config=config(
            cross_ai_execution=True,
            cross_ai_command="cat >/dev/null; printf '# Summary\\n\\nBuilt outside.\\n'",
        ),
    )
    out = (await run(execute_graph(), ctx, {"phase": "1"})).output
    assert statuses(out) == {"01-01": "complete"}
    assert "Built outside." in (ws.root / f"{PHASE_DIR}/01-01-SUMMARY.md").read_text()
    # a failing command: skip falls back to the normal executor
    bad = make_repo(tmp_path / "bad", {"01": plan_text("01", extra=extra)})
    ctx = make_ctx(
        bad,
        {"gsd-executor": executor_script("01")},
        workspaces=SharedWorkspaceFactory(),
        config=config(cross_ai_execution=True, cross_ai_command="cat >/dev/null; echo broke >&2; exit 3"),
    )
    result = await run(execute_graph(), ctx, {"phase": "1"}, {"core.execute.cross_ai_failure": "skip"})
    assert result.question_ids == ["core.execute.cross_ai_failure"]
    assert result.interrupts[0]["data"]["exit_code"] == 3 and "broke" in result.interrupts[0]["data"]["error"]
    assert statuses(result.output) == {"01-01": "complete"}
    # --no-cross-ai disables it
    off = make_repo(tmp_path / "off", {"01": plan_text("01", extra=extra)})
    ctx = make_ctx(
        off,
        {"gsd-executor": executor_script("01")},
        workspaces=SharedWorkspaceFactory(),
        config=config(cross_ai_execution=True, cross_ai_command="exit 9"),
    )
    out = (await run(execute_graph(), ctx, {"phase": "1", "cross_ai": False})).output
    assert statuses(out) == {"01-01": "complete"}


async def test_a_phase_branch_is_created_when_the_branching_strategy_asks_for_one(tmp_path: Path) -> None:
    ws = make_repo(tmp_path, {"01": plan_text("01")})
    cfg = config().with_values({"git.branching_strategy": "phase"})
    ctx = make_ctx(
        ws, {"gsd-executor": executor_script("01")}, workspaces=SharedWorkspaceFactory(), config=cfg
    )
    await run(execute_graph(), ctx, {"phase": "1"})
    assert sh(ws.root, "git branch --show-current").strip() == "gsd/phase-01-foundation"


def test_a_plan_that_touches_a_submodule_is_not_isolated() -> None:
    def plan(*files: str) -> PlanRef:
        return PlanRef(id="01-01", path="p", files_modified=list(files))

    mods = ["vendor/foo"]
    assert plan_uses_isolation(plan("src/a.py"), mods, use_worktrees=True) is True
    assert plan_uses_isolation(plan("vendor/foo/x.c"), mods, use_worktrees=True) is False
    assert plan_uses_isolation(plan("./vendor/foo/"), mods, use_worktrees=True) is False
    assert plan_uses_isolation(plan("vendor"), mods, use_worktrees=True) is False
    assert plan_uses_isolation(plan("vendor/**/*.c"), mods, use_worktrees=True) is False
    assert plan_uses_isolation(plan(), mods, use_worktrees=True) is False  # unknown paths: the safe fallback
    assert plan_uses_isolation(plan("vendor/foo/x.c"), [], use_worktrees=True) is True
    assert plan_uses_isolation(plan("src/a.py"), mods, use_worktrees=False) is False


# -- the prompt ------------------------------------------------------------------------------------
async def render(ctx: GSDContext, *, isolated: bool, workspace: Any, tdd: bool = False, **extra: Any) -> str:
    plan = PlanRef(id="01-01", path=f"{PHASE_DIR}/01-01-PLAN.md")
    state = {
        "phase": PhaseRef(number="01", name="Foundation", slug="foundation", dir=PHASE_DIR),
        "plan": plan,
        "isolated": isolated,
        "sequential": not isolated,
        "tdd": tdd,
        "prior_summaries": [f"{PHASE_DIR}/01-00-SUMMARY.md"],
        **extra,
    }
    return await render_executor_prompt(state, Runtime(context=ctx), workspace=workspace)


async def test_the_isolated_prompt_carries_the_parallel_block_and_a_bound_branch_check(
    tmp_path: Path,
) -> None:
    ws = make_repo(tmp_path, {"01": plan_text("01")})
    factory = worktrees(tmp_path)
    ctx = make_ctx(ws, {}, workspaces=factory)
    wt = await factory.isolate(ws, "01-01")
    text = await render(ctx, isolated=True, workspace=wt)
    head = (await ws.head()).strip()
    assert text.startswith("<objective>\nExecute plan 01 of phase 01-Foundation.")
    assert '[gsd:dispatch phase="01" plan="01-01"]' in text
    assert "<parallel_execution>" in text and "<sequential_execution>" not in text
    assert "<worktree_branch_check>" in text and head in text and "gsd/01-01" in text
    assert "{EXPECTED_BASE}" not in text and "{{" not in text
    assert "PROJECT_ROOT=$(git rev-parse --show-toplevel 2>/dev/null)" in text
    assert f"- ${{PROJECT_ROOT}}/{PHASE_DIR}/01-01-PLAN.md (Plan)" in text
    assert "- ${PROJECT_ROOT}/CLAUDE.md (Project instructions" in text


async def test_the_execution_context_inlines_the_listed_files_in_order(tmp_path: Path) -> None:
    registry = PromptRegistry.default()
    context = assemble_execution_context(registry, compact=False, tdd=False, context_window=200_000)
    order = [
        registry.text("core/workflows/execute-plan").strip("\n")[:60],
        registry.text("core/templates/summary").strip("\n")[:60],
        registry.text("core/references/checkpoints").strip("\n")[:60],
        registry.text("core/references/worktree-path-safety").strip("\n")[:60],
        registry.text("core/references/executor-examples").strip("\n")[:60],
    ]
    positions = [context.index(chunk) for chunk in order]
    assert positions == sorted(positions)
    assert registry.text("core/references/tdd")[:60] not in context
    thin = assemble_execution_context(registry, compact=False, tdd=True, context_window=100_000)
    assert registry.text("core/references/tdd").strip("\n")[:60] in thin
    assert registry.text("core/references/executor-examples").strip("\n")[:60] not in thin
    compact = assemble_execution_context(registry, compact=True, tdd=False, context_window=200_000)
    assert registry.text("core/templates/summary.compact").strip("\n")[:60] in compact


async def test_the_sequential_prompt_carries_the_root_pin_and_no_branch_check(tmp_path: Path) -> None:
    ws = make_repo(tmp_path, {"01": plan_text("01")})
    ctx = make_ctx(ws, {}, workspaces=SharedWorkspaceFactory())
    text = await render(ctx, isolated=False, workspace=ws)
    root = str(ws.root)
    assert "<sequential_execution>" in text and "<parallel_execution>" not in text
    assert "<worktree_branch_check>" not in text.split("<execution_context>")[0]
    pin = text.split("<project_root_pin>\n", 1)[1].split("</project_root_pin>", 1)[0]
    assert f"PINNED_ROOT='{root}'" in pin and "PINNED_ROOT='{PINNED_ROOT}'" not in pin
    assert "''|'{PINNED_ROOT}') PIN_STAGE=pin-unbound" in pin  # the unbound check keeps its literal
    assert f"PROJECT_ROOT='{root}'" in text
    assert "STATE.md updated with position and decisions" in text
    quoted = project_root_pin_block(PromptRegistry.default(), "/tmp/it's here")
    assert "PINNED_ROOT='/tmp/it'\\''s here'" in quoted


def test_the_branch_check_keeps_upstreams_guard_and_accepts_the_factorys_branch() -> None:
    registry = PromptRegistry.default()
    block = worktree_branch_check_block(registry, expected_base="abc123", branch="gsd/01-01")
    assert block.startswith("<worktree_branch_check>") and block.endswith("</worktree_branch_check>")
    assert 'ACTUAL_BASE" != "abc123"' in block and "gsd/01\\-01" not in block and "gsd/01-01" in block
    assert "main|master|develop|trunk|release" in block and "exit 42" in block
    assert "{EXPECTED_BASE}" not in block and "{EXPECTED_BASE_ALTERNATE}" not in block
    assert 'EXPECTED_BASE_ALTERNATE=""' in block


async def test_agent_skills_block_lists_the_configured_skills_that_exist(tmp_path: Path) -> None:
    ws = make_repo(tmp_path, extra={".claude/skills/lint/SKILL.md": "---\nname: lint\n---\n"})
    cfg = GSDConfig.from_mapping(
        {
            "agent_skills": {
                "gsd-executor": [".claude/skills/lint", ".claude/skills/absent", "global:x", "../x"]
            }
        }
    )
    block = await agent_skills_block(ws, cfg, "gsd-executor")
    assert (
        block
        == "<agent_skills>\nRead these user-configured skills:\n- @.claude/skills/lint/SKILL.md\n</agent_skills>"
    )
    assert await agent_skills_block(ws, GSDConfig(), "gsd-executor") == ""


async def test_the_carried_text_is_the_prompt(tmp_path: Path) -> None:
    """Every sentence of the carried spawn prompt reaches the executor's message."""
    ws = make_repo(tmp_path, {"01": plan_text("01")})
    ctx = make_ctx(ws, {}, workspaces=SharedWorkspaceFactory())
    text = await render(ctx, isolated=False, workspace=ws, tdd=True)
    for sentence in (
        "Commit each task atomically. Create SUMMARY.md.",
        "Read these files at execution start using the Read tool.",
        "prefer those tools over Grep/Glob for code navigation when available.",
        "SUMMARY.md created in plan directory",
        "Execute a phase prompt (PLAN.md) and create the outcome summary (SUMMARY.md).",
        "Red-Green-Refactor",
    ):
        assert sentence in text


async def test_a_contribution_at_a_loop_point_reaches_the_executors_system_prompt(tmp_path: Path) -> None:
    from gsd_langgraph import Contribution

    ws = make_repo(tmp_path, {"01": plan_text("01")})
    hint_plans(ws, {"01": "exec-a"})
    hooks = HookRegistry.empty().register(
        "execute:wave:pre",
        Contribution(name="house-rules", into="executor", text="HOUSE RULE: never touch vendor/."),
    )
    ctx = make_ctx(
        ws,
        {"exec-a": executor_script("01")},
        workspaces=SharedWorkspaceFactory(),
        executors={"exec-a": spec("exec-a")},
        hooks=hooks,
    )
    await run(execute_graph(), ctx, {"phase": "1"})
    system = ctx.models.roles["exec-a"].calls[0][0]
    assert "HOUSE RULE: never touch vendor/." in str(system.content)


async def test_tdd_applicability_adds_the_tdd_reference_to_the_prompt(tmp_path: Path) -> None:
    ws = make_repo(tmp_path, {"01": plan_text("01", extra="type: tdd\n")})
    ctx = make_ctx(ws, {}, workspaces=SharedWorkspaceFactory())
    text = await render(ctx, isolated=False, workspace=ws)
    assert PromptRegistry.default().text("core/references/tdd").strip("\n")[:60] in text
    plain = make_repo(tmp_path / "plain", {"01": plan_text("01")})
    text = await render(
        make_ctx(plain, {}, workspaces=SharedWorkspaceFactory()), isolated=False, workspace=plain
    )
    assert PromptRegistry.default().text("core/references/tdd").strip("\n")[:60] not in text


async def test_execute_plan_overrides_replace_the_executor_and_the_self_check(tmp_path: Path) -> None:
    ws = make_repo(tmp_path, {"01": plan_text("01")})
    checked: list[str] = []

    async def own_check(state: Any, runtime: Any) -> dict[str, Any]:
        checked.append(state["plan"].id)
        return {
            "check_passed": True,
            "check_reasons": [],
            "summary_path": None,
            "self_check": "passed",
            "deviations": [],
            "commits": [],
        }

    graph = build_execute_plan_graph(
        checkpointer=InMemorySaver(),
        overrides=ExecutePlanOverrides(executor=spec("exec-a"), self_check=own_check),
    )
    ctx = make_ctx(ws, {"exec-a": executor_script("01")}, workspaces=worktrees(tmp_path))
    plan = PlanRef(id="01-01", path=f"{PHASE_DIR}/01-01-PLAN.md")
    out = await graph.ainvoke(
        {"phase": "1", "plan": plan, "workspace_key": "01-01", "isolated": True},
        {"configurable": {"thread_id": "o"}},
        context=ctx,
    )
    assert out["status"] == "complete" and checked == ["01-01"]
    assert ctx.models.roles["exec-a"].calls  # the override ran in place of gsd-executor


async def test_the_commit_probe_can_be_dropped(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from gsd_langgraph.core import execute as mod

    seen: list[bool] = []

    async def probe(ws: Any, plan_id: str) -> Any:
        seen.append(True)
        return []

    original = mod.plan_commits
    mod.plan_commits = probe
    try:
        ws = make_repo(tmp_path, {"01": plan_text("01")})
        state = {
            "phase": PhaseRef(number="01", dir=PHASE_DIR, name="Foundation"),
            "plan": PlanRef(id="01-01", path=f"{PHASE_DIR}/01-01-PLAN.md"),
            "workspace_key": None,
        }
        runtime = SimpleNamespace(context=make_ctx(ws, {}))
        without = await mod.check_plan(state, runtime, check_commits=False)
        assert seen == [] and "no commit of the plan on this branch" not in without["check_reasons"]
        with_probe = await mod.check_plan(state, runtime)
        assert seen == [True] and "no commit of the plan on this branch" in with_probe["check_reasons"]
    finally:
        mod.plan_commits = original
