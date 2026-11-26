"""The whole flow: entry, the phase queue with its filters, the lifecycle, and resume after a crash.

The stages are stubs (``flow_stubs``) that do what the stages do to the planning files; the phase graph
is the real one.  What is under test is the driver: which phases run, in which order, what stops it, and
that a resumed run repeats only the step that was in flight.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from gsd_langgraph.context import Limits
from gsd_langgraph.core.flow import FlowOverrides, build_phase_graph, build_project_graph
from gsd_langgraph.hooks import HookRegistry
from gsd_langgraph.interaction import Answer, StaticPolicy
from gsd_langgraph.testing import make_context, run_until_interrupt


def _load(name: str) -> Any:
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_gsd_tests_flow_{name}", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


kit = _load("flow_stubs")

BLOCKER = "core.flow.blocker"
LIFECYCLE_BLOCKER = "core.flow.lifecycle_blocker"
DONE = {"core.flow.next_milestone": "Done"}


def per_phase(statuses: Mapping[str, list[str]]) -> Any:
    """An execute stub whose verification status depends on the phase and on how often it ran."""
    seen: dict[str, int] = {}

    async def effect(state: Any, runtime: Any, n: int) -> dict[str, Any]:
        number = kit.number_of(state)
        seen[number] = seen.get(number, 0) + 1
        options = statuses.get(number, ["passed"])
        status = options[min(seen[number] - 1, len(options) - 1)]
        await kit.write(runtime, f"{kit.DIRS[number]}/{number.zfill(2)}-01-SUMMARY.md", "# Summary\n")
        await kit.write(
            runtime, f"{kit.DIRS[number]}/{number.zfill(2)}-VERIFICATION.md", kit.verification(status)
        )
        return {"status": status}

    return effect


def flow(
    calls: Any,
    *,
    execute: Any = None,
    audit: str | None = "passed",
    new_project: Any = None,
    new_milestone: Any = None,
    hooks_phase: Any = None,
) -> FlowOverrides:
    phase_overrides = hooks_phase or kit.phase_stubs(calls, execute=execute or per_phase({}))
    return FlowOverrides(
        phase=build_phase_graph(overrides=phase_overrides),
        new_project=kit.stage("new_project", calls, new_project),
        new_milestone=kit.stage("new_milestone", calls, new_milestone),
        audit=kit.stage("audit", calls, kit.audit_effect(audit)),
        complete=kit.stage("complete", calls, kit.complete_effect),
    )


async def run(
    tmp_path: Path,
    overrides: FlowOverrides,
    answers: Any = None,
    *,
    state: str = kit.STATE,
    policy: Any = None,
    limits: Limits | None = None,
    files: Mapping[str, str] | None = None,
    workspace: Any = None,
    **inputs: Any,
) -> tuple[Any, kit.Script, Any]:
    ws = workspace or kit.project(tmp_path / "p", state=state, extra=files)
    extra: dict[str, Any] = {"hooks": HookRegistry.empty()}
    if policy is not None:
        extra["policy"] = policy
    if limits is not None:
        extra["limits"] = limits
    ctx = make_context(ws, **extra)
    script = kit.Script({**DONE, **(answers or {})})
    graph = build_project_graph(checkpointer=InMemorySaver(), overrides=overrides)
    result = await run_until_interrupt(graph, inputs, ctx, script)
    return result.output, script, ws


# -- from the roadmap to a completed milestone ----------------------------------------------------
async def test_two_phases_and_the_lifecycle_from_an_idea_to_a_completed_milestone(tmp_path: Path) -> None:
    calls = kit.Calls()
    out, script, ws = await run(tmp_path, flow(calls), {})
    assert out["status"] == "complete"
    assert out["completed"] == ["1", "2"]
    assert out["milestone"] == "v1.0"
    assert calls.names == [
        *("discuss", "plan", "execute", "transition"),
        *("discuss", "plan", "execute", "transition"),
        *("audit", "complete"),
    ]
    assert await ws.exists(".planning/milestones/v1.0-ROADMAP.md")
    # the only question of a clean run is the offer of the next milestone, which the policy answers
    assert script.ids == ["core.flow.next_milestone"] or script.ids == []


async def test_a_static_policy_answers_every_question_so_that_nothing_interrupts(tmp_path: Path) -> None:
    calls = kit.Calls()
    ws = kit.project(tmp_path / "p")
    ctx = make_context(
        ws, hooks=HookRegistry.empty(), policy=StaticPolicy({"core.flow.next_milestone": "Done"})
    )
    graph = build_project_graph(checkpointer=InMemorySaver(), overrides=flow(calls))
    cfg = {"configurable": {"thread_id": "t"}}
    out = await graph.ainvoke({}, cfg, context=ctx, durability="sync")
    assert "__interrupt__" not in out
    assert out["status"] == "complete"


async def test_a_run_with_auto_never_offers_the_next_milestone(tmp_path: Path) -> None:
    calls = kit.Calls()
    out, script, _ = await run(tmp_path, flow(calls), {}, auto=True)
    assert out["status"] == "complete"
    assert script.asked == []


async def next_roadmap(state: Any, runtime: Any, n: int) -> None:
    roadmap = kit.ROADMAP.replace("v1.0 Demo", "v2.0 Next").replace(
        "- [ ] **Phase 1: Foundation** - base\n- [ ] **Phase 2: Auth** - login",
        "- [ ] **Phase 3: Billing** - pay",
    )
    roadmap = roadmap.replace("### Phase 1: Foundation", "### Phase 3: Billing").split("### Phase 2: Auth")[0]
    await kit.write(runtime, ".planning/ROADMAP.md", roadmap + "\n")


async def test_the_next_milestone_is_started_when_given_and_its_phases_run(tmp_path: Path) -> None:
    calls = kit.Calls()
    out, _, _ = await run(tmp_path, flow(calls, new_milestone=next_roadmap), {}, next_milestone="v2")
    assert calls.of("new_milestone") == [{"milestone": "v2", "auto": False}]
    assert out["completed"] == ["1", "2", "3"]


async def test_the_next_milestone_is_given_its_own_documents_and_auto(tmp_path: Path) -> None:
    calls = kit.Calls()
    out, script, _ = await run(
        tmp_path,
        flow(calls, new_milestone=next_roadmap),
        {},
        documents=["docs/brief.md"],
        auto=True,
        next_milestone=True,
        milestone_documents=["docs/v2.md", "Billing by invoice"],
    )
    assert calls.of("new_milestone") == [{"auto": True, "documents": ["docs/v2.md", "Billing by invoice"]}]
    assert out["completed"] == ["1", "2", "3"]
    assert script.asked == []


# -- the filters ----------------------------------------------------------------------------------
async def test_from_starts_at_that_phase_and_the_milestone_is_not_completed(tmp_path: Path) -> None:
    calls = kit.Calls()
    out, _, _ = await run(tmp_path, flow(calls), {}, from_phase="2")
    assert out["completed"] == ["2"]
    assert "audit" not in calls.names  # phase 1 is still incomplete: no lifecycle
    assert out["status"] == "phases_complete"


async def test_to_stops_after_that_phase(tmp_path: Path) -> None:
    calls = kit.Calls()
    out, _, _ = await run(tmp_path, flow(calls), {}, to_phase="1")
    assert out["completed"] == ["1"]
    assert out["status"] == "phases_complete"
    assert "audit" not in calls.names


async def test_to_on_an_already_completed_target_has_nothing_to_do(tmp_path: Path) -> None:
    done = kit.verification("passed")
    files = {
        f"{kit.DIRS['1']}/01-01-PLAN.md": "---\nwave: 1\n---\n",
        f"{kit.DIRS['1']}/01-01-SUMMARY.md": "# S\n",
        f"{kit.DIRS['1']}/01-VERIFICATION.md": done,
    }
    calls = kit.Calls()
    out, _, _ = await run(tmp_path, flow(calls), {}, files=files, to_phase="1")
    assert out["status"] == "nothing_to_do"
    assert calls.names == []


async def test_only_runs_exactly_one_phase_and_skips_the_lifecycle(tmp_path: Path) -> None:
    calls = kit.Calls()
    out, _, _ = await run(tmp_path, flow(calls), {}, only_phase="2")
    assert out["completed"] == ["2"]
    assert out["status"] == "phases_complete"
    assert {i["phase"].number for i in calls.of("execute")} == {"2"}
    assert "audit" not in calls.names


async def test_only_on_a_complete_phase_exits_with_nothing_to_do(tmp_path: Path) -> None:
    files = {
        f"{kit.DIRS['1']}/01-01-PLAN.md": "---\nwave: 1\n---\n",
        f"{kit.DIRS['1']}/01-01-SUMMARY.md": "# S\n",
        f"{kit.DIRS['1']}/01-VERIFICATION.md": kit.verification("passed"),
    }
    calls = kit.Calls()
    out, _, _ = await run(tmp_path, flow(calls), {}, files=files, only_phase="1")
    assert out["status"] == "nothing_to_do"


# -- what stops the run, and what does not --------------------------------------------------------
async def test_skip_goes_on_to_the_next_phase_and_the_skipped_phase_is_not_retried(tmp_path: Path) -> None:
    calls = kit.Calls()
    out, _, _ = await run(
        tmp_path,
        flow(calls, execute=per_phase({"1": ["bogus"]})),
        {BLOCKER: "Skip this phase"},
    )
    assert out["skipped"] == ["1"]
    assert out["completed"] == ["2"]
    assert out["status"] == "phases_complete"  # phase 1 stays incomplete: no audit, no completion
    assert calls.count("audit") == 0


async def test_stop_ends_the_run_and_the_next_phase_does_not_run(tmp_path: Path) -> None:
    calls = kit.Calls()
    out, _, _ = await run(
        tmp_path, flow(calls, execute=per_phase({"1": ["bogus"]})), {BLOCKER: "Stop autonomous mode"}
    )
    assert out["status"] == "stopped"
    assert out["completed"] in ([], None)
    assert {i["phase"].number for i in calls.of("execute")} == {"1"}


async def test_three_failed_retries_stop_the_whole_run_with_needs_human(tmp_path: Path) -> None:
    calls = kit.Calls()
    out, script, ws = await run(
        tmp_path, flow(calls, execute=per_phase({"1": ["bogus"]})), {BLOCKER: "Fix and retry"}
    )
    assert out["status"] == "needs_human"
    assert script.ids == [BLOCKER] * 3
    assert "## Needs Human" in await ws.read_text(".planning/STATE.md")
    assert {i["phase"].number for i in calls.of("execute")} == {"1"}


async def test_a_phase_with_deferred_verification_in_state_is_dropped_from_the_queue_and_stops_the_run(
    tmp_path: Path,
) -> None:
    state = (
        kit.STATE
        + "\n## Deferred Verification\n\n| Phase | State | Resume |\n|-------|-------|--------|\n"
        + "| 1 | verification_deferred_human | /gsd:verify-work 1 |\n"
    )
    calls = kit.Calls()
    out, _, _ = await run(tmp_path, flow(calls), {}, state=state)
    assert {i["phase"].number for i in calls.of("execute")} == {"2"}
    assert out["status"] == "deferred_pending"
    assert "audit" not in calls.names
    assert "Resume them with the commands listed in Deferred Verification" in out["message"]


async def test_a_deferral_in_this_run_goes_on_to_the_next_phase_and_then_stops_with_it_pending(
    tmp_path: Path,
) -> None:
    calls = kit.Calls()
    answers = {
        "core.flow.human_needed": "Continue without validation",
        BLOCKER: "Skip this phase",
    }
    out, _, ws = await run(tmp_path, flow(calls, execute=per_phase({"1": ["human_needed"]})), answers)
    assert out["deferred"] == ["1"]
    assert out["completed"] == ["2"]
    assert out["status"] == "deferred_pending"
    assert "verification_deferred_human" in await ws.read_text(".planning/STATE.md")


async def test_blockers_in_state_are_raised_before_the_next_phase_runs(tmp_path: Path) -> None:
    state = kit.STATE.replace("None yet.", "- The payment sandbox key has expired")
    calls = kit.Calls()
    out, script, _ = await run(tmp_path, flow(calls), {BLOCKER: "Stop autonomous mode"}, state=state)
    assert out["status"] == "stopped"
    assert "encountered an issue: The payment sandbox key has expired" in script.asked[0]["text"]
    assert calls.names == []


async def test_skipping_a_state_blocker_acknowledges_it_for_the_run(tmp_path: Path) -> None:
    state = kit.STATE.replace("None yet.", "- The payment sandbox key has expired")
    calls = kit.Calls()
    out, script, _ = await run(tmp_path, flow(calls), {BLOCKER: "Skip this phase"}, state=state)
    assert script.ids.count(BLOCKER) == 1  # asked once, not before every phase
    assert out["skipped"] == ["1"]
    assert out["completed"] == ["2"]


async def test_the_flow_is_bounded_by_the_iteration_limit(tmp_path: Path) -> None:
    calls = kit.Calls()
    out, _, _ = await run(
        tmp_path, flow(calls), {}, limits=Limits(flow_iterations=1, retry_initial_delay=0.0)
    )
    assert out["status"] == "iteration_limit"
    assert out["completed"] == ["1"]


# -- the lifecycle --------------------------------------------------------------------------------
async def test_audit_gaps_continue_anyway_completes_the_milestone(tmp_path: Path) -> None:
    calls = kit.Calls()
    answers = {"core.flow.audit_gaps": "Continue anyway — accept gaps", **DONE}
    out, script, _ = await run(tmp_path, flow(calls, audit="gaps_found"), answers)
    assert out["status"] == "complete"
    assert "core.flow.audit_gaps" in script.ids


async def test_audit_tech_debt_stop_goes_to_the_lifecycle_blocker(tmp_path: Path) -> None:
    calls = kit.Calls()
    answers = {
        "core.flow.audit_tech_debt": "Stop — address debt first",
        LIFECYCLE_BLOCKER: "Stop autonomous mode",
    }
    out, script, _ = await run(tmp_path, flow(calls, audit="tech_debt"), answers)
    assert out["status"] == "stopped"
    assert "User stopped — tech debt to address." in script.asked[-1]["text"]
    assert "complete" not in calls.names


async def test_an_audit_without_a_report_is_a_blocker_and_retry_reruns_it(tmp_path: Path) -> None:
    calls = kit.Calls()
    answers = {LIFECYCLE_BLOCKER: "Stop autonomous mode"}
    out, script, _ = await run(tmp_path, flow(calls, audit=None), answers)
    assert out["status"] == "stopped"
    assert "Audit did not produce results — audit file missing or malformed." in script.asked[0]["text"]
    retry = kit.Calls()
    out, script, _ = await run(
        tmp_path / "r",
        flow(retry, audit=None),
        {LIFECYCLE_BLOCKER: ["Fix and retry", "Stop autonomous mode"]},
    )
    assert retry.count("audit") == 2


async def test_a_complete_milestone_that_archived_nothing_is_a_blocker(tmp_path: Path) -> None:
    calls = kit.Calls()
    ov = flow(calls)
    ov = FlowOverrides(phase=ov.phase, audit=ov.audit, complete=kit.stage("complete", calls))
    out, script, _ = await run(tmp_path, ov, {LIFECYCLE_BLOCKER: "Stop autonomous mode"})
    assert out["status"] == "stopped"
    assert "Complete milestone did not produce expected archive files." in script.asked[0]["text"]


# -- the entry ------------------------------------------------------------------------------------
async def test_with_no_project_the_flow_starts_with_new_project_and_then_runs_the_phases(
    tmp_path: Path,
) -> None:
    calls = kit.Calls()
    from gsd_langgraph.testing import seed

    ws = seed(tmp_path / "empty", {"README.md": "x\n"})

    async def create(state: Any, runtime: Any, n: int) -> None:
        await kit.write(runtime, ".planning/PROJECT.md", "# Demo\n")
        await kit.write(runtime, ".planning/ROADMAP.md", kit.ROADMAP)
        await kit.write(runtime, ".planning/STATE.md", kit.STATE)

    out, _, _ = await run(
        tmp_path,
        flow(calls, new_project=create),
        {},
        workspace=ws,
        idea="A CLI",
        documents=["spec.md"],
        auto=True,
    )
    assert calls.names[0] == "new_project"
    assert calls.of("new_project") == [{"idea": "A CLI", "documents": ["spec.md"], "auto": True}]
    assert out["status"] == "complete"


async def test_a_project_without_a_roadmap_says_to_start_a_milestone(tmp_path: Path) -> None:
    from gsd_langgraph.testing import seed

    ws = seed(tmp_path / "p2", {".planning/PROJECT.md": "# Demo\n"})
    out, _, _ = await run(tmp_path, flow(kit.Calls()), {}, workspace=ws)
    assert out["status"] == "no_roadmap"
    assert out["message"] == "No ROADMAP.md found. Run /gsd:new-milestone first."


# -- resume ---------------------------------------------------------------------------------------
async def test_a_crash_in_the_second_phase_resumes_without_repeating_a_completed_step(tmp_path: Path) -> None:
    calls = kit.Calls()
    crashed = {"done": False}
    inner = per_phase({})

    async def execute(state: Any, runtime: Any, n: int) -> dict[str, Any]:
        if kit.number_of(state) == "2" and not crashed["done"]:
            crashed["done"] = True
            raise RuntimeError("injected crash")
        return await inner(state, runtime, n)

    ws = kit.project(tmp_path / "p")
    ctx = make_context(
        ws, hooks=HookRegistry.empty(), policy=StaticPolicy({"core.flow.next_milestone": "Done"})
    )
    graph = build_project_graph(checkpointer=InMemorySaver(), overrides=flow(calls, execute=execute))
    cfg = {"configurable": {"thread_id": "resume"}, "recursion_limit": 1000}
    with pytest.raises(RuntimeError, match="injected crash"):
        await graph.ainvoke({}, cfg, context=ctx, durability="sync")
    assert calls.names == ["discuss", "plan", "execute", "transition", "discuss", "plan", "execute"]
    out = await graph.ainvoke(None, cfg, context=ctx, durability="sync")
    assert out["status"] == "complete"
    assert out["completed"] == ["1", "2"]
    # nothing that had completed ran again: phase 1 once, phase 2's discuss and plan once, and only the
    # step in flight (the execute that crashed) was repeated
    assert calls.names[7:] == ["execute", "transition", "audit", "complete"]
    assert calls.count("discuss") == 2 and calls.count("plan") == 2 and calls.count("execute") == 3


async def test_an_interrupt_in_a_phase_resumes_inside_that_phase(tmp_path: Path) -> None:
    calls = kit.Calls()
    ws = kit.project(tmp_path / "p")
    ctx = make_context(ws, hooks=HookRegistry.empty())
    graph = build_project_graph(
        checkpointer=InMemorySaver(), overrides=flow(calls, execute=per_phase({"1": ["bogus", "passed"]}))
    )
    cfg = {"configurable": {"thread_id": "q"}, "recursion_limit": 1000}
    out = await graph.ainvoke({"only_phase": "1"}, cfg, context=ctx, durability="sync")
    (pending,) = out["__interrupt__"]
    assert pending.value["id"] == BLOCKER
    out = await graph.ainvoke(
        Command(resume={pending.id: Answer(choice="Fix and retry").to_dict()}),
        cfg,
        context=ctx,
        durability="sync",
    )
    assert out["completed"] == ["1"]
    assert calls.count("discuss") == 1 and calls.count("plan") == 1 and calls.count("execute") == 2


# -- the phase graph over the real plan, execute and verify stages --------------------------------
REAL_CONFIG = '{"workflow": {"research": false, "nyquist_validation": false, "plan_check": true}, "planning": {"commit_docs": false}}'


def real_turns(number: str) -> dict[str, list[Any]]:
    """The scripted turns of the plan, execute and verify roles for one phase of the fixture project."""
    from gsd_langgraph.core.execute import PlanComplete as ExecutorDone
    from gsd_langgraph.core.plan import CheckerResult, PlanningComplete
    from gsd_langgraph.testing import returns, says, write_file

    phase_dir = kit.DIRS[number]
    padded = number.zfill(2)
    plan = (
        f'---\nphase: {padded}\nplan: "01"\ntype: execute\nwave: 1\ndepends_on: []\nfiles_modified: [src/p{number}.py]\n'
        f"autonomous: true\nrequirements: [REQ-0{number}]\n---\n\n<objective>\nBuild part {number}.\n</objective>\n\n"
        f'<tasks>\n<task type="auto">\n  <name>Task one</name>\n  <files>src/p{number}.py</files>\n  <action>x</action>\n'
        "  <verify>\n    <automated>true</automated>\n    <fails_when>non-zero exit</fails_when>\n"
        "  </verify>\n  <done>done</done>\n</task>\n</tasks>\n"
    )
    summary = (
        f"---\nphase: {padded}\nplan: {padded}-01\nstatus: complete\nkey-files:\n  created: [src/p{number}.py]\n---\n\n"
        f"# Phase {number} Plan 01: Summary\n\n**Built**\n\n## Deviations from Plan\n\nNone.\n\n## Self-Check: PASSED\n"
    )
    done = ExecutorDone(
        plan=f"{padded}-01",
        tasks="1/1",
        summary=f"{phase_dir}/{padded}-01-SUMMARY.md",
        commits=[],
        duration="1 min",
    )
    return {
        "gsd-planner": [write_file(f"{phase_dir}/{padded}-01-PLAN.md", plan), returns(PlanningComplete())],
        "gsd-plan-checker": [returns(CheckerResult(marker="## VERIFICATION PASSED"))],
        "gsd-executor": [
            write_file(f"src/p{number}.py", "print('built')\n"),
            write_file(f"{phase_dir}/{padded}-01-SUMMARY.md", summary),
            returns(done),
        ],
        "gsd-verifier": [
            write_file(f"{phase_dir}/{padded}-VERIFICATION.md", kit.verification("passed")),
            says("## Verification Complete"),
        ],
    }


def real_scripts(*numbers: str) -> dict[str, list[Any]]:
    merged: dict[str, list[Any]] = {}
    for number in numbers:
        for role, turns in real_turns(number).items():
            merged.setdefault(role, []).extend(turns)
    return merged


def real_context(tmp_path: Path, *numbers: str, hooks: HookRegistry | None = None) -> Any:
    from gsd_langgraph import GSDContext, GuardSet, Limits, PromptRegistry
    from gsd_langgraph.testing import scripted_models

    files = {
        ".planning/config.json": REAL_CONFIG,
        ".planning/REQUIREMENTS.md": "# Requirements\n\n- [ ] **REQ-01**: The base runs\n- [ ] **REQ-02**: Login\n",
        **{
            f"{kit.DIRS[n]}/{n.zfill(2)}-CONTEXT.md": "<decisions>\n## Implementation Decisions\n\nNone.\n</decisions>\n"
            for n in numbers
        },
    }
    ws = kit.project(tmp_path / "p", extra=files)
    return GSDContext(
        models=scripted_models(real_scripts(*numbers)),
        workspace=ws,
        prompts=PromptRegistry.default(),
        hooks=hooks if hooks is not None else HookRegistry.empty(),
        guards=GuardSet.none(),
        limits=Limits(retry_initial_delay=0.0),
    )


SKIP_RESEARCH = {"core.plan.research_decision": "Skip research"}


async def test_one_phase_runs_through_the_real_plan_execute_and_verify_stages(tmp_path: Path) -> None:
    from gsd_langgraph.core.flow import PhaseOverrides

    calls = kit.Calls()
    ctx = real_context(tmp_path, "1")
    overrides = PhaseOverrides(transition=kit.stage("transition", calls))
    graph = build_phase_graph(checkpointer=InMemorySaver(), overrides=overrides)
    result = await run_until_interrupt(graph, {"phase": "1"}, ctx, SKIP_RESEARCH)
    assert result.output["outcome"] == "passed", result.output
    assert calls.names == ["transition"]  # discuss was skipped (CONTEXT.md exists); the rest ran for real
    for role, model in ctx.models.roles.items():
        assert model.remaining == 0, role  # every scripted turn was used, and none was run twice
    assert await ctx.workspace.exists(f"{kit.DIRS['1']}/01-01-SUMMARY.md")
    assert "status: passed" in await ctx.workspace.read_text(f"{kit.DIRS['1']}/01-VERIFICATION.md")


async def test_the_whole_flow_over_the_real_phase_stages_runs_a_callers_hooks_where_expected(
    tmp_path: Path,
) -> None:
    from gsd_langgraph.core.flow import PhaseOverrides
    from gsd_langgraph.hooks import Gate, GateVerdict, Step

    calls = kit.Calls()
    seen: list[str] = []

    async def after_planning(hook_input: Any, runtime: Any) -> None:
        seen.append(f"step {hook_input.point} {hook_input.phase}")

    async def after_wave(hook_input: Any, runtime: Any) -> GateVerdict:
        seen.append(f"gate {hook_input.point} {hook_input.phase}")
        return GateVerdict("pass")

    async def review_panel(hook_input: Any, runtime: Any) -> None:
        seen.append(f"panel {hook_input.point} {hook_input.phase}")

    hooks = (
        HookRegistry.empty()
        .register("plan:post", Step(name="acceptance-tests", run=after_planning))
        .register("execute:wave:post", Gate(name="reuse-check", check=after_wave))
        .register("verify:post", Step(name="panel", run=review_panel, replaces="code_review_gate"))
    )
    ctx = real_context(tmp_path, "1", "2", hooks=hooks)
    phase_overrides = PhaseOverrides(transition=kit.stage("transition", calls))
    overrides = FlowOverrides(
        phase=build_phase_graph(overrides=phase_overrides),
        audit=kit.stage("audit", calls, kit.audit_effect("passed")),
        complete=kit.stage("complete", calls, kit.complete_effect),
    )
    graph = build_project_graph(checkpointer=InMemorySaver(), overrides=overrides)
    result = await run_until_interrupt(graph, {}, ctx, {**SKIP_RESEARCH, **DONE})
    assert result.output["status"] == "complete", result.output
    assert result.output["completed"] == ["1", "2"]
    assert calls.names == ["transition", "transition", "audit", "complete"]
    for phase in ("1", "2"):
        assert f"step plan:post {phase}" in seen
        assert f"gate execute:wave:post {phase}" in seen
        assert f"panel verify:post {phase}" in seen  # the caller's panel took the review gate's place
    for role, model in ctx.models.roles.items():
        assert model.remaining == 0, role


async def test_a_crash_in_the_second_phase_of_the_real_stages_resumes_without_repeating_a_role(
    tmp_path: Path,
) -> None:
    from gsd_langgraph.core.flow import PhaseOverrides
    from gsd_langgraph.testing import InjectedCrash, crash_after

    calls = kit.Calls()
    ctx = real_context(tmp_path, "1", "2")
    executor = ctx.models.roles["gsd-executor"]
    crash_after(executor, 4)  # phase 1 used the executor's first three calls; the fifth call dies once
    overrides = FlowOverrides(
        phase=build_phase_graph(overrides=PhaseOverrides(transition=kit.stage("transition", calls))),
        audit=kit.stage("audit", calls, kit.audit_effect("passed")),
        complete=kit.stage("complete", calls, kit.complete_effect),
    )
    graph = build_project_graph(checkpointer=InMemorySaver(), overrides=overrides)
    cfg = {"configurable": {"thread_id": "real-resume"}, "recursion_limit": 1000}
    from gsd_langgraph import StaticPolicy

    ctx = ctx.evolve(policy=StaticPolicy({**SKIP_RESEARCH, **DONE}))
    with pytest.raises(InjectedCrash):
        await graph.ainvoke({}, cfg, context=ctx, durability="sync")
    before = {role: len(model.calls) for role, model in ctx.models.roles.items()}
    out = await graph.ainvoke(None, cfg, context=ctx, durability="sync")
    assert out["status"] == "complete" and out["completed"] == ["1", "2"]
    for role, model in ctx.models.roles.items():
        assert model.remaining == 0, role
    # phase 1 was not touched again, and phase 2's planner and checker were not run again: only the executor
    # call that was in flight repeated, then the verifier of phase 2 ran
    after = {role: len(model.calls) for role, model in ctx.models.roles.items()}
    assert after["gsd-planner"] == before["gsd-planner"] == 4
    assert after["gsd-plan-checker"] == before["gsd-plan-checker"] == 2
    assert after["gsd-verifier"] - before["gsd-verifier"] == 2
    assert calls.names == ["transition", "transition", "audit", "complete"]
