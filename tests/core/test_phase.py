"""The phase graph: autonomous step 3 and its routing (3c.5, 3d, the blocker of step 6).

The stages are stubs (``flow_stubs``); what is under test is the driver's own order and routing.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from gsd_langgraph.context import GSDContext
from gsd_langgraph.core.flow import PhaseOverrides, build_phase_graph
from gsd_langgraph.hooks import HookRegistry, Step
from gsd_langgraph.testing import make_context, run_until_interrupt


def _load(name: str) -> Any:
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_gsd_tests_{name}", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


kit = _load("flow_stubs")

BLOCKER = "core.flow.blocker"


Script = kit.Script
stubs = kit.phase_stubs


async def run(
    tmp_path: Path,
    overrides: PhaseOverrides,
    answers: Mapping[str, Any] | None = None,
    *,
    phase: str = "1",
    state: str = kit.STATE,
    hooks: HookRegistry | None = None,
    files: Mapping[str, str] | None = None,
    **inputs: Any,
) -> tuple[Any, Script, Any]:
    ws = kit.project(tmp_path / "p", state=state, extra=files)
    ctx = make_context(ws, hooks=hooks if hooks is not None else HookRegistry.empty())
    script = Script(answers or {})
    graph = build_phase_graph(checkpointer=InMemorySaver(), overrides=overrides)
    result = await run_until_interrupt(graph, {"phase": phase, **inputs}, ctx, script)
    return result.output, script, ws


# -- the order of autonomous step 3 ---------------------------------------------------------------
async def test_a_passing_phase_runs_discuss_plan_execute_and_transition_in_order(tmp_path: Path) -> None:
    calls = kit.Calls()
    out, script, _ = await run(tmp_path, stubs(calls))
    assert out["outcome"] == "passed"
    assert calls.names == ["discuss", "plan", "execute", "transition"]
    assert script.asked == []


async def test_discuss_is_smart_and_single_pass_unless_interactive(tmp_path: Path) -> None:
    calls = kit.Calls()
    await run(tmp_path, stubs(calls))
    assert list(calls.of("discuss")[0]["flags"]) == ["smart"]
    assert calls.of("discuss")[0]["skip_configured"] is True
    interactive = kit.Calls()
    await run(tmp_path / "i", stubs(interactive), interactive=True)
    assert list(interactive.of("discuss")[0]["flags"]) == []


async def test_existing_context_skips_discuss(tmp_path: Path) -> None:
    calls = kit.Calls()
    files = {".planning/phases/01-foundation/01-CONTEXT.md": "<decisions>\n</decisions>\n"}
    out, _, _ = await run(tmp_path, stubs(calls), files=files)
    assert out["outcome"] == "passed"
    assert "discuss" not in calls.names


async def test_execute_runs_with_no_transition_and_transition_is_the_drivers(tmp_path: Path) -> None:
    calls = kit.Calls()
    await run(tmp_path, stubs(calls))
    assert calls.of("execute")[0]["transition"] is False
    assert calls.count("transition") == 1


async def test_converge_routes_planning_through_plan_review(tmp_path: Path) -> None:
    calls = kit.Calls()
    out, _, _ = await run(tmp_path, stubs(calls), converge=True, reviewers=["a"], max_cycles=2)
    assert out["outcome"] == "passed"
    assert calls.names == ["discuss", "plan_review", "execute", "transition"]
    assert calls.of("plan_review")[0]["reviewers"] == ["a"]
    assert calls.of("plan_review")[0]["max_cycles"] == 2


# -- the checks before and after the stages -------------------------------------------------------
async def test_missing_context_goes_to_the_blocker_and_skip_ends_the_phase_skipped(tmp_path: Path) -> None:
    calls = kit.Calls()
    out, script, _ = await run(tmp_path, stubs(calls, discuss=None), {BLOCKER: "Skip this phase"})
    assert out["outcome"] == "skipped"
    assert script.ids == [BLOCKER]
    assert script.asked[0]["text"] == (
        "Phase 1 (Foundation) encountered an issue: Discuss for phase 1 did not produce CONTEXT.md."
    )
    assert [o["label"] for o in script.asked[0]["options"]] == [
        "Fix and retry",
        "Skip this phase",
        "Stop autonomous mode",
    ]
    assert calls.names == ["discuss"]


async def test_no_plans_goes_to_the_blocker(tmp_path: Path) -> None:
    calls = kit.Calls()
    out, script, _ = await run(tmp_path, stubs(calls, plan=None), {BLOCKER: "Stop autonomous mode"})
    assert out["outcome"] == "stopped"
    assert "Plan phase 1 did not produce any plans." in script.asked[0]["text"]
    assert "execute" not in calls.names


async def test_fix_and_retry_reruns_the_failed_step(tmp_path: Path) -> None:
    calls = kit.Calls()

    def plan_second_time(state: Any, runtime: Any, n: int) -> Any:
        return kit.plan_effect(state, runtime, n) if n >= 2 else None

    out, script, _ = await run(tmp_path, stubs(calls, plan=plan_second_time), {BLOCKER: "Fix and retry"})
    assert out["outcome"] == "passed"
    assert calls.names == ["discuss", "plan", "plan", "execute", "transition"]
    assert script.ids == [BLOCKER]


# -- 3d: the verification status ------------------------------------------------------------------
async def test_a_status_outside_the_closed_set_is_a_blocker_with_the_reports_next_action(
    tmp_path: Path,
) -> None:
    calls = kit.Calls()
    out, script, _ = await run(tmp_path, stubs(calls, statuses=["bogus"]), {BLOCKER: "Skip this phase"})
    assert out["outcome"] == "skipped"
    assert "outside the closed set" in script.asked[0]["text"]
    assert "transition" not in calls.names


async def test_a_missing_report_is_a_blocker_not_no_results(tmp_path: Path) -> None:
    calls = kit.Calls()

    async def no_report(state: Any, runtime: Any, n: int) -> None:
        await kit.write(runtime, ".planning/phases/01-foundation/01-01-SUMMARY.md", "# Summary\n")

    out, script, _ = await run(tmp_path, stubs(calls, execute=no_report), {BLOCKER: "Skip this phase"})
    assert out["outcome"] == "skipped"
    assert "encountered an issue:" in script.asked[0]["text"]
    assert "transition" not in calls.names


async def test_human_needed_validate_now_all_good_marks_passed_and_transitions(tmp_path: Path) -> None:
    calls = kit.Calls()
    answers = {"core.flow.human_needed": "Validate now", "core.flow.validation_result": "All good — continue"}
    out, script, ws = await run(tmp_path, stubs(calls, statuses=["human_needed"]), answers)
    assert out["outcome"] == "passed"
    assert script.ids == ["core.flow.human_needed", "core.flow.validation_result"]
    assert calls.names[-1] == "transition"
    report = await ws.read_text(".planning/phases/01-foundation/01-VERIFICATION.md")
    assert "status: passed" in report


async def test_the_validation_questions_carry_the_human_verification_items(tmp_path: Path) -> None:
    calls = kit.Calls()
    report = kit.verification(
        "human_needed", extra="human_verification:\n  - Open the login page\n  - Log out\n"
    )

    async def effect(state: Any, runtime: Any, n: int) -> None:
        await kit.write(runtime, ".planning/phases/01-foundation/01-01-SUMMARY.md", "# Summary\n")
        await kit.write(runtime, ".planning/phases/01-foundation/01-VERIFICATION.md", report)

    answers = {"core.flow.human_needed": "Validate now", "core.flow.validation_result": "All good — continue"}
    _, script, _ = await run(tmp_path, stubs(calls, execute=effect), answers)
    assert script.asked[0]["data"]["human_verification"] == ["Open the login page", "Log out"]
    assert script.asked[1]["text"] == "Validation result?"


async def test_human_needed_found_issues_goes_to_the_blocker_with_the_reported_issues(tmp_path: Path) -> None:
    calls = kit.Calls()
    answers = {
        "core.flow.human_needed": "Validate now",
        "core.flow.validation_result": {"choice": "Found issues", "text": "The button does nothing"},
        BLOCKER: "Skip this phase",
    }
    out, script, _ = await run(tmp_path, stubs(calls, statuses=["human_needed"]), answers)
    assert out["outcome"] == "skipped"
    assert "encountered an issue: The button does nothing" in script.asked[-1]["text"]
    assert "transition" not in calls.names


async def test_human_needed_continue_without_validation_records_the_deferral_and_blocks(
    tmp_path: Path,
) -> None:
    calls = kit.Calls()
    answers = {"core.flow.human_needed": "Continue without validation", BLOCKER: "Skip this phase"}
    out, script, ws = await run(tmp_path, stubs(calls, statuses=["human_needed"]), answers)
    assert out["outcome"] == "deferred_human"
    assert "Human verification deferred for phase 1." in script.asked[-1]["text"]
    state = await ws.read_text(".planning/STATE.md")
    assert "## Deferred Verification" in state
    assert "| 1 | verification_deferred_human | /gsd:verify-work 1 |" in state
    assert "transition" not in calls.names


async def test_gaps_run_one_gap_closure_attempt_then_route_normally(tmp_path: Path) -> None:
    calls = kit.Calls()
    out, script, _ = await run(
        tmp_path,
        stubs(calls, statuses=["gaps_found", "passed"]),
        {"core.flow.gaps": "Run gap closure"},
    )
    assert out["outcome"] == "passed"
    assert calls.names == ["discuss", "plan", "execute", "plan", "execute", "transition"]
    assert calls.of("plan")[1]["mode"] == "gaps"
    assert calls.of("execute")[1]["transition"] is False
    assert script.ids == ["core.flow.gaps"]


async def test_gaps_that_persist_ask_once_and_continue_anyway_defers_and_blocks(tmp_path: Path) -> None:
    calls = kit.Calls()
    answers = {
        "core.flow.gaps": "Run gap closure",
        "core.flow.gaps_persist": "Continue anyway",
        BLOCKER: "Skip this phase",
    }
    out, script, ws = await run(tmp_path, stubs(calls, statuses=["gaps_found"]), answers)
    assert out["outcome"] == "deferred_gaps"
    assert script.ids == ["core.flow.gaps", "core.flow.gaps_persist", BLOCKER]
    assert calls.count("execute") == 2  # one gap-closure attempt, never a second
    assert "Verification gaps deferred for phase 1." in script.asked[-1]["text"]
    state = await ws.read_text(".planning/STATE.md")
    assert "| 1 | verification_deferred_gaps | /gsd:plan-phase 1 --gaps |" in state


async def test_gaps_that_persist_and_stop_go_to_the_blocker_without_a_deferral(tmp_path: Path) -> None:
    calls = kit.Calls()
    answers = {
        "core.flow.gaps": "Run gap closure",
        "core.flow.gaps_persist": "Stop autonomous mode",
        BLOCKER: "Stop autonomous mode",
    }
    out, script, ws = await run(tmp_path, stubs(calls, statuses=["gaps_found"]), answers)
    assert out["outcome"] == "stopped"
    assert "User stopped — gaps remain in phase 1" in script.asked[-1]["text"]
    assert "Deferred Verification" not in await ws.read_text(".planning/STATE.md")


async def test_gaps_continue_without_fixing_defers_and_blocks(tmp_path: Path) -> None:
    calls = kit.Calls()
    answers = {"core.flow.gaps": "Continue without fixing", BLOCKER: "Skip this phase"}
    out, _, ws = await run(tmp_path, stubs(calls, statuses=["gaps_found"]), answers)
    assert out["outcome"] == "deferred_gaps"
    assert calls.count("execute") == 1
    assert "verification_deferred_gaps" in await ws.read_text(".planning/STATE.md")


async def test_gaps_stop_goes_to_the_blocker(tmp_path: Path) -> None:
    calls = kit.Calls()
    answers = {"core.flow.gaps": "Stop autonomous mode", BLOCKER: "Stop autonomous mode"}
    out, script, _ = await run(tmp_path, stubs(calls, statuses=["gaps_found"]), answers)
    assert out["outcome"] == "stopped"
    assert "User stopped — gaps remain in phase 1" in script.asked[-1]["text"]


async def test_gap_closure_that_ends_human_needed_routes_to_validation(tmp_path: Path) -> None:
    calls = kit.Calls()
    answers = {
        "core.flow.gaps": "Run gap closure",
        "core.flow.human_needed": "Validate now",
        "core.flow.validation_result": "All good — continue",
    }
    out, _, _ = await run(tmp_path, stubs(calls, statuses=["gaps_found", "human_needed"]), answers)
    assert out["outcome"] == "passed"


# -- the blocker ----------------------------------------------------------------------------------
async def test_three_failed_retries_of_one_step_end_in_needs_human(tmp_path: Path) -> None:
    calls = kit.Calls()
    out, script, ws = await run(tmp_path, stubs(calls, statuses=["bogus"]), {BLOCKER: "Fix and retry"})
    assert out["outcome"] == "needs_human"
    assert script.ids == [BLOCKER] * 3  # the fourth failure does not offer the options again
    assert calls.count("execute") == 4
    state = await ws.read_text(".planning/STATE.md")
    assert "## Needs Human" in state
    assert "| 1 | needs_human | resolve blocker, then /gsd:autonomous --from 1 |" in state


async def test_skip_is_the_only_answer_that_goes_on(tmp_path: Path) -> None:
    for answer, outcome in (
        ("Skip this phase", "skipped"),
        ("Stop autonomous mode", "stopped"),
    ):
        calls = kit.Calls()
        out, _, _ = await run(tmp_path / outcome, stubs(calls, statuses=["bogus"]), {BLOCKER: answer})
        assert out["outcome"] == outcome


# -- 3c.5: code review and fix --------------------------------------------------------------------
def with_review_hook(*extra: Step) -> HookRegistry:
    async def noop(hook_input: Any, runtime: Any) -> None:
        return None

    registry = HookRegistry.empty().register(
        "execute:post", Step(name="code-review.step.0", run=noop, capability="code-review")
    )
    for step in extra:
        registry = registry.register("execute:post", step)
    return registry


def review_file(status: str) -> Callable[..., Any]:
    async def effect(state: Any, runtime: Any, n: int) -> None:
        await kit.write(
            runtime,
            ".planning/phases/01-foundation/01-REVIEW.md",
            f"---\nstatus: {status}\n---\n\n# Review\n",
        )

    return effect


async def test_review_and_fix_are_skipped_when_no_code_review_step_is_active(tmp_path: Path) -> None:
    calls = kit.Calls()
    await run(tmp_path, stubs(calls))
    assert calls.count("code_review") == 0


async def test_a_clean_review_does_not_fix(tmp_path: Path) -> None:
    calls = kit.Calls()
    out, _, _ = await run(tmp_path, stubs(calls, review=review_file("clean")), hooks=with_review_hook())
    assert out["outcome"] == "passed"
    assert calls.names == ["discuss", "plan", "execute", "code_review", "transition"]
    assert calls.of("code_review") == [calls.of("code_review")[0]]
    assert "fix" not in calls.of("code_review")[0]


async def test_findings_are_fixed_automatically(tmp_path: Path) -> None:
    calls = kit.Calls()
    await run(tmp_path, stubs(calls, review=review_file("issues_found")), hooks=with_review_hook())
    reviews = calls.of("code_review")
    assert len(reviews) == 2
    assert reviews[1]["fix"] is True and reviews[1]["auto"] is True


async def test_a_failing_review_is_non_blocking(tmp_path: Path) -> None:
    calls = kit.Calls()

    def boom(state: Any, runtime: Any, n: int) -> None:
        raise RuntimeError("reviewer crashed")

    out, script, _ = await run(tmp_path, stubs(calls, review=boom), hooks=with_review_hook())
    assert out["outcome"] == "passed"
    assert script.asked == []


async def test_review_fix_is_replaceable_by_a_callers_step(tmp_path: Path) -> None:
    calls = kit.Calls()

    async def panel(hook_input: Any, runtime: Any) -> None:
        raise AssertionError("a step runs at the point of a stage that hosts it, not in the phase graph")

    hooks = with_review_hook(Step(name="panel", run=panel, replaces="review_fix"))
    out, _, _ = await run(tmp_path, stubs(calls, review=review_file("issues_found")), hooks=hooks)
    assert out["outcome"] == "passed"
    assert calls.count("code_review") == 0  # the built-in review_fix did not run


# -- 3a.5 and 3d.5: the UI capability -------------------------------------------------------------
def ui_hook(
    point: str, ran: list[str], *, produces: tuple[str, ...] = (), consumes: tuple[str, ...] = ()
) -> HookRegistry:
    async def step(hook_input: Any, runtime: Any) -> None:
        ran.append(point)

    return HookRegistry.empty().register(
        point, Step(name=f"ui.{point}", run=step, capability="ui", produces=produces, consumes=consumes)
    )


async def test_ui_contract_is_skipped_for_a_phase_that_is_not_frontend(tmp_path: Path) -> None:
    ran: list[str] = []
    out, _, _ = await run(tmp_path, stubs(kit.Calls()), hooks=ui_hook("plan:pre", ran))
    assert out["outcome"] == "passed"
    assert ran == []


async def test_ui_contract_runs_for_a_frontend_phase_without_a_ui_spec_and_not_with_one(
    tmp_path: Path,
) -> None:
    roadmap = kit.ROADMAP.replace(
        "**Requirements**: [REQ-01]", "**UI hint**: yes\n**Requirements**: [REQ-01]"
    )
    ran: list[str] = []
    await run(
        tmp_path / "a",
        stubs(kit.Calls()),
        hooks=ui_hook("plan:pre", ran),
        files={".planning/ROADMAP.md": roadmap},
    )
    assert ran == ["plan:pre"]
    ran.clear()
    spec = {".planning/phases/01-foundation/01-UI-SPEC.md": "# UI\n", ".planning/ROADMAP.md": roadmap}
    await run(tmp_path / "b", stubs(kit.Calls()), hooks=ui_hook("plan:pre", ran), files=spec)
    assert ran == []  # the contract already exists


async def test_ui_review_runs_only_with_a_ui_spec_and_without_its_report(tmp_path: Path) -> None:
    spec = {".planning/phases/01-foundation/01-UI-SPEC.md": "# UI\n"}
    ran: list[str] = []
    hooks = ui_hook("verify:post", ran, produces=("UI-REVIEW.md",), consumes=("UI-SPEC.md",))
    await run(tmp_path / "a", stubs(kit.Calls()), hooks=hooks)
    assert ran == []  # no UI-SPEC: the hook is skipped
    await run(tmp_path / "b", stubs(kit.Calls()), hooks=hooks, files=spec)
    assert ran == ["verify:post"]
    ran.clear()
    done = {**spec, ".planning/phases/01-foundation/01-UI-REVIEW.md": "# Review\n"}
    await run(tmp_path / "c", stubs(kit.Calls()), hooks=hooks, files=done)
    assert ran == []  # the verify stage already produced it


async def test_a_failing_ui_review_does_not_block(tmp_path: Path) -> None:
    async def step(hook_input: Any, runtime: Any) -> None:
        raise RuntimeError("no browser")

    hooks = HookRegistry.empty().register(
        "verify:post", Step(name="ui.review", run=step, capability="ui", on_error="halt")
    )
    out, script, _ = await run(tmp_path, stubs(kit.Calls()), hooks=hooks)
    assert out["outcome"] == "passed"
    assert script.asked == []


# -- the graph as a stage --------------------------------------------------------------------------
async def test_the_phase_graph_is_stateless_between_runs(tmp_path: Path) -> None:
    calls = kit.Calls()
    ws = kit.project(tmp_path / "p")
    ctx = make_context(ws, hooks=HookRegistry.empty())
    graph = build_phase_graph(checkpointer=InMemorySaver(), overrides=stubs(calls))
    first = await run_until_interrupt(graph, {"phase": "1"}, ctx, {})
    assert first.output["outcome"] == "passed"
    # a second phase on the same compiled graph starts clean (no retries, no deferral carried over)
    second = await run_until_interrupt(graph, {"phase": "2"}, ctx, {})
    assert second.output["outcome"] == "passed"
    assert [str(i["phase"].number) for i in calls.of("execute")] == ["1", "2"]


@pytest.mark.parametrize("phase", ["1", "01", 1])
async def test_the_phase_may_be_given_as_text_or_number(tmp_path: Path, phase: Any) -> None:
    out, _, _ = await run(tmp_path, stubs(kit.Calls()), phase=phase)
    assert out["outcome"] == "passed"


# -- verify:verdict: a caller's acceptance enters the gap route -----------------------------------
async def test_a_blocking_verdict_gate_after_verification_leads_into_gap_closure(tmp_path: Path) -> None:
    from gsd_langgraph.core.verify import build_verify_graph, frontmatter_yaml
    from gsd_langgraph.hooks import Gate, GateVerdict
    from gsd_langgraph.prompts import PromptRegistry
    from gsd_langgraph.testing import says, write_file

    report = ".planning/phases/01-foundation/01-VERIFICATION.md"
    passed = "---\nphase: 01-foundation\nstatus: passed\nscore: 1/1\n---\n\n# Verification\n"
    verify = build_verify_graph()
    verdicts: list[tuple[str, str]] = []
    after_verify: list[dict[str, Any]] = []

    async def acceptance(hook_input: Any, runtime: Any) -> GateVerdict:
        verdicts.append((hook_input.state["status"], hook_input.paths["verification"]))
        if len(verdicts) > 1:
            return GateVerdict("pass")
        gap = {"truth": "Exports open in the spreadsheet", "reason": "tests/test_export.py fails"}
        return GateVerdict("block", "acceptance failed", {"gaps": [gap]})

    async def execute(state: Any, runtime: Any, n: int) -> dict[str, Any]:
        await kit.write(runtime, ".planning/phases/01-foundation/01-01-SUMMARY.md", "# Summary\n")
        out = await verify.ainvoke({"phase": state["phase"]}, context=runtime.context)
        after_verify.append(frontmatter_yaml(await runtime.context.workspace.read_text(report)))
        return {"status": out["status"]}

    ws = kit.project(tmp_path / "p")
    hooks = HookRegistry.empty().register("verify:verdict", Gate("acceptance", acceptance))
    verifier = [write_file(report, passed), says("## Verification Complete")] * 2
    ctx = make_context(ws, {"gsd-verifier": verifier}, hooks=hooks).evolve(prompts=PromptRegistry.default())
    calls = kit.Calls()
    script = Script({"core.flow.gaps": "Run gap closure"})
    graph = build_phase_graph(checkpointer=InMemorySaver(), overrides=stubs(calls, execute=execute))
    out = (await run_until_interrupt(graph, {"phase": "1"}, ctx, script)).output

    assert verdicts == [("passed", report), ("passed", report)]
    assert after_verify[0]["status"] == "gaps_found"
    assert after_verify[0]["gaps"] == [
        {
            "truth": "Exports open in the spreadsheet",
            "status": "failed",
            "reason": "tests/test_export.py fails",
        }
    ]
    assert script.ids == ["core.flow.gaps"]
    assert script.asked[0]["data"]["verification_path"] == report
    assert calls.names == ["discuss", "plan", "execute", "plan", "execute", "transition"]
    assert calls.of("plan")[1]["mode"] == "gaps"
    assert after_verify[1]["status"] == "passed"
    assert out["outcome"] == "passed"


# -- the blocker's text reaches the retried step --------------------------------------------------
def agent_stage(name: str, point: str, into: str, calls: Any, effect: Any) -> Any:
    """A stub stage with the shape of a real one: its loop point, then one agent of the role ``into``."""
    from langgraph.graph import END, START, StateGraph

    from gsd_langgraph.agents import AgentSpec, add_agent_node
    from gsd_langgraph.core.nodes import add_hook_point, agent_node
    from gsd_langgraph.core.state import StageState

    class State(kit.StubState, StageState, total=False):
        result: Any

    spec = AgentSpec(role="core/agents/gsd-toy", model_role=f"toy:{name}", into=into)
    builder: Any = StateGraph(State, context_schema=GSDContext, input_schema=kit.StubState)
    add_hook_point(builder, point, stage=name, source=START, next_node="agent", blocked_node=None)
    add_agent_node(builder, "agent", agent_node(spec, lambda state, runtime: f"Run {name}."))
    builder.add_node("effect", kit.stage(name, calls, effect))
    builder.add_edge("agent", "effect")
    builder.add_edge("effect", END)
    return builder.compile(name=f"agent_stub_{name}")


async def test_the_text_of_fix_and_retry_reaches_the_retried_steps_roles_for_that_retry_only(
    tmp_path: Path,
) -> None:
    from gsd_langgraph.interaction import Answer, StaticPolicy
    from gsd_langgraph.testing import says

    calls = kit.Calls()

    def plan_second_time(state: Any, runtime: Any, n: int) -> Any:
        return kit.plan_effect(state, runtime, n) if n >= 2 else None

    overrides = PhaseOverrides(
        discuss=kit.stage("discuss", calls, kit.discuss_effect),
        plan=agent_stage("plan", "plan:pre", "planner", calls, plan_second_time),
        execute=agent_stage("execute", "execute:pre", "executor", calls, kit.executor(["passed"])),
        code_review=kit.stage("code_review", calls),
        transition=kit.stage("transition", calls),
    )
    fix = "Write the plan under the phase directory; the last attempt wrote none."
    policy = StaticPolicy({BLOCKER: Answer(choice="Fix and retry", text=fix)})
    ws = kit.project(tmp_path / "p")
    turns = {"toy:plan": [says("planned")] * 3, "toy:execute": [says("done")] * 2}
    ctx = make_context(ws, turns, hooks=HookRegistry.empty(), policy=policy)
    graph = build_phase_graph(checkpointer=InMemorySaver(), overrides=overrides)
    first = await run_until_interrupt(graph, {"phase": "1"}, ctx, {})
    second = await run_until_interrupt(graph, {"phase": "2"}, ctx, {})

    def systems(role: str) -> list[str]:
        return [str(call[0].content) for call in ctx.models.roles[role].calls]

    assert first.output["outcome"] == "passed" and second.output["outcome"] == "passed"
    assert calls.names == [
        *("discuss", "plan", "plan", "execute", "transition"),
        *("discuss", "plan", "execute", "transition"),
    ]
    plans, executes = systems("toy:plan"), systems("toy:execute")
    assert [fix in s for s in plans] == [False, True, False]  # phase 1, its retry, phase 2
    assert [fix in s for s in executes] == [False, False]  # the step after the retry, and phase 2
