"""Diagnosis (one debugger per gap, by Send) and the debug session loop (terminal shapes, resumes, bounds)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from gsd_langgraph import SharedWorkspaceFactory
from gsd_langgraph.core.debug import (
    ContinueRequired,
    DebugSessionComplete,
    FileIssue,
    InvestigationInconclusive,
    RootCauseFound,
    build_debug_graph,
    build_diagnose_graph,
    classify_return,
    parse_debug_arguments,
    slugify,
    supplied_symptoms,
    valid_slug,
)
from gsd_langgraph.prompts import PromptRegistry
from gsd_langgraph.testing import (
    ScriptedChatModel,
    returns,
    run_until_interrupt,
    says,
    tool_call,
    write_file,
)

PHASE_DIR = ".planning/phases/01-foo"
UAT_PATH = f"{PHASE_DIR}/01-UAT.md"

UAT = """---
status: complete
phase: 01-foo
source: [01-01-SUMMARY.md]
started: 2026-01-01T00:00:00Z
updated: 2026-01-01T00:00:00Z
---

## Current Test

[testing complete]

## Tests

### 1. Create Comment
expected: Comment appears at once
result: issue
reported: "works but doesn't show until I refresh"
severity: major

### 2. Reply Button
expected: Reply button is aligned
result: issue
reported: "the button is in the wrong place"
severity: minor

### 3. Delete
expected: Delete removes the comment
result: pass

## Summary

total: 3
passed: 1
issues: 2
pending: 0
skipped: 0
blocked: 0

## Gaps

- gap_id: G-01-1
  truth: Comment appears at once
  status: failed
  reason: "User reported: works but doesn't show until I refresh"
  severity: major
  test: 1
  artifacts: []
  missing: []
- gap_id: G-01-2
  truth: Reply button is aligned
  status: failed
  reason: "User reported: the button is in the wrong place"
  severity: minor
  test: 2
  artifacts: []
  missing: []
"""


class ParallelFactory(SharedWorkspaceFactory):
    """A factory that runs children in parallel (the isolation decision of the original)."""

    parallel = True


def seed(workspace: Any, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = Path(workspace.resolve(rel))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def real(make_ctx: Any, script: Any = None, **kw: Any) -> Any:
    return make_ctx(script or {}, **kw).evolve(prompts=PromptRegistry.default())


def debugger_turn(causes: dict[str, Any]) -> Any:
    """A scripted debugger that answers each gap by the slug named in its prompt."""

    def turn(messages: list[Any]) -> Any:
        human = next(m.content for m in messages if m.type == "human")
        slug = re.search(r"Investigate issue: (\S+)", human).group(1)
        outcome = causes[slug]
        if outcome == "text":
            return says("I could not conclude anything")
        if outcome == "inconclusive":
            return returns(
                InvestigationInconclusive(
                    debug_session=f".planning/debug/{slug}.md", remaining_possibilities=["a cache"]
                )
            )
        return returns(
            RootCauseFound(
                debug_session=f".planning/debug/{slug}.md",
                root_cause=outcome,
                files_involved=[FileIssue(path="src/comments.ts", issue="missing dependency")],
                suggested_fix_direction="add the dependency",
            )
        )

    return turn


async def stream_nodes(graph: Any, state: dict[str, Any], ctx: Any) -> list[str]:
    nodes: list[str] = []
    cfg = {"configurable": {"thread_id": "t"}, "recursion_limit": 200}
    async for chunk in graph.astream(state, cfg, context=ctx, stream_mode="updates"):
        nodes.extend(chunk.keys())
    return nodes


# -- diagnosis -------------------------------------------------------------------------------------
async def test_diagnosis_fans_out_per_gap_and_writes_root_causes(make_ctx: Any, workspace: Any) -> None:
    seed(workspace, {UAT_PATH: UAT})
    slugs = {
        "comment-appears-at-once": "useEffect misses a dependency",
        "reply-button-is-aligned": "css order",
    }
    model = ScriptedChatModel(script=[debugger_turn(slugs)] * 2, role="gsd-debugger")
    ctx = real(make_ctx, {}, workspaces=ParallelFactory())
    ctx = ctx.evolve(models=ctx.models.with_role("gsd-debugger", model))
    graph = build_diagnose_graph(checkpointer=InMemorySaver())
    nodes = await stream_nodes(graph, {"phase": "1"}, ctx)
    assert nodes.count("diagnose_gap") == 2
    assert nodes.count("fan_out") == 2  # one round: both gaps at once
    assert len(model.calls) == 2
    text = Path(workspace.resolve(UAT_PATH)).read_text()
    assert "root_cause: useEffect misses a dependency" in text
    assert "root_cause: css order" in text
    assert "debug_session: .planning/debug/comment-appears-at-once.md" in text
    assert "path: src/comments.ts" in text
    assert text.startswith("---\nstatus: diagnosed")


async def test_without_parallel_isolation_the_debuggers_run_one_at_a_time(
    make_ctx: Any, workspace: Any
) -> None:
    seed(workspace, {UAT_PATH: UAT})
    slugs = {"comment-appears-at-once": "cause one", "reply-button-is-aligned": "cause two"}
    model = ScriptedChatModel(script=[debugger_turn(slugs)] * 2, role="gsd-debugger")
    ctx = real(make_ctx, {})  # SharedWorkspaceFactory: parallel is False
    ctx = ctx.evolve(models=ctx.models.with_role("gsd-debugger", model))
    nodes = await stream_nodes(build_diagnose_graph(checkpointer=InMemorySaver()), {"phase": "1"}, ctx)
    assert nodes.count("diagnose_gap") == 2
    assert nodes.count("fan_out") == 3  # a round per gap
    assert "root_cause: cause two" in Path(workspace.resolve(UAT_PATH)).read_text()


async def test_the_debugger_prompt_carries_the_symptoms_prefilled(make_ctx: Any, workspace: Any) -> None:
    seed(workspace, {UAT_PATH: UAT})
    seen: list[Any] = []

    def spy(messages: list[Any]) -> Any:
        seen.extend(messages)
        return debugger_turn({"comment-appears-at-once": "x", "reply-button-is-aligned": "y"})(messages)

    model = ScriptedChatModel(script=[spy, spy], role="gsd-debugger")
    ctx = real(make_ctx, {}).evolve()
    ctx = ctx.evolve(models=ctx.models.with_role("gsd-debugger", model))
    await run_until_interrupt(build_diagnose_graph(checkpointer=InMemorySaver()), {"phase": "1"}, ctx)
    human = next(m.content for m in seen if m.type == "human")
    assert "symptoms_prefilled: true" in human
    assert "goal: find_root_cause_only" in human
    assert "expected: Comment appears at once" in human
    assert "actual: User reported: works but doesn't show until I refresh" in human
    assert "reproduction: Test 1 in UAT" in human
    assert "Create: .planning/debug/comment-appears-at-once.md" in human
    assert f"- {PHASE_DIR}/01-UAT.md" in human  # the required reading


async def test_an_inconclusive_or_failed_debugger_marks_the_gap_for_manual_review(
    make_ctx: Any, workspace: Any
) -> None:
    seed(workspace, {UAT_PATH: UAT})
    causes = {"comment-appears-at-once": "inconclusive", "reply-button-is-aligned": "text"}
    model = ScriptedChatModel(script=[debugger_turn(causes)] * 2, role="gsd-debugger")
    ctx = real(make_ctx, {})
    ctx = ctx.evolve(models=ctx.models.with_role("gsd-debugger", model))
    out = (
        await run_until_interrupt(build_diagnose_graph(checkpointer=InMemorySaver()), {"phase": "1"}, ctx)
    ).output
    assert out["status"] == "failed" or out["status"] == "partial"
    statuses = {d["slug"]: d["status"] for d in out["diagnoses"]}
    assert statuses == {"comment-appears-at-once": "inconclusive", "reply-button-is-aligned": "failed"}
    text = Path(workspace.resolve(UAT_PATH)).read_text()
    assert text.count("Investigation inconclusive - manual review needed") == 2


async def test_a_diagnosis_in_which_every_debugger_failed_is_reported(make_ctx: Any, workspace: Any) -> None:
    seed(workspace, {UAT_PATH: UAT})
    causes = {"comment-appears-at-once": "text", "reply-button-is-aligned": "text"}
    model = ScriptedChatModel(script=[debugger_turn(causes)] * 2, role="gsd-debugger")
    ctx = real(make_ctx, {})
    ctx = ctx.evolve(models=ctx.models.with_role("gsd-debugger", model))
    out = (
        await run_until_interrupt(build_diagnose_graph(checkpointer=InMemorySaver()), {"phase": "1"}, ctx)
    ).output
    assert out["status"] == "failed"


async def test_gaps_already_diagnosed_or_resolved_are_not_diagnosed_again(
    make_ctx: Any, workspace: Any
) -> None:
    done = UAT.replace(
        "  test: 1\n  artifacts: []\n  missing: []\n",
        "  test: 1\n  root_cause: known already\n  artifacts: []\n  missing: []\n",
        1,
    ).replace(
        'status: failed\n  reason: "User reported: the button',
        'status: resolved\n  reason: "User reported: the button',
    )
    seed(workspace, {UAT_PATH: done})
    model = ScriptedChatModel(script=[], role="gsd-debugger")
    ctx = real(make_ctx, {})
    ctx = ctx.evolve(models=ctx.models.with_role("gsd-debugger", model))
    out = (
        await run_until_interrupt(build_diagnose_graph(checkpointer=InMemorySaver()), {"phase": "1"}, ctx)
    ).output
    assert out["status"] == "no_gaps"
    assert model.calls == []


# -- the debug command -----------------------------------------------------------------------------
def test_arguments_are_parsed_by_the_commands_rules() -> None:
    assert parse_debug_arguments("list")["subcommand"] == "list"
    assert parse_debug_arguments("status auth-null") == {
        "subcommand": "status",
        "slug": "auth-null",
        "issue": "",
        "diagnose_only": False,
    }
    assert parse_debug_arguments("continue  auth-null ")["slug"] == "auth-null"
    parsed = parse_debug_arguments("Login fails --diagnose on mobile")
    assert (
        parsed["subcommand"] == "debug"
        and parsed["diagnose_only"] is True
        and parsed["issue"] == "Login fails on mobile"
    )


def test_supplied_symptoms_split_only_before_a_recognised_label() -> None:
    found = supplied_symptoms(
        "expected: mean() returns 5; actual: returns NaN; error: TypeError: x is not a function; retry also failed; "
        "timeline: since last commit; repro: node run.js"
    )
    assert found == {
        "expected": "mean() returns 5",
        "actual": "returns NaN",
        "errors": "TypeError: x is not a function; retry also failed",
        "timeline": "since last commit",
        "reproduction": "node run.js",
    }
    assert supplied_symptoms("expected: ; actual:   ; error: boom") == {"errors": "boom"}


def test_slugs() -> None:
    assert slugify("Login fails on mobile Safari!!") == "login-fails-on-mobile-safari"
    assert len(slugify("x" * 100)) == 30
    assert valid_slug("auth-token-null")
    assert (
        not valid_slug("../etc")
        and not valid_slug("a/b")
        and not valid_slug("x" * 31)
        and not valid_slug("-a")
    )


def test_the_two_terminal_shapes_and_everything_else() -> None:
    assert classify_return(DebugSessionComplete()) == "complete"
    assert classify_return(DebugSessionComplete(abandoned=True)) == "abandoned"
    assert classify_return(ContinueRequired()) == "resume"
    assert classify_return(None) == "resume"
    assert classify_return("## DEBUG SESSION COMPLETE") == "resume"  # a malformed (plain text) summary


SESSION = (
    '---\nstatus: investigating\ntrigger: "auth fails"\ncreated: 2026-04-12T10:00:00Z\nupdated: 2026-04-12T10:00:00Z\n---\n\n'
    "## Current Focus\n\nhypothesis: JWT decode fails\ntest: log\nexpecting: x\nnext_action: Add logging at jwt.verify()\n\n"
    "## Session Loop\n\ngoal: find_and_fix\ntdd_mode: false\ntdd_phase: none\nresume_count: 0\nawaiting: none\nquestion: none\nlast_next_action: \n\n"
    "## Evidence\n\n- timestamp: t1\n  checked: a\n- timestamp: t2\n  checked: b\n\n## Eliminated\n\n- hypothesis: h\n"
)


async def run_debug(
    make_ctx: Any, workspace: Any, state: dict[str, Any], script: Any = None, answers: Any = None, **kw: Any
) -> Any:
    ctx = real(make_ctx, script or {}, **kw)
    return await run_until_interrupt(build_debug_graph(checkpointer=InMemorySaver()), state, ctx, answers)


async def test_list_status_and_continue_are_answered_before_any_agent(make_ctx: Any, workspace: Any) -> None:
    seed(
        workspace,
        {".planning/debug/auth-token-null.md": SESSION, ".planning/debug/knowledge-base.md": "# kb\n"},
    )
    listed = (await run_debug(make_ctx, workspace, {"arguments": "list"})).output
    assert listed["status"] == "listed"
    assert [s["slug"] for s in listed["sessions"]] == ["auth-token-null"]
    assert "hypothesis: JWT decode fails" in listed["report"]
    status = (await run_debug(make_ctx, workspace, {"arguments": "status auth-token-null"})).output
    assert status["status"] == "status"
    assert "Evidence entries: 2" in status["report"] and "Eliminated: 1" in status["report"]
    missing = (await run_debug(make_ctx, workspace, {"arguments": "status nope"})).output
    assert missing["status"] == "not_found" and "No debug session found with slug: nope" in missing["report"]
    bad = (await run_debug(make_ctx, workspace, {"arguments": "status ../x"})).output
    assert bad["status"] == "not_found"


async def test_no_sessions_listed(make_ctx: Any, workspace: Any) -> None:
    out = (await run_debug(make_ctx, workspace, {"subcommand": "list"})).output
    assert out["report"].startswith("No active debug sessions.")


ANSWERS = {
    "core.debug.symptom.expected": {"text": "mean() returns 5"},
    "core.debug.symptom.actual": {"text": "returns NaN"},
    "core.debug.symptom.errors": {"text": "none"},
    "core.debug.symptom.timeline": {"text": "since last commit"},
    "core.debug.symptom.reproduction": {"text": "node run.js"},
}


def manager_model(script: list[Any]) -> ScriptedChatModel:
    return ScriptedChatModel(script=script, role="gsd-debug-session-manager")


def with_manager(ctx: Any, model: ScriptedChatModel) -> Any:
    return ctx.evolve(models=ctx.models.with_role("gsd-debug-session-manager", model))


async def run_new(make_ctx: Any, workspace: Any, model: ScriptedChatModel, **state: Any) -> Any:
    ctx = with_manager(real(make_ctx, {}), model)
    graph = build_debug_graph(checkpointer=InMemorySaver())
    return await run_until_interrupt(graph, {"issue": "mean returns NaN", **state}, ctx, ANSWERS)


async def test_a_new_session_gathers_symptoms_creates_the_file_and_runs_the_manager(
    make_ctx: Any, workspace: Any
) -> None:
    model = manager_model([returns(DebugSessionComplete(root_cause="x", fix="y"))])
    run = await run_new(make_ctx, workspace, model)
    assert run.output["status"] == "complete"
    assert run.output["slug"] == "mean-returns-nan"
    assert run.question_ids == [
        f"core.debug.symptom.{n}" for n in ("expected", "actual", "errors", "timeline", "reproduction")
    ]
    assert len(run.interrupts) == 1  # the five questions are one call
    text = Path(workspace.resolve(".planning/debug/mean-returns-nan.md")).read_text()
    assert "status: investigating" in text and "next_action: gather initial evidence" in text
    assert "expected: mean() returns 5" in text and 'trigger: "mean returns NaN"' in text
    human = next(m.content for m in model.calls[0] if m.type == "human")
    assert (
        "slug: mean-returns-nan" in human and "debug_file_path: .planning/debug/mean-returns-nan.md" in human
    )
    assert "goal: find_and_fix" in human and "specialist_dispatch_enabled: true" in human
    assert "resume:" not in human
    assert {"Agent", "AskUserQuestion"} <= set(model.bound_tools)


async def test_the_diagnose_flag_sets_the_goal(make_ctx: Any, workspace: Any) -> None:
    model = manager_model([returns(DebugSessionComplete())])
    await run_new(make_ctx, workspace, model, diagnose_only=True)
    human = next(m.content for m in model.calls[0] if m.type == "human")
    assert "goal: find_root_cause_only" in human


async def test_symptoms_given_in_the_arguments_are_confirmed_not_asked(make_ctx: Any, workspace: Any) -> None:
    model = manager_model([returns(DebugSessionComplete())])
    ctx = with_manager(real(make_ctx, {}), model)
    answers = {
        **ANSWERS,
        "core.debug.symptom_confirm.expected": {"choice": "Accept as-is"},
        "core.debug.symptom_confirm.actual": {"choice": "Accept as-is"},
    }
    run = await run_until_interrupt(
        build_debug_graph(checkpointer=InMemorySaver()),
        {"arguments": "mean NaN; expected: mean() returns 5; actual: returns NaN"},
        ctx,
        answers,
    )
    assert run.question_ids == [
        "core.debug.symptom_confirm.expected",
        "core.debug.symptom_confirm.actual",
        "core.debug.symptom.errors",
        "core.debug.symptom.timeline",
        "core.debug.symptom.reproduction",
    ]
    created = list(Path(workspace.resolve(".planning/debug")).glob("*.md"))
    assert "expected: mean() returns 5" in created[0].read_text()


async def test_an_abandoned_session_is_terminal(make_ctx: Any, workspace: Any) -> None:
    model = manager_model([returns(DebugSessionComplete(abandoned=True))])
    run = await run_new(make_ctx, workspace, model)
    assert run.output["status"] == "abandoned"
    assert len(model.calls) == 1


def checkpoint_writer(step: int) -> Any:
    """A manager turn that records its progress in the debug file (a new next_action each time)."""

    def write(messages: list[Any]) -> Any:
        text = SESSION.replace("Add logging at jwt.verify()", f"step {step}").replace(
            "investigating", "investigating"
        )
        return write_file(".planning/debug/mean-returns-nan.md", text)

    return write


async def test_continue_required_resumes_with_the_resume_parameters_and_without_asking(
    make_ctx: Any, workspace: Any
) -> None:
    model = manager_model(
        [checkpoint_writer(1), returns(ContinueRequired(reason="budget")), returns(DebugSessionComplete())]
    )
    run = await run_new(make_ctx, workspace, model)
    assert run.output["status"] == "complete"
    assert run.output["resumes"] == 1
    assert "core.debug.symptom.expected" in run.question_ids
    assert len(run.interrupts) == 1  # nothing asked between the resumes
    humans = [next(m.content for m in call if m.type == "human") for call in model.calls]
    first, resumed = humans[0], humans[-1]
    assert "resume:" not in first
    assert "resume: true" in resumed
    assert "resume_status: investigating" in resumed
    assert "resume_next_action: step 1" in resumed
    assert "slug: mean-returns-nan" in resumed and "goal: find_and_fix" in resumed  # the same parameters
    text = Path(workspace.resolve(".planning/debug/mean-returns-nan.md")).read_text()
    assert "resume_count: 1" in text and "last_next_action: step 1" in text


async def test_a_malformed_return_is_not_complete(make_ctx: Any, workspace: Any) -> None:
    model = manager_model([says("DEBUG SESSION COMPLETE (probably)"), returns(DebugSessionComplete())])
    run = await run_new(make_ctx, workspace, model)
    assert run.output["status"] == "complete"
    assert run.output["resumes"] == 1
    assert len(model.calls) == 2


async def test_two_consecutive_resumes_with_next_action_unchanged_stop(make_ctx: Any, workspace: Any) -> None:
    model = manager_model(
        [
            returns(ContinueRequired()),
            returns(ContinueRequired()),
            returns(ContinueRequired()),
            returns(DebugSessionComplete()),
        ]
    )
    run = await run_new(make_ctx, workspace, model)
    assert run.output["status"] == "stopped_no_progress"
    assert len(model.calls) == 3  # the cold start and two resumes
    assert "2 auto-resumes made no progress" in run.output["report"]
    assert "gather initial evidence" in run.output["report"]
    assert model.remaining == 1


async def test_three_resumes_in_all_stop_even_when_next_action_changes(make_ctx: Any, workspace: Any) -> None:
    script: list[Any] = []
    for step in range(1, 6):
        script += [checkpoint_writer(step), returns(ContinueRequired())]
    model = manager_model(script)
    run = await run_new(make_ctx, workspace, model)
    assert run.output["status"] == "stopped_cap"
    assert run.output["resumes"] == 3
    humans = [next(m.content for m in call if m.type == "human") for call in model.calls]
    resumed = [h for h in humans if "resume: true" in h]
    assert len(resumed) == 6  # three resumed runs of two model calls each
    assert "3 auto-resumes made" in run.output["report"]
    assert model.remaining == 2  # four runs (the cold start and three resumes) of two turns each; no fifth


async def test_the_manager_runs_the_debugger_through_the_agent_tool_and_asks_through_ask_user_question(
    make_ctx: Any, workspace: Any
) -> None:
    debugger = ScriptedChatModel(
        script=[says("## ROOT CAUSE FOUND\n\n**Root Cause:** a cache")], role="gsd-debugger"
    )
    ask = tool_call(
        "AskUserQuestion",
        questions=[
            {
                "question": "How would you like to proceed?",
                "header": "Fix",
                "options": [
                    {"label": "Fix now", "description": "apply"},
                    {"label": "Manual fix", "description": "me"},
                ],
                "multiSelect": False,
            }
        ],
    )
    model = manager_model(
        [
            tool_call(
                "Agent", subagent_type="gsd-debugger", description="Debug", prompt="Continue debugging."
            ),
            ask,
            returns(DebugSessionComplete()),
        ]
    )
    ctx = with_manager(real(make_ctx, {}), model)
    ctx = ctx.evolve(models=ctx.models.with_role("gsd-debugger", debugger))

    def answer(question: Any) -> Any:
        if question["id"].startswith("gsd-debug-session-manager.tool."):
            return {"choice": "Fix now"}
        return ANSWERS.get(question["id"])

    run = await run_until_interrupt(
        build_debug_graph(checkpointer=InMemorySaver()), {"issue": "mean returns NaN"}, ctx, answer
    )
    assert run.output["status"] == "complete"
    assert len(debugger.calls) == 1
    assert any(q.startswith("gsd-debug-session-manager.tool.") for q in run.question_ids)


async def test_continue_loads_the_session_and_skips_symptoms(make_ctx: Any, workspace: Any) -> None:
    seed(workspace, {".planning/debug/auth-token-null.md": SESSION})
    model = manager_model([returns(DebugSessionComplete())])
    ctx = with_manager(real(make_ctx, {}), model)
    run = await run_until_interrupt(
        build_debug_graph(checkpointer=InMemorySaver()), {"arguments": "continue auth-token-null"}, ctx
    )
    assert run.output["status"] == "complete"
    assert run.interrupts == []
    human = next(m.content for m in model.calls[0] if m.type == "human")
    assert "slug: auth-token-null" in human and "symptoms_prefilled: true" in human
    gone = (
        await run_until_interrupt(
            build_debug_graph(checkpointer=InMemorySaver()), {"arguments": "continue nope"}, ctx
        )
    ).output
    assert gone["status"] == "not_found"


async def test_active_sessions_are_offered_when_no_description_is_given(
    make_ctx: Any, workspace: Any
) -> None:
    seed(workspace, {".planning/debug/auth-token-null.md": SESSION})
    model = manager_model([returns(DebugSessionComplete())])
    ctx = with_manager(real(make_ctx, {}), model)
    run = await run_until_interrupt(
        build_debug_graph(checkpointer=InMemorySaver()),
        {"arguments": ""},
        ctx,
        {"core.debug.active_sessions": {"text": "1"}},
    )
    assert run.question_ids == ["core.debug.active_sessions"]
    assert run.output["status"] == "complete" and run.output["slug"] == "auth-token-null"


async def test_a_manager_crash_resumes_from_the_checkpoint_without_asking_again(
    make_ctx: Any, workspace: Any
) -> None:
    from langgraph.types import Command

    from gsd_langgraph.testing import InjectedCrash, crash_after, resume_value

    model = manager_model([returns(DebugSessionComplete())])
    crash_after(model, 0)  # the first model call of the manager raises, once
    ctx = with_manager(real(make_ctx, {}), model)
    graph = build_debug_graph(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "crash"}, "recursion_limit": 100}
    out = await graph.ainvoke({"issue": "mean returns NaN"}, cfg, context=ctx, durability="sync")
    pending = out["__interrupt__"]
    resume = {i.id: resume_value(i.value, ANSWERS) for i in pending}
    with pytest.raises(InjectedCrash):
        await graph.ainvoke(Command(resume=resume), cfg, context=ctx, durability="sync")
    final = await graph.ainvoke(None, cfg, context=ctx, durability="sync")
    assert final["status"] == "complete"
    assert "__interrupt__" not in final
    assert len(model.calls) == 2  # the crashed call and its repetition
