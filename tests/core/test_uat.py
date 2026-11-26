"""The UAT graph (verify-work): one question per test, a file that is never reset, gap closure."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, TypedDict

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from gsd_langgraph import Gate, GateVerdict, HookRegistry, Step
from gsd_langgraph.core.state import Issue
from gsd_langgraph.core.uat import (
    Checkpoint,
    IssuesFound,
    PlanningComplete,
    PlanningInconclusive,
    ResponseClass,
    RevisionConflict,
    TestList,
    UATOverrides,
    VerificationPassed,
    append_deferred,
    append_gap,
    apply_results,
    build_uat_graph,
    classify_coverage,
    cold_start_wanted,
    create_uat_text,
    parse_deferred,
    reconcile_gaps_text,
    set_gaps,
    unresolved_issues,
)
from gsd_langgraph.planning.uat import UATTest, parse_gaps, parse_tests
from gsd_langgraph.prompts import PromptRegistry
from gsd_langgraph.testing import (
    ScriptedChatModel,
    crash_after,
    returns,
    run_until_interrupt,
    write_file,
)

PHASE_DIR = ".planning/phases/01-foo"
UAT_PATH = f"{PHASE_DIR}/01-UAT.md"
VERIFICATION = f"{PHASE_DIR}/01-VERIFICATION.md"

ROADMAP = """# Roadmap

## Phases

- [ ] **Phase 1: Foo**

### Phase 1: Foo
**Goal:** Users can foo
**Requirements**: REQ-01
"""

SUMMARY = """---
phase: 01-foo
plan: "01"
key-files:
  created: [src/comments.ts]
---

# Summary

## Accomplishments

- Added comment threading with infinite nesting
- Added a reply button
- Added deletion of comments
"""

PLAN = '---\nphase: 01-foo\nplan: "01"\ntype: execute\nwave: 1\ndepends_on: []\nfiles_modified: []\nautonomous: true\n---\n\n<objective>x</objective>\n'
PASSED = "---\nphase: 01-foo\nstatus: passed\nscore: 1/1\n---\n\n# Verification\n"


def seed(workspace: Any, **extra: str) -> None:
    files = {
        ".planning/ROADMAP.md": ROADMAP,
        ".planning/STATE.md": "# State\n",
        f"{PHASE_DIR}/01-01-PLAN.md": PLAN,
        f"{PHASE_DIR}/01-01-SUMMARY.md": SUMMARY,
        VERIFICATION: PASSED,
        **extra,
    }
    for rel, text in files.items():
        path = Path(workspace.resolve(rel))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def read(workspace: Any, rel: str = UAT_PATH) -> str:
    return Path(workspace.resolve(rel)).read_text(encoding="utf-8")


def real(make_ctx: Any, script: Any = None, **kw: Any) -> Any:
    return make_ctx(script or {}, **kw).evolve(prompts=PromptRegistry.default())


def extracted(*names: str) -> Any:
    return returns(TestList(tests=[Checkpoint(name=n, expected=f"{n} works") for n in names]))


def person(answers: dict[int, str]) -> Callable[[Any], Any]:
    """An answer source: the person's response to each test, by test number."""

    def answer(question: Any) -> Any:
        if question["id"] == "core.uat.test":
            return {"text": answers[question["data"]["test"]["number"]]}
        return None

    return answer


def stub(name: str, record: list[Any] | None = None) -> Any:
    class S(TypedDict, total=False):
        phase: Any
        uat_path: Any
        mode: Any
        status: str

    builder: StateGraph[Any, Any, Any, Any] = StateGraph(S)

    def run(state: Any) -> dict[str, Any]:
        if record is not None:
            record.append(dict(state))
        return {"status": name}

    builder.add_node("run", run)
    builder.add_edge(START, "run")
    builder.add_edge("run", END)
    return builder.compile()


async def run_uat(ctx: Any, answers: Any, state: Any = None, **kw: Any) -> Any:
    graph = build_uat_graph(checkpointer=InMemorySaver(), **kw)
    return await run_until_interrupt(graph, state if state is not None else {"phase": "1"}, ctx, answers)


# -- one question per test, the file recorded as the person answers ---------------------------------------------
async def test_one_question_per_test_and_the_file_records_each_answer(make_ctx: Any, workspace: Any) -> None:
    seed(workspace)
    classify = ScriptedChatModel(
        script=[returns(ResponseClass(kind="issue", severity="major", reason=""))],
        role="verify-work:classify",
    )
    ctx = real(make_ctx, {"extract-tests": [extracted("Create comment", "Reply", "Delete")]})
    ctx = ctx.evolve(models=ctx.models.with_role("verify-work:classify", classify))
    overrides = UATOverrides(diagnose=stub("diagnosed"), plan_gaps=stub("planned"))
    run = await run_uat(
        ctx, person({1: "y", 2: "the reply button is in the wrong place", 3: "skip"}), overrides=overrides
    )
    assert run.question_ids == ["core.uat.test"] * 3
    assert len(run.interrupts) == 3
    text = read(workspace)
    tests = {t.number: t for t in parse_tests(text)}
    assert tests[1].result == "pass"
    assert tests[2].result == "issue" and tests[2].reported == "the reply button is in the wrong place"
    assert tests[2].severity == "major"
    assert tests[3].result == "skipped"
    gaps = parse_gaps(text)
    assert (
        [g["gap_id"] for g in gaps] == ["G-01-2"] and gaps[0]["status"] == "failed" and gaps[0]["test"] == "2"
    )
    assert "User reported: the reply button is in the wrong place" in gaps[0]["reason"]
    assert run.output["status"] == "gap_plans_ready"
    assert len(classify.calls) == 1  # "y" and "skip" are decided by the rules' exact tokens, without a call


async def test_the_checkpoint_is_upstreams_rendering(make_ctx: Any, workspace: Any) -> None:
    seed(workspace)
    ctx = real(make_ctx, {"extract-tests": [extracted("Only test")]})
    run = await run_uat(ctx, person({1: "pass"}))
    payload = run.interrupts[0]
    assert payload["text"].startswith(
        "### CHECKPOINT: Verification Required\n\n**Test 1: Only test**\n\nOnly test works\n\n---\n\n**Type `pass` or describe what's wrong.**"
    )
    assert payload["data"]["progress"]["total"] == 1


async def test_an_existing_uat_file_is_resumed_and_never_reset(make_ctx: Any, workspace: Any) -> None:
    existing = create_uat_text(
        phase_label="01-foo",
        sources=["01-01-SUMMARY.md"],
        tests=[
            UATTest(number=1, name="Create comment", expected="x", result="pass"),
            UATTest(number=2, name="Reply", expected="y"),
        ],
        now="2026-01-01T00:00:00Z",
    )
    seed(workspace, **{UAT_PATH: existing})
    extractor = ScriptedChatModel(script=[], role="extract-tests")
    ctx = real(make_ctx, {})
    ctx = ctx.evolve(models=ctx.models.with_role("extract-tests", extractor))
    run = await run_uat(ctx, person({2: "ok"}))
    assert extractor.calls == []  # the tests are not extracted again
    assert run.question_ids == ["core.uat.test"]  # only the pending test is presented
    assert run.interrupts[0]["data"]["test"]["number"] == 2
    tests = {t.number: t for t in parse_tests(read(workspace))}
    assert tests[1].result == "pass" and tests[2].result == "pass"
    text = read(workspace)
    assert "started: 2026-01-01T00:00:00Z" in text and "status: complete" in text
    assert "[testing complete]" in text
    assert run.output["status"] == "complete"


async def test_extraction_gets_the_assembled_inputs_and_the_cold_start_test_is_guaranteed(
    make_ctx: Any, workspace: Any
) -> None:
    seed(workspace, **{f"{PHASE_DIR}/01-01-SUMMARY.md": SUMMARY.replace("src/comments.ts", "src/server.ts")})
    extractor = ScriptedChatModel(script=[extracted("Create comment")], role="extract-tests")
    ctx = real(make_ctx, {})
    ctx = ctx.evolve(models=ctx.models.with_role("extract-tests", extractor))
    await run_uat(ctx, person({1: "pass", 2: "pass"}))
    system = next(m.content for m in extractor.calls[0] if m.type == "system")
    human = next(m.content for m in extractor.calls[0] if m.type == "human")
    assert "Cold start smoke test injection" in system or "Cold-start smoke test injection" in system
    assert "Show expected, ask if reality matches." in system  # the workflow's philosophy
    assert "The orchestrator has assembled these inputs for you:" in human
    assert f"## PHASE_DIR\n{PHASE_DIR}" in human and "## MVP_MODE\nfalse" in human
    assert f"{PHASE_DIR}/01-01-SUMMARY.md" in human
    tests = parse_tests(read(workspace))
    assert [t.name for t in tests] == ["Cold Start Smoke Test", "Create comment"]  # prepended, numbered


async def test_coverage_classified_entries_are_resolved_without_a_question(
    make_ctx: Any, workspace: Any
) -> None:
    summary = (
        "---\nphase: 01-foo\ncoverage:\n"
        "  - id: D-01\n    description: Threading works\n    human_judgment: false\n"
        "    verification:\n      - kind: unit\n        ref: tests/test_thread.py\n        status: pass\n"
        "  - id: D-02\n    description: Layout looks right\n    human_judgment: true\n    rationale: visual\n"
        "---\n\n# Summary\n"
    )
    seed(workspace, **{f"{PHASE_DIR}/01-01-SUMMARY.md": summary})
    extractor = ScriptedChatModel(script=[extracted("Layout looks right")], role="extract-tests")
    ctx = real(make_ctx, {})
    ctx = ctx.evolve(models=ctx.models.with_role("extract-tests", extractor))
    run = await run_uat(ctx, person({1: "pass"}))
    assert run.question_ids == ["core.uat.test"]
    human = next(m.content for m in extractor.calls[0] if m.type == "human")
    assert '"auto_passed"' in human and "D-01" in human
    text = read(workspace)
    assert "### 2. Threading works" in text and "source: automated" in text and "coverage_id: D-01" in text
    assert {t.number: t.result for t in parse_tests(text)} == {1: "pass", 2: "pass"}


async def test_blocked_and_deferred_responses_are_not_gaps(make_ctx: Any, workspace: Any) -> None:
    seed(workspace)
    classify = ScriptedChatModel(
        script=[
            returns(ResponseClass(kind="blocked", blocked_by="server")),
            returns(ResponseClass(kind="deferred")),
        ],
        role="verify-work:classify",
    )
    ctx = real(make_ctx, {"extract-tests": [extracted("A", "B")]})
    ctx = ctx.evolve(models=ctx.models.with_role("verify-work:classify", classify))
    answers = person({1: "server not running", 2: "later, as a nice to have"})

    def answers_with_promotion(q):
        return {"choice": "Keep them in the UAT file only"} if q["id"] == "core.uat.deferred" else answers(q)

    run = await run_uat(ctx, answers_with_promotion)
    text = read(workspace)
    tests = {t.number: t for t in parse_tests(text)}
    assert (
        tests[1].result == "blocked"
        and tests[1].blocked_by == "server"
        and "server not running" in (tests[1].reason or "")
    )
    assert (
        tests[2].result == "skipped"
        and tests[2].reason
        and "Deferred follow-up: later, as a nice to have" in tests[2].reason
    )
    assert parse_gaps(text) == []
    assert parse_deferred(text)[0]["idea"] == "later, as a nice to have"
    assert "status: partial" in text  # a blocked test is outstanding
    assert run.output["status"] == "partial"
    assert "core.uat.deferred" in run.question_ids


async def test_deferred_follow_ups_can_be_promoted_to_the_backlog(make_ctx: Any, workspace: Any) -> None:
    seed(workspace)
    classify = ScriptedChatModel(
        script=[returns(ResponseClass(kind="deferred"))], role="verify-work:classify"
    )
    ctx = real(make_ctx, {"extract-tests": [extracted("A")]})
    ctx = ctx.evolve(models=ctx.models.with_role("verify-work:classify", classify))

    def answers(q: Any) -> Any:
        if q["id"] == "core.uat.deferred":
            return {"choice": "Promote to ROADMAP.md 999.x backlog"}
        return person({1: "phase 2 idea"})(q)

    await run_uat(ctx, answers)
    roadmap = read(workspace, ".planning/ROADMAP.md")
    assert "### Phase 999.1: Follow-up — Phase 01 deferred UAT follow-up: Test 1 (BACKLOG)" in roadmap
    assert "- [ ] Test 1: phase 2 idea (deferred " in roadmap


async def test_severity_is_inferred_never_asked(make_ctx: Any, workspace: Any) -> None:
    seed(workspace)
    classify = ScriptedChatModel(script=[returns(ResponseClass(kind="issue"))], role="verify-work:classify")
    ctx = real(make_ctx, {"extract-tests": [extracted("A")]})
    ctx = ctx.evolve(models=ctx.models.with_role("verify-work:classify", classify))
    run = await run_uat(
        ctx,
        person({1: "it crashes with an error"}),
        overrides=UATOverrides(diagnose=stub("d"), plan_gaps=stub("p")),
    )
    assert parse_tests(read(workspace))[0].severity == "blocker"
    assert run.question_ids == ["core.uat.test"]


# -- the tail of a clean session -----------------------------------------------------------------------------------
async def test_verify_post_steps_whose_artefact_exists_are_not_run_again(
    make_ctx: Any, workspace: Any
) -> None:
    seed(workspace, **{f"{PHASE_DIR}/01-SECURITY.md": "---\nthreats_open: 0\n---\n"})
    ran: list[str] = []

    async def secure(hook_input: Any, runtime: Any) -> None:
        ran.append("secure")

    async def other(hook_input: Any, runtime: Any) -> None:
        ran.append("other")

    hooks = (
        HookRegistry.empty()
        .register("verify:post", Step("secure", secure, capability="security", produces=("SECURITY.md",)))
        .register("verify:post", Step("other", other))
    )
    ctx = real(make_ctx, {"extract-tests": [extracted("A")]}, hooks=hooks)
    run = await run_uat(ctx, person({1: "pass"}))
    assert ran == ["other"]
    assert run.output["status"] == "complete"


async def test_security_enforcement_needs_a_security_file_without_open_threats(
    make_ctx: Any, workspace: Any
) -> None:
    async def secure_missing(hook_input: Any, runtime: Any) -> None:
        return None

    hooks = HookRegistry.empty().register(
        "verify:post", Step("secure", secure_missing, capability="security", produces=("SECURITY.md",))
    )
    seed(workspace)
    ctx = real(make_ctx, {"extract-tests": [extracted("A")]}, hooks=hooks)
    out = (await run_uat(ctx, person({1: "pass"}))).output
    assert out["status"] == "blocked"
    assert "did not produce SECURITY.md" in out["next_action"]

    seed(workspace, **{f"{PHASE_DIR}/01-SECURITY.md": "---\nthreats_open: 2\n---\n"})
    seed(workspace, **{UAT_PATH: "stale"})
    Path(workspace.resolve(UAT_PATH)).unlink()
    ctx = real(make_ctx, {"extract-tests": [extracted("A")]}, hooks=hooks)
    out = (await run_uat(ctx, person({1: "pass"}))).output
    assert out["status"] == "blocked" and "2 threats open" in out["next_action"]


async def test_a_report_waiting_on_human_uat_becomes_passed_when_every_test_passes(
    make_ctx: Any, workspace: Any
) -> None:
    seed(workspace, **{VERIFICATION: "---\nphase: 01-foo\nstatus: human_needed\n---\n"})
    ctx = real(make_ctx, {"extract-tests": [extracted("A", "B")]})
    out = (await run_uat(ctx, person({1: "pass", 2: "pass"}))).output
    assert out["status"] == "complete"
    assert "status: passed" in read(workspace, VERIFICATION)


async def test_blockers_stop_the_phase_and_name_the_owners_next_command(
    make_ctx: Any, workspace: Any
) -> None:
    seed(workspace, **{VERIFICATION: "---\nphase: 01-foo\nstatus: gaps_found\n---\n"})
    ctx = real(make_ctx, {"extract-tests": [extracted("A")]})
    out = (await run_uat(ctx, person({1: "pass"}))).output
    assert out["status"] == "blocked"
    assert "phase advancement is blocked until canonical verification passes" in out["next_action"]
    assert "verification status is gaps_found" in out["next_action"]
    assert "/gsd-plan-phase 01 --gaps" in out["next_action"]


async def test_a_stale_report_is_regenerated_by_the_verify_graph(make_ctx: Any, workspace: Any) -> None:
    seed(
        workspace,
        **{VERIFICATION: "---\nphase: 01-foo\nstatus: passed\ncovered_files: []\ncovered_digest: \n---\n"},
    )
    calls: list[Any] = []

    class V(TypedDict, total=False):
        phase: Any
        status: str

    builder: StateGraph[Any, Any, Any, Any] = StateGraph(V)

    def regenerate(state: Any) -> dict[str, Any]:
        calls.append(state)
        Path(workspace.resolve(VERIFICATION)).write_text(PASSED)
        return {"status": "passed"}

    builder.add_node("v", regenerate)
    builder.add_edge(START, "v")
    builder.add_edge("v", END)
    ctx = real(make_ctx, {"extract-tests": [extracted("A")]})
    out = (await run_uat(ctx, person({1: "pass"}), overrides=UATOverrides(verify=builder.compile()))).output
    assert len(calls) == 1 and out["status"] == "complete"


async def test_open_artifacts_of_the_phase_need_a_confirmation(make_ctx: Any, workspace: Any) -> None:
    context = "---\nphase: 01-foo\nopen_questions:\n  - which database?\n---\n\n<decisions>\n</decisions>\n"
    seed(workspace, **{f"{PHASE_DIR}/01-CONTEXT.md": context})
    ctx = real(make_ctx, {"extract-tests": [extracted("A")]})
    ran = await run_uat(
        ctx,
        lambda q: (
            {"choice": "Proceed anyway"} if q["id"] == "core.uat.artifact_check" else person({1: "pass"})(q)
        ),
    )
    assert "core.uat.artifact_check" in ran.question_ids and ran.output["status"] == "complete"
    assert "Phase 01 Artifact Check" in next(
        i["text"] for i in ran.interrupts if i["id"] == "core.uat.artifact_check"
    )
    assert "## Acknowledged Gaps" in read(workspace, VERIFICATION)
    Path(workspace.resolve(UAT_PATH)).unlink()
    ctx = real(make_ctx, {"extract-tests": [extracted("A")]})
    stopped = await run_uat(
        ctx, lambda q: {"choice": "Stop"} if q["id"] == "core.uat.artifact_check" else person({1: "pass"})(q)
    )
    assert stopped.output["status"] == "blocked"


# -- blocked starts -----------------------------------------------------------------------------------------------
async def test_no_summaries_means_nothing_to_test(make_ctx: Any, workspace: Any) -> None:
    seed(workspace)
    Path(workspace.resolve(f"{PHASE_DIR}/01-01-SUMMARY.md")).unlink()
    out = (await run_uat(real(make_ctx, {}), {})).output
    assert out["status"] == "blocked" and "nothing to test" in out["next_action"]


async def test_verify_pre_gate_blocks_before_any_test(make_ctx: Any, workspace: Any) -> None:
    seed(workspace)

    async def block(hook_input: Any, runtime: Any) -> GateVerdict:
        return GateVerdict("block", "API coverage matrix missing")

    hooks = HookRegistry.empty().register("verify:pre", Gate("api", block))
    out = (await run_uat(real(make_ctx, {}, hooks=hooks), {})).output
    assert out["status"] == "blocked" and "API coverage matrix missing" in out["next_action"]


async def test_without_a_phase_the_active_sessions_are_listed_and_one_resumed(
    make_ctx: Any, workspace: Any
) -> None:
    existing = create_uat_text(
        phase_label="01-foo",
        sources=["s"],
        tests=[UATTest(number=1, name="A", expected="x")],
        now="2026-01-01T00:00:00Z",
    )
    seed(workspace, **{UAT_PATH: existing})

    def answers(q: Any) -> Any:
        if q["id"] == "core.uat.sessions":
            return {"text": "1"}
        return person({1: "pass"})(q)

    run = await run_uat(real(make_ctx, {}), answers, state={})
    assert run.question_ids[0] == "core.uat.sessions"
    assert "| 1 | 01-foo | testing |" in run.interrupts[0]["text"]
    assert run.output["status"] == "complete"
    none = await run_uat(real(make_ctx, {}), answers, state={})  # the session is complete now
    assert none.output["status"] == "no_session"


# -- gap closure ----------------------------------------------------------------------------------------------------
GAP_UAT = create_uat_text(
    phase_label="01-foo",
    sources=["s"],
    tests=[
        UATTest(
            number=1,
            name="Reply",
            expected="Reply is aligned",
            result="issue",
            reported="wrong place",
            severity="major",
        ),
    ],
    now="2026-01-01T00:00:00Z",
)
GAP_UAT = append_gap(
    GAP_UAT,
    {
        "gap_id": "G-01-1",
        "truth": "Reply is aligned",
        "status": "failed",
        "reason": "User reported: wrong place",
        "severity": "major",
        "test": 1,
        "artifacts": [],
        "missing": [],
    },
)
FIX_PLAN = '---\nphase: 01-foo\nplan: "02"\ntype: execute\nwave: 1\ndepends_on: []\nfiles_modified: []\nautonomous: true\ngap_closure: true\ngap_ids: [G-01-1]\n---\n\n<objective>fix</objective>\n'


def write_plan(messages: list[Any]) -> Any:
    return write_file(f"{PHASE_DIR}/01-02-PLAN.md", FIX_PLAN)


def planner_runs(*final: Any) -> list[Any]:
    """A scripted planner: each run writes the fix plan, then returns its result."""
    script: list[Any] = []
    for result in final:
        script += [write_plan, returns(result)]
    return script


def gap_ctx(make_ctx: Any, workspace: Any, planner: list[Any], checker: list[Any], **kw: Any) -> Any:
    seed(workspace, **{UAT_PATH: GAP_UAT})
    return real(make_ctx, {"gsd-planner": planner, "gsd-plan-checker": checker}, **kw)


GAP_OVERRIDES = UATOverrides(diagnose=stub("diagnosed"))


async def test_issues_are_diagnosed_planned_and_checked(make_ctx: Any, workspace: Any) -> None:
    diagnosed: list[Any] = []
    ctx = gap_ctx(make_ctx, workspace, planner_runs(PlanningComplete()), [returns(VerificationPassed())])
    run = await run_uat(ctx, {}, overrides=UATOverrides(diagnose=stub("diagnosed", diagnosed)))
    assert diagnosed[0]["uat_path"] == UAT_PATH
    assert run.output["status"] == "gap_plans_ready"
    assert run.output["plans"] == [f"{PHASE_DIR}/01-02-PLAN.md"]
    assert run.question_ids == []  # diagnosis and planning ask nothing
    planner = ctx.models.for_role("gsd-planner")
    human = next(m.content for m in planner.calls[0] if m.type == "human")
    assert "**Mode:** gap_closure" in human and f"{PHASE_DIR}/01-UAT.md (UAT with diagnoses)" in human
    assert "gap_ids: [G-{phase}-{N}, ...]" in human
    checker = next(m.content for m in ctx.models.for_role("gsd-plan-checker").calls[0] if m.type == "human")
    assert "**Phase Goal:** Close diagnosed gaps from UAT" in checker


async def test_the_revision_loop_is_bounded_at_three_checker_runs(make_ctx: Any, workspace: Any) -> None:
    blocker = IssuesFound(issues=[Issue(severity="blocker", required_property="p", description="d")])
    ctx = gap_ctx(
        make_ctx,
        workspace,
        planner_runs(PlanningComplete(), PlanningComplete(), PlanningComplete()),
        [returns(blocker)] * 3,
    )
    run = await run_uat(ctx, {"core.uat.max_iterations": {"choice": "Abandon"}}, overrides=GAP_OVERRIDES)
    assert run.question_ids == ["core.uat.max_iterations"]
    assert run.output["status"] == "abandoned"
    assert len(ctx.models.for_role("gsd-plan-checker").calls) == 3
    assert (
        len(ctx.models.for_role("gsd-planner").calls) == 6
    )  # three runs of two turns: the plan, and two revisions
    revision = next(m.content for m in ctx.models.for_role("gsd-planner").calls[2] if m.type == "human")
    assert "**Mode:** revision" in revision and "required_property: p" in revision
    assert (
        "`required_property` + evidence + severity BIND" in revision
    )  # the spine's contract is in the prompt


async def test_force_proceed_and_guidance_at_the_bound(make_ctx: Any, workspace: Any) -> None:
    blocker = IssuesFound(issues=[Issue(severity="warning", description="w")])
    ctx = gap_ctx(make_ctx, workspace, planner_runs(*[PlanningComplete()] * 3), [returns(blocker)] * 3)
    forced = await run_uat(
        ctx, {"core.uat.max_iterations": {"choice": "Force proceed"}}, overrides=GAP_OVERRIDES
    )
    assert forced.output["status"] == "gap_plans_ready"
    planner = [*planner_runs(*[PlanningComplete()] * 4)]
    ctx = gap_ctx(make_ctx, workspace, planner, [returns(blocker)] * 3 + [returns(VerificationPassed())])
    guided = await run_uat(
        ctx,
        {"core.uat.max_iterations": {"choice": "Provide guidance", "text": "use the grid"}},
        overrides=GAP_OVERRIDES,
    )
    assert guided.output["status"] == "gap_plans_ready"
    assert "**User guidance:** use the grid" in next(
        m.content for m in ctx.models.for_role("gsd-planner").calls[-1] if m.type == "human"
    )


async def test_a_pass_that_lists_a_blocker_and_a_missing_severity_are_issues(
    make_ctx: Any, workspace: Any
) -> None:
    sneaky = VerificationPassed(issues=[Issue(severity="blocker", description="really bad")])
    ctx = gap_ctx(
        make_ctx,
        workspace,
        planner_runs(PlanningComplete(), PlanningComplete()),
        [returns(sneaky), returns(VerificationPassed())],
    )
    run = await run_uat(ctx, {}, overrides=GAP_OVERRIDES)
    assert len(ctx.models.for_role("gsd-plan-checker").calls) == 2  # the sentinel did not decide alone
    assert run.output["status"] == "gap_plans_ready"
    assert Issue.model_validate({"description": "x"}).severity == "blocker"
    assert Issue.model_validate({"severity": "urgent", "description": "x"}).severity == "blocker"


async def test_info_issues_are_advisory_and_never_enter_the_loop(make_ctx: Any, workspace: Any) -> None:
    info = IssuesFound(issues=[Issue(severity="info", dimension="style", description="nit")])
    ctx = gap_ctx(make_ctx, workspace, planner_runs(PlanningComplete()), [returns(info)])
    run = await run_uat(ctx, {}, overrides=GAP_OVERRIDES)
    assert run.output["status"] == "gap_plans_ready"
    assert len(ctx.models.for_role("gsd-plan-checker").calls) == 1


async def test_a_revision_conflict_spends_no_iteration_and_asks(make_ctx: Any, workspace: Any) -> None:
    blocker = IssuesFound(issues=[Issue(severity="blocker", required_property="p", description="d")])
    conflict = RevisionConflict(
        required_property="latency", body="the hint breaks D-01", alternatives=["use a cache"]
    )
    planner = planner_runs(PlanningComplete(), conflict, PlanningComplete())
    ctx = gap_ctx(make_ctx, workspace, planner, [returns(blocker), returns(VerificationPassed())])
    run = await run_uat(
        ctx, {"core.uat.revision_conflict": {"choice": "Adopt a named alternative"}}, overrides=GAP_OVERRIDES
    )
    assert run.question_ids == ["core.uat.revision_conflict"]
    assert (
        "the hint breaks D-01" in run.interrupts[0]["text"] and "- use a cache" in run.interrupts[0]["text"]
    )
    assert (
        len(ctx.models.for_role("gsd-plan-checker").calls) == 2
    )  # the conflict did not re-spawn the checker
    rerun = next(m.content for m in ctx.models.for_role("gsd-planner").calls[-1] if m.type == "human")
    assert "**Conflict resolution chosen by the user:** Adopt a named alternative" in rerun
    assert run.output["status"] == "gap_plans_ready"


async def test_the_same_conflict_twice_goes_to_the_escalation(make_ctx: Any, workspace: Any) -> None:
    blocker = IssuesFound(issues=[Issue(severity="blocker", required_property="p", description="d")])
    conflict = RevisionConflict(required_property="latency", body="conflict")
    planner = planner_runs(PlanningComplete(), conflict, conflict)
    ctx = gap_ctx(make_ctx, workspace, planner, [returns(blocker)])
    run = await run_uat(
        ctx,
        {
            "core.uat.revision_conflict": {"choice": "Amend the constraint itself"},
            "core.uat.max_iterations": {"choice": "Abandon"},
        },
        overrides=GAP_OVERRIDES,
    )
    assert run.question_ids == ["core.uat.revision_conflict", "core.uat.max_iterations"]
    assert run.output["status"] == "abandoned"


async def test_planning_inconclusive_reports_and_stops(make_ctx: Any, workspace: Any) -> None:
    seed(workspace, **{UAT_PATH: GAP_UAT})
    ctx = real(
        make_ctx,
        {"gsd-planner": [returns(PlanningInconclusive(body="no root cause"))], "gsd-plan-checker": []},
    )
    out = (await run_uat(ctx, {}, overrides=GAP_OVERRIDES)).output
    assert out["status"] == "planning_inconclusive" and "no root cause" in out["next_action"]


async def test_gap_planning_can_be_substituted_by_a_graph(make_ctx: Any, workspace: Any) -> None:
    seen: list[Any] = []
    seed(workspace, **{UAT_PATH: GAP_UAT, f"{PHASE_DIR}/01-02-PLAN.md": FIX_PLAN})
    ctx = real(make_ctx, {})
    ctx = ctx.evolve(
        models=ctx.models.with_role("gsd-planner", ScriptedChatModel(script=[], role="gsd-planner"))
    )
    run = await run_uat(
        ctx, {}, overrides=UATOverrides(diagnose=stub("diagnosed"), plan_gaps=stub("planned", seen))
    )
    assert seen[0]["mode"] == "gaps"
    assert ctx.models.for_role("gsd-planner").calls == []
    assert run.output["status"] == "gap_plans_ready"


async def test_a_resumed_session_whose_issues_were_fixed_goes_to_no_diagnosis(
    make_ctx: Any, workspace: Any
) -> None:
    fixed = create_uat_text(
        phase_label="01-foo",
        sources=["s"],
        tests=[
            UATTest(
                number=1,
                name="Reply",
                expected="Reply is aligned",
                result="issue",
                reported="wrong place",
                severity="major",
            ),
            UATTest(number=2, name="Delete", expected="Delete works", result="pass"),
        ],
        now="2026-01-01T00:00:00Z",
    )
    fixed = append_gap(
        fixed,
        {
            "gap_id": "G-01-1",
            "truth": "Reply is aligned",
            "status": "failed",
            "reason": "User reported: wrong place",
            "severity": "major",
            "test": 1,
        },
    )
    seed(
        workspace,
        **{UAT_PATH: fixed, f"{PHASE_DIR}/01-02-PLAN.md": FIX_PLAN, f"{PHASE_DIR}/01-02-SUMMARY.md": SUMMARY},
    )
    diagnosed: list[Any] = []
    ctx = real(make_ctx, {})
    out = (await run_uat(ctx, {}, overrides=UATOverrides(diagnose=stub("d", diagnosed)))).output
    assert diagnosed == []  # the gap is resolved by an executed plan, never re-diagnosed
    gap = parse_gaps(read(workspace))[0]
    assert gap["status"] == "resolved" and gap["resolved_by"] == "01-02-PLAN.md"
    assert out["status"] == "complete"


async def test_a_crash_while_extracting_resumes_without_repeating_finished_work(
    make_ctx: Any, workspace: Any
) -> None:
    from langgraph.types import Command

    from gsd_langgraph.testing import InjectedCrash, resume_value

    seed(workspace)
    extractor = ScriptedChatModel(script=[extracted("A")], role="extract-tests")
    crash_after(extractor, 0)
    ctx = real(make_ctx, {})
    ctx = ctx.evolve(models=ctx.models.with_role("extract-tests", extractor))
    graph = build_uat_graph(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "t"}, "recursion_limit": 100}
    with pytest.raises(InjectedCrash):
        await graph.ainvoke({"phase": "1"}, cfg, context=ctx, durability="sync")
    out = await graph.ainvoke(None, cfg, context=ctx, durability="sync")
    assert out["__interrupt__"][0].value["id"] == "core.uat.test"
    final = await graph.ainvoke(
        Command(resume={i.id: resume_value(i.value, person({1: "pass"})) for i in out["__interrupt__"]}),
        cfg,
        context=ctx,
        durability="sync",
    )
    assert final["status"] == "complete"
    assert len(extractor.calls) == 2  # the crashed call and its repetition, no more


# -- the file: pure text operations --------------------------------------------------------------------------------
def test_coverage_classification_is_strict_about_auto_pass() -> None:
    def classify(block: str) -> Any:
        return classify_coverage(f"---\n{block}---\n", "s.md")

    assert classify("title: x\n").mode == "legacy"
    assert classify("coverage: []\n").all_auto_covered is True
    ok = (
        "coverage:\n  - id: A\n    description: d\n    human_judgment: false\n"
        "    verification:\n      - {kind: unit, ref: t.py, status: pass}\n"
    )
    assert [e["id"] for e in classify(ok).auto_passed] == ["A"]
    failing = ok.replace("status: pass", "status: fail")
    assert classify(failing).present[0]["reason"] == "verification_not_passing"
    assert (
        classify(ok.replace("human_judgment: false", "human_judgment: 'false'")).present[0]["reason"]
        == "validation_failed"
    )
    assert (
        classify(
            ok.replace("    verification:\n      - {kind: unit, ref: t.py, status: pass}\n", "")
        ).present[0]["reason"]
        == "no_verification"
    )
    assert classify(ok.replace("false", "true")).present[0]["reason"] == "validation_failed"  # no rationale
    assert classify("coverage: nope\n").mode == "legacy"


def test_cold_start_patterns() -> None:
    assert (
        cold_start_wanted(["src/server.ts"])
        and cold_start_wanted(["db/schema.sql"])
        and cold_start_wanted(["a/Dockerfile.dev"])
    )
    assert cold_start_wanted(["lib/migrations/001.sql"])
    assert not cold_start_wanted(["src/comments.ts", "docs/readme.md"])


def test_results_are_written_in_place_and_gaps_are_appended_once() -> None:
    text = create_uat_text(
        phase_label="01-foo",
        sources=["s"],
        tests=[
            UATTest(number=1, name="A", expected="a"),
            UATTest(number=2, name="B", expected="b", result="pass"),
        ],
        now="2026-01-01T00:00:00Z",
    )
    done = apply_results(
        text,
        [UATTest(number=1, name="A", expected="a", result="issue", reported="bad: very", severity="major")],
    )
    tests = {t.number: t for t in parse_tests(done)}
    assert tests[1].result == "issue" and tests[1].reported == "bad: very" and tests[2].result == "pass"
    gap = {
        "gap_id": "G-1-1",
        "truth": "a",
        "status": "failed",
        "reason": "User reported: bad",
        "severity": "major",
        "test": 1,
    }
    twice = append_gap(append_gap(done, gap), gap)
    assert len(parse_gaps(twice)) == 1
    assert (
        len(parse_deferred(append_deferred(twice, {"test": 2, "idea": "later", "deferred_at": "2026-01-02"})))
        == 1
    )
    assert set_gaps(text, []).count("[none yet]") == 1


def test_gaps_reconcile_only_with_an_executed_plan() -> None:
    text = set_gaps(
        "---\nstatus: testing\n---\n\n## Gaps\n\n",
        [
            {"gap_id": "G-1-1", "truth": "a", "status": "failed", "test": 1},
            {"gap_id": "G-1-2", "truth": "b", "status": "failed", "test": 2},
        ],
    )
    plans = {"01-04-PLAN.md": {"gap_ids": ["G-1-1"]}, "01-05-PLAN.md": {"gap_ids": ["G-1-2"]}}
    out, resolved, still_open = reconcile_gaps_text(text, plans, {"01-04-SUMMARY.md"}, "2026-01-03")
    assert (resolved, still_open) == (1, 1)
    gaps = {g["gap_id"]: g for g in parse_gaps(out)}
    assert gaps["G-1-1"]["status"] == "resolved" and gaps["G-1-1"]["resolved_by"] == "01-04-PLAN.md"
    assert gaps["G-1-2"]["status"] == "failed"


def test_unresolved_issues_need_a_verified_resolution_for_every_entry() -> None:
    issue = UATTest(number=1, name="a", expected="a", result="issue")
    files = {"01-04-PLAN.md", "01-04-SUMMARY.md"}
    resolved = {"gap_id": "G-1-1", "status": "resolved", "test": "1", "resolved_by": "01-04-PLAN.md"}
    assert unresolved_issues([issue], [resolved], files) == []
    assert unresolved_issues([issue], [resolved], {"01-04-PLAN.md"}) == [issue]  # no SUMMARY: it never ran
    assert unresolved_issues([issue], [{**resolved, "resolved_by": "../x-PLAN.md"}], files) == [issue]
    regression = {"gap_id": "G-1-9", "status": "failed", "test": "1"}
    assert unresolved_issues([issue], [resolved, regression], files) == [
        issue
    ]  # one open regression keeps it open
    assert unresolved_issues([issue], [], files) == [issue]


async def test_a_file_with_recorded_results_that_cannot_be_parsed_is_never_overwritten(
    make_ctx: Any, workspace: Any
) -> None:
    mangled = "---\nstatus: testing\n---\n\n## Tests\n\nresult: pass\n"
    seed(workspace, **{UAT_PATH: mangled})
    out = (await run_uat(real(make_ctx, {"extract-tests": [extracted("A")]}), {})).output
    assert out["status"] == "blocked" and "never reset" in out["next_action"]
    assert read(workspace) == mangled
