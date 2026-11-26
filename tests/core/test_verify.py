"""The verify graph: the sequence of verify-phase-goal.md, its gates and its status routing."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from gsd_langgraph import Gate, GateVerdict, HookRegistry, Step
from gsd_langgraph.config import GSDConfig
from gsd_langgraph.core.verify import VerifyOverrides, build_verify_graph, frontmatter_yaml
from gsd_langgraph.hooks import Contribution
from gsd_langgraph.prompts import PromptRegistry
from gsd_langgraph.testing import ScriptedChatModel, run_until_interrupt, says, write_file

PHASE_DIR = ".planning/phases/01-foo"
REPORT = f"{PHASE_DIR}/01-VERIFICATION.md"

ROADMAP = """# Roadmap

## Phases

- [ ] **Phase 1: Foo**

### Phase 1: Foo
**Goal:** Users can foo
**Requirements**: REQ-01
**Success Criteria**:
  1. foo works
"""

PLAN = """---
phase: 01-foo
plan: "01"
type: execute
wave: 1
depends_on: []
files_modified: [src/foo.py]
autonomous: true
requirements: [REQ-01]
---

<objective>
Foo
</objective>
"""

SUMMARY = '---\nphase: 01-foo\nplan: "01"\n---\n\n# Summary\n\nDone.\n'


def report(status: str, extra: str = "") -> str:
    return f"---\nphase: 01-foo\nstatus: {status}\nscore: 1/1\n{extra}---\n\n# Verification\n"


def seed_project(workspace: Any, **extra: str) -> None:
    files = {
        ".planning/ROADMAP.md": ROADMAP,
        ".planning/REQUIREMENTS.md": "- [ ] **REQ-01**: foo\n",
        f"{PHASE_DIR}/01-01-PLAN.md": PLAN,
        f"{PHASE_DIR}/01-01-SUMMARY.md": SUMMARY,
        **extra,
    }
    for rel, text in files.items():
        path = Path(workspace.resolve(rel))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def verifier_script(report_text: str | None, order: list[str] | None = None) -> list[Any]:
    """A scripted verifier: writes the report (when given), then ends in plain text."""

    def write(messages: list[Any]) -> Any:
        if order is not None:
            order.append("verifier")
        return write_file(REPORT, report_text or "")

    def end(messages: list[Any]) -> Any:
        if order is not None and report_text is None:
            order.append("verifier")
        return says("## Verification Complete")

    return [write, end] if report_text is not None else [end]


def real(make_ctx: Any, script: Mapping[str, Any] | None = None, **kw: Any) -> Any:
    return make_ctx(script or {}, **kw).evolve(prompts=PromptRegistry.default())


async def run(
    make_ctx: Any,
    workspace: Any,
    script: Any,
    *,
    hooks: HookRegistry | None = None,
    overrides: VerifyOverrides | None = None,
    answers: Any = None,
    **kw: Any,
) -> Any:
    seed_project(workspace)
    if hooks is not None:
        kw["hooks"] = hooks
    ctx = real(make_ctx, script, **kw)
    graph = build_verify_graph(checkpointer=InMemorySaver(), overrides=overrides)
    return await run_until_interrupt(graph, {"phase": "1"}, ctx, answers)


def recorder(order: list[str], name: str, *, raises: bool = False) -> Any:
    async def fn(hook_input: Any, runtime: Any) -> None:
        order.append(name)
        if raises:
            raise RuntimeError(f"{name} failed")

    return fn


async def test_the_sequence_runs_in_upstream_order(make_ctx: Any, workspace: Any) -> None:
    order: list[str] = []

    async def gate(hook_input: Any, runtime: Any) -> GateVerdict:
        order.append("execute-post-gate")
        return GateVerdict("pass")

    hooks = (
        HookRegistry.empty()
        .register("verify:pre", Step("pre", recorder(order, "verify-pre")))
        .register("execute:post", Step("review", recorder(order, "code-review"), capability="code-review"))
        .register("execute:post", Gate("g", gate))
        .register("verify:post", Step("post", recorder(order, "verify-post")))
    )
    dispositions: list[str] = []

    async def disposition(tree: Any, phase_dir: str, number: str) -> str:
        order.append("disposition")
        dispositions.append(phase_dir)
        return f"{phase_dir}/01-REVIEW-DISPOSITION.md"

    out = (
        await run(
            make_ctx,
            workspace,
            {"gsd-verifier": verifier_script(report("passed"), order)},
            hooks=hooks,
            overrides=VerifyOverrides(disposition=disposition),
        )
    ).output
    # verify-phase-goal.md: verify:post (with the security gate) first, before the verifier; verify:pre
    # belongs to verify-work.md alone and is not dispatched here.
    assert order == [
        "verify-post",
        "code-review",
        "disposition",
        "execute-post-gate",
        "verifier",
    ]
    assert dispositions == [PHASE_DIR]
    assert out["status"] == "passed"
    assert out["verification_path"] == REPORT


async def test_the_verifier_gets_its_prompt_and_the_phase_inputs(make_ctx: Any, workspace: Any) -> None:
    seen: list[Any] = []
    model = ScriptedChatModel(script=[], role="gsd-verifier")
    seed_project(workspace)

    def spy(messages: list[Any]) -> Any:
        seen.extend(messages)
        return says("## Verification Complete")

    model.script.append(spy)
    ctx = real(make_ctx, {"gsd-verifier": []}, language="French")
    ctx = ctx.evolve(models=ctx.models.with_role("gsd-verifier", model))
    await run_until_interrupt(build_verify_graph(checkpointer=InMemorySaver()), {"phase": "1"}, ctx)
    human = next(m.content for m in seen if m.type == "human")
    assert f"Phase directory: {PHASE_DIR}" in human
    assert "Phase goal: Users can foo" in human
    assert "Phase requirement IDs: REQ-01" in human
    assert "Use response_language French" in human
    assert "- .planning/REQUIREMENTS.md (Requirement traceability)" in human
    assert "-CONTEXT.md" not in human  # only with a 500000-token window


async def test_contributions_reach_the_verifier(make_ctx: Any, workspace: Any) -> None:
    seen: list[Any] = []
    model = ScriptedChatModel(script=[], role="gsd-verifier")

    def spy(messages: list[Any]) -> Any:
        seen.extend(messages)
        return says("## Verification Complete")

    model.script.append(spy)
    hooks = HookRegistry.empty().register(
        "verify:post", Contribution("c", "verifier", "EXTRA RULE FOR THE VERIFIER")
    )
    seed_project(workspace)
    ctx = real(make_ctx, {}, hooks=hooks)
    ctx = ctx.evolve(models=ctx.models.with_role("gsd-verifier", model))
    await run_until_interrupt(build_verify_graph(checkpointer=InMemorySaver()), {"phase": "1"}, ctx)
    system = next(m.content for m in seen if m.type == "system")
    assert "EXTRA RULE FOR THE VERIFIER" in system


async def test_review_gate_is_advisory_on_error(make_ctx: Any, workspace: Any) -> None:
    order: list[str] = []
    hooks = HookRegistry.empty().register(
        "execute:post", Step("review", recorder(order, "code-review", raises=True), capability="code-review")
    )
    out = (
        await run(make_ctx, workspace, {"gsd-verifier": verifier_script(report("passed"))}, hooks=hooks)
    ).output
    assert order == ["code-review"]
    assert out["status"] == "passed"
    assert out.get("blocked") is None


async def test_review_gate_is_skipped_without_a_review_step(make_ctx: Any, workspace: Any) -> None:
    out = (await run(make_ctx, workspace, {"gsd-verifier": verifier_script(report("passed"))})).output
    assert out["status"] == "passed"


async def test_review_gate_is_replaceable(make_ctx: Any, workspace: Any) -> None:
    order: list[str] = []
    hooks = (
        HookRegistry.empty()
        .register("execute:post", Step("review", recorder(order, "code-review"), capability="code-review"))
        .register("verify:post", Step("panel", recorder(order, "panel"), replaces="code_review_gate"))
    )
    out = (
        await run(make_ctx, workspace, {"gsd-verifier": verifier_script(report("passed"))}, hooks=hooks)
    ).output
    assert order == ["panel"]
    assert out["status"] == "passed"


@pytest.mark.parametrize(
    ("status", "extra", "gaps", "human"),
    [
        ("passed", "", 0, 0),
        (
            "gaps_found",
            "gaps:\n  - truth: foo works\n    status: failed\n    reason: no\n    missing:\n      - the foo\n",
            1,
            0,
        ),
        (
            "human_needed",
            "human_verification:\n  - description: look at foo\n    expected: it foos\n",
            0,
            1,
        ),
    ],
)
async def test_status_routes_the_closed_set(
    make_ctx: Any, workspace: Any, status: str, extra: str, gaps: int, human: int
) -> None:
    out = (await run(make_ctx, workspace, {"gsd-verifier": verifier_script(report(status, extra))})).output
    assert out["status"] == status
    assert len(out["gaps"]) == gaps
    assert len(out["human_items"]) == human
    assert out["next_action"]
    if gaps:
        assert out["gaps"][0]["truth"] == "foo works"
        assert out["gaps"][0]["missing"] == ["the foo"]
    if human:
        assert out["human_items"][0]["expected"] == "it foos"


async def test_status_outside_the_set_is_reported_with_next_action(make_ctx: Any, workspace: Any) -> None:
    out = (await run(make_ctx, workspace, {"gsd-verifier": verifier_script(report("done"))})).output
    assert out["status"] == "invalid"
    assert "outside the closed set" in out["next_action"]
    assert "passed | gaps_found | human_needed" in out["next_action"]


async def test_no_report_is_reported_not_swallowed(make_ctx: Any, workspace: Any) -> None:
    out = (await run(make_ctx, workspace, {"gsd-verifier": verifier_script(None)})).output
    assert out["status"] == "missing"
    assert "No verification report found" in out["next_action"]
    assert out["next_command"].startswith("/gsd-execute-phase")


async def test_a_stale_report_stops_with_the_remedy(make_ctx: Any, workspace: Any) -> None:
    stale = report("passed", "covered_files: []\ncovered_digest: \n")
    out = (await run(make_ctx, workspace, {"gsd-verifier": verifier_script(stale)})).output
    assert out["status"] == "stale"
    assert "stale" in out["next_action"].lower()


async def test_a_blocking_gate_stops_before_the_verifier(make_ctx: Any, workspace: Any) -> None:
    async def block(hook_input: Any, runtime: Any) -> GateVerdict:
        return GateVerdict("block", "needs a human")

    hooks = HookRegistry.empty().register("execute:post", Gate("g", block, blocking=True))
    model = ScriptedChatModel(script=[], role="gsd-verifier")
    seed_project(workspace)
    ctx = real(make_ctx, {}, hooks=hooks)
    ctx = ctx.evolve(models=ctx.models.with_role("gsd-verifier", model))
    out = (
        await run_until_interrupt(build_verify_graph(checkpointer=InMemorySaver()), {"phase": "1"}, ctx)
    ).output
    assert out["status"] == "blocked"
    assert out["blocked"].message == "needs a human"
    assert model.calls == []


async def test_an_unavailable_gate_is_never_a_pass(make_ctx: Any, workspace: Any) -> None:
    async def unavailable(hook_input: Any, runtime: Any) -> GateVerdict:
        return GateVerdict("unavailable", "could not read the evidence")

    hooks = HookRegistry.empty().register("execute:post", Gate("g", unavailable))  # on_error defaults to halt
    out = (
        await run(make_ctx, workspace, {"gsd-verifier": verifier_script(report("passed"))}, hooks=hooks)
    ).output
    assert out["status"] == "blocked"


async def test_an_advisory_tdd_verdict_with_block_true_blocks_under_tdd_mode(
    make_ctx: Any, workspace: Any
) -> None:
    async def checkpoint(hook_input: Any, runtime: Any) -> GateVerdict:
        return GateVerdict("advisory", "plan 01 has no GREEN", {"block": True, "violations": 2})

    hooks = HookRegistry.empty().register(
        "execute:post", Gate("tdd.review-checkpoint", checkpoint, blocking=False, capability="tdd")
    )
    script = {"gsd-verifier": verifier_script(report("passed"))}
    config = GSDConfig.from_mapping({"workflow": {"tdd_mode": True}})
    off = GSDConfig.from_mapping({"workflow": {"tdd_mode": False}})
    advisory = (await run(make_ctx, workspace, script, hooks=hooks, config=off)).output
    assert advisory["status"] == "passed"
    blocked = (await run(make_ctx, workspace, dict(script), hooks=hooks, config=config)).output
    assert blocked["status"] == "blocked"
    assert blocked["blocked"].message.startswith("Phase blocked: 2 TDD plan(s) violate")


async def test_tdd_checkpoint_is_blocking_only_under_tdd_mode(make_ctx: Any, workspace: Any) -> None:
    async def red_green(hook_input: Any, runtime: Any) -> GateVerdict:
        return GateVerdict("block", "plan 01 has no RED commit", {"violations": ["01"]})

    hooks = HookRegistry.empty().register(
        "execute:post", Gate("tdd.gate.0", red_green, blocking=False, capability="tdd")
    )
    script = {"gsd-verifier": verifier_script(report("passed"))}
    advisory = (await run(make_ctx, workspace, script, hooks=hooks)).output
    assert advisory["status"] == "passed"

    config = GSDConfig.from_mapping({"workflow": {"tdd_mode": True}})
    blocked = (
        await run(
            make_ctx,
            workspace,
            {"gsd-verifier": verifier_script(report("passed"))},
            hooks=hooks,
            config=config,
        )
    ).output
    assert blocked["status"] == "blocked"
    assert blocked["blocked"].message.startswith(
        "Phase blocked: 1 TDD plan(s) violate the RED→GREEN gate sequence"
    )


async def test_verify_post_halting_step_blocks(make_ctx: Any, workspace: Any) -> None:
    hooks = HookRegistry.empty().register(
        "verify:post", Step("secure", recorder([], "secure", raises=True), on_error="halt")
    )
    out = (
        await run(make_ctx, workspace, {"gsd-verifier": verifier_script(report("passed"))}, hooks=hooks)
    ).output
    # a halt at verify:post stops the phase even after a passing report: it is not read as passed
    assert out["status"] == "blocked"
    assert out["blocked"].hook == "secure" and out["next_action"] == out["blocked"].message


async def test_verify_post_gate_blocks_before_anything_runs(make_ctx: Any, workspace: Any) -> None:
    order: list[str] = []

    async def block(hook_input: Any, runtime: Any) -> GateVerdict:
        return GateVerdict("block", "API coverage matrix missing")

    hooks = (
        HookRegistry.empty()
        .register("verify:post", Gate("api", block))
        .register("execute:post", Step("review", recorder(order, "code-review"), capability="code-review"))
    )
    out = (await run(make_ctx, workspace, {}, hooks=hooks)).output
    assert out["status"] == "blocked"
    assert order == []


# -- regression gate -----------------------------------------------------------------------------
PRIOR = {
    ".planning/phases/00-base/00-VERIFICATION.md": report("passed") + "\nTests: tests/test_base.py\n",
    ".planning/phases/00-base/00-01-PLAN.md": PLAN.replace("01-foo", "00-base"),
    "tests/test_base.py": "def test_x():\n    assert True\n",
}


async def _run_regression(
    make_ctx: Any, workspace: Any, command: str, answers: Any, verifier: list[Any]
) -> Any:
    seed_project(workspace, **PRIOR)
    config = GSDConfig.from_mapping({"workflow": {"test_command": command}})
    ctx = real(make_ctx, {"gsd-verifier": verifier}, config=config)
    return await run_until_interrupt(
        build_verify_graph(checkpointer=InMemorySaver()), {"phase": "1"}, ctx, answers
    )


async def test_regression_gate_passes_and_verification_goes_on(make_ctx: Any, workspace: Any) -> None:
    result = await _run_regression(make_ctx, workspace, "true", {}, verifier_script(report("passed")))
    assert result.output["status"] == "passed"
    assert "core.verify.regression" not in result.question_ids


async def test_regression_failure_asks_and_continue_runs_the_verifier(make_ctx: Any, workspace: Any) -> None:
    answers = {"core.verify.regression": {"choice": "Continue to verification anyway"}}
    result = await _run_regression(make_ctx, workspace, "false", answers, verifier_script(report("passed")))
    assert result.question_ids == ["core.verify.regression"]
    assert result.output["status"] == "passed"


@pytest.mark.parametrize("label", ["Fix regressions before verification", "Abort phase"])
async def test_regression_failure_stops_without_the_verifier(
    make_ctx: Any, workspace: Any, label: str
) -> None:
    answers = {"core.verify.regression": {"choice": label}}
    result = await _run_regression(make_ctx, workspace, "false", answers, [])
    assert result.output["status"] == "blocked"
    assert result.output["blocked"].hook == "regression_gate"


# -- gap-closure parent artifacts ------------------------------------------------------------------
async def test_a_decimal_phase_resolves_its_parents_uat_gaps_and_debug_sessions(
    make_ctx: Any, workspace: Any
) -> None:
    uat = (
        "---\nstatus: diagnosed\nphase: 01-foo\nsource: [01-01-SUMMARY.md]\nstarted: 2026-01-01T00:00:00Z\n"
        "updated: 2026-01-01T00:00:00Z\n---\n\n## Current Test\n\n[testing complete]\n\n## Tests\n\n"
        '### 1. Foo\nexpected: foo\nresult: issue\nreported: "no"\nseverity: major\n\n'
        "## Summary\n\ntotal: 1\npassed: 0\nissues: 1\npending: 0\nskipped: 0\n\n## Gaps\n\n"
        "- truth: foo\n  status: failed\n  reason: no\n  severity: major\n  test: 1\n"
        "  debug_session: .planning/debug/foo-broken.md\n"
    )
    debug = "---\nstatus: investigating\ntrigger: foo\ncreated: 2026-01-01T00:00:00Z\nupdated: 2026-01-01T00:00:00Z\n---\n\n## Current Focus\n"
    seed_project(
        workspace,
        **{
            f"{PHASE_DIR}/01-UAT.md": uat,
            ".planning/debug/foo-broken.md": debug,
            ".planning/phases/01.1-fix/01.1-01-PLAN.md": PLAN.replace("01-foo", "01.1-fix"),
            ".planning/phases/01.1-fix/01.1-01-SUMMARY.md": SUMMARY,
            ".planning/ROADMAP.md": ROADMAP + "\n### Phase 1.1: Fix (INSERTED)\n**Goal:** Fix foo\n",
        },
    )
    ctx = real(make_ctx, {"gsd-verifier": []})
    ctx = ctx.evolve(
        models=ctx.models.with_role(
            "gsd-verifier", ScriptedChatModel(script=[says("## Verification Complete")], role="v")
        )
    )
    await run_until_interrupt(build_verify_graph(checkpointer=InMemorySaver()), {"phase": "1.1"}, ctx)
    text = Path(workspace.resolve(f"{PHASE_DIR}/01-UAT.md")).read_text()
    assert "status: resolved" in text.split("## Gaps")[0]
    assert "status: failed" not in text
    assert Path(workspace.resolve(".planning/debug/resolved/foo-broken.md")).is_file()
    assert not Path(workspace.resolve(".planning/debug/foo-broken.md")).exists()


async def test_phase_not_found_is_reported(make_ctx: Any, workspace: Any) -> None:
    ctx = real(make_ctx, {})
    out = (
        await run_until_interrupt(build_verify_graph(checkpointer=InMemorySaver()), {"phase": "9"}, ctx)
    ).output
    assert out["status"] == "phase_dir_not_found"
    assert out["next_action"]


async def test_the_graph_mounts_as_a_subgraph(make_ctx: Any, workspace: Any) -> None:
    from typing import TypedDict

    from langgraph.graph import END, START, StateGraph

    class Parent(TypedDict, total=False):
        phase: str
        status: str

    parent: StateGraph[Any, Any, Any, Any] = StateGraph(Parent)
    parent.add_node("verify", build_verify_graph())
    parent.add_edge(START, "verify")
    parent.add_edge("verify", END)
    seed_project(workspace)
    ctx = real(make_ctx, {"gsd-verifier": verifier_script(report("passed"))})
    out = (
        await run_until_interrupt(parent.compile(checkpointer=InMemorySaver()), {"phase": "1"}, ctx)
    ).output
    assert out["status"] == "passed"


async def test_an_aborted_regression_run_halts_without_asking(make_ctx: Any, workspace: Any) -> None:
    seed_project(workspace, **PRIOR)
    config = GSDConfig.from_mapping({"workflow": {"test_command": "sleep 5", "test_gate_timeout": 1}})
    ctx = real(make_ctx, {"gsd-verifier": []}, config=config)
    result = await run_until_interrupt(build_verify_graph(checkpointer=InMemorySaver()), {"phase": "1"}, ctx)
    assert result.question_ids == []
    assert result.output["status"] == "blocked"
    assert "REGRESSION GATE ABORTED" in result.output["next_action"]


def test_the_factories_are_reachable_from_core() -> None:
    import gsd_langgraph.core as core
    from gsd_langgraph.core.debug import build_debug_graph, build_diagnose_graph
    from gsd_langgraph.core.uat import build_uat_graph

    assert core.build_verify_graph is build_verify_graph
    assert core.build_uat_graph is build_uat_graph
    assert core.build_diagnose_graph is build_diagnose_graph
    assert core.build_debug_graph is build_debug_graph


async def test_the_projects_instruction_file_reaches_the_agent_as_project_context(
    make_ctx: Any, workspace: Any
) -> None:
    seen: list[Any] = []
    model = ScriptedChatModel(script=[], role="gsd-verifier")

    def spy(messages: list[Any]) -> Any:
        seen.extend(messages)
        return says("## Verification Complete")

    model.script.append(spy)
    seed_project(workspace, **{"CLAUDE.md": "Always run the linter.\n"})
    ctx = real(make_ctx, {})
    ctx = ctx.evolve(models=ctx.models.with_role("gsd-verifier", model))
    await run_until_interrupt(build_verify_graph(checkpointer=InMemorySaver()), {"phase": "1"}, ctx)
    system = next(m.content for m in seen if m.type == "system")
    assert (
        "# Project Context\n\nProject-specific instructions and guidelines:\n\n## CLAUDE.md\n\nAlways run the linter."
        in system
    )


# -- verify:verdict -----------------------------------------------------------------------------------
def verdict_gate(seen: list[tuple[str, str]], verdict: GateVerdict, *, blocking: bool = True) -> HookRegistry:
    async def check(hook_input: Any, runtime: Any) -> GateVerdict:
        seen.append((hook_input.state["status"], hook_input.paths["verification"]))
        return verdict

    return HookRegistry.empty().register("verify:verdict", Gate("acceptance", check, blocking=blocking))


ACCEPTANCE_GAP = {
    "truth": "The login form rejects a wrong password",
    "reason": "tests/test_login.py::test_wrong_password fails",
    "artifacts": [{"path": "src/login.py", "issue": "no password check"}, "src/forms.py"],
    "missing": ["Compare the password hash"],
}


@pytest.mark.parametrize("status", ["passed", "human_needed"])
async def test_a_blocking_verdict_lowers_the_status_to_gaps_found_with_its_gaps(
    make_ctx: Any, workspace: Any, status: str
) -> None:
    seen: list[tuple[str, str]] = []
    hooks = verdict_gate(seen, GateVerdict("block", "acceptance failed", {"gaps": [ACCEPTANCE_GAP]}))
    extra = "human_verification:\n  - Open the page\n" if status == "human_needed" else ""
    out = (
        await run(make_ctx, workspace, {"gsd-verifier": verifier_script(report(status, extra))}, hooks=hooks)
    ).output
    assert seen == [(status, REPORT)]
    assert out["status"] == "gaps_found" and out.get("blocked") is None
    expected = {
        "truth": "The login form rejects a wrong password",
        "status": "failed",
        "reason": "tests/test_login.py::test_wrong_password fails",
        "artifacts": [{"path": "src/login.py", "issue": "no password check"}, {"path": "src/forms.py"}],
        "missing": ["Compare the password hash"],
    }
    assert out["gaps"] == [expected]
    meta = frontmatter_yaml(Path(workspace.resolve(REPORT)).read_text(encoding="utf-8"))
    assert meta["status"] == "gaps_found" and meta["gaps"] == [expected]
    if status == "human_needed":
        assert meta["human_verification"] == ["Open the page"]


async def test_a_verdict_on_gaps_found_appends_its_gaps_and_without_gaps_states_its_message(
    make_ctx: Any, workspace: Any
) -> None:
    prior = "gaps:\n  - truth: Foo works\n    status: partial\n    reason: half done\n"
    hooks = verdict_gate([], GateVerdict("block", "the suite fails"))
    out = (
        await run(
            make_ctx, workspace, {"gsd-verifier": verifier_script(report("gaps_found", prior))}, hooks=hooks
        )
    ).output
    assert out["status"] == "gaps_found"
    assert out["gaps"] == [
        {"truth": "Foo works", "status": "partial", "reason": "half done"},
        {"truth": "the suite fails", "status": "failed", "reason": "the suite fails"},
    ]


@pytest.mark.parametrize(
    ("verdict", "blocking"),
    [(GateVerdict("pass"), True), (GateVerdict("block", "advice only"), False), (GateVerdict("skip"), True)],
)
async def test_a_verdict_that_does_not_block_leaves_the_report(
    make_ctx: Any, workspace: Any, verdict: GateVerdict, blocking: bool
) -> None:
    seen: list[tuple[str, str]] = []
    hooks = verdict_gate(seen, verdict, blocking=blocking)
    out = (
        await run(make_ctx, workspace, {"gsd-verifier": verifier_script(report("passed"))}, hooks=hooks)
    ).output
    assert seen == [("passed", REPORT)]
    assert out["status"] == "passed" and out["gaps"] == []
    assert "status: passed" in Path(workspace.resolve(REPORT)).read_text(encoding="utf-8")


async def test_the_verdict_point_is_not_reached_without_a_status_of_the_closed_set(
    make_ctx: Any, workspace: Any
) -> None:
    seen: list[tuple[str, str]] = []
    hooks = verdict_gate(seen, GateVerdict("block", "no"))
    out = (
        await run(make_ctx, workspace, {"gsd-verifier": verifier_script(report("bogus"))}, hooks=hooks)
    ).output
    assert seen == [] and out["status"] == "invalid"
