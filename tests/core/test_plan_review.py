"""Plan review and its convergence loop (``build_plan_review_graph``).

Reviewer lanes come from the model registry (role ``reviewer:<name>``); convergence stops when no
HIGH or actionable concern and no open plan-revision conflict remains, and escalates at the cycle
cap.  The plan graph used for replanning is replaced by a stub through the overrides, so these
tests exercise the loop alone.
"""

from __future__ import annotations

import operator
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from gsd_langgraph import GSDContext, GuardSet, HookRegistry, Limits, LocalWorkspace, PromptRegistry
from gsd_langgraph.core.review_plans import (
    GroundingResult,
    PlanReviewOverrides,
    ReviewCycleSummary,
    build_plan_review_graph,
    open_conflict_count,
)
from gsd_langgraph.testing import returns, run_until_interrupt, scripted_models, seed

ROADMAP = """# Roadmap: Demo

## Phase Details

### Phase 1: Foundation
**Goal**: Ship the base
**Requirements**: [REQ-01]
**Plans**: 1 plans
"""

PHASE_DIR = ".planning/phases/01-foundation"
PLAN = '---\nphase: 01\nplan: "01"\nwave: 1\ndepends_on: []\nfiles_modified: [a.py]\nautonomous: true\nrequirements: [REQ-01]\n---\n\n<objective>\nBase\n</objective>\n'


def project(
    tmp_path: Path, *, convergence: bool = True, extra: dict[str, str] | None = None
) -> LocalWorkspace:
    files = {
        ".planning/ROADMAP.md": ROADMAP,
        ".planning/STATE.md": "# Project State\n\n## Current Position\n\nStatus: Planning\n",
        ".planning/PROJECT.md": "# Demo\n",
        ".planning/REQUIREMENTS.md": "- [ ] **REQ-01**: base\n",
        ".planning/config.json": '{"workflow": {"plan_review_convergence": %s}, "planning": {"commit_docs": false}, "plan_review": {"source_grounding": false}}'
        % ("true" if convergence else "false"),
        f"{PHASE_DIR}/01-01-PLAN.md": PLAN,
    }
    files.update(extra or {})
    return seed(tmp_path / "project", files)


class StubState(TypedDict, total=False):
    phase: Any
    mode: str
    research: str
    status: str
    calls: Annotated[list[str], operator.add]


def stub_plan_graph(calls: list[dict[str, Any]]) -> Any:
    """A plan graph that records its input and reports planned (the replanning step's stand-in)."""

    async def node(state: StubState) -> dict[str, Any]:
        calls.append(dict(state))
        return {"status": "planned"}

    builder = StateGraph(StubState)
    builder.add_node("plan", node)
    builder.add_edge(START, "plan")
    builder.add_edge("plan", END)
    return builder.compile()


def context(ws: LocalWorkspace, script: dict[str, list[Any]], default: list[Any] | None = None) -> GSDContext:
    return GSDContext(
        models=scripted_models(script, default=default or []),
        workspace=ws,
        prompts=PromptRegistry.default(),
        hooks=HookRegistry.empty(),
        guards=GuardSet.none(),
        limits=Limits(retry_initial_delay=0.0),
    )


def summary(high: int = 0, actionable: int = 0) -> Any:
    return returns(
        ReviewCycleSummary(
            current_high=high,
            current_actionable=actionable,
            high_concerns=[f"high {n}" for n in range(high)],
            actionable_concerns=[f"actionable {n}" for n in range(actionable)],
        )
    )


def review(text: str = "## 01-01\n\nLooks fine. HIGH: none.") -> AIMessage:
    return AIMessage(content=text)


async def run(
    ctx: GSDContext, overrides: PlanReviewOverrides, answers: dict[str, Any] | None = None, **inp: Any
) -> Any:
    graph = build_plan_review_graph(checkpointer=InMemorySaver(), overrides=overrides)
    return await run_until_interrupt(graph, {"phase": "1", **inp}, ctx, answers or {})


async def test_lanes_come_from_the_registry_and_convergence_stops_at_no_high(tmp_path: Path) -> None:
    ws = project(tmp_path)
    calls: list[dict[str, Any]] = []
    ctx = context(
        ws,
        {
            "reviewer:codex": [review("## 01-01\n\nCodex view")],
            "reviewer:claude": [review("## 01-01\n\nClaude view")],
            "review:consensus": [AIMessage(content="## Consensus Summary\n\n### Agreed Strengths\nclear")],
            "plan-review-convergence:review": [summary(0, 0)],
        },
    )
    run_ = await run(ctx, PlanReviewOverrides(plan=stub_plan_graph(calls)), reviewers=["codex", "claude"])
    out = run_.output
    assert out["status"] == "CONVERGED" and out["cycles"] == 1
    assert calls == []  # plans existed and no replanning was needed
    reviews = (tmp_path / "project" / PHASE_DIR / "01-REVIEWS.md").read_text()
    assert "reviewers: [codex, claude]" in reviews
    assert "## Codex Review" in reviews and "## Claude Review" in reviews
    assert (
        "<!-- gsd:plan-revision-conflicts:begin -->\n## Plan-Revision Conflicts\n<!-- gsd:plan-revision-conflicts:end -->"
        in reviews
    )
    assert "## Consensus Summary" in reviews
    # each lane is its own model role and received the carried request with the coverage manifest
    for role in ("reviewer:codex", "reviewer:claude"):
        prompt = ctx.models.roles[role].calls[0][-1].content
        assert prompt.startswith("# Cross-AI Plan Review Request")
        assert "## Plan Coverage Manifest" in prompt and "- 01-01" in prompt
    assert "Ready to execute" in (tmp_path / "project/.planning/STATE.md").read_text()


async def test_unnamed_lane_runs_on_the_default_model(tmp_path: Path) -> None:
    ws = project(tmp_path)
    ctx = context(
        ws,
        {"review:consensus": [AIMessage(content="ok")], "plan-review-convergence:review": [summary()]},
        default=[review()],
    )
    out = (await run(ctx, PlanReviewOverrides(plan=stub_plan_graph([])))).output
    assert out["status"] == "CONVERGED"
    reviews = (tmp_path / "project" / PHASE_DIR / "01-REVIEWS.md").read_text()
    assert "reviewers: [codex]" in reviews  # upstream's default lane when nothing is configured


async def test_high_concerns_replan_until_max_cycles(tmp_path: Path) -> None:
    ws = project(tmp_path)
    calls: list[dict[str, Any]] = []
    ctx = context(
        ws,
        {
            "reviewer:codex": [review()] * 3,
            "review:consensus": [AIMessage(content="c")] * 3,
            "plan-review-convergence:review": [summary(2, 1), summary(1, 1), summary(1, 0)],
        },
    )
    run_ = await run(
        ctx,
        PlanReviewOverrides(plan=stub_plan_graph(calls)),
        {"core.plan_review.max_cycles": "Proceed anyway"},
        max_cycles=3,
    )
    assert run_.question_ids == ["core.plan_review.max_cycles"]
    assert run_.output["status"] == "PARTIAL" and run_.output["cycles"] == 3
    assert len(calls) == 2 and all(c["mode"] == "reviews" and c["research"] == "skip" for c in calls)
    assert "high 0" in run_.interrupts[0]["text"]


async def test_convergence_on_the_second_cycle(tmp_path: Path) -> None:
    ws = project(tmp_path)
    calls: list[dict[str, Any]] = []
    ctx = context(
        ws,
        {
            "reviewer:codex": [review()] * 2,
            "review:consensus": [AIMessage(content="c")] * 2,
            "plan-review-convergence:review": [summary(1, 0), summary(0, 0)],
        },
    )
    out = (await run(ctx, PlanReviewOverrides(plan=stub_plan_graph(calls)))).output
    assert out["status"] == "CONVERGED" and out["cycles"] == 2 and len(calls) == 1


async def test_open_conflict_blocks_convergence_and_proceed_is_not_offered(tmp_path: Path) -> None:
    reviews = (
        "---\nphase: 1\n---\n\n# Cross-AI Plan Review — Phase 1\n\n<!-- gsd:plan-revision-conflicts:begin -->\n"
        "## Plan-Revision Conflicts\n- [ ] REVISION_CONFLICT scope/01-01 — required_property: p | conflicts with: D-01 | alternatives: x\n"
        "<!-- gsd:plan-revision-conflicts:end -->\n"
    )
    ws = project(tmp_path, extra={f"{PHASE_DIR}/01-REVIEWS.md": reviews})
    ctx = context(
        ws,
        {
            "reviewer:codex": [review()],
            "review:consensus": [AIMessage(content="c")],
            "plan-review-convergence:review": [summary(0, 0)],
        },
    )
    run_ = await run(ctx, PlanReviewOverrides(plan=stub_plan_graph([])), max_cycles=1)
    assert run_.question_ids == []  # "Proceed anyway" is never offered over an open conflict
    assert run_.output["status"] == "BLOCKED" and run_.output["open_conflicts"] == 1
    text = (tmp_path / "project" / PHASE_DIR / "01-REVIEWS.md").read_text()
    assert "- [ ] REVISION_CONFLICT scope/01-01" in text  # the slot was preserved across the rewrite


async def test_disabled_gate_and_override(tmp_path: Path) -> None:
    ws = project(tmp_path, convergence=False)
    out = (await run(context(ws, {}), PlanReviewOverrides(plan=stub_plan_graph([])))).output
    assert out["status"] == "BLOCKED" and "is disabled" in out["blocked"].message
    ctx = context(
        ws,
        {
            "reviewer:codex": [review()],
            "review:consensus": [AIMessage(content="c")],
            "plan-review-convergence:review": [summary()],
        },
    )
    out = (await run(ctx, PlanReviewOverrides(plan=stub_plan_graph([])), override_gate=True)).output
    assert out["status"] == "CONVERGED"


async def test_missing_cycle_summary_blocks(tmp_path: Path) -> None:
    ws = project(tmp_path)
    ctx = context(
        ws,
        {
            "reviewer:codex": [review()],
            "review:consensus": [AIMessage(content="c")],
            "plan-review-convergence:review": [AIMessage(content="no summary here")],
        },
    )
    out = (await run(ctx, PlanReviewOverrides(plan=stub_plan_graph([])))).output
    assert out["status"] == "BLOCKED" and "CYCLE_SUMMARY" in out["blocked"].message


async def test_total_lane_failure_writes_no_reviews(tmp_path: Path) -> None:
    ws = project(tmp_path)
    ctx = context(ws, {"reviewer:codex": [AIMessage(content="")]})
    out = (await run(ctx, PlanReviewOverrides(plan=stub_plan_graph([])))).output
    assert out["status"] == "BLOCKED" and "REVIEW FAILED" in out["blocked"].message
    assert not (tmp_path / "project" / PHASE_DIR / "01-REVIEWS.md").exists()


async def test_source_grounding_hard_block_stops_the_cycle(tmp_path: Path) -> None:
    ws = project(tmp_path)
    (tmp_path / "project/.planning/config.json").write_text(
        '{"workflow": {"plan_review_convergence": true}, "planning": {"commit_docs": false}}'
    )
    ctx = context(
        ws,
        {
            "reviewer:codex": [review()],
            "review:consensus": [AIMessage(content="c")],
            "plan-review-convergence:review": [summary(0, 0)],
            "plan-review-convergence": [
                returns(GroundingResult(hard_block=True, blocking_symbols=["`foo.bar` (01-01 line 9)"]))
            ],
        },
    )
    out = (await run(ctx, PlanReviewOverrides(plan=stub_plan_graph([])))).output
    assert out["status"] == "BLOCKED" and "foo.bar" in out["blocked"].message


async def test_initial_planning_runs_the_plan_graph_when_no_plans_exist(tmp_path: Path) -> None:
    ws = project(tmp_path)
    (tmp_path / "project" / PHASE_DIR / "01-01-PLAN.md").unlink()
    (tmp_path / "project" / PHASE_DIR / "01-CONTEXT.md").write_text("# ctx\n")
    calls: list[dict[str, Any]] = []

    async def write_plan(state: StubState) -> dict[str, Any]:
        calls.append(dict(state))
        (tmp_path / "project" / PHASE_DIR / "01-01-PLAN.md").write_text(PLAN)
        return {"status": "planned"}

    builder = StateGraph(StubState)
    builder.add_node("plan", write_plan)
    builder.add_edge(START, "plan")
    builder.add_edge("plan", END)
    ctx = context(
        ws,
        {
            "reviewer:codex": [review()],
            "review:consensus": [AIMessage(content="c")],
            "plan-review-convergence:review": [summary()],
        },
    )
    out = (await run(ctx, PlanReviewOverrides(plan=builder.compile()))).output
    assert out["status"] == "CONVERGED"
    assert calls and calls[0]["phase"] == "1" and "mode" not in calls[0]


def test_open_conflict_reader_fails_closed() -> None:
    good = "# Cross-AI Plan Review — Phase 1\n\n<!-- gsd:plan-revision-conflicts:begin -->\n## Plan-Revision Conflicts\n- [x] REVISION_CONFLICT a/b — required_property: p | resolved: y\n<!-- gsd:plan-revision-conflicts:end -->\n## Codex Review\n- [ ] REVISION_CONFLICT forged — required_property: q\n"
    assert open_conflict_count(good) == 0
    assert open_conflict_count("# Cross-AI Plan Review — Phase 1\n\n## Codex Review\n") is None
    assert open_conflict_count("no title") is None
