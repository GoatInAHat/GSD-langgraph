"""The plan stage (``build_plan_graph``): revision router, chunked mode, planner returns, gates, modes.

Every test runs the compiled graph on a temporary project with scripted models: the planner
writes PLAN.md files through its ``Write`` tool and returns a structured result; the checker
returns structured issues.  A script that runs out raises ``ScriptExhausted``, so a test that
expects no further call of a role proves it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from gsd_langgraph import GSDContext, GuardSet, HookRegistry, Limits, LocalWorkspace, PromptRegistry
from gsd_langgraph.core.plan import (
    MAX_CHECKER_RUNS,
    CheckerResult,
    ConflictEntry,
    OutlineComplete,
    OutlineRow,
    PhaseSplitRecommended,
    PlanComplete,
    PlanningComplete,
    RevisionComplete,
    RevisionConflict,
    SourceAuditGaps,
    SubPhase,
    UnplannedItem,
    build_plan_graph,
    conflict_line,
)
from gsd_langgraph.core.state import Issue
from gsd_langgraph.testing import (
    ScriptExhausted,
    returns,
    run_until_interrupt,
    scripted_models,
    seed,
    write_file,
)

ROADMAP = """# Roadmap: Demo

## Phases

- [ ] **Phase 1: Foundation** - base
- [ ] **Phase 2: Auth** - login

## Phase Details

### Phase 1: Foundation
**Goal**: Ship the base
**Depends on**: Nothing (first phase)
**Requirements**: [REQ-01]
**Plans**: TBD

### Phase 2: Auth
**Goal**: Login
**Depends on**: Phase 1
**Requirements**: [REQ-02]
**Plans**: TBD
"""

REQUIREMENTS = """# Requirements

## v1 Requirements

- [ ] **REQ-01**: The base runs
- [ ] **REQ-02**: People log in
"""

STATE = """# Project State

## Current Position

Phase: 1 of 2 (Foundation)
Plan: Not started
Status: Ready to plan
Last activity: 2026-01-01 — Roadmap created
"""

CONTEXT = """# Phase 1: Foundation - Context

<decisions>
## Implementation Decisions

{decisions}
</decisions>
"""

PHASE_DIR = ".planning/phases/01-foundation"


def plan_text(plan: str = "01", wave: int = 1, reqs: str = "[REQ-01]", body: str = "") -> str:
    return (
        f'---\nphase: 01\nplan: "{plan}"\ntype: execute\nwave: {wave}\ndepends_on: []\nfiles_modified: [src/{plan}.py]\n'
        f"autonomous: true\nrequirements: {reqs}\n---\n\n<objective>\nBuild part {plan}. {body}\n</objective>\n\n"
        '<tasks>\n<task type="auto">\n  <name>Task one</name>\n  <files>src/a.py</files>\n  <action>x</action>\n'
        "  <verify>\n    <automated>pytest tests/test_a.py</automated>\n    <fails_when>non-zero exit</fails_when>\n"
        "  </verify>\n  <done>done</done>\n</task>\n</tasks>\n"
    )


def project(
    tmp_path: Path, *, config: str | None = None, extra: dict[str, str] | None = None, decisions: str = ""
) -> LocalWorkspace:
    files = {
        ".planning/ROADMAP.md": ROADMAP,
        ".planning/REQUIREMENTS.md": REQUIREMENTS,
        ".planning/STATE.md": STATE,
        ".planning/PROJECT.md": "# Demo\n\nA demo project.\n",
        ".planning/config.json": config
        or '{"workflow": {"nyquist_validation": false, "research": true, "plan_check": true}, "planning": {"commit_docs": false}}',
        f"{PHASE_DIR}/01-CONTEXT.md": CONTEXT.format(decisions=decisions),
    }
    files.update(extra or {})
    return seed(tmp_path / "project", files)


def context(ws: LocalWorkspace, script: dict[str, list[Any]], **kw: Any) -> GSDContext:
    fields: dict[str, Any] = {
        "models": scripted_models(script),
        "workspace": ws,
        "prompts": PromptRegistry.default(),
        "hooks": HookRegistry.empty(),
        "guards": GuardSet.none(),
        "limits": Limits(retry_initial_delay=0.0),
    }
    fields.update(kw)
    return GSDContext(**fields)


def passed() -> CheckerResult:
    return CheckerResult(marker="## VERIFICATION PASSED")


def issues(*severities: str, prop: str = "Every task has a verify") -> CheckerResult:
    return CheckerResult(
        marker="## ISSUES FOUND",
        issues=[
            Issue(
                plan="01-01",
                dimension="task_completeness",
                severity=s,
                required_property=f"{prop} {n}",
                description="missing",
            )  # type: ignore[arg-type]
            for n, s in enumerate(severities)
        ],
    )


def plans_written(*ids: str) -> list[Any]:
    return [write_file(f"{PHASE_DIR}/01-{i}-PLAN.md", plan_text(i)) for i in ids]


async def run(ws: LocalWorkspace, ctx: GSDContext, answers: dict[str, Any] | None = None, **inp: Any) -> Any:
    graph = build_plan_graph(checkpointer=InMemorySaver())
    return await run_until_interrupt(graph, {"phase": "1", "research": "skip", **inp}, ctx, answers or {})


def models(ctx: GSDContext, role: str) -> Any:
    return ctx.models.roles[role]


# =============================================================================================
# The checker result: the sentinel never decides alone
# =============================================================================================
def test_passed_with_a_blocker_is_issues_found() -> None:
    result = CheckerResult(
        marker="## VERIFICATION PASSED",
        issues=[Issue(dimension="scope", severity="blocker", description="too big")],
    )
    assert result.marker == "## ISSUES FOUND"
    assert result.issue_count == 1 and not result.passed


def test_passed_with_only_info_stays_passed() -> None:
    result = CheckerResult(
        marker="## VERIFICATION PASSED", issues=[Issue(severity="info", description="could split")]
    )
    assert result.marker == "## VERIFICATION PASSED"
    assert result.passed and result.issue_count == 0


def test_missing_or_unknown_severity_is_a_blocker() -> None:
    result = CheckerResult.model_validate(
        {
            "marker": "## VERIFICATION PASSED",
            "issues": [{"description": "no severity"}, {"description": "odd", "severity": "critical"}],
        }
    )
    assert [i.severity for i in result.issues] == ["blocker", "blocker"]
    assert result.marker == "## ISSUES FOUND"


def test_conflict_line_is_sanitized() -> None:
    line = conflict_line(
        ConflictEntry(
            dimension="## scope",
            plan="01-01",
            required_property="a\nb",
            conflicts_with="| D-01",
            alternatives="`x`",
        )
    )
    assert line.startswith(
        "- [ ] REVISION_CONFLICT scope/01-01 — required_property: a b | conflicts with: D-01"
    )
    assert "\n" not in line


# =============================================================================================
# The revision router
# =============================================================================================
async def test_pass_plans_without_revision(tmp_path: Path) -> None:
    ws = project(tmp_path)
    ctx = context(
        ws,
        {
            "gsd-planner": [*plans_written("01"), returns(PlanningComplete())],
            "gsd-plan-checker": [returns(passed())],
        },
    )
    out = (await run(ws, ctx)).output
    assert out["status"] == "planned"
    assert [p.id for p in out["plans"]] == ["01-01"]
    assert out["waves"] == [["01-01"]]
    assert "Ready to execute" in (tmp_path / "project/.planning/STATE.md").read_text()
    assert models(ctx, "gsd-planner").remaining == 0 and models(ctx, "gsd-plan-checker").remaining == 0


async def test_bookkeeping_annotates_the_roadmap_with_waves(tmp_path: Path) -> None:
    roadmap = ROADMAP.replace(
        "**Plans**: TBD\n\n### Phase 2",
        "**Plans**: 2 plans\n\nPlans:\n- [ ] 01-01-PLAN.md — First\n- [ ] 01-02-PLAN.md — Second\n\n### Phase 2",
    )
    ws = project(tmp_path, extra={".planning/ROADMAP.md": roadmap})
    ctx = context(
        ws,
        {
            "gsd-planner": [
                write_file(f"{PHASE_DIR}/01-01-PLAN.md", plan_text("01", wave=1)),
                write_file(f"{PHASE_DIR}/01-02-PLAN.md", plan_text("02", wave=2)),
                returns(PlanningComplete()),
            ],
            "gsd-plan-checker": [returns(passed())],
        },
    )
    out = (await run(ws, ctx)).output
    assert out["status"] == "planned"
    text = (tmp_path / "project/.planning/ROADMAP.md").read_text()
    assert (
        "**Wave 1**\n- [ ] 01-01-PLAN.md — First\n\n**Wave 2** *(blocked on Wave 1 completion)*\n- [ ] 01-02-PLAN.md"
        in text
    )
    assert "### Phase 2: Auth" in text


async def test_passed_with_blocker_triggers_a_revision(tmp_path: Path) -> None:
    ws = project(tmp_path)
    blocker_in_passed = CheckerResult(
        marker="## VERIFICATION PASSED",
        issues=[Issue(plan="01-01", dimension="scope", severity="warning", description="w")],
    )
    ctx = context(
        ws,
        {
            "gsd-planner": [*plans_written("01"), returns(PlanningComplete()), returns(RevisionComplete())],
            "gsd-plan-checker": [returns(blocker_in_passed), returns(passed())],
        },
    )
    out = (await run(ws, ctx)).output
    assert out["status"] == "planned"
    revision_request = models(ctx, "gsd-planner").calls[-1][1].content
    assert "<revision_context>" in revision_request and "severity: warning" in revision_request


async def test_info_only_never_revises(tmp_path: Path) -> None:
    ws = project(tmp_path)
    ctx = context(
        ws,
        {
            "gsd-planner": [*plans_written("01"), returns(PlanningComplete())],
            "gsd-plan-checker": [returns(issues("info"))],
        },
    )
    out = (await run(ws, ctx)).output
    assert out["status"] == "planned"


async def test_stall_asks_proceed_or_adjust(tmp_path: Path) -> None:
    ws = project(tmp_path)
    ctx = context(
        ws,
        {
            "gsd-planner": [*plans_written("01"), returns(PlanningComplete()), returns(RevisionComplete())],
            "gsd-plan-checker": [
                returns(issues("blocker", "warning")),
                returns(issues("blocker", "warning")),
            ],
        },
    )
    run_ = await run(ws, ctx, {"core.plan.stall": "Proceed anyway"})
    assert "core.plan.stall" in run_.question_ids
    assert run_.output["status"] == "planned"


async def test_adjust_approach_replans_and_is_bounded_at_two(tmp_path: Path) -> None:
    ws = project(tmp_path)
    same = issues("blocker")
    planner = [*plans_written("01"), returns(PlanningComplete()), returns(RevisionComplete())]
    ctx = context(
        ws,
        {
            # plan, revise (stall) -> adjust; replan, revise (stall) -> adjust; replan, revise (stall) -> persists
            "gsd-planner": planner * 3,
            "gsd-plan-checker": [returns(same)] * 6,
        },
    )
    run_ = await run(
        ws,
        ctx,
        {
            "core.plan.stall": {"choice": "Adjust approach", "text": "use a queue"},
            "core.plan.stall_persists": "Abandon",
        },
    )
    assert run_.question_ids.count("core.plan.stall") == 2
    assert run_.question_ids[-1] == "core.plan.stall_persists"
    assert run_.output["status"] == "abandoned"
    assert "use a queue" in models(ctx, "gsd-planner").calls[-2][1].content


async def test_cap_at_three_checker_runs(tmp_path: Path) -> None:
    ws = project(tmp_path)
    ctx = context(
        ws,
        {
            "gsd-planner": [
                *plans_written("01"),
                returns(PlanningComplete()),
                returns(RevisionComplete()),
                returns(RevisionComplete()),
            ],
            "gsd-plan-checker": [
                returns(issues("blocker", "blocker", "warning")),
                returns(issues("blocker", "warning")),
                returns(issues("blocker")),
            ],
        },
    )
    run_ = await run(ws, ctx, {"core.plan.max_iterations": "Force proceed"})
    assert run_.question_ids == ["core.plan.max_iterations"]
    assert len(models(ctx, "gsd-plan-checker").calls) == MAX_CHECKER_RUNS
    assert run_.output["status"] == "planned" and run_.output["override"] is True


async def test_conflict_spends_no_iteration_and_escalates_on_the_third(tmp_path: Path) -> None:
    ws = project(tmp_path)

    def conflict(prop: str) -> Any:
        return returns(
            RevisionConflict(
                conflicts=[
                    ConflictEntry(
                        dimension="scope",
                        plan="01-01",
                        required_property=prop,
                        conflicts_with="D-01",
                        alternatives="split",
                    )
                ]
            )
        )

    ctx = context(
        ws,
        {
            "gsd-planner": [
                *plans_written("01"),
                returns(PlanningComplete()),
                conflict("p1"),
                conflict("p2"),
                conflict("p3"),
            ],
            "gsd-plan-checker": [returns(issues("blocker"))],
        },
    )
    run_ = await run(
        ws,
        ctx,
        {"core.plan.revision_conflict": "Adopt a named alternative", "core.plan.max_iterations": "Abandon"},
    )
    # two conflicts resolved by the person, the third escalates through the iteration-cap gate
    assert run_.question_ids == [
        "core.plan.revision_conflict",
        "core.plan.revision_conflict",
        "core.plan.max_iterations",
    ]
    assert len(models(ctx, "gsd-plan-checker").calls) == 1  # no checker re-run: no iteration was spent
    assert run_.output["status"] == "abandoned"


async def test_same_conflict_property_twice_escalates_as_a_stall(tmp_path: Path) -> None:
    ws = project(tmp_path)
    same = returns(
        RevisionConflict(
            conflicts=[
                ConflictEntry(dimension="scope", plan="01-01", required_property="p", conflicts_with="D-01")
            ]
        )
    )
    ctx = context(
        ws,
        {
            "gsd-planner": [*plans_written("01"), returns(PlanningComplete()), same, same],
            "gsd-plan-checker": [returns(issues("blocker"))],
        },
    )
    run_ = await run(
        ws,
        ctx,
        {"core.plan.revision_conflict": "Amend the constraint itself", "core.plan.stall": "Proceed anyway"},
    )
    assert run_.question_ids == ["core.plan.revision_conflict", "core.plan.stall"]
    assert run_.output["status"] == "planned"


async def test_conflict_is_recorded_in_reviews_and_closed_when_resolved(tmp_path: Path) -> None:
    reviews = (
        "---\nphase: 1\n---\n\n# Cross-AI Plan Review — Phase 1\n\n<!-- gsd:plan-revision-conflicts:begin -->\n"
        "## Plan-Revision Conflicts\n<!-- gsd:plan-revision-conflicts:end -->\n"
    )
    ws = project(
        tmp_path,
        config='{"workflow": {"nyquist_validation": false, "plan_review_convergence": true}, "planning": {"commit_docs": false}}',
        extra={f"{PHASE_DIR}/01-REVIEWS.md": reviews, f"{PHASE_DIR}/01-01-PLAN.md": plan_text("01")},
    )
    conflict = returns(
        RevisionConflict(
            conflicts=[
                ConflictEntry(
                    dimension="scope",
                    plan="01-01",
                    required_property="p",
                    conflicts_with="D-01",
                    alternatives="x",
                )
            ]
        )
    )
    ctx = context(
        ws,
        {
            "gsd-planner": [returns(PlanningComplete()), conflict, returns(RevisionComplete())],
            "gsd-plan-checker": [returns(issues("blocker")), returns(passed())],
        },
    )
    run_ = await run(
        ws,
        ctx,
        {"core.plan.revision_conflict": {"choice": "Adopt a named alternative", "text": "x"}},
        mode="reviews",
    )
    text = (tmp_path / "project" / PHASE_DIR / "01-REVIEWS.md").read_text()
    assert "- [x] REVISION_CONFLICT scope/01-01 — required_property: p" in text
    assert "| resolved: Adopt a named alternative: x" in text
    assert run_.output["status"] == "planned"


# =============================================================================================
# Chunked mode
# =============================================================================================
async def test_chunked_fans_out_per_row_by_wave_and_skips_existing_plans(tmp_path: Path) -> None:
    ws = project(
        tmp_path,
        config='{"workflow": {"nyquist_validation": false, "plan_check": false}, "planning": {"commit_docs": false, "chunked_parallel": true}}',
        extra={f"{PHASE_DIR}/01-01-PLAN.md": plan_text("01")},
    )
    rows = [
        OutlineRow(plan_id="01-01", objective="a", wave=1, requirements=["REQ-01"]),
        OutlineRow(plan_id="01-02", objective="b", wave=1),
        OutlineRow(plan_id="01-03", objective="c", wave=1),
        OutlineRow(plan_id="01-04", objective="d", wave=2, depends_on=["01-02"]),
    ]
    outline_text = (
        "| Plan ID | Objective | Wave | Depends On | Requirements |\n|---|---|---|---|---|\n"
        + "".join(f"| {r.plan_id} | {r.objective} | {r.wave} | none | |\n" for r in rows)
        + "\n## OUTLINE COMPLETE\n"
    )

    def chunk_turn(messages: list[Any]) -> Any:
        # parallel tasks share one scripted model: each turn decides from its own history
        from langchain_core.messages import ToolMessage

        prompt = messages[1].content
        pid = next(p for p in ("01-02", "01-03", "01-04") if f"Plan to write: {p}" in prompt)
        if any(isinstance(m, ToolMessage) for m in messages):
            return returns(PlanComplete(plan_id=pid))
        return write_file(f"{PHASE_DIR}/{pid}-PLAN.md", plan_text(pid[3:]))

    ctx = context(
        ws,
        {
            "gsd-planner": [
                write_file(f"{PHASE_DIR}/01-PLAN-OUTLINE.md", outline_text),
                returns(OutlineComplete(rows=rows)),
                *[chunk_turn] * 4,  # wave 1: 01-02 and 01-03 (01-01 exists)
                *[chunk_turn] * 2,  # wave 2: 01-04
            ]
        },
    )
    out = (await run(ws, ctx, {"core.plan.existing_plans": "Add more plans"}, chunked=True)).output
    assert out["status"] == "planned"
    planner = models(ctx, "gsd-planner")
    asked = [c[1].content for c in planner.calls if "Chunked mode: single-plan" in c[1].content]
    written = [next(p for p in ("01-02", "01-03", "01-04") if f"Plan to write: {p}" in a) for a in asked]
    written = list(dict.fromkeys(written))
    assert sorted(written[:2]) == ["01-02", "01-03"] and written[2] == "01-04"
    assert "Plan to write: 01-01" not in " ".join(asked)
    assert sorted(p.id for p in out["plans"]) == ["01-01", "01-02", "01-03", "01-04"]


async def test_chunked_resumes_from_an_existing_outline(tmp_path: Path) -> None:
    outline = "| Plan ID | Objective | Wave | Depends On | Requirements |\n|---|---|---|---|---|\n| 01-01 | a | 1 | none | REQ-01 |\n\n## OUTLINE COMPLETE\n"
    ws = project(
        tmp_path,
        config='{"workflow": {"nyquist_validation": false, "plan_check": false, "plan_chunked": true}, "planning": {"commit_docs": false}}',
        extra={f"{PHASE_DIR}/01-PLAN-OUTLINE.md": outline},
    )
    ctx = context(
        ws,
        {
            "gsd-planner": [
                write_file(f"{PHASE_DIR}/01-01-PLAN.md", plan_text("01")),
                returns(PlanComplete(plan_id="01-01")),
            ]
        },
    )
    out = (await run(ws, ctx)).output
    assert out["status"] == "planned"
    assert all("outline-only" not in c[1].content for c in models(ctx, "gsd-planner").calls)


# =============================================================================================
# Planner returns: split, source audit, checkpoint, filesystem fallback
# =============================================================================================
async def test_phase_split_question_inserts_sub_phases(tmp_path: Path) -> None:
    ws = project(tmp_path)
    split = PhaseSplitRecommended(
        sub_phases=[SubPhase(name="Core engine", items=["REQ-01"]), SubPhase(name="Billing", items=["D-02"])],
        body="Split proposed",
    )
    ctx = context(ws, {"gsd-planner": [returns(split)]})
    run_ = await run(ws, ctx, {"core.plan.phase_split": "Split into sub-phases"})
    assert run_.question_ids == ["core.plan.phase_split"]
    assert run_.output["status"] == "split"
    roadmap = (tmp_path / "project/.planning/ROADMAP.md").read_text()
    assert "Core engine" in roadmap and "Billing" in roadmap


async def test_phase_split_proceed_returns_to_the_planner(tmp_path: Path) -> None:
    ws = project(tmp_path)
    ctx = context(
        ws,
        {
            "gsd-planner": [
                returns(PhaseSplitRecommended(body="too big")),
                *plans_written("01"),
                returns(PlanningComplete()),
            ],
            "gsd-plan-checker": [returns(passed())],
        },
    )
    run_ = await run(ws, ctx, {"core.plan.phase_split": "Proceed anyway"})
    assert run_.output["status"] == "planned"
    # the second planner spawn carries the person's answer in its assembled inputs
    assert "Proceed anyway" in models(ctx, "gsd-planner").calls[1][1].content


async def test_source_audit_asks_per_item(tmp_path: Path) -> None:
    ws = project(tmp_path)
    audit = SourceAuditGaps(
        items=[
            UnplannedItem(item="Export CSV", source="REQUIREMENTS.md"),
            UnplannedItem(item="Dark mode", source="CONTEXT.md"),
        ]
    )
    ctx = context(
        ws,
        {
            "gsd-planner": [*plans_written("01"), returns(audit), returns(PlanningComplete())],
            "gsd-plan-checker": [returns(passed())],
        },
    )
    run_ = await run(ws, ctx, {"core.plan.source_audit.1": "Add plan", "core.plan.source_audit.2": "Defer"})
    assert run_.question_ids == ["core.plan.source_audit.1", "core.plan.source_audit.2"]
    assert run_.output["status"] == "planned"
    assert "Dark mode" in (tmp_path / "project" / PHASE_DIR / "01-CONTEXT.md").read_text()
    assert "Export CSV" in models(ctx, "gsd-planner").calls[-1][1].content


async def test_empty_planner_return_with_plans_on_disk_asks_accept(tmp_path: Path) -> None:
    from langchain_core.messages import AIMessage

    ws = project(tmp_path)
    ctx = context(
        ws,
        {
            "gsd-planner": [*plans_written("01"), AIMessage(content="done")],
            "gsd-plan-checker": [returns(passed())],
        },
    )
    run_ = await run(ws, ctx, {"core.plan.planner_fallback": "Accept plans"})
    assert run_.question_ids == ["core.plan.planner_fallback"]
    assert run_.output["status"] == "planned"


# =============================================================================================
# Coverage gates
# =============================================================================================
async def test_requirements_coverage_gap_asks_and_replans(tmp_path: Path) -> None:
    ws = project(tmp_path)
    uncovered = write_file(f"{PHASE_DIR}/01-01-PLAN.md", plan_text("01", reqs="[]"))
    ctx = context(
        ws,
        {
            "gsd-planner": [
                uncovered,
                returns(PlanningComplete()),
                *plans_written("01"),
                returns(PlanningComplete()),
            ],
            "gsd-plan-checker": [returns(passed()), returns(passed())],
        },
    )
    run_ = await run(
        ws, ctx, {"core.plan.requirements_coverage": "Re-plan to include missing requirements (recommended)"}
    )
    assert run_.question_ids == ["core.plan.requirements_coverage"]
    assert "REQ-01" in run_.interrupts[0]["text"]
    assert run_.output["status"] == "planned"


async def test_decision_coverage_blocks_and_proceed_records_the_override(tmp_path: Path) -> None:
    ws = project(tmp_path, decisions="- **D-01:** Use SQLite for storage\n- **D-02:** Ship a CLI first\n")
    covered_one = write_file(f"{PHASE_DIR}/01-01-PLAN.md", plan_text("01", body="Per D-01."))
    ctx = context(
        ws,
        {"gsd-planner": [covered_one, returns(PlanningComplete())], "gsd-plan-checker": [returns(passed())]},
    )
    run_ = await run(ws, ctx, {"core.plan.decision_coverage": "Proceed anyway — accept the coverage gap"})
    assert run_.question_ids == ["core.plan.decision_coverage"]
    assert "D-02" in run_.interrupts[0]["text"]
    assert run_.output["status"] == "planned" and run_.output["override"] is True


# =============================================================================================
# Modes and pre-flight gates
# =============================================================================================
async def test_research_only_exits_before_planning(tmp_path: Path) -> None:
    from gsd_langgraph.core.plan import ResearchComplete

    ws = project(tmp_path)
    ctx = context(
        ws,
        {
            "gsd-phase-researcher": [
                write_file(f"{PHASE_DIR}/01-RESEARCH.md", "# Research\n"),
                returns(ResearchComplete()),
            ]
        },
    )
    out = (await run(ws, ctx, research="only")).output
    assert out["status"] == "research_only"
    assert "gsd-planner" not in ctx.models.roles


async def test_research_only_with_existing_research_spawns_nothing(tmp_path: Path) -> None:
    ws = project(tmp_path, extra={f"{PHASE_DIR}/01-RESEARCH.md": "# Research\n"})
    ctx = context(ws, {})
    out = (await run(ws, ctx, research="only")).output
    assert out["status"] == "research_only" and out["research_status"] == "existing"


async def test_research_question_and_auto_rule(tmp_path: Path) -> None:
    from gsd_langgraph.core.plan import ResearchComplete

    ws = project(tmp_path)
    ctx = context(
        ws,
        {
            "gsd-phase-researcher": [
                write_file(f"{PHASE_DIR}/01-RESEARCH.md", "# Research\n"),
                returns(ResearchComplete()),
            ],
            "gsd-planner": [*plans_written("01"), returns(PlanningComplete())],
            "gsd-plan-checker": [returns(passed())],
        },
    )
    graph = build_plan_graph(checkpointer=InMemorySaver())
    run_ = await run_until_interrupt(graph, {"phase": "1", "auto": True}, ctx, {})
    assert run_.question_ids == []  # the auto rule answered "Research first" with workflow.research on
    assert run_.output["research_status"] == "completed"
    assert run_.output["answers"][0].by == "rule"


async def test_closed_phase_gate(tmp_path: Path) -> None:
    verification = "---\nphase: 01-foundation\nstatus: passed\n---\n\n# Verification\n"
    summary = "---\nphase: 01\nplan: 01\nstatus: complete\n---\n\n# Summary\n\n## Self-Check: PASSED\n"
    ws = project(
        tmp_path,
        extra={
            f"{PHASE_DIR}/01-01-PLAN.md": plan_text("01"),
            f"{PHASE_DIR}/01-01-SUMMARY.md": summary,
            f"{PHASE_DIR}/01-VERIFICATION.md": verification,
        },
    )
    ctx = context(ws, {})
    out = (await run(ws, ctx)).output
    assert out["status"] == "blocked" and "already CLOSED" in out["blocked"].message
    out = (await run(ws, ctx, mode="reviews")).output
    assert out["status"] == "blocked"


async def test_gaps_mode_skips_research_and_existing_plans_question(tmp_path: Path) -> None:
    ws = project(
        tmp_path,
        extra={
            f"{PHASE_DIR}/01-01-PLAN.md": plan_text("01"),
            f"{PHASE_DIR}/01-VERIFICATION.md": "---\nstatus: gaps_found\n---\n",
        },
    )
    ctx = context(
        ws,
        {
            "gsd-planner": [
                write_file(f"{PHASE_DIR}/01-02-PLAN.md", plan_text("02")),
                returns(PlanningComplete()),
            ],
            "gsd-plan-checker": [returns(passed())],
        },
    )
    graph = build_plan_graph(checkpointer=InMemorySaver())
    run_ = await run_until_interrupt(graph, {"phase": "1", "mode": "gaps"}, ctx, {})
    assert run_.question_ids == []
    assert run_.output["research_status"] == "skipped"
    first = models(ctx, "gsd-planner").calls[0][1].content
    assert "**Mode:** gap_closure" in first and "01-VERIFICATION.md (Verification Gaps" in first


async def test_missing_context_asks_and_discuss_first_blocks(tmp_path: Path) -> None:
    ws = project(tmp_path)
    (tmp_path / "project" / PHASE_DIR / "01-CONTEXT.md").unlink()
    ctx = context(ws, {})
    run_ = await run(ws, ctx, {"core.plan.no_context": "Run discuss-phase first"})
    assert run_.question_ids == ["core.plan.no_context"]
    assert run_.output["status"] == "blocked" and "/gsd:discuss-phase 1" in run_.output["blocked"].message


async def test_existing_plans_question_in_standard_mode(tmp_path: Path) -> None:
    ws = project(tmp_path, extra={f"{PHASE_DIR}/01-01-PLAN.md": plan_text("01")})
    ctx = context(
        ws,
        {"gsd-planner": [returns(PlanningComplete())], "gsd-plan-checker": [returns(passed())]},
    )
    run_ = await run(ws, ctx, {"core.plan.existing_plans": "Add more plans"})
    assert run_.question_ids == ["core.plan.existing_plans"]
    assert "Add more plans" in models(ctx, "gsd-planner").calls[0][1].content


async def test_planner_prompt_is_the_carried_text(tmp_path: Path) -> None:
    ws = project(tmp_path)
    ctx = context(
        ws,
        {
            "gsd-planner": [*plans_written("01"), returns(PlanningComplete())],
            "gsd-plan-checker": [returns(passed())],
        },
    )
    await run(ws, ctx, tracer=False)
    prompt = models(ctx, "gsd-planner").calls[0][1].content
    carried = PromptRegistry.default().text("core/workflows/plan-phase/planner")
    assert "<deep_work_rules>" in prompt and "<downstream_consumer>" in prompt
    assert "**TRACER_MODE:** false" in prompt
    assert "{{" not in prompt
    assert carried.splitlines()[0] == prompt.splitlines()[0] == "<planning_context>"
    checker_prompt = models(ctx, "gsd-plan-checker").calls[0][1].content
    assert "<verify_command_path_probe>" in checker_prompt and "REQ-01" in checker_prompt


async def test_resume_after_an_interrupt_runs_no_planner_twice(tmp_path: Path) -> None:
    ws = project(tmp_path)
    ctx = context(
        ws,
        {
            "gsd-planner": [*plans_written("01"), returns(PlanningComplete()), returns(RevisionComplete())],
            "gsd-plan-checker": [returns(issues("blocker")), returns(issues("blocker"))],
        },
    )
    run_ = await run(ws, ctx, {"core.plan.stall": "Proceed anyway"})
    assert run_.output["status"] == "planned"
    with pytest.raises(ScriptExhausted):
        models(ctx, "gsd-planner")._next([])
