"""The ui-phase and ui-review graphs and the UI-consideration probe."""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver

from gsd_langgraph.config import GSDConfig
from gsd_langgraph.core.capabilities.common import glue
from gsd_langgraph.core.capabilities.ui import (
    UI_TAXONOMY,
    PlaywrightResult,
    ProbeResult,
    RevisionConflict,
    UIElement,
    UIIssuesFound,
    UIReviewComplete,
    UISpecBlocked,
    UISpecComplete,
    UISpecVerified,
    analyze_ui_coverage,
    applicable_categories,
    auto_resolve,
    build_ui_graph,
    build_ui_review_graph,
    classify_element,
    probe_ui_elements,
    propose_elements,
    ui_probe_tool,
)
from gsd_langgraph.planning.edge_probe import ProbeError, Resolution
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.testing import returns, run_until_interrupt, tool_call, write_file

PHASE_DIR = ".planning/phases/01-foo"
SPEC = f"{PHASE_DIR}/01-UI-SPEC.md"
REVIEW = f"{PHASE_DIR}/01-UI-REVIEW.md"


# -- the probe engine (port of ui-consideration-probe.cts) -------------------------------------
def test_elements_are_classified_by_cue_words_and_raise_the_categories_of_their_kinds() -> None:
    assert classify_element("a login form with a submit button") == ["form", "interactive-control"]
    assert classify_element("Prices shown in a table of rows") == ["list-collection"]
    assert classify_element("zzz") == []
    assert applicable_categories(["list-collection"]) == [
        "empty",
        "loading",
        "error",
        "populated",
        "partial",
        "overflow",
        "zero-one-many",
    ]
    assert len(UI_TAXONOMY) == 8


def test_an_element_with_no_cue_is_one_unclassified_soft_signal_and_an_empty_override_is_silent() -> None:
    proposals = propose_elements([UIElement(id="E1", text="zzz"), UIElement(id="E2", elements=[])])
    assert (proposals[0].unclassified, proposals[0].categories) == (True, [])
    assert (proposals[1].unclassified, proposals[1].kinds) == (False, [])
    report = analyze_ui_coverage([UIElement(id="E1", text="zzz"), UIElement(id="E2", elements=[])])
    assert [(i.requirement_id, i.category) for i in report.items] == [("E1", "unclassified")]
    assert report.coverage.unclassified == 1


def test_text_en_is_classified_in_preference_to_text() -> None:
    report = analyze_ui_coverage([UIElement(id="E1", text="un formulaire", text_en="a form with fields")])
    assert {i.category for i in report.items} >= {"empty", "partial"}


@pytest.mark.parametrize(
    "bad",
    [
        UIElement(id="", text="a form"),
        UIElement(id="E1"),
        UIElement(id="E1", text="a form", text_en=" "),
        UIElement(id="E1", elements=["carousel"]),
    ],
)
def test_invalid_elements_fail_closed(bad: UIElement) -> None:
    with pytest.raises(ProbeError):
        analyze_ui_coverage([bad])


def test_coverage_merges_resolutions_and_refuses_unknown_or_malformed_ones() -> None:
    elements = [UIElement(id="E1", text="a list of items")]
    resolution = Resolution(
        requirement_id="E1",
        category="empty",
        status="resolved",
        verification="explicit",
        resolution="shows 'No items'",
    )
    report = analyze_ui_coverage(elements, [resolution])
    assert report.coverage.resolved == 1 and report.coverage.by_verification["explicit"] == 1
    with pytest.raises(ProbeError, match="unknown resolution"):
        analyze_ui_coverage(
            elements,
            [Resolution(requirement_id="E1", category="long-text", status="dismissed", reason="n/a")],
        )
    with pytest.raises(ProbeError, match="requires a resolution"):
        analyze_ui_coverage(
            elements,
            [Resolution(requirement_id="E1", category="empty", status="resolved", verification="backstop")],
        )
    with pytest.raises(ProbeError, match="duplicate element id"):
        analyze_ui_coverage(elements + elements)


def test_the_auto_floor_backstops_every_applicable_item_and_never_dismisses() -> None:
    report = analyze_ui_coverage([UIElement(id="E1", text="a list of items"), UIElement(id="E2", text="zzz")])
    resolutions = auto_resolve(report.items)
    assert all(r.status != "dismissed" for r in resolutions)
    assert {r.status for r in resolutions if r.category == "unclassified"} == {"unresolved"}
    assert {(r.status, r.verification) for r in resolutions if r.category != "unclassified"} == {
        ("resolved", "backstop")
    }
    assert (
        analyze_ui_coverage(
            [UIElement(id="E1", text="a list of items"), UIElement(id="E2", text="zzz")], resolutions
        ).coverage.unresolved
        == 1
    )


async def test_the_probe_tool_reports_json_and_refuses_what_upstreams_guards_refuse() -> None:
    tool = ui_probe_tool(glue(PromptRegistry.default(), "tool.ui_consideration_probe"))
    report = json.loads(await tool.ainvoke({"elements": [{"id": "E1", "text": "a form"}]}))
    assert report["coverage"]["applicable"] == 5 and report["elements"][0]["kinds"] == ["form"]
    assert (await tool.ainvoke({"elements": []})).startswith("ERROR:")
    assert "placeholder" in await tool.ainvoke(
        {"elements": [{"id": "E1", "text": "<replace: element/surface description from the UI-SPEC prose>"}]}
    )
    assert probe_ui_elements([{"id": "E1", "text": "x"}], [])["coverage"]["unclassified"] == 1


# -- ui-phase ----------------------------------------------------------------------------------
def ui_graph() -> Any:
    return build_ui_graph(checkpointer=InMemorySaver())


def verified() -> UISpecVerified:
    return UISpecVerified(
        body="## UI-SPEC VERIFIED\n\n| 1 Copywriting | PASS |\n| 2 Visuals | FLAG | small |"
    )


def issues(n: int = 1) -> UIIssuesFound:
    return UIIssuesFound(
        body="## ISSUES FOUND",
        blocking_issues=[f"Dimension {n} — Color: the accent covers too many elements"],
    )


def probe_turns() -> list[Any]:
    return [returns(ProbeResult(written=True))]


async def test_researcher_checker_probe_commit_and_the_state_record(make: Any, project: Any, h: Any) -> None:
    script = {
        "gsd-ui-researcher": [
            write_file(SPEC, "# UI-SPEC\n"),
            returns(UISpecComplete(body="## UI-SPEC COMPLETE")),
        ],
        "gsd-ui-checker": [returns(verified())],
        "ui-phase:probe": probe_turns(),
    }
    ctx = make(script)
    await project.write_text(".planning/STATE.md", "# State\n\n**Stopped At:** none\n**Resume File:** None\n")
    out = (await run_until_interrupt(ui_graph(), {"phase": "1"}, ctx)).output
    assert (out["status"], out["revisions"], out["ui_spec_path"]) == ("approved", 0, SPEC)
    researcher = h.tasks(ctx, "gsd-ui-researcher")[0]
    assert (
        "Create UI design contract for Phase 01: foo" in researcher
        and f"- {PHASE_DIR}/01-CONTEXT.md (USER DECISIONS from /gsd:discuss-phase)" in researcher
    )
    assert "RESEARCH.md" not in researcher and "commit_docs: true" in researcher  # a null path is omitted
    assert "ui_safety_gate: true" in h.tasks(ctx, "gsd-ui-checker")[0]
    assert h.git_log(project)[0] == "docs(01): UI design contract"
    assert any("Recommendations: 1 (non-blocking)" in m for m in out["messages"])
    state = await project.read_text(".planning/STATE.md")
    assert "**Stopped At:** Phase 01 UI-SPEC approved" in state and f"**Resume File:** {SPEC}" in state
    probe_tools = ctx.models.roles["ui-phase:probe"].bound_tools
    assert "ui_consideration_probe" in probe_tools and "AskUserQuestion" in probe_tools


async def test_a_blocked_researcher_stops_the_stage(make: Any) -> None:
    ctx = make({"gsd-ui-researcher": [returns(UISpecBlocked(body="## UI-SPEC BLOCKED\n\nno design system"))]})
    out = (await run_until_interrupt(ui_graph(), {"phase": "1"}, ctx)).output
    assert out["status"] == "blocked" and any("no design system" in m for m in out["messages"])


async def test_issues_are_revised_with_the_checkers_text_and_each_revision_spends_one_iteration(
    make: Any, h: Any
) -> None:
    script = {
        "gsd-ui-researcher": [returns(UISpecComplete(body="c")), returns(UISpecComplete(body="revised"))],
        "gsd-ui-checker": [returns(issues()), returns(verified())],
        "ui-phase:probe": probe_turns(),
    }
    ctx = make(script)
    out = (await run_until_interrupt(ui_graph(), {"phase": "1"}, ctx)).output
    assert out["status"] == "approved" and out["revisions"] == 1
    revision = h.tasks(ctx, "gsd-ui-researcher")[1]
    assert "<revision>" in revision and "the accent covers too many elements" in revision
    assert "`required_property` + evidence + severity BIND." in revision


async def test_at_the_cap_the_person_chooses_and_force_approve_still_runs_the_probe(make: Any) -> None:
    script = {
        "gsd-ui-researcher": [returns(UISpecComplete(body="c"))] * 3,
        "gsd-ui-checker": [returns(issues())] * 3,
        "ui-phase:probe": probe_turns(),
    }
    ctx = make(script)
    run = await run_until_interrupt(
        ui_graph(),
        {"phase": "1"},
        ctx,
        answers={
            "core.ui.max_iterations": "Force approve — proceed with current UI-SPEC (FLAGs become accepted)"
        },
    )
    assert run.output["status"] == "approved" and run.output["forced"] and run.output["revisions"] == 2
    assert (
        run.question_ids == ["core.ui.max_iterations"]
        and "Max revision iterations reached. Remaining issues:" in run.interrupts[0]["text"]
    )
    assert ctx.models.roles["ui-phase:probe"].remaining == 0  # the probe runs on the accepted spec


@pytest.mark.parametrize(
    ("choice", "status"),
    [
        ("Edit manually — open UI-SPEC.md in editor, re-run /gsd:ui-phase", "edit_manually"),
        ("Abandon — exit without approving", "abandoned"),
    ],
)
async def test_edit_manually_and_abandon_exit_without_the_probe(make: Any, choice: str, status: str) -> None:
    script = {
        "gsd-ui-researcher": [returns(UISpecComplete(body="c"))] * 3,
        "gsd-ui-checker": [returns(issues())] * 3,
    }
    ctx = make(script)
    out = (
        await run_until_interrupt(ui_graph(), {"phase": "1"}, ctx, answers={"core.ui.max_iterations": choice})
    ).output
    assert out["status"] == status and "ui-phase:probe" not in ctx.models.roles


async def test_a_revision_conflict_spends_no_iteration_and_does_not_rerun_the_checker(
    make: Any, h: Any
) -> None:
    conflict = RevisionConflict(
        body="## REVISION_CONFLICT\n\nthe hint contradicts the locked palette",
        required_properties=["contrast"],
    )
    script = {
        "gsd-ui-researcher": [
            returns(UISpecComplete(body="c")),
            returns(conflict),
            returns(UISpecComplete(body="revised")),
        ],
        "gsd-ui-checker": [returns(issues()), returns(verified())],
        "ui-phase:probe": probe_turns(),
    }
    ctx = make(script)
    run = await run_until_interrupt(
        ui_graph(), {"phase": "1"}, ctx, answers={"core.ui.revision_conflict": "Adopt a named alternative"}
    )
    assert (
        run.output["status"] == "approved" and run.output["revisions"] == 1
    )  # the conflict spent none; the revision after it spent one
    assert (
        run.question_ids == ["core.ui.revision_conflict"]
        and "the hint contradicts the locked palette" in run.interrupts[0]["text"]
    )
    assert "Adopt a named alternative" in h.tasks(ctx, "gsd-ui-researcher")[2]
    assert h.runs(ctx, "gsd-ui-checker") == 2  # not re-run between the conflict and the revision


async def test_the_same_conflict_property_twice_goes_to_the_cap_escalation(make: Any) -> None:
    conflict = RevisionConflict(body="## REVISION_CONFLICT", required_properties=["contrast"])
    script = {
        "gsd-ui-researcher": [returns(UISpecComplete(body="c")), returns(conflict), returns(conflict)],
        "gsd-ui-checker": [returns(issues())],
    }
    ctx = make(script)
    answers = {
        "core.ui.revision_conflict": "Amend the constraint itself",
        "core.ui.max_iterations": "Abandon — exit without approving",
    }
    run = await run_until_interrupt(ui_graph(), {"phase": "1"}, ctx, answers=answers)
    assert run.question_ids == ["core.ui.revision_conflict", "core.ui.max_iterations"]
    assert run.output["status"] == "abandoned"


async def test_an_existing_spec_asks_and_under_auto_it_is_skipped_to_the_checker(
    make: Any, project: Any, h: Any
) -> None:
    await project.write_text(SPEC, "# UI-SPEC draft\n")
    script = {"gsd-ui-checker": [returns(verified())], "ui-phase:probe": probe_turns()}
    ctx = make(script)
    run = await run_until_interrupt(ui_graph(), {"phase": "1", "auto": True}, ctx)
    assert (
        run.output["status"] == "approved"
        and "gsd-ui-researcher" not in ctx.models.roles
        and run.interrupts == []
    )
    assert (
        run.output["answers"][0].by == "rule"
        and "[auto] UI-SPEC exists — reusing as-is, proceeding to verification." in run.output["messages"]
    )
    ctx = make({})
    out = (
        await run_until_interrupt(
            ui_graph(),
            {"phase": "1"},
            ctx,
            answers={"core.ui.existing_spec": "View — display current UI-SPEC and exit"},
        )
    ).output
    assert out["status"] == "viewed" and "UI-SPEC draft" in out["messages"][-1]


async def test_ui_phase_off_and_missing_prerequisites_warn(make: Any, project: Any) -> None:
    off = make({}, config=GSDConfig.from_mapping({"workflow": {"ui_phase": False}}))
    out = (await run_until_interrupt(ui_graph(), {"phase": "1"}, off)).output
    assert (
        out["status"] == "skipped"
        and out["messages"][-1] == "UI phase is disabled in config. Enable via /gsd:settings."
    )
    await project.remove(f"{PHASE_DIR}/01-CONTEXT.md")
    script = {"gsd-ui-researcher": [returns(UISpecBlocked(body="b"))]}
    out = (await run_until_interrupt(ui_graph(), {"phase": "1"}, make(script))).output
    assert any(
        "Continuing without user decisions — UI researcher will ask all questions." in m
        for m in out["messages"]
    )
    assert any("No RESEARCH.md found for Phase 01." in m for m in out["messages"])


async def test_sketch_findings_are_announced_and_given_to_the_researcher(
    make: Any, project: Any, h: Any
) -> None:
    await project.write_text(".claude/skills/sketch-findings-x/SKILL.md", "# sketch\n")
    script = {"gsd-ui-researcher": [returns(UISpecBlocked(body="b"))]}
    ctx = make(script)
    out = (await run_until_interrupt(ui_graph(), {"phase": "1"}, ctx)).output
    assert any(
        "Sketch findings detected: .claude/skills/sketch-findings-x/SKILL.md" in m for m in out["messages"]
    )
    assert "(Sketch Findings — validated design decisions" in h.tasks(ctx, "gsd-ui-researcher")[0]


# -- ui-review ---------------------------------------------------------------------------------
def review_graph() -> Any:
    return build_ui_review_graph(checkpointer=InMemorySaver())


def complete() -> UIReviewComplete:
    return UIReviewComplete(
        body="## UI REVIEW COMPLETE",
        overall_score=18,
        pillars={"Copywriting": 3, "Visuals": 3},
        top_fixes=["a", "b", "c", "d"],
    )


async def test_the_auditor_runs_with_the_baseline_and_the_score_is_presented_and_committed(
    make: Any, project: Any, h: Any
) -> None:
    await project.write_text(SPEC, "# spec\n")
    ctx = make({"gsd-ui-auditor": [write_file(REVIEW, "# review\n"), returns(complete())]})
    out = (await run_until_interrupt(review_graph(), {"phase": "1"}, ctx)).output
    assert (out["status"], out["overall_score"]) == ("reviewed", 18)
    task = h.tasks(ctx, "gsd-ui-auditor")[0]
    assert "Audit against UI-SPEC.md design contract." in task and "interaction_capture: false" in task
    assert f"- {PHASE_DIR}/01-UI-SPEC.md (UI Design Contract" in task
    assert h.git_log(project)[0] == "docs(01): UI audit review"
    assert any("Overall: 18/24" in m and "3. c" in m and "4. d" not in m for m in out["messages"])


async def test_without_a_spec_the_audit_is_against_the_abstract_pillars(make: Any, h: Any) -> None:
    ctx = make({"gsd-ui-auditor": [returns(complete())]})
    await run_until_interrupt(review_graph(), {"phase": "1"}, ctx)
    assert "Audit against abstract 6-pillar standards." in h.tasks(ctx, "gsd-ui-auditor")[0]


async def test_an_existing_review_is_viewed_under_auto_and_not_executed_exits(
    make: Any, project: Any
) -> None:
    await project.write_text(REVIEW, "# old review\n")
    run = await run_until_interrupt(review_graph(), {"phase": "1", "auto": True}, make({}))
    assert (
        run.output["status"] == "viewed"
        and "[auto] UI-REVIEW.md exists — reusing as-is." in run.output["messages"]
    )
    await project.remove(f"{PHASE_DIR}/01-01-SUMMARY.md")
    out = (await run_until_interrupt(review_graph(), {"phase": "1"}, make({}))).output
    assert out["status"] == "not_executed"


async def test_the_playwright_verification_runs_only_when_playwright_tools_are_present(make: Any) -> None:
    async def navigate(url: str) -> str:
        return "ok"

    tool = StructuredTool.from_function(
        coroutine=navigate, name="mcp__playwright__navigate", description="navigate"
    )
    script = {
        "gsd-ui-auditor": [returns(complete())],
        "ui-review:playwright": [
            tool_call("mcp__playwright__navigate", url="http://localhost"),
            returns(PlaywrightResult()),
        ],
    }
    ctx = make(script, tools=[tool])
    out = (await run_until_interrupt(review_graph(), {"phase": "1"}, ctx)).output
    assert out["status"] == "reviewed" and ctx.models.roles["ui-review:playwright"].remaining == 0
    ctx = make({"gsd-ui-auditor": [returns(complete())]})
    await run_until_interrupt(review_graph(), {"phase": "1"}, ctx)
    assert "ui-review:playwright" not in ctx.models.roles
