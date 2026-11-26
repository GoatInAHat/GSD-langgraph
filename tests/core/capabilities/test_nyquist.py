"""The validate graph (Nyquist) and the add-tests graph."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from gsd_langgraph.config import GSDConfig
from gsd_langgraph.core.capabilities.nyquist import (
    AddTestsResult,
    Gap,
    GapMap,
    GapsFilled,
    NyquistEscalate,
    Partial,
    RequirementStatus,
    TestCounts,
    TestInfrastructure,
    build_add_tests_graph,
    build_validate_graph,
)
from gsd_langgraph.core.capabilities.security import RecordDone
from gsd_langgraph.testing import returns, run_until_interrupt, tool_call, write_file

PHASE_DIR = ".planning/phases/01-foo"
VALIDATION = f"{PHASE_DIR}/01-VALIDATION.md"
INFRA = TestInfrastructure(framework="pytest", config="pyproject.toml", commands=["pytest -q"])


def gap_map(*statuses: str) -> GapMap:
    reqs = [
        RequirementStatus(requirement=f"REQ-0{i}", task_id=f"1-{i}", status=s)
        for i, s in enumerate(statuses, 1)
    ]  # type: ignore[arg-type]
    gaps = [
        Gap(
            task_id=r.task_id,
            requirement=r.requirement,
            gap_type=r.status,
            suggested_test_path=f"tests/test_{i}.py",
            suggested_command="pytest -q",
        )  # type: ignore[arg-type]
        for i, r in enumerate(reqs, 1)
        if r.status != "COVERED"
    ]
    return GapMap(requirements=reqs, gaps=gaps, test_infrastructure=INFRA)


def record_turns() -> list[Any]:
    return [
        write_file(VALIDATION, "---\nstatus: validated\nnyquist_compliant: true\n---\n# V\n"),
        returns(RecordDone(path=VALIDATION)),
    ]


def graph() -> Any:
    return build_validate_graph(checkpointer=InMemorySaver())


async def test_gaps_are_planned_filled_and_the_tests_committed_before_the_document(
    make: Any, project: Any, h: Any
) -> None:
    await project.write_text("tests/test_1.py", "def test_x(): pass\n")
    script = {
        "validate-phase:discovery": [returns(gap_map("COVERED", "MISSING"))],
        "gsd-nyquist-auditor": [
            returns(GapsFilled(body="## GAPS FILLED", resolved=1, files_for_commit=["tests/test_1.py"]))
        ],
        "validate-phase:record": record_turns(),
    }
    ctx = make(script)
    run = await run_until_interrupt(
        graph(), {"phase": "1"}, ctx, answers={"core.validate.gap_plan": "Fix all gaps"}
    )
    out = run.output
    assert (out["status"], out["gaps_found"]) == ("compliant", 1)
    assert (
        run.question_ids == ["core.validate.gap_plan"]
        and "| 1-2 | REQ-02 | MISSING |" in run.interrupts[0]["text"]
    )
    log = h.git_log(project)
    assert log[:2] == [
        "docs(phase-01): add/update validation strategy",
        "test(phase-01): add Nyquist validation tests",
    ]
    auditor = h.tasks(ctx, "gsd-nyquist-auditor")[0]
    assert (
        "<constraints>Never modify impl files. Max 3 debug iterations. Escalate impl bugs.</constraints>"
        in auditor
    )
    assert (
        "pytest; config: pyproject.toml; commands: pytest -q" in auditor
        and '"requirement":"REQ-02"' in auditor
    )


async def test_no_gap_goes_straight_to_the_write_and_is_compliant(make: Any) -> None:
    ctx = make(
        {
            "validate-phase:discovery": [returns(gap_map("COVERED", "COVERED"))],
            "validate-phase:record": record_turns(),
        }
    )
    run = await run_until_interrupt(graph(), {"phase": "1"}, ctx)
    assert run.output["status"] == "compliant" and run.interrupts == []
    assert "set `nyquist_compliant: true`" in ctx.models.roles["validate-phase:record"].calls[0][-1].content
    assert any("IS NYQUIST-COMPLIANT" in m for m in run.output["messages"])


async def test_a_partial_return_escalates_to_manual_only_and_the_stage_is_partial(make: Any) -> None:
    script = {
        "validate-phase:discovery": [returns(gap_map("MISSING", "PARTIAL"))],
        "gsd-nyquist-auditor": [returns(Partial(body="## PARTIAL", resolved=1, escalated=["REQ-02"]))],
        "validate-phase:record": record_turns(),
    }
    ctx = make(script)
    out = (
        await run_until_interrupt(
            graph(), {"phase": "1"}, ctx, answers={"core.validate.gap_plan": "Fix all gaps"}
        )
    ).output
    assert (out["status"], out["resolved"], out["manual_only"]) == ("partial", 1, 1)
    assert any("VALIDATED (PARTIAL)" in m and "1 automated, 1 manual-only" in m for m in out["messages"])
    assert (
        "move the escalated ones to Manual-Only"
        in ctx.models.roles["validate-phase:record"].calls[0][-1].content
    )


async def test_an_escalation_is_recorded_as_manual_only(make: Any) -> None:
    script = {
        "validate-phase:discovery": [returns(gap_map("MISSING"))],
        "gsd-nyquist-auditor": [returns(NyquistEscalate(body="## ESCALATE\n\nthe implementation is wrong"))],
        "validate-phase:record": record_turns(),
    }
    out = (
        await run_until_interrupt(
            graph(), {"phase": "1"}, make(script), answers={"core.validate.gap_plan": "Fix all gaps"}
        )
    ).output
    assert out["status"] == "partial" and out["manual_only"] == 1


async def test_skip_marks_manual_only_without_the_auditor_and_cancel_stops(make: Any) -> None:
    script = {
        "validate-phase:discovery": [returns(gap_map("MISSING"))],
        "validate-phase:record": record_turns(),
    }
    ctx = make(script)
    out = (
        await run_until_interrupt(
            graph(), {"phase": "1"}, ctx, answers={"core.validate.gap_plan": "Skip — mark manual-only"}
        )
    ).output
    assert out["status"] == "partial" and "gsd-nyquist-auditor" not in ctx.models.roles
    out = (
        await run_until_interrupt(
            graph(),
            {"phase": "1"},
            make({"validate-phase:discovery": [returns(gap_map("MISSING"))]}),
            answers={"core.validate.gap_plan": "Cancel"},
        )
    ).output
    assert out["status"] == "cancelled"


async def test_validation_off_and_state_c(make: Any, project: Any) -> None:
    off = make({}, config=GSDConfig.from_mapping({"workflow": {"nyquist_validation": False}}))
    out = (await run_until_interrupt(graph(), {"phase": "1"}, off)).output
    assert (
        out["status"] == "skipped"
        and out["messages"][-1] == "Nyquist validation is disabled. Enable via /gsd:settings."
    )
    await project.remove(f"{PHASE_DIR}/01-01-SUMMARY.md")
    out = (await run_until_interrupt(graph(), {"phase": "1"}, make({}))).output
    assert out["status"] == "not_executed"


async def test_state_a_tells_the_discovery_role_to_read_the_existing_validation(
    make: Any, project: Any
) -> None:
    await project.write_text(VALIDATION, "---\nstatus: draft\n---\n")
    ctx = make(
        {"validate-phase:discovery": [returns(gap_map("COVERED"))], "validate-phase:record": record_turns()}
    )
    await run_until_interrupt(graph(), {"phase": "1"}, ctx)
    discovery_task = ctx.models.roles["validate-phase:discovery"].calls[0][-1].content
    assert "A: parse the test infrastructure from the existing VALIDATION.md" in discovery_task
    assert "Detect Test Infrastructure" in ctx.models.roles["validate-phase:discovery"].calls[0][0].content


# -- add-tests ---------------------------------------------------------------------------------
def add_graph() -> Any:
    return build_add_tests_graph(checkpointer=InMemorySaver())


async def test_add_tests_refuses_a_missing_phase_directory_or_summary(make: Any, project: Any) -> None:
    out = (await run_until_interrupt(add_graph(), {}, make({}))).output
    assert out["status"] == "invalid" and out["messages"][0].startswith(
        "ERROR: Phase number required\nUsage: /gsd:add-tests <phase>"
    )
    out = (await run_until_interrupt(add_graph(), {"phase": "9"}, make({}))).output
    assert out["messages"][0].startswith("ERROR: Phase directory not found for phase 9")
    await project.remove(f"{PHASE_DIR}/01-01-SUMMARY.md")
    out = (await run_until_interrupt(add_graph(), {"phase": "1"}, make({}))).output
    assert out["messages"][0].startswith(
        "ERROR: No SUMMARY.md found for phase 1\nThis command works on completed phases."
    )


async def test_add_tests_is_one_role_that_asks_through_the_ask_tool_and_ends_on_its_result(
    make: Any, h: Any
) -> None:
    question = {
        "question": "## Files classified for testing\n\n### TDD (Unit Tests) — 1 files\nsrc/app.py",
        "header": "Test Classification",
        "options": [
            {"label": "Approve and generate test plan", "description": ""},
            {"label": "Cancel", "description": ""},
        ],
        "multiSelect": False,
    }
    result = AddTestsResult(unit=TestCounts(generated=2, passing=2), files=["tests/test_app.py"])
    script = {"add-tests": [tool_call("AskUserQuestion", questions=[question]), returns(result)]}
    ctx = make(script)
    run = await run_until_interrupt(
        add_graph(),
        {"phase": "1", "instructions": "focus on edge cases"},
        ctx,
        answers=lambda q: "Approve and generate test plan",
    )
    out = run.output
    assert out["status"] == "complete" and out["result"]["unit"]["generated"] == 2
    assert run.interrupts[0]["header"] == "Test Classification"
    task = ctx.models.roles["add-tests"].calls[0][-1].content
    assert "focus on edge cases" in task and "01-01-SUMMARY.md" in task
    system = h.system_prompt(ctx, "add-tests")
    assert (
        "**No-skip rule:**" in system and "focus on edge cases" in system
    )  # the extra instructions are rendered into the role's text
    assert "Parse `$ARGUMENTS`" not in system  # the argument and init steps are the init node's


async def test_add_tests_cancelled_by_the_role(make: Any) -> None:
    ctx = make({"add-tests": [returns(AddTestsResult(cancelled=True))]})
    out = (await run_until_interrupt(add_graph(), {"phase": "1"}, ctx)).output
    assert out["status"] == "cancelled"
