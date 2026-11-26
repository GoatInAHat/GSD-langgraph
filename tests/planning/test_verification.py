"""VERIFICATION: the closed status set, routing, completion and the phase status ladder."""

from __future__ import annotations

from pathlib import Path

import pytest

from gsd_langgraph.planning.status import (
    clamp_percent,
    fold_phase_statuses,
    match_roadmap_status_cell,
    parse_roadmap_status_cell,
    phase_status_from_facts,
    render_progress_bar,
    to_completion_status,
    to_disk_status,
    to_display_label,
    to_progress_status,
    to_roadmap_status_cell,
    to_wire_status,
)
from gsd_langgraph.planning.tree import PlanningTree
from gsd_langgraph.planning.verification import (
    VERIFICATION_STATUS_VALUES,
    VERIFIER_STATUSES,
    VerificationStatusError,
    assert_verification_status,
    is_phase_complete,
    is_verification_status,
    phase_status,
    read_verification_status,
    report_status_of,
    resolve_uat_file,
    resolve_verification_file,
    scope_to_phase,
)
from gsd_langgraph.workspace.local import LocalWorkspace

from .conftest import plan_text, summary_text, verification_text, write

PHASE = ".planning/phases/03-auth"


def tree_with(tmp_path: Path, files: dict[str, str]) -> PlanningTree:
    for rel, text in files.items():
        write(tmp_path, f"{PHASE}/{rel}", text)
    return PlanningTree(LocalWorkspace(tmp_path))


def test_the_closed_set() -> None:
    assert VERIFIER_STATUSES == ("passed", "gaps_found", "human_needed")
    assert set(VERIFICATION_STATUS_VALUES) == {
        "passed",
        "gaps_found",
        "human_needed",
        "stale",
        "missing",
        "unparseable",
        "phase_dir_not_found",
    }
    assert (
        is_verification_status("passed")
        and not is_verification_status("verified")
        and not is_verification_status("Passed")
    )
    with pytest.raises(TypeError):
        assert_verification_status("unknown", "here")


@pytest.mark.parametrize("raw", ["verified", "Passed", "stale", "complete", "5", "true"])
def test_a_status_outside_the_writer_set_raises_never_folds(raw: str) -> None:
    with pytest.raises(VerificationStatusError) as err:
        report_status_of({"status": raw}, "x-VERIFICATION.md")
    assert "outside the closed set" in str(err.value) and err.value.reason == "verification_status_invalid"


def test_missing_and_blank_status_read_as_none() -> None:
    assert report_status_of({}, "f") is None and report_status_of({"status": "  "}, "f") is None
    with pytest.raises(VerificationStatusError):
        report_status_of({"status": ["passed"]}, "f")


def test_the_error_message_is_control_free_and_bounded() -> None:
    err = VerificationStatusError("x\x1b[31m" + "y" * 500, "f")
    assert "\x1b" not in str(err) and "…(" in str(err)


async def test_routes_come_from_the_one_table(tmp_path: Path) -> None:
    tree = tree_with(tmp_path, {"03-VERIFICATION.md": verification_text("gaps_found")})
    r = await read_verification_status(tree, PHASE)
    assert (
        r.status == "gaps_found" and r.route == "plan-phase" and r.next_command == "/gsd-plan-phase 03 --gaps"
    )
    write(tmp_path, f"{PHASE}/03-VERIFICATION.md", verification_text("human_needed"))
    r = await read_verification_status(tree, PHASE)
    assert (
        r.status == "human_needed"
        and r.route == "verify-work"
        and "Human verification required" in r.next_action
    )
    write(tmp_path, f"{PHASE}/03-VERIFICATION.md", verification_text("passed"))
    r = await read_verification_status(tree, PHASE)
    assert (
        r.status == "passed"
        and r.route == ""
        and r.next_command == ""
        and r.next_action == "Verification passed — continue."
    )


async def test_missing_unparseable_and_absent_directory(tmp_path: Path) -> None:
    tree = tree_with(tmp_path, {"03-01-PLAN.md": plan_text()})
    assert (await read_verification_status(tree, PHASE)).status == "missing"
    write(tmp_path, f"{PHASE}/03-VERIFICATION.md", "---\n- a\n- b: [\n---\n")
    r = await read_verification_status(tree, PHASE)
    assert r.status == "unparseable" and "YAML" in r.next_action and r.route == ""
    gone = await read_verification_status(tree, ".planning/phases/09-nope")
    assert (
        gone.status == "phase_dir_not_found"
        and gone.route == ""
        and gone.message
        and "09-nope" in gone.message
    )
    write(tmp_path, f"{PHASE}/03-VERIFICATION.md", "---\nstatus:\n---\n")
    assert (await read_verification_status(tree, PHASE)).status == "missing"


async def test_an_out_of_set_status_raises_before_anything_else(tmp_path: Path) -> None:
    tree = tree_with(tmp_path, {"03-VERIFICATION.md": verification_text("verified")})
    with pytest.raises(VerificationStatusError):
        await read_verification_status(tree, PHASE)


async def test_completion_is_exactly_a_passing_report(tmp_path: Path) -> None:
    tree = tree_with(tmp_path, {"03-VERIFICATION.md": verification_text("passed")})
    assert (await is_phase_complete(tree, PHASE)).complete
    write(tmp_path, f"{PHASE}/03-VERIFICATION.md", verification_text("gaps_found"))
    assert not (await is_phase_complete(tree, PHASE)).complete
    write(tmp_path, f"{PHASE}/03-VERIFICATION.md", verification_text("verified"))
    c = await is_phase_complete(tree, PHASE)  # no throw: the out-of-set projection
    assert not c.complete and c.verification.status is None and c.status_error and not c.readable


async def test_a_ticked_roadmap_checkbox_is_not_completion(tmp_path: Path) -> None:
    write(tmp_path, ".planning/ROADMAP.md", "- [x] **Phase 3: Auth**\n")
    tree = tree_with(tmp_path, {"03-01-PLAN.md": plan_text(), "03-01-SUMMARY.md": summary_text()})
    assert not (await is_phase_complete(tree, PHASE)).complete


async def test_a_phase_with_zero_plans_and_a_passing_report_is_complete(tmp_path: Path) -> None:  # #3168
    tree = tree_with(tmp_path, {"03-VERIFICATION.md": verification_text("passed")})
    assert (await phase_status(tree, PHASE)).status == "COMPLETE"


async def test_a_fingerprint_that_is_malformed_reads_stale_and_a_good_one_is_flagged(tmp_path: Path) -> None:
    tree = tree_with(
        tmp_path,
        {"03-VERIFICATION.md": verification_text("passed", 'covered_files: []\ncovered_digest: ""\n')},
    )
    assert (await read_verification_status(tree, PHASE)).status == "stale"
    write(
        tmp_path,
        f"{PHASE}/03-VERIFICATION.md",
        verification_text("passed", 'covered_files:\n  - a.py\ncovered_digest: "v4:sha256:abc"\n'),
    )
    r = await read_verification_status(tree, PHASE)
    assert r.status == "passed" and r.stale_check_indeterminate  # upstream's "could not look" flag


async def test_the_ladder_on_disk(tmp_path: Path) -> None:
    tree = tree_with(tmp_path, {})
    write(tmp_path, f"{PHASE}/.gitkeep", "")
    assert (await phase_status(tree, PHASE)).status == "NOT_STARTED"
    write(tmp_path, f"{PHASE}/03-01-PLAN.md", plan_text())
    write(tmp_path, f"{PHASE}/03-02-PLAN.md", plan_text(plan="02"))
    assert (await phase_status(tree, PHASE)).status == "PLANNED"
    write(tmp_path, f"{PHASE}/03-01-SUMMARY.md", summary_text())
    assert (await phase_status(tree, PHASE)).status == "IN_PROGRESS"
    write(tmp_path, f"{PHASE}/03-02-SUMMARY.md", summary_text(plan="02"))
    assert (await phase_status(tree, PHASE)).status == "EXECUTED"
    write(tmp_path, f"{PHASE}/03-VERIFICATION.md", verification_text("human_needed"))
    assert (await phase_status(tree, PHASE)).status == "NEEDS_REVIEW"
    write(tmp_path, f"{PHASE}/03-VERIFICATION.md", verification_text("passed"))
    assert (await phase_status(tree, PHASE)).status == "COMPLETE"


def test_ladder_facts_and_projections() -> None:
    f = phase_status_from_facts
    assert f(plan_count=0, summary_count=0, complete=True, verification_status="passed") == "COMPLETE"
    assert f(plan_count=2, summary_count=2, complete=False, verification_status="gaps_found") == "EXECUTED"
    assert f(plan_count=2, summary_count=2, complete=False, verification_status="stale") == "EXECUTED"
    assert (
        fold_phase_statuses("PLANNED", "COMPLETE") == "COMPLETE"
        and fold_phase_statuses("EXECUTED", "PLANNED") == "EXECUTED"
    )
    assert to_wire_status("PLANNED") == "in_progress" and to_wire_status("NOT_STARTED") == "pending"
    assert (
        to_roadmap_status_cell("EXECUTED") == "In Progress" and to_roadmap_status_cell("PLANNED") == "Planned"
    )
    assert to_disk_status("NOT_STARTED", has_research=True, has_context=True) == "researched"
    assert to_disk_status("NOT_STARTED", has_research=False, has_context=True) == "discussed"
    assert (
        to_completion_status("NEEDS_REVIEW") == "executed"
        and to_progress_status("PLANNED", has_research=False) == "in_progress"
    )
    assert (
        to_display_label("NOT_STARTED") == "Not Started"
        and to_display_label("NOT_STARTED", "Pending") == "Pending"
    )
    with pytest.raises(TypeError):
        to_wire_status("DONE")  # type: ignore[arg-type]


def test_status_cells() -> None:
    assert (
        parse_roadmap_status_cell("Complete (2026-01-01)") == "complete"
        and parse_roadmap_status_cell("Completed") == "pending"
    )
    assert (
        parse_roadmap_status_cell("in   progress") == "in_progress"
        and parse_roadmap_status_cell("Deferred") == "pending"
    )
    assert (
        match_roadmap_status_cell("Planned: waiting") == ("Planned", "Planned")
        and match_roadmap_status_cell(None) is None
    )
    for status in (
        "COMPLETE",
        "PLANNED",
        "NOT_STARTED",
        "IN_PROGRESS",
    ):  # the cell is the inverse of the wire status
        assert parse_roadmap_status_cell(to_roadmap_status_cell(status)) == to_wire_status(status)  # type: ignore[arg-type]


def test_percent_and_bar() -> None:
    assert clamp_percent(1, 3) == 33 and clamp_percent(5, 3) == 100 and clamp_percent(1, 0) == 0
    assert (
        render_progress_bar(100, 10) == "█" * 10 and render_progress_bar(97, 10) == "█" * 9 + "░"
    )  # a full bar is reserved for 100
    assert render_progress_bar(None, 5) == "░" * 5 and render_progress_bar(150, 5) == "█" * 5


def test_artifact_resolution_prefers_the_phase_token_and_ignores_strays() -> None:
    entries = ["03-CORRECTION-VERIFICATION.md", "03-VERIFICATION.md", "04-VERIFICATION.md"]
    assert (
        resolve_verification_file(entries, phase_token="03", phase_dir_name="03-auth") == "03-VERIFICATION.md"
    )
    assert (
        resolve_verification_file(["04-VERIFICATION.md"], phase_token="03", phase_dir_name="03-auth") is None
    )
    assert resolve_verification_file(["VERIFICATION.md"], allow_bare=True) == "VERIFICATION.md"
    assert (
        resolve_uat_file(["03-UAT.md", "04-UAT.md"], phase_dir_name="03-auth", phase_token="03")
        == "03-UAT.md"
    )
    assert scope_to_phase(["01-UAT.md", "CK-01-UAT.md", "02-UAT.md"], "CK-01-foundation") == [
        "01-UAT.md",
        "CK-01-UAT.md",
    ]
