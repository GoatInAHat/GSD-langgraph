"""STATE.md: body fields, status normalisation, transitions, Deferred Verification and Needs Human."""

from __future__ import annotations

import pytest

from gsd_langgraph.planning.frontmatter import extract_frontmatter
from gsd_langgraph.planning.state import (
    STATE_FIELD_SCHEMA,
    begin_phase,
    complete_phase,
    is_state_past_phase,
    is_unfilled_field_value,
    normalize_state_status,
    parse_deferred_verification,
    parse_needs_human,
    planned_phase,
    record_deferred_verification,
    record_needs_human,
    state_extract_field,
    state_replace_field,
    sync_state_frontmatter,
)

from .conftest import STATE, template_block


def test_fields_read_in_bold_plain_and_table_forms() -> None:
    text = "**Core value:** thing\nStatus: Planning\n| Field | Value |\n|---|---|\n| Stopped At | nowhere |\n"
    assert state_extract_field(text, "Core value") == "thing"
    assert state_extract_field(text, "status") == "Planning"
    assert state_extract_field(text, "Stopped At") == "nowhere"
    assert state_extract_field(text, "Missing") is None


def test_replace_changes_only_the_value() -> None:
    text = "# T\n\n**Status:** old\nStatus: plain\n"
    out = state_replace_field(text, "Status", "new")
    assert out == "# T\n\n**Status:** new\nStatus: plain\n"
    assert (
        state_replace_field("| Field | Value |\n|---|---|\n| Stopped At | x |\n", "Stopped At", "y")
        == "| Field | Value |\n|---|---|\n| Stopped At | y |\n"
    )
    assert (
        state_replace_field(text, "Status", "a\nb") is None and state_replace_field(text, "Nope", "x") is None
    )


def test_unfilled_values() -> None:
    assert is_unfilled_field_value("[date]") and is_unfilled_field_value("") and is_unfilled_field_value(None)
    assert not is_unfilled_field_value("Planning")


@pytest.mark.parametrize(
    "raw,token",
    [
        ("Ready to execute", "executing"),
        ("Executing Phase 5", "executing"),
        ("Phase 3 complete", "completed"),
        ("v1.0 milestone complete", "completed"),
        ("Complete ✓", "completed"),
        ("Phase complete — ready for verification", "verifying"),
        ("Complete but needs manual QA", "Complete but needs manual QA"),
        ("Executing Phase 5 — final stretch", "Executing Phase 5 — final stretch"),
        (None, "unknown"),
    ],
)
def test_status_normalisation_is_anchored(raw: str | None, token: str) -> None:
    assert normalize_state_status(raw) == token


def test_paused_at_wins() -> None:
    assert normalize_state_status("Executing", "2026-01-01") == "paused"


def test_the_schema_lists_the_mirrored_keys() -> None:
    assert STATE_FIELD_SCHEMA["status"].enum and "executing" in STATE_FIELD_SCHEMA["status"].enum
    assert STATE_FIELD_SCHEMA["progress.percent"].type == "number" and STATE_FIELD_SCHEMA[
        "current_plan"
    ].body_source == ("Current Plan",)


def test_begin_phase_marks_executing_and_resumes() -> None:
    template = template_block("state.md")
    t = begin_phase(template, phase="3", name="Auth", plan_count=4, today="2026-02-02")
    assert (
        "Phase: 3 (Auth) — EXECUTING" in t.content
        and "Plan: 1 of 4" in t.content
        and "Status: Executing Phase 3" in t.content
    )
    assert "Current Position" in t.updated
    again = begin_phase(t.content, phase="3", name="Auth", plan_count=4, today="2026-02-03")
    assert (
        "Last activity: 2026-02-03 — Phase 3 execution resumed (wave continue)" in again.content
    )  # a resume touches the last-activity line only
    assert "Plan: 1 of 4" in again.content


def test_planned_phase_sets_ready_to_execute() -> None:
    t = planned_phase(STATE, phase="1", name="Foundation", plan_count=2, today="2026-02-02")
    assert "Status: Ready to execute" in t.content and "Plan: 0 of 2" in t.content
    assert (
        extract_frontmatter(t.content)["status"] == "executing"
    )  # "Ready to execute" normalises to executing


def test_complete_phase_moves_to_the_next_phase() -> None:
    t = complete_phase(
        STATE, phase="1", next_phase="2", next_phase_name="Auth", is_last_phase=False, today="2026-03-03"
    )
    assert (
        "Phase: 2 of 3 (Auth)" in t.content
        and "Status: Ready to plan" in t.content
        and "Plan: Not started" in t.content
    )
    assert "Stopped at: Phase 1 complete, ready to plan Phase 2" in t.content
    assert "Last activity: 2026-03-03 — Phase 1 complete, transitioned to Phase 2" in t.content
    fm = extract_frontmatter(t.content)
    assert fm["status"] == "planning" and fm["current_phase"] == "2"
    assert is_state_past_phase(t.content, "1") and not is_state_past_phase(t.content, "2")


def test_complete_the_last_phase() -> None:
    t = complete_phase(
        STATE, phase="3", next_phase=None, next_phase_name=None, is_last_phase=True, today="2026-03-03"
    )
    assert (
        "Status: All phases complete" in t.content and extract_frontmatter(t.content)["status"] == "completed"
    )


def test_next_phase_disk_wording() -> None:
    t = complete_phase(
        STATE,
        phase="1",
        next_phase="2",
        next_phase_name=None,
        is_last_phase=False,
        next_phase_status="IN_PROGRESS",
        next_phase_plan_count=3,
        next_phase_summary_count=1,
        today="d",
    )
    assert "Status: Ready to execute" in t.content and "Plan: 2" in t.content
    t = complete_phase(
        STATE,
        phase="1",
        next_phase="2",
        next_phase_name=None,
        is_last_phase=False,
        next_phase_status="EXECUTED",
        next_phase_plan_count=3,
        today="d",
    )
    assert "Phase complete — ready for verification" in t.content


def test_progress_counters_follow_the_roadmap_and_never_lower() -> None:
    state = STATE + "\n**Completed Phases:** 1\n**Total Phases:** 3\n**Progress:** 33%\n"
    t = complete_phase(
        state,
        phase="2",
        next_phase="3",
        next_phase_name="B",
        is_last_phase=False,
        roadmap_progress=(2, 3),
        today="d",
    )
    assert "**Completed Phases:** 2" in t.content and "**Progress:** 67%" in t.content
    lowered = complete_phase(
        state,
        phase="2",
        next_phase="3",
        next_phase_name="B",
        is_last_phase=False,
        roadmap_progress=(0, 3),
        today="d",
    )
    assert "**Completed Phases:** 1" in lowered.content


def test_sync_creates_a_frontmatter_block() -> None:
    out = sync_state_frontmatter(
        "# State\n\n**Status:** Planning\n**Current Phase:** 4\n", now="2026-01-01T00:00:00.000Z"
    )
    fm = extract_frontmatter(out)
    assert (
        fm["status"] == "planning"
        and fm["current_phase"] == "4"
        and fm["last_updated"] == "2026-01-01T00:00:00.000Z"
    )


def test_deferred_verification_and_needs_human_sections() -> None:
    state = STATE
    state = record_deferred_verification(state, "3", "verification_deferred_human")
    state = record_deferred_verification(state, "5", "verification_deferred_gaps")
    state = record_deferred_verification(
        state, "3", "verification_deferred_gaps"
    )  # updates the row, never duplicates it
    assert parse_deferred_verification(state) == {
        "3": "/gsd:plan-phase 3 --gaps",
        "5": "/gsd:plan-phase 5 --gaps",
    }
    assert state.count("## Deferred Verification") == 1 and "| Phase | State | Resume |" in state
    state = record_needs_human(state, "4")
    rows = parse_needs_human(state)
    assert [(r.phase, r.state, r.resume) for r in rows] == [
        ("4", "needs_human", "resolve blocker, then /gsd:autonomous --from 4")
    ]
    assert parse_deferred_verification(state)["5"].endswith("--gaps")  # the other section is untouched
    with pytest.raises(ValueError):
        record_deferred_verification(state, "1", "bogus")


def test_a_state_without_the_sections_has_no_deferred_phases() -> None:
    assert parse_deferred_verification(STATE) == {} and parse_needs_human(STATE) == []
