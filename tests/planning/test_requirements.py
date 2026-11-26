"""REQUIREMENTS: completion, the revert rule of execute-phase-requirement-revert, ready ids."""

from __future__ import annotations

from gsd_langgraph.planning.requirements import (
    body_requirement_ids,
    mark_requirements_complete,
    parse_req_ids,
    ready_requirement_ids,
    revert_phase_requirements,
    traceability_req_ids,
    traceability_row_exists,
)

from .conftest import REQUIREMENTS, template_block


def test_id_list_forms() -> None:
    assert parse_req_ids("REQ-01,REQ-02") == ["REQ-01", "REQ-02"]
    assert parse_req_ids(["[REQ-01", "REQ-02]"]) == ["REQ-01", "REQ-02"]


def test_mark_complete_flips_the_box_and_the_row_together() -> None:
    r = mark_requirements_complete(REQUIREMENTS, ["REQ-01", "REQ-03", "NOPE-9"])
    assert r.marked_complete == ["REQ-01", "REQ-03"] and r.not_found == ["NOPE-9"] and r.updated
    assert "- [x] **REQ-01**" in r.content and "| REQ-01 | Phase 1 | Complete |" in r.content
    assert "- [ ] **REQ-02**" in r.content and "| REQ-02 | Phase 1 | Pending |" in r.content
    again = mark_requirements_complete(r.content, ["REQ-01"])
    assert again.already_complete == ["REQ-01"] and not again.updated and again.content == r.content


def test_mark_complete_undoes_the_box_when_the_row_would_not_change() -> None:
    odd = REQUIREMENTS.replace("| REQ-01 | Phase 1 | Pending |", "| REQ-01 | Phase 1 | Blocked |")
    r = mark_requirements_complete(odd, ["REQ-01"])
    assert (
        "- [ ] **REQ-01**" in r.content and "REQ-01" not in r.marked_complete
    )  # the two surfaces never disagree


def test_the_upstream_template_roundtrips() -> None:
    t = template_block("requirements.md")
    r = mark_requirements_complete(t, ["AUTH-01"])
    assert r.marked_complete == ["AUTH-01"] and "| AUTH-01 | Phase 1 | Complete |" in r.content


def test_revert_touches_only_this_phases_ids() -> None:
    done = mark_requirements_complete(REQUIREMENTS, ["REQ-01", "REQ-02", "REQ-03"]).content
    r = revert_phase_requirements(done, ["REQ-01", "REQ-02"])
    assert r.reverted == ["REQ-01", "REQ-02"] and r.total == 2
    assert "- [ ] **REQ-01**" in r.content and "| REQ-01 | Phase 1 | Gaps Found |" in r.content
    assert (
        "- [x] **REQ-03**" in r.content and "| REQ-03 | Phase 2 | Complete |" in r.content
    )  # another phase's Complete row is never touched
    again = revert_phase_requirements(r.content, ["REQ-01", "REQ-04"])
    assert again.unchanged == ["REQ-01", "REQ-04"] and again.reverted == []


def test_a_gaps_found_row_completes_again() -> None:
    done = mark_requirements_complete(REQUIREMENTS, ["REQ-01"]).content
    gaps = revert_phase_requirements(done, ["REQ-01"]).content
    assert mark_requirements_complete(gaps, ["REQ-01"]).marked_complete == ["REQ-01"]


def test_ready_ids_wait_for_a_sibling_that_declares_the_same_id() -> None:
    plans = {
        "01-01-PLAN.md": "---\nrequirements: [REQ-01]\n---\n",
        "01-02-PLAN.md": "---\nrequirements: [REQ-01, REQ-02]\n---\n",
    }
    r = ready_requirement_ids("01-01-PLAN.md", ["REQ-01"], plans, summarized=set())
    assert r == {"ready": [], "blocked": ["REQ-01"]}
    assert ready_requirement_ids("01-01-PLAN.md", ["REQ-01"], plans, summarized={"01-02-PLAN.md"})[
        "ready"
    ] == ["REQ-01"]
    assert ready_requirement_ids("01-02-PLAN.md", ["REQ-02"], plans, summarized=set())["ready"] == ["REQ-02"]


def test_body_ids_skip_fences_and_deferred_sections() -> None:
    text = "## v1\n- [ ] **A-01**: x\n```\n**A-02**\n```\n## v2 Requirements (deferred)\n- **A-03**: later\n### Sub\n- **A-04**: later\n## Active\n- **A-05**: y\n"
    assert body_requirement_ids(text) == ["A-01", "A-05"]
    assert traceability_req_ids(REQUIREMENTS) == {"REQ-01", "REQ-02", "REQ-03", "REQ-04"}
    assert traceability_row_exists(REQUIREMENTS, "REQ-02") and not traceability_row_exists(
        REQUIREMENTS, "REQ-09"
    )
