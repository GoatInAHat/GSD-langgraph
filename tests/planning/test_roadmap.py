"""ROADMAP: phases, checklist, progress table, Mode, analyze (the derived position), writers."""

from __future__ import annotations

from pathlib import Path

import pytest

from gsd_langgraph.planning.roadmap import (
    add_phase,
    analyze_roadmap,
    current_milestone_scope,
    derive_progress_from_roadmap,
    extract_phase_field_multiline,
    get_roadmap_phase_section,
    insert_phase,
    is_closed_milestone_block,
    next_incomplete_phase,
    parse_checklist,
    parse_phase_sections,
    parse_roadmap,
    phase_display_name,
    phase_mode,
    requirements_line_warnings,
    update_plan_progress,
)
from gsd_langgraph.planning.tree import PlanningTree

from .conftest import ROADMAP, summary_text, template_block, verification_text, write


def test_the_upstream_template_parses() -> None:
    roadmap = parse_roadmap(template_block("roadmap.md"))
    numbers = [p.number for p in roadmap.phases]
    assert numbers == ["1", "2", "2.1", "3", "4"]
    p1, p21 = roadmap.phase("1"), roadmap.phase("2.1")
    assert p1 and p1.requirements == ["REQ-01", "REQ-02", "REQ-03"] and len(p1.success_criteria) == 3
    assert [x.id for x in p1.plans] == [
        "01-01",
        "01-02",
        "01-03",
    ] and p1.depends_on == "Nothing (first phase)"
    assert p21 and p21.inserted and p21.name == "Critical Fix" and p21.plans_field == "1 plan"
    assert len(roadmap.progress) == 4 and roadmap.progress[0].plans_complete == "0/3"


def test_mode_lines_and_fields() -> None:
    assert (
        phase_mode(ROADMAP, "2") == "mvp"
        and phase_mode(ROADMAP, "1") is None
        and phase_mode(ROADMAP, "9") is None
    )
    section = get_roadmap_phase_section(ROADMAP, "1")
    assert section and section.startswith("### Phase 1: Foundation") and "Phase 2" not in section
    assert (
        extract_phase_field_multiline("**Goal**: line one\n  line two\n\n**Next**: x", "Goal")
        == "line one line two"
    )
    assert extract_phase_field_multiline("**Goal**: ```\ncode", "Goal") is None


def test_a_phase_heading_in_a_fence_is_not_a_phase() -> None:
    text = "### Phase 1: Real\n**Goal**: g\n\n```\n### Phase 2: Fake\n```\n"
    assert [p.number for p in parse_phase_sections(text)] == ["1"]


def test_checklist_progress_and_sentinels() -> None:
    text = "- [x] **Phase 1: A** - done\n- [ ] **Phase 2: B**\n- [ ] **Phase 999.1: Backlog**\n- [ ] **Phase 0: Zero**\n"
    assert [(c.number, c.checked) for c in parse_checklist(text)] == [("1", True), ("2", False)]


def test_progress_derivation_counts_complete_rows_by_column_name() -> None:
    table = "| Phase | Plans Complete | Status | Completed |\n|---|---|---|---|\n| 1. A | 2/2 | Complete | 2026-01-01 |\n| 2. B | 1/3 | In progress | - |\n| 999.1 Backlog | 0/0 | Complete | - |\n"
    p = derive_progress_from_roadmap(table)
    assert (p.completed_phases, p.total_phases, p.total_plans) == (1, 2, 5)
    grouped = "| Milestone | Phase | Plans Complete | Status |\n|---|---|---|---|\n| v1.0 | 1. A | 2/2 | Complete |\n| v1.1 | 2. B | 0/1 | Planned |\n"
    assert derive_progress_from_roadmap(grouped, "v1.1").total_phases == 1
    assert derive_progress_from_roadmap(grouped, "v1.1").completed_phases is None
    assert derive_progress_from_roadmap("no table").total_phases is None


def test_closed_milestones_are_out_of_the_active_scope() -> None:
    text = (
        "# Roadmap\n\n<details>\n<summary>✅ v1.0 MVP (shipped 2026-01-01)</summary>\n\n### Phase 1: Old\n**Goal**: old\n\n</details>\n\n"
        "## v1.1 Next\n\n### Phase 2: New\n**Goal**: new\n"
    )
    assert [p.number for p in parse_roadmap(text).phases] == ["2"]
    assert is_closed_milestone_block("<details><summary>v1.0 complete</summary></details>")
    assert not is_closed_milestone_block("<details><summary>Notes</summary></details>")
    assert "Phase 1" not in current_milestone_scope(text)


def test_state_milestone_selects_the_section() -> None:
    text = "## ✅ v1.0 Old (shipped)\n\n### Phase 1: Old\n**Goal**: a\n\n## 🚧 v1.1 New\n\n### Phase 2: New\n**Goal**: b\n"
    assert [p.number for p in parse_roadmap(text).phases] == ["2"]
    assert [p.number for p in parse_roadmap(text, state_milestone="v1.0").phases] == ["1"]


def test_requirements_line_range_warning() -> None:
    assert requirements_line_warnings("3", "REQ-01 – REQ-05") != []
    assert requirements_line_warnings("3", "REQ-01, REQ-02") == []


def test_display_name_drops_the_inserted_marker() -> None:
    assert phase_display_name("### Phase 2.1: Fix (INSERTED)\n**Goal**: g\n", "2.1") == "Fix"
    assert phase_display_name(ROADMAP, "9") is None


async def test_analyze_derives_the_position_from_the_disk(project: tuple[Path, PlanningTree]) -> None:
    root, tree = project
    a = await analyze_roadmap(tree)
    assert [p.disk_status for p in a.phases] == ["planned", "no_directory", "no_directory"]
    assert a.current_phase == "1" and a.next_phase == "2" and a.phase_count == 3 and a.completed_phases == 0
    assert a.total_plans == 2 and a.total_summaries == 0 and a.progress_percent == 0
    assert a.phases[1].mode == "mvp" and next_incomplete_phase(a).number == "1"  # type: ignore[union-attr]
    write(root, ".planning/phases/01-foundation/01-01-SUMMARY.md", summary_text())
    a = await analyze_roadmap(tree)
    assert a.phases[0].disk_status == "partial" and a.progress_percent == 50


async def test_analyze_completes_a_phase_only_on_a_passing_verification(
    project: tuple[Path, PlanningTree],
) -> None:
    root, tree = project
    for plan in ("01", "02"):
        write(root, f".planning/phases/01-foundation/01-{plan}-SUMMARY.md", summary_text(plan=plan))
    assert (await analyze_roadmap(tree)).phases[0].disk_status == "executed"
    write(root, ".planning/phases/01-foundation/01-VERIFICATION.md", verification_text("human_needed"))
    assert (await analyze_roadmap(tree)).phases[0].disk_status == "executed"
    write(root, ".planning/phases/01-foundation/01-VERIFICATION.md", verification_text("passed"))
    a = await analyze_roadmap(tree)
    assert a.phases[0].disk_status == "complete" and a.completed_phases == 1 and a.next_phase == "2"
    # the checkbox disagrees with the disk: reported, not trusted
    assert a.checkbox_conflict == [
        {
            "number": "1",
            "roadmap_complete": False,
            "disk_status": "complete",
            "plan_count": 2,
            "summary_count": 2,
        }
    ]
    assert next_incomplete_phase(a).number == "2"  # type: ignore[union-attr]


async def test_analyze_carries_a_report_status_outside_the_closed_set(
    project: tuple[Path, PlanningTree],
) -> None:
    root, tree = project
    write(root, ".planning/phases/01-foundation/01-VERIFICATION.md", verification_text("verified"))
    a = await analyze_roadmap(tree)
    assert a.error and "outside the closed set" in a.error and a.phases[0].status_error


async def test_analyze_without_a_roadmap(tmp_path: Path) -> None:
    from gsd_langgraph.workspace.local import LocalWorkspace

    a = await analyze_roadmap(PlanningTree(LocalWorkspace(tmp_path)))
    assert a.error == "ROADMAP.md not found" and a.phases == []


async def test_analyze_synthesizes_checklist_only_roadmaps(tmp_path: Path) -> None:
    from gsd_langgraph.workspace.local import LocalWorkspace

    write(tmp_path, ".planning/ROADMAP.md", "- [x] **Phase 1: A**\n- [ ] **Phase 2: B**\n")
    a = await analyze_roadmap(PlanningTree(LocalWorkspace(tmp_path)))
    assert [(p.number, p.roadmap_complete) for p in a.phases] == [("1", True), ("2", False)]
    assert a.missing_phase_details == ["1", "2"]


def test_update_plan_progress_sets_the_row() -> None:
    out = update_plan_progress(ROADMAP, "1", 1, 2)
    assert "| 1. Foundation | 1/2 | In Progress | - |" in out
    done = update_plan_progress(ROADMAP, "1", 2, 2)
    assert "| 1. Foundation | 2/2 | Complete | - |" in done


def test_add_phase_appends_entry_section_and_row() -> None:
    out = add_phase(ROADMAP, 4, "Reporting")
    roadmap = parse_roadmap(out)
    p4 = roadmap.phase("4")
    assert p4 and p4.name == "Reporting" and p4.depends_on == "Phase 3" and not roadmap.checklist[-1].checked
    assert "| 4. Reporting | 0/0 | Not started | - |" in out and out.index("### Phase 4") < out.index(
        "## Progress"
    )


def test_insert_phase_places_a_decimal_after_its_parent() -> None:
    out = insert_phase(ROADMAP, "1", "1.1", "Urgent fix")
    roadmap = parse_roadmap(out)
    assert [p.number for p in roadmap.phases] == ["1", "1.1", "2", "3"]
    assert roadmap.phase("1.1").inserted and roadmap.phase("1.1").depends_on == "Phase 1"  # type: ignore[union-attr]
    with pytest.raises(ValueError):
        insert_phase(ROADMAP, "9", "9.1", "x")
