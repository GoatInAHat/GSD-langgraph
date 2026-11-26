"""Phases on disk: find, decimal insertion, the completion transaction, milestone archive, sub-repos."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from gsd_langgraph.planning.frontmatter import extract_frontmatter
from gsd_langgraph.planning.milestone import MilestoneError, complete_milestone, milestone_phase_dirs
from gsd_langgraph.planning.phase import (
    PhaseCompleteRefused,
    add_phase_to_roadmap,
    complete_phase,
    describe_goal_shaped_title,
    find_phase,
    insert_phase_after,
    next_decimal_phase,
)
from gsd_langgraph.planning.roadmap import parse_roadmap
from gsd_langgraph.planning.subrepos import apply_sub_repos, detect_sub_repos
from gsd_langgraph.planning.tree import PlanningTree
from gsd_langgraph.workspace.local import LocalWorkspace

from .conftest import summary_text, verification_text, write

P1 = ".planning/phases/01-foundation"


def finish_phase_one(root: Path, *, verification: str | None = "passed") -> None:
    for plan in ("01", "02"):
        write(root, f"{P1}/01-{plan}-SUMMARY.md", summary_text(plan=plan))
    if verification:
        write(root, f"{P1}/01-VERIFICATION.md", verification_text(verification))


async def test_find_phase_reports_plans_summaries_and_artifacts(project: tuple[Path, PlanningTree]) -> None:
    root, tree = project
    write(root, f"{P1}/01-CONTEXT.md", "x")
    write(root, f"{P1}/01-01-SUMMARY.md", summary_text())
    info = await find_phase(tree, "1")
    assert (
        info.found
        and info.directory == P1
        and info.phase_number == "01"
        and info.has_context
        and not info.has_research
    )
    assert info.plans == ["01-01-PLAN.md", "01-02-PLAN.md"] and info.incomplete_plans == ["01-02-PLAN.md"]
    assert (await find_phase(tree, "7")).found is False
    write(root, ".planning/phases/01-other/x.md", "x")
    assert (await find_phase(tree, "1")).ambiguous_matches == ["01-foundation", "01-other"]


async def test_next_decimal_scans_directories_and_roadmap(project: tuple[Path, PlanningTree]) -> None:
    root, tree = project
    assert (await next_decimal_phase(tree, "1"))["next"] == "01.1"
    write(root, ".planning/phases/01.1-hotfix/x.md", "x")
    write(
        root, ".planning/ROADMAP.md", (root / ".planning/ROADMAP.md").read_text() + "\n### Phase 1.3: Later\n"
    )
    r = await next_decimal_phase(tree, "1")
    assert r["next"] == "01.4" and r["existing"] == ["01.1", "01.3"] and r["found"] is True


async def test_complete_refuses_unsummarized_plans_and_changes_nothing(
    project: tuple[Path, PlanningTree],
) -> None:
    root, tree = project
    write(root, f"{P1}/01-01-SUMMARY.md", summary_text())
    write(root, f"{P1}/01-VERIFICATION.md", verification_text("passed"))
    before = {
        p: (root / p).read_text()
        for p in (".planning/ROADMAP.md", ".planning/REQUIREMENTS.md", ".planning/STATE.md")
    }
    with pytest.raises(PhaseCompleteRefused) as err:
        await complete_phase(tree, "1", today="2026-05-05")
    assert (
        err.value.reason == "plan_coverage_incomplete"
        and "01-02-PLAN.md" in str(err.value)
        and "#2648" in str(err.value)
    )
    assert {p: (root / p).read_text() for p in before} == before


async def test_a_superseded_plan_does_not_block_completion(project: tuple[Path, PlanningTree]) -> None:
    root, tree = project
    write(root, f"{P1}/01-02-PLAN.md", "---\nstatus: superseded\n---\n")
    write(root, f"{P1}/01-01-SUMMARY.md", summary_text())
    write(root, f"{P1}/01-VERIFICATION.md", verification_text("passed"))
    r = await complete_phase(tree, "1", today="2026-05-05")
    assert r.plans_executed == "1/1"


@pytest.mark.parametrize(
    "status,expect",
    [
        ("gaps_found", "/gsd-plan-phase 01 --gaps"),
        ("human_needed", "/gsd-verify-work 01"),
        (None, "/gsd-execute-phase 01"),
    ],
)
async def test_complete_refuses_without_a_passing_report(
    project: tuple[Path, PlanningTree], status: str | None, expect: str
) -> None:
    root, tree = project
    finish_phase_one(root, verification=status)
    with pytest.raises(PhaseCompleteRefused) as err:
        await complete_phase(tree, "1", today="2026-05-05")
    assert (
        err.value.reason == "verification_incomplete"
        and err.value.next_command == expect
        and f"Next: {expect}" in str(err.value)
    )


async def test_the_completion_transaction(project: tuple[Path, PlanningTree]) -> None:
    root, tree = project
    finish_phase_one(root)
    r = await complete_phase(tree, "1", today="2026-05-05")
    assert (
        r.completed_phase == "1" and r.plans_executed == "2/2" and r.next_phase == "2" and not r.is_last_phase
    )
    assert r.roadmap_updated and r.requirements_updated and r.state_updated
    roadmap = (root / ".planning/ROADMAP.md").read_text()
    assert "- [x] **Phase 1: Foundation** - base (completed 2026-05-05)" in roadmap
    assert "| 1. Foundation | 2/2 | Complete    | 2026-05-05 |" in roadmap
    assert (
        "**Plans**: 2/2 plans complete" in roadmap
        and "- [x] 01-01: first plan" in roadmap
        and "- [x] 01-02: second plan" in roadmap
    )
    assert "- [ ] **Phase 2: Auth**" in roadmap
    reqs = (root / ".planning/REQUIREMENTS.md").read_text()
    assert (
        "- [x] **REQ-01**" in reqs
        and "| REQ-02 | Phase 1 | Complete |" in reqs
        and "- [ ] **REQ-03**" in reqs
    )
    state = (root / ".planning/STATE.md").read_text()
    assert (
        "Phase: 2 of 3" in state
        and "Status: Ready to plan" in state
        and extract_frontmatter(state)["status"] == "planning"
    )
    assert "Last activity: 2026-05-05 — Phase 1 complete, transitioned to Phase 2" in state


async def test_completion_is_idempotent(project: tuple[Path, PlanningTree]) -> None:
    root, tree = project
    finish_phase_one(root)
    await complete_phase(tree, "1", today="2026-05-05")
    snapshot = {
        p: (root / p).read_text()
        for p in (".planning/ROADMAP.md", ".planning/REQUIREMENTS.md", ".planning/STATE.md")
    }
    again = await complete_phase(tree, "1", today="2026-06-06")
    assert not again.roadmap_updated and not again.requirements_updated and not again.state_updated
    assert {
        p: (root / p).read_text() for p in snapshot
    } == snapshot  # a second completion rewrites nothing, not even the date


async def test_dry_run_computes_without_writing(project: tuple[Path, PlanningTree]) -> None:
    root, tree = project
    finish_phase_one(root)
    before = (root / ".planning/ROADMAP.md").read_text()
    r = await complete_phase(tree, "1", today="2026-05-05", apply=False)
    assert (root / ".planning/ROADMAP.md").read_text() == before and ".planning/ROADMAP.md" in r.writes


async def test_the_last_phase_ends_the_milestone_position(project: tuple[Path, PlanningTree]) -> None:
    root, tree = project
    write(
        root,
        ".planning/ROADMAP.md",
        "- [x] **Phase 1: Foundation**\n\n### Phase 1: Foundation\n**Goal**: g\n**Requirements**: [REQ-01]\n\n## Progress\n\n| Phase | Plans Complete | Status | Completed |\n|---|---|---|---|\n| 1. Foundation | 0/2 | Planned | - |\n",
    )
    finish_phase_one(root)
    r = await complete_phase(tree, "1", today="2026-05-05")
    assert r.is_last_phase and r.next_phase is None
    assert "Status: All phases complete" in (root / ".planning/STATE.md").read_text()


async def test_completion_warnings(project: tuple[Path, PlanningTree]) -> None:
    root, tree = project
    finish_phase_one(root)
    write(root, f"{P1}/01-UAT.md", "---\nstatus: partial\n---\n\n### 1. A\nresult: pending\n")
    write(root, f"{P1}/01-01-SUMMARY.md", summary_text(body="Created: `src/missing/file.py`\n"))
    r = await complete_phase(tree, "1", today="2026-05-05")
    assert (
        "01-UAT.md: has pending tests" in r.warnings
        and "01-UAT.md: testing incomplete (partial)" in r.warnings
    )


async def test_add_and_insert_phase(project: tuple[Path, PlanningTree]) -> None:
    root, tree = project
    added = await add_phase_to_roadmap(tree, "Reporting")
    assert (
        added.phase_number == "4"
        and added.directory == ".planning/phases/04-reporting"
        and (root / added.directory / ".gitkeep").exists()
    )
    ins = await insert_phase_after(tree, "2", "Urgent auth fix")
    assert ins.phase_number == "02.1" and ins.directory.endswith("02.1-urgent-auth-fix")
    numbers = [p.number for p in parse_roadmap((root / ".planning/ROADMAP.md").read_text()).phases]
    assert numbers == ["1", "2", "2.1", "3", "4"]
    assert (
        describe_goal_shaped_title("x" * 90)
        and describe_goal_shaped_title("Fix it. Then ship it.")
        and describe_goal_shaped_title("Short") is None
    )


# -- milestone ---------------------------------------------------------------------------------


async def test_milestone_dry_run_then_confirmed_archive(project: tuple[Path, PlanningTree]) -> None:
    root, tree = project
    write(
        root,
        ".planning/ROADMAP.md",
        "- [x] **Phase 1: Foundation**\n\n### Phase 1: Foundation\n**Goal**: g\n",
    )
    finish_phase_one(root)
    write(root, f"{P1}/01-01-SUMMARY.md", "---\nphase: 01\none-liner: Built the base\n---\n\n**Tasks:** 3\n")
    write(root, ".planning/v1.0-MILESTONE-AUDIT.md", "---\nstatus: passed\n---\n")
    dry = await complete_milestone(tree, "v1.0", dry_run=True, today="2026-07-07")
    assert (
        dry.dry_run
        and dry.would_archive_phases == ["01-foundation"]
        and dry.stats.phases == 1
        and dry.stats.plans == 2
        and dry.accomplishments == ["Built the base", "One liner"]
    )
    assert (root / P1).exists()
    with pytest.raises(MilestoneError, match="irreversible"):
        await complete_milestone(tree, "v1.0")
    done = await complete_milestone(tree, "v1.0", name="MVP", confirm=True, today="2026-07-07")
    assert done.archived == {"roadmap": True, "requirements": True, "audit": True, "phases": True}
    assert (root / ".planning/milestones/v1.0-ROADMAP.md").exists() and (
        root / ".planning/milestones/v1.0-phases/01-foundation/01-01-PLAN.md"
    ).exists()
    assert (
        not (root / P1 / "01-01-PLAN.md").exists()
        and not (root / ".planning/v1.0-MILESTONE-AUDIT.md").exists()
    )
    archive = (root / ".planning/milestones/v1.0-REQUIREMENTS.md").read_text()
    assert archive.startswith(
        "# Requirements Archive: v1.0 MVP\n\n**Archived:** 2026-07-07\n**Status:** SHIPPED"
    )
    ms = (root / ".planning/MILESTONES.md").read_text()
    assert (
        ms.startswith("# Milestones\n\n## v1.0 MVP (Shipped: 2026-07-07)")
        and "**Phases completed:** 1 phases, 2 plans, 3 tasks" in ms
        and "- Built the base" in ms
    )
    assert "Status: v1.0 milestone complete" in (root / ".planning/STATE.md").read_text()
    # a second milestone entry goes above the first, under the header
    await complete_milestone(tree, "v1.1", confirm=True, force=True, archive_phases=False, today="2026-08-08")
    assert (root / ".planning/MILESTONES.md").read_text().index("v1.1") < (
        root / ".planning/MILESTONES.md"
    ).read_text().index("v1.0 MVP")


async def test_milestone_refuses_unstarted_phases_unless_forced(project: tuple[Path, PlanningTree]) -> None:
    _root, tree = project
    with pytest.raises(MilestoneError, match="unstarted phase"):
        await complete_milestone(tree, "v1.0", confirm=True)
    r = await complete_milestone(
        tree, "v1.0", confirm=True, force=True, archive_phases=False, today="2026-07-07"
    )
    assert r.archived.get("roadmap")


@pytest.mark.parametrize("version", ["", "../x", "v1/0", "v 1"])
async def test_milestone_version_labels_are_validated(
    project: tuple[Path, PlanningTree], version: str
) -> None:
    with pytest.raises(MilestoneError):
        await complete_milestone(project[1], version, confirm=True)


async def test_milestone_phase_dirs_follow_the_roadmap_window(project: tuple[Path, PlanningTree]) -> None:
    root, tree = project
    write(root, ".planning/phases/02-auth/x.md", "x")
    assert await milestone_phase_dirs(tree, "v1.0") == ["01-foundation", "02-auth"]


# -- sub-repos -----------------------------------------------------------------------------------


async def test_detect_sub_repos(tmp_path: Path) -> None:
    for name in ("api", "web", ".hidden", "node_modules", "docs"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "file.txt").write_text("x")
    for name in ("api", "web", ".hidden", "node_modules"):
        subprocess.run(["git", "init", "-q", str(tmp_path / name)], check=True)
    assert await detect_sub_repos(LocalWorkspace(tmp_path)) == ["api", "web"]


def test_sub_repos_force_commit_docs_off_and_ignore_planning() -> None:
    config, ignore = apply_sub_repos(["api", "web"], "node_modules\n")
    assert (
        config == {"planning.sub_repos": ["api", "web"], "planning.commit_docs": False}
        and ignore == "node_modules\n.planning/\n"
    )
    _, again = apply_sub_repos(["api"], ignore)
    assert again == ignore
