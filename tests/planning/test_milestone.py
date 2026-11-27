"""Milestones: the newest shipped entry of MILESTONES.md and whether a milestone is archived."""

from __future__ import annotations

from pathlib import Path

from gsd_langgraph.planning.milestone import latest_completed_milestone, milestone_archived
from gsd_langgraph.planning.tree import PlanningTree

from .conftest import write

MILESTONES = (
    "# Milestones\n\n## v1.1 Albums (Shipped: 2026-02-01)\n\n**Phases completed:** 1 phases\n\n---\n\n"
    "## v1.0 Photo Renamer (Shipped: 2026-01-03)\n\n**Phases completed:** 2 phases\n\n---\n\n"
)


async def test_the_newest_shipped_entry_is_the_latest_completed_milestone(
    project: tuple[Path, PlanningTree],
) -> None:
    root, tree = project
    assert await latest_completed_milestone(tree) is None
    write(root, ".planning/MILESTONES.md", MILESTONES)
    assert await latest_completed_milestone(tree) == ("v1.1", "Albums")


async def test_a_milestone_is_archived_by_its_archived_roadmap_or_as_the_newest_shipped_entry(
    project: tuple[Path, PlanningTree],
) -> None:
    root, tree = project
    assert not await milestone_archived(tree, "v1.0")
    write(root, ".planning/milestones/v1.0-ROADMAP.md", "# archived\n")
    assert await milestone_archived(tree, "1.0") and await milestone_archived(tree, "v1.0")
    assert not await milestone_archived(tree, "v1.1")
    write(root, ".planning/MILESTONES.md", MILESTONES)
    assert await milestone_archived(tree, "v1.1")
    assert not await milestone_archived(tree, "v1.2")
