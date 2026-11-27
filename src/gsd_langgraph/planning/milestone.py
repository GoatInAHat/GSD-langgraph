"""Milestone archive: ``milestone complete``.

Port of upstream ``cmdMilestoneComplete``.  Completing a milestone archives ROADMAP.md and
REQUIREMENTS.md to ``.planning/milestones/<version>-*.md`` (the requirements with an archive
header), moves the audit file, prepends an entry to ``MILESTONES.md``, rewrites STATE.md to the
terminal ``<version> milestone complete`` and moves every phase directory of the milestone into
``.planning/milestones/<version>-phases/``.  It is irreversible and so needs ``confirm``; ``dry_run``
returns what would move.  Files are moved by copy and remove through the workspace, so directories
that hold non-text files are not moved faithfully (``Workspace.read_text`` reads text).
"""

from __future__ import annotations

import re
from datetime import date

from pydantic import BaseModel, Field

from gsd_langgraph.planning.frontmatter import extract_frontmatter
from gsd_langgraph.planning.phase_id import is_sentinel_phase_id, match_phase_dirs
from gsd_langgraph.planning.plans import scan_phase_plans
from gsd_langgraph.planning.roadmap import PHASE_HEADING_RE, current_milestone_scope, list_milestone_headings
from gsd_langgraph.planning.state import replace_body_fields, state_extract_field, sync_state_frontmatter
from gsd_langgraph.planning.summary import extract_one_liner_from_body
from gsd_langgraph.planning.tree import PlanningTree

ARCHIVE_VERSION_LABEL = re.compile(r"^[A-Za-z0-9._-]+$")


class MilestoneError(ValueError):
    """The milestone cannot be completed (invalid version, no confirmation, unstarted phases ...)."""


class MilestoneStats(BaseModel):
    """What the milestone holds."""

    phases: int = 0
    plans: int = 0
    tasks: int = 0


class MilestoneResult(BaseModel):
    """Outcome of :func:`complete_milestone` (also the dry-run report)."""

    version: str
    name: str
    date: str
    dry_run: bool = False
    stats: MilestoneStats = Field(default_factory=MilestoneStats)
    accomplishments: list[str] = Field(default_factory=list)
    would_archive_phases: list[str] = Field(default_factory=list)
    archived: dict[str, bool] = Field(default_factory=dict)
    milestones_updated: bool = False
    state_updated: bool = False


_SHIPPED_ENTRY = re.compile(r"^##\s+(v[\d.]+)\s+(.+?)\s+\(Shipped:", re.M)


def _version_label(version: str) -> str:
    return version if version.startswith("v") else f"v{version}"


async def latest_completed_milestone(tree: PlanningTree) -> tuple[str, str] | None:
    """The version and name of the newest shipped entry of MILESTONES.md (upstream ``getLatestCompletedMilestone``)."""
    content = await tree.read_planning("MILESTONES.md")
    if content is None:
        return None
    m = _SHIPPED_ENTRY.search(content)
    return (m.group(1), m.group(2).strip()) if m else None


async def milestone_archived(tree: PlanningTree, version: str) -> bool:
    """Whether ``version`` was completed: its roadmap is archived, or MILESTONES.md's newest entry shipped it."""
    label = _version_label(version)
    if await tree.exists(tree.path("milestones", f"{label}-ROADMAP.md")):
        return True
    latest = await latest_completed_milestone(tree)
    return latest is not None and latest[0].lower() == label.lower()


async def milestone_info(tree: PlanningTree, version: str | None = None) -> tuple[str | None, str | None]:
    """The version label and name of the milestone, from the argument, STATE.md or the open ROADMAP milestone."""
    name: str | None = None
    state = await tree.read_planning("STATE.md")
    fm = extract_frontmatter(state) if state else {}
    if version is None:
        raw = fm.get("milestone")
        version = str(raw) if raw else None
        name = str(fm["milestone_name"]) if fm.get("milestone_name") else None
    elif str(fm.get("milestone") or "") == version and fm.get("milestone_name"):
        name = str(fm["milestone_name"])
    roadmap = await tree.read_planning("ROADMAP.md") or ""
    headings = list_milestone_headings(roadmap)
    if version is None:
        open_ones = [h for h in headings if h["version"] and h["closed"] == "false"]
        if open_ones:
            version = open_ones[0]["version"]
    if version is None:
        return None, None
    version = _version_label(str(version))
    if name is None:
        for h in headings:
            if h["version"].lower() == version.lower():
                name = (
                    re.sub(r"^[^\w]*v\d+(?:\.\d+)*\s*[-:—]*\s*", "", h["heading"], flags=re.I).strip() or None
                )
                break
    return version, name or version


async def milestone_phase_dirs(tree: PlanningTree, version: str) -> list[str]:
    """The phase directories whose phases the ROADMAP lists under ``version``'s window (sentinels excluded)."""
    roadmap = await tree.read_planning("ROADMAP.md") or ""
    scope = current_milestone_scope(roadmap, version)
    dirs = await tree.subdirs(tree.phases)
    out: list[str] = []
    for m in PHASE_HEADING_RE.finditer(scope):
        if is_sentinel_phase_id(m.group(1)):
            continue
        for d in match_phase_dirs(dirs, m.group(1)).matches:
            if d not in out:
                out.append(d)
    return out


async def _move_tree(tree: PlanningTree, src: str, dst: str) -> int:
    moved = 0
    for rel in await tree.files(src, recursive=True):
        text = await tree.read(f"{src}/{rel}")
        if text is None:
            continue
        await tree.write(f"{dst}/{rel}", text)
        await tree.workspace.remove(f"{src}/{rel}")
        moved += 1
    return moved


async def complete_milestone(
    tree: PlanningTree,
    version: str,
    *,
    name: str | None = None,
    confirm: bool = False,
    dry_run: bool = False,
    force: bool = False,
    archive_phases: bool = True,
    today: str | None = None,
) -> MilestoneResult:
    """Archive a milestone (``gsd-tools milestone complete``).

    Without ``confirm`` or ``dry_run`` nothing is changed and :class:`MilestoneError` is raised.  Unless
    ``force``, a ROADMAP phase of the milestone with no directory (an unstarted phase) refuses the
    archive.
    """
    if not version:
        raise MilestoneError("version required for milestone complete (e.g., v1.0) — and --confirm to mutate")
    if not ARCHIVE_VERSION_LABEL.match(version) or ".." in version:
        raise MilestoneError(
            f"milestone complete: version \"{version}\" is invalid — a milestone version label may contain only letters, digits, '.', '-' and '_', and must not contain path separators or \"..\"."
        )
    if not dry_run and not confirm:
        raise MilestoneError(
            f"milestone complete is irreversible: it archives ROADMAP.md and REQUIREMENTS.md, MOVES every phase directory for {version} into "
            ".planning/milestones/, and rewrites STATE.md. Nothing has been changed. Re-run with --confirm to proceed, or --dry-run to preview exactly what would move."
        )
    today = today or date.today().isoformat()
    milestone_name = name or version
    roadmap = await tree.read_planning("ROADMAP.md")
    requirements = await tree.read_planning("REQUIREMENTS.md")
    if not force and roadmap is not None:
        scope = current_milestone_scope(roadmap, version)
        dirs = await tree.subdirs(tree.phases)
        unstarted = [
            m.group(1)
            for m in PHASE_HEADING_RE.finditer(scope)
            if not is_sentinel_phase_id(m.group(1)) and not match_phase_dirs(dirs, m.group(1)).matches
        ]
        if unstarted:
            raise MilestoneError(
                f"Cannot mark milestone complete: ROADMAP lists {len(unstarted)} unstarted phase(s) (e.g. Phase {unstarted[0]}). Re-run with --force to override."
            )
    phase_dirs = await milestone_phase_dirs(tree, version)
    stats = MilestoneStats()
    accomplishments: list[str] = []
    for d in phase_dirs:
        directory = f"{tree.phases}/{d}"
        scan = await scan_phase_plans(tree, directory)
        stats.phases += 1
        stats.plans += scan.plan_count
        for s in scan.summary_files:
            text = await tree.read(f"{directory}/{s}") or ""
            fm = extract_frontmatter(text)
            raw = fm.get("one-liner")
            one = (raw if isinstance(raw, str) else "") or extract_one_liner_from_body(text)
            if one:
                accomplishments.append(one)
            m = re.search(r"\*\*Tasks:\*\*\s*(\d+)", text)
            if m:
                stats.tasks += int(m.group(1))
            else:
                stats.tasks += len(re.findall(r"<task[\s>]", text, re.I)) or len(
                    re.findall(r"##\s*Task\s*\d+", text, re.I)
                )
    result = MilestoneResult(
        version=version,
        name=milestone_name,
        date=today,
        dry_run=dry_run,
        stats=stats,
        accomplishments=accomplishments,
    )
    if dry_run:
        result.would_archive_phases = list(phase_dirs) if archive_phases else []
        return result

    archive = tree.path("milestones")
    if roadmap is not None:
        await tree.write(f"{archive}/{version}-ROADMAP.md", roadmap)
        result.archived["roadmap"] = True
    if requirements is not None:
        header = f"# Requirements Archive: {version} {milestone_name}\n\n**Archived:** {today}\n**Status:** SHIPPED\n\nFor current requirements, see `{tree.path('REQUIREMENTS.md')}`.\n\n---\n\n"
        await tree.write(f"{archive}/{version}-REQUIREMENTS.md", header + requirements)
        result.archived["requirements"] = True
    audit_path = tree.path(f"{version}-MILESTONE-AUDIT.md")
    audit = await tree.read(audit_path)
    if audit is not None:
        await tree.write(f"{archive}/{version}-MILESTONE-AUDIT.md", audit)
        await tree.workspace.remove(audit_path)
        result.archived["audit"] = True
    bullets = "\n".join(f"- {a}" for a in accomplishments) or "- (none recorded)"
    entry = f"## {version} {milestone_name} (Shipped: {today})\n\n**Phases completed:** {stats.phases} phases, {stats.plans} plans, {stats.tasks} tasks\n\n**Key accomplishments:**\n{bullets}\n\n---\n\n"
    ms_path = tree.path("MILESTONES.md")
    existing = await tree.read(ms_path)
    if existing is None or not existing.strip():
        new_ms = f"# Milestones\n\n{entry}"
    else:
        head = re.match(r"^(#{1,3}\s+[^\r\n]*\r?\n(?:\r?\n)?)", existing)
        new_ms = existing[: head.end()] + entry + existing[head.end() :] if head else entry + existing
    await tree.write(ms_path, new_ms)
    result.milestones_updated = new_ms != existing
    state = await tree.read_planning("STATE.md")
    if state is not None:
        updated = replace_body_fields(
            state,
            {
                "Status": (f"{version} milestone complete", None),
                "Stopped At": (f"{version} milestone complete", "Stopped at"),
            },
        )
        updated = sync_state_frontmatter(updated)
        await tree.write(tree.path("STATE.md"), updated)
        result.state_updated = updated != state
    if archive_phases:
        for d in phase_dirs:
            await _move_tree(tree, f"{tree.phases}/{d}", f"{archive}/{version}-phases/{d}")
        result.archived["phases"] = bool(phase_dirs)
    return result


_ = state_extract_field
