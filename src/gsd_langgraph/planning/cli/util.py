"""Helpers shared by the verb modules: frontmatter reads, phase lookup, STATE.md and ROADMAP.md access."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from gsd_langgraph.planning.cli.core import Ctx
from gsd_langgraph.planning.phase_id import (
    match_phase_dirs,
    normalize_phase_name,
    phase_number_for_match,
)
from gsd_langgraph.planning.plans import (
    describe_non_canonical_plans,
    is_canonical_plan_file,
    scan_phase_plans,
)

_DIR_RE = re.compile(r"^(?:[A-Z][A-Z0-9_]*-)?(\d+[A-Z]?(?:\.\d+)*)-?(.*)", re.I)


def mapping(value: Any) -> dict[str, Any]:
    """``value`` when it is a mapping, else an empty one."""
    return value if isinstance(value, dict) else {}


def fm_str(fm: Mapping[str, Any], key: str) -> str:
    """A frontmatter value as a string (``""`` when absent or not a scalar)."""
    value = fm.get(key)
    return value if isinstance(value, str) else ""


def fm_list(fm: Mapping[str, Any], key: str) -> list[str]:
    """A frontmatter value as a list of strings."""
    value = fm.get(key)
    if isinstance(value, list):
        return [v if isinstance(v, str) else str(v) for v in value]
    if isinstance(value, str) and value:
        return [value]
    return []


async def phase_search_roots(ctx: Ctx) -> list[str]:
    """The directories that hold phase directories: ``phases/`` then each archived ``vX.Y-phases``."""
    roots: list[str] = []
    if await ctx.is_dir(ctx.tree.phases):
        roots.append(ctx.tree.phases)
    milestones = ctx.planning_path("milestones")
    archived = [n for n in await ctx.tree.subdirs(milestones) if re.match(r"^v\d+.*-phases$", n)]
    archived.sort(key=lambda n: [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", n)])
    roots.extend(f"{milestones}/{n}" for n in archived)
    return roots


async def find_phase(ctx: Ctx, phase: str) -> dict[str, Any]:
    """Upstream's ``find-phase`` result for ``phase`` (also its internal lookup): ``found``, ``directory`` and the plan files."""
    normalized = normalize_phase_name(phase)
    roots = await phase_search_roots(ctx)
    not_found: dict[str, Any] = {
        "found": False,
        "directory": None,
        "phase_number": None,
        "phase_name": None,
        "plans": [],
        "summaries": [],
        "plan_count": None,
        "summary_count": None,
        "plan_count_all": None,
        "searched_directories": roots,
    }
    for root in roots:
        dirs = await ctx.tree.subdirs(root)
        found = match_phase_dirs(sorted(dirs), phase)
        if not found.matches:
            continue
        if len(found.matches) > 1:
            names = ", ".join(f'"{m}"' for m in found.matches)
            return {
                **not_found,
                "ambiguous_matches": found.matches,
                "warning": (
                    f"Phase {normalized} is ambiguous: {len(found.matches)} directories match ({names}). "
                    "Set a distinct project_code in .planning/config.json to disambiguate."
                ),
            }
        match = found.matches[0]
        m = _DIR_RE.match(match)
        number = phase_number_for_match(match, found.used_bare_fallback)
        if m and not found.used_bare_fallback and number == match:
            number = m.group(1)
        name = (m.group(2) or None) if m else None
        phase_dir = f"{root}/{match}"
        files = await ctx.tree.files(phase_dir)
        scan = await scan_phase_plans(ctx.tree, phase_dir)
        plans = sorted(f for f in scan.plan_files if is_canonical_plan_file(f))
        summaries = sorted(scan.summary_files)
        canonical_all = [f for f in scan.all_plan_files if is_canonical_plan_file(f)]
        warning = describe_non_canonical_plans(files, canonical_all)
        result: dict[str, Any] = {
            "found": True,
            "directory": phase_dir,
            "phase_number": number,
            "phase_name": name,
            "plans": plans,
            "summaries": summaries,
            "plan_count": len(plans),
            "summary_count": len(summaries),
            "plan_count_all": len(canonical_all),
        }
        if warning:
            result["warning"] = warning
        return result
    return not_found


async def read_state(ctx: Ctx) -> str | None:
    """The text of STATE.md, ``None`` when it does not exist."""
    return await ctx.read(ctx.planning_path("STATE.md"))


async def read_roadmap(ctx: Ctx) -> str | None:
    """The text of ROADMAP.md, ``None`` when it does not exist."""
    return await ctx.read(ctx.planning_path("ROADMAP.md"))


async def commit_hash(ctx: Ctx) -> str | None:
    """The short hash of ``HEAD``."""
    return await ctx.git_short_head()
