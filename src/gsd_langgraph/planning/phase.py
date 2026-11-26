"""Phases on disk: finding, the completion transaction, decimal insertion.

Port of upstream ``find-phase``, ``phase next-decimal``, ``phase add``, ``phase insert`` and
``phase complete`` (``src/phase.cts``).  :func:`complete_phase` is the transaction of the flow's
``complete_phase`` node: it refuses unless every non-retired plan has a SUMMARY (#2648) and the
verification report reads ``passed``; then, together, it ticks the ROADMAP entry and progress row,
marks the phase's requirements ``Complete`` in REQUIREMENTS.md and moves STATE.md to the next phase.
All writes are computed first and applied after, so a refusal changes nothing.
"""

from __future__ import annotations

import re
from datetime import date

from pydantic import BaseModel, Field

from gsd_langgraph.planning.phase_id import (
    compare_phase_num,
    extract_phase_token,
    generate_slug,
    is_sentinel_phase_id,
    match_phase_dirs,
    next_decimal,
    normalize_phase_name,
    phase_key,
    phase_number_for_match,
    strip_inserted_marker,
)
from gsd_langgraph.planning.plans import find_unsummarized_plans, scan_phase_plans
from gsd_langgraph.planning.requirements import (
    body_requirement_ids,
    mark_requirements_complete,
    parse_req_ids,
    traceability_req_ids,
)
from gsd_langgraph.planning.roadmap import (
    CHECKLIST_ENTRY_RE,
    PHASE_HEADING_RE,
    add_phase,
    cited_req_ids,
    current_milestone_scope,
    derive_progress_from_roadmap,
    extract_phase_field_multiline,
    get_roadmap_phase_section,
    insert_phase,
    mark_phase_complete_in_roadmap,
    parse_checklist,
    phase_display_name,
    requirements_line_warnings,
)
from gsd_langgraph.planning.state import complete_phase as state_complete_phase
from gsd_langgraph.planning.state import is_state_past_phase
from gsd_langgraph.planning.tree import PlanningTree
from gsd_langgraph.planning.uat import uat_phase_warnings
from gsd_langgraph.planning.verification import phase_status, read_verification_status, scope_to_phase


class PhaseInfo(BaseModel):
    """What ``find-phase`` reports for a phase."""

    found: bool
    directory: str | None = None
    phase_number: str | None = None
    phase_name: str | None = None
    phase_slug: str | None = None
    plans: list[str] = Field(default_factory=list)
    summaries: list[str] = Field(default_factory=list)
    incomplete_plans: list[str] = Field(default_factory=list)
    has_research: bool = False
    has_context: bool = False
    has_verification: bool = False
    has_reviews: bool = False
    ambiguous_matches: list[str] = Field(default_factory=list)


async def find_phase(tree: PlanningTree, phase: str) -> PhaseInfo:
    """Locate a phase directory (a query matches ``05``, ``5``, ``5.1`` and ``CK-05`` alike); several matches are reported, not chosen."""
    dirs = await tree.subdirs(tree.phases)
    match = match_phase_dirs(dirs, phase)
    if len(match.matches) > 1:
        return PhaseInfo(found=False, ambiguous_matches=match.matches)
    if not match.matches:
        return PhaseInfo(found=False)
    name = match.matches[0]
    directory = f"{tree.phases}/{name}"
    scan = await scan_phase_plans(tree, directory)
    files = await tree.files(directory)
    token = phase_number_for_match(name, match.used_bare_fallback)
    slug = (
        re.sub(
            rf"^(?:[A-Z][A-Z0-9_]*-)?{re.escape(token.split('-', 1)[-1] if re.match(r'^[A-Z]', token) else token)}-?",
            "",
            name,
            flags=re.I,
        )
        or None
    )
    return PhaseInfo(
        found=True,
        directory=directory,
        phase_number=token,
        phase_name=name,
        phase_slug=slug,
        plans=scan.plan_files,
        summaries=scan.summary_files,
        incomplete_plans=find_unsummarized_plans(scan.plan_files, scan.summary_files),
        has_research=any(f == "RESEARCH.md" or f.endswith("-RESEARCH.md") for f in files),
        has_context=any(f == "CONTEXT.md" or f.endswith("-CONTEXT.md") for f in files),
        has_verification=any(f == "VERIFICATION.md" or f.endswith("-VERIFICATION.md") for f in files),
        has_reviews=any(f.endswith("REVIEWS.md") for f in files),
    )


async def next_decimal_phase(tree: PlanningTree, base_phase: str) -> dict[str, object]:
    """The next decimal phase after ``base_phase`` (``06`` -> ``06.1``; with ``06.1`` and ``06.3`` present, ``06.4``)."""
    base = normalize_phase_name(base_phase)
    tokens: list[str] = []
    for d in await tree.subdirs(tree.phases):
        tokens.append(extract_phase_token(d))
    roadmap = await tree.read_planning("ROADMAP.md") or ""
    for m in re.finditer(r"\bPhase\s+(\d+(?:\.\d+)+)", roadmap):
        tokens.append(m.group(1))
    dirs = await tree.subdirs(tree.phases)
    result = next_decimal(base, tokens)
    result["found"] = bool(match_phase_dirs(dirs, base).matches)
    return result


class AddedPhase(BaseModel):
    """Outcome of :func:`add_phase_to_roadmap` and :func:`insert_phase_after`."""

    phase_number: str
    description: str
    slug: str
    directory: str
    warning: str | None = None


_GOAL_SHAPED_MAX = 80


def describe_goal_shaped_title(description: str) -> str | None:
    """A warning when a phase description reads as a goal (long or several sentences) rather than a title (#2390)."""
    trimmed = description.strip()
    too_long = len(trimmed) > _GOAL_SHAPED_MAX
    multi = re.search(r"[.!?]['\")\]]?\s+\S", trimmed) is not None
    if not too_long and not multi:
        return None
    reasons = ", ".join(
        r
        for r in (
            f"{len(trimmed)} chars (over the {_GOAL_SHAPED_MAX}-char title threshold)" if too_long else None,
            "multiple sentences" if multi else None,
        )
        if r
    )
    return f"description looks goal-shaped, not title-shaped ({reasons}). It was written verbatim as the phase title; consider a short title with the detail moved to **Goal:**."


async def add_phase_to_roadmap(tree: PlanningTree, description: str) -> AddedPhase:
    """Append the next integer phase to the roadmap and create its directory (a ``.gitkeep`` marks it)."""
    roadmap = await tree.read_planning("ROADMAP.md")
    if roadmap is None:
        raise FileNotFoundError("ROADMAP.md not found")
    used: set[int] = set()
    for p in PHASE_HEADING_RE.finditer(roadmap):
        n = re.match(r"^\d+", p.group(1))
        if n and not is_sentinel_phase_id(p.group(1)):
            used.add(int(n.group(0)))
    for d in await tree.subdirs(tree.phases):
        n = re.match(r"^(?:[A-Z][A-Z0-9_]*-)?(\d+)", d)
        if n and not is_sentinel_phase_id(d):
            used.add(int(n.group(1)))
    number = (max(used) + 1) if used else 1
    slug = generate_slug(description) or "phase"
    padded = f"{number:02d}"
    directory = f"{tree.phases}/{padded}-{slug}"
    await tree.write(tree.path("ROADMAP.md"), add_phase(roadmap, number, description))
    await tree.write(f"{directory}/.gitkeep", "")
    return AddedPhase(
        phase_number=str(number),
        description=description,
        slug=slug,
        directory=directory,
        warning=describe_goal_shaped_title(description),
    )


async def insert_phase_after(tree: PlanningTree, after: str, description: str) -> AddedPhase:
    """Insert a decimal phase after ``after`` (``2`` -> ``02.1``): ROADMAP section marked ``(INSERTED)``, checklist entry and directory."""
    roadmap = await tree.read_planning("ROADMAP.md")
    if roadmap is None:
        raise FileNotFoundError("ROADMAP.md not found")
    info = await next_decimal_phase(tree, after)
    number = str(info["next"])
    slug = generate_slug(description) or "phase"
    directory = f"{tree.phases}/{number}-{slug}"
    await tree.write(
        tree.path("ROADMAP.md"),
        insert_phase(
            roadmap,
            normalize_phase_name(after).lstrip("0") or "0",
            number.lstrip("0") if number.startswith("0") else number,
            description,
        ),
    )
    await tree.write(f"{directory}/.gitkeep", "")
    return AddedPhase(
        phase_number=number,
        description=description,
        slug=slug,
        directory=directory,
        warning=describe_goal_shaped_title(description),
    )


# -- the completion transaction ---------------------------------------------------------------


class PhaseCompleteRefused(RuntimeError):
    """``phase complete`` refused; ``reason`` is ``plan_coverage_incomplete``, ``verification_incomplete`` or ``phase_not_found``."""

    def __init__(self, reason: str, message: str, *, next_command: str = "") -> None:
        super().__init__(message)
        self.reason = reason
        self.next_command = next_command


class PhaseCompleteResult(BaseModel):
    """What the completion transaction did (upstream ``phase complete`` output)."""

    completed_phase: str
    phase_name: str | None = None
    plans_executed: str
    next_phase: str | None = None
    next_phase_name: str | None = None
    is_last_phase: bool = True
    date: str
    roadmap_updated: bool = False
    state_updated: bool = False
    requirements_updated: bool = False
    warnings: list[str] = Field(default_factory=list)
    writes: dict[str, str] = Field(default_factory=dict)


async def complete_phase(
    tree: PlanningTree, phase: str, *, today: str | None = None, apply: bool = True
) -> PhaseCompleteResult:
    """Complete a phase (upstream ``cmdPhaseComplete``).

    Refuses with :class:`PhaseCompleteRefused` when a plan has no SUMMARY (a plan with ``status:
    superseded`` is retired and excluded) or the verification status is not ``passed``.  Otherwise
    computes ROADMAP.md, REQUIREMENTS.md and STATE.md together and, with ``apply``, writes them;
    ``writes`` carries the new texts either way.  Warnings name pending or blocked UAT tests, SUMMARY
    files that reference files not on disk, requirement ids missing from the Traceability table and
    cited ids registered nowhere.
    """
    today = today or date.today().isoformat()
    info = await find_phase(tree, phase)
    if not info.found or info.directory is None:
        raise PhaseCompleteRefused("phase_not_found", f"Phase {phase} not found")
    directory = info.directory
    scan = await scan_phase_plans(tree, directory)
    if not scan.readable:
        raise PhaseCompleteRefused(
            "plan_coverage_incomplete",
            f"Phase {phase} cannot be completed: its plan directory is unreadable ({directory}), so plan coverage cannot be verified. "
            "Restore read access and retry — a coverage gate that passes when it cannot read the plans is no gate at all (#2648).",
        )
    unsummarized = find_unsummarized_plans(scan.plan_files, scan.summary_files)
    if unsummarized:
        listed = ", ".join(re.sub(r"[\x00-\x1f\x7f]", "?", n) for n in unsummarized[:20])
        more = f" (and {len(unsummarized) - 20} more)" if len(unsummarized) > 20 else ""
        retired = max(0, len(info.plans) - len(scan.plan_files)) if scan.plan_files else 0
        note = f" {retired} plan(s) excluded as status: superseded (retired)." if retired else ""
        raise PhaseCompleteRefused(
            "plan_coverage_incomplete",
            f"Phase {phase} cannot be completed: {len(unsummarized)} plan(s) have no completion record (*-SUMMARY.md): {listed}{more}.{note} "
            "Execute the plans and write their summaries, or retire a plan with machine-readable `status: superseded` frontmatter (#2349) "
            "if it was deliberately dropped — a retired plan is excluded from this gate. "
            "Completing a phase with unexecuted plans is what lost an entire promised deliverable silently (#2648).",
        )
    warnings: list[str] = []
    base = directory.rsplit("/", 1)[-1]
    for f in scope_to_phase(
        [f for f in await tree.files(directory) if "-UAT" in f and f.endswith(".md")], base
    ):
        warnings.extend(uat_phase_warnings(f, await tree.read(f"{directory}/{f}") or ""))
    verification = await read_verification_status(tree, directory)
    if verification.stale_check_indeterminate:
        warnings.append(
            f"verification staleness check could not complete for phase {phase} — routed as not-stale, but this was not actually verified (#3057)"
        )
    if verification.status != "passed":
        step = f" Next: {verification.next_command}" if verification.next_command else ""
        raise PhaseCompleteRefused(
            "verification_incomplete",
            f"Phase {phase} verification is incomplete: {verification.next_action}{step}",
            next_command=verification.next_command,
        )

    writes: dict[str, str] = {}
    roadmap_path, state_path, req_path = (
        tree.path("ROADMAP.md"),
        tree.path("STATE.md"),
        tree.path("REQUIREMENTS.md"),
    )
    roadmap = await tree.read(roadmap_path)
    roadmap_updated = state_updated = requirements_updated = False
    already_complete = False
    plan_count, summary_count = len(info.plans), len(info.summaries)
    new_roadmap = roadmap
    if roadmap is not None:
        state_text = await tree.read(state_path)
        milestone_name = None
        if state_text:
            from gsd_langgraph.planning.frontmatter import extract_frontmatter

            ms = extract_frontmatter(state_text).get("milestone")
            milestone_name = ms if isinstance(ms, str) and ms else None
        new_roadmap, already_complete = mark_phase_complete_in_roadmap(
            roadmap,
            phase,
            today=today,
            plan_count=plan_count,
            summary_count=summary_count,
            summary_files=info.summaries,
            plan_files=info.plans,
        )
        roadmap_updated = new_roadmap != roadmap
        writes[roadmap_path] = new_roadmap
        req = await tree.read(req_path)
        if req is not None:
            scoped = current_milestone_scope(new_roadmap, milestone_name)
            section = get_roadmap_phase_section(scoped, phase) or ""
            line = extract_phase_field_multiline(section, "Requirements") if section else None
            cited = [i for i in cited_req_ids(line)] if line else []
            if line:
                warnings.extend(requirements_line_warnings(phase, line))
            result = mark_requirements_complete(req, [c for c in cited if c.upper() != "TBD"])
            new_req = result.content
            unregistered = [
                i for i in body_requirement_ids(new_req) if i not in traceability_req_ids(new_req)
            ]
            if unregistered:
                warnings.append(
                    f"REQUIREMENTS.md: {len(unregistered)} REQ-ID(s) found in body but missing from Traceability table: {', '.join(unregistered)} — add them manually to keep traceability in sync"
                )
            ghosts = [
                c
                for c in cited
                if c.upper() != "TBD"
                and c in result.not_found
                and not re.search(rf"\*\*{re.escape(c)}\*\*", new_req)
            ]
            if ghosts:
                warnings.append(
                    f"ROADMAP Phase {phase} cites REQ-ID(s) not registered anywhere in REQUIREMENTS.md (neither body nor Traceability table): {', '.join(ghosts)} — add them to REQUIREMENTS.md or correct the ROADMAP citation"
                )
            requirements_updated = new_req != req
            writes[req_path] = new_req

    next_num, next_name, is_last = await _next_phase(tree, new_roadmap, phase, directory)
    state_text = await tree.read(state_path)
    if state_text is not None:
        past = already_complete and is_state_past_phase(state_text, phase)
        if not past:
            next_info = await find_phase(tree, next_num) if next_num and not is_last else None
            next_status = None
            next_plans = next_summaries = 0
            if next_info and next_info.found and next_info.directory:
                ps = await phase_status(tree, next_info.directory)
                next_status, next_plans, next_summaries = ps.status, ps.plan_count, ps.summary_count
            display = phase_display_name(new_roadmap, next_num) or (
                next_name.replace("-", " ").title() if next_name else None
            )
            progress = (
                derive_progress_from_roadmap(current_milestone_scope(new_roadmap, None))
                if new_roadmap
                else None
            )
            transition = state_complete_phase(
                state_text,
                phase=phase,
                next_phase=next_num,
                next_phase_name=display,
                is_last_phase=is_last,
                next_phase_status=next_status,
                next_phase_plan_count=next_plans,
                next_phase_summary_count=next_summaries,
                roadmap_progress=(progress.completed_phases, progress.total_phases) if progress else None,
                today=today,
            )
            writes[state_path] = transition.content
            state_updated = transition.content != state_text
    if apply:
        for path, text in writes.items():
            await tree.write(path, text)
    return PhaseCompleteResult(
        completed_phase=phase,
        phase_name=info.phase_slug,
        plans_executed=f"{summary_count}/{plan_count}",
        next_phase=next_num,
        next_phase_name=next_name,
        is_last_phase=is_last,
        date=today,
        roadmap_updated=roadmap_updated,
        state_updated=state_updated,
        requirements_updated=requirements_updated,
        warnings=warnings,
        writes=writes,
    )


async def _next_phase(
    tree: PlanningTree, roadmap: str | None, phase: str, directory: str
) -> tuple[str | None, str | None, bool]:
    """The next phase after ``phase``: the lowest unchecked phase later than it (roadmap and disk agreeing), else an earlier unchecked one."""
    complete_nums: list[str] = []
    scope = current_milestone_scope(roadmap, None) if roadmap is not None else ""
    for c in parse_checklist(scope):
        if c.checked and not any(compare_phase_num(c.number, n) == 0 for n in complete_nums):
            complete_nums.append(c.number)

    def is_complete(num: str) -> bool:
        return any(compare_phase_num(num, n) == 0 for n in complete_nums)

    disk_num = disk_name = None
    for d in await tree.subdirs(tree.phases):
        m = re.match(r"^(\d+[A-Z]?(?:\.\d+)*)-?(.*)", d, re.I)
        if not m or is_sentinel_phase_id(m.group(1)):
            continue
        if roadmap is not None and is_complete(m.group(1)):
            continue
        if compare_phase_num(m.group(1), phase) > 0 and (
            disk_num is None or compare_phase_num(m.group(1), disk_num) < 0
        ):
            disk_num, disk_name = m.group(1), m.group(2) or None
    road_num = road_name = None
    if roadmap is not None:
        for m in PHASE_HEADING_RE.finditer(scope):
            num, raw = m.group(1), m.group(2)
            if is_sentinel_phase_id(num) or is_complete(num):
                continue
            if compare_phase_num(num, phase) > 0 and (
                road_num is None or compare_phase_num(num, road_num) < 0
            ):
                road_num = num
                road_name = re.sub(r"\s+", "-", strip_inserted_marker(raw.strip("*")).lower())
        if road_num is None:
            for m in CHECKLIST_ENTRY_RE.finditer(scope):
                num = m.group(2)
                if (
                    m.group(1) == " "
                    and not is_sentinel_phase_id(num)
                    and compare_phase_num(num, phase) > 0
                    and (road_num is None or compare_phase_num(num, road_num) < 0)
                ):
                    road_num = num
                    road_name = (
                        re.sub(r"\s+", "-", strip_inserted_marker(m.group(3).strip(" :-–—*_")).lower())
                        or None
                    )
    nxt: tuple[str | None, str | None]
    if road_num is not None:
        agrees = disk_num is not None and compare_phase_num(disk_num, road_num) == 0
        nxt = (disk_num, disk_name) if agrees else (road_num, road_name)
        is_last = False
    elif disk_num is not None:
        nxt, is_last = (disk_num, disk_name), False
    else:
        nxt, is_last = (None, None), True
    lowest = None
    if roadmap is not None:
        for c in parse_checklist(scope):
            if (
                not c.checked
                and not is_sentinel_phase_id(c.number)
                and compare_phase_num(c.number, phase) < 0
                and (lowest is None or compare_phase_num(c.number, lowest.number) < 0)
            ):
                lowest = c
    if lowest is not None:
        return lowest.number, re.sub(r"\s+", "-", lowest.text.lower()) or None, False
    return nxt[0], nxt[1], is_last


_ = (phase_key, parse_req_ids)
