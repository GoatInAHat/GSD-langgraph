"""ROADMAP.md: phases, checklists, the progress table, ``**Mode:**`` lines and the derived position.

Port of the legacy-grammar paths of upstream ``roadmap-parser``, ``roadmap``, ``roadmap-progress``
and ``phase-lifecycle``.  The reader finds phase sections (``### Phase N: Name``), checklist entries
(``- [ ] **Phase N: Name** - ...``), the ``## Progress`` table, the ``**Goal**`` / ``**Depends on**`` /
``**Mode**`` / ``**Requirements**`` / ``**Success Criteria**`` / ``**Plans**`` fields and the plan
checklist under ``Plans:``.  Milestones: a ``<details>`` block whose summary is closed (shipped) and
a closed-marked milestone heading are outside the active scope.  The bracket and custom phase-id
conventions of upstream are not ported; the sequential and milestone-prefixed grammars are.

:func:`analyze_roadmap` is the derived position of a project (what upstream's ``roadmap analyze``
prints): per phase its disk status (from plans, summaries and the verification report), whether its
checkbox agrees, the current and the next phase and the overall progress.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from gsd_langgraph.planning.markdown import (
    Table,
    extract_tagged_blocks,
    find_tables,
    mask_fenced_lines,
    strip_tagged_blocks,
    update_table_cell,
)
from gsd_langgraph.planning.phase_id import (
    compare_phase_num,
    extract_phase_token,
    is_sentinel_phase_id,
    match_phase_dirs,
    normalize_phase_name,
    phase_key,
    phase_markdown_regex_source,
    strip_inserted_marker,
)
from gsd_langgraph.planning.plans import scan_phase_plans, tick_plan_row
from gsd_langgraph.planning.status import (
    clamp_percent,
    parse_roadmap_status_cell,
    to_disk_status,
    to_roadmap_status_cell,
)
from gsd_langgraph.planning.tree import PlanningTree
from gsd_langgraph.planning.verification import phase_status

# -- grammar -------------------------------------------------------------------------------------

PHASE_NUMBER = r"[A-Za-z]?\d+[A-Z]?(?:[.-]\d+)*"
OPTIONAL_PHASE_TAG = r"(?:\s*\([^)\n]{0,200}\))?"
_BRACKET_OR_LABEL = r"(?:\[[^\]]{1,200}\]\s*(?:Phase\s+)?|Phase\s+)"
PHASE_HEADING_RE = re.compile(
    rf"^ {{0,3}}#{{2,4}}\s*(?:\*\*|__)?\s*{_BRACKET_OR_LABEL}({PHASE_NUMBER}){OPTIONAL_PHASE_TAG}\s*:\s*([^\n]+)",
    re.I | re.M,
)
_NEXT_PHASE_HEADING = re.compile(rf"\n {{0,3}}#{{2,4}}\s+{_BRACKET_OR_LABEL}[A-Za-z]?\d[\d.-]*", re.I)
_LINE_OPEN = r"^﻿?[ \t]*[-*][ \t]{1,4}"
_BOLD = r"(?:(?:\*\*|__)[ \t]*)?"
CHECKLIST_ENTRY_RE = re.compile(
    rf"{_LINE_OPEN}\[([ xX])\][ \t]*{_BOLD}Phase[ \t]+({PHASE_NUMBER}){OPTIONAL_PHASE_TAG}(?=[:\s]|$)([^\r\n]*)",
    re.I | re.M,
)
_ANY_PHASE_BULLET = re.compile(rf"{_LINE_OPEN}(?:\[[ xX]\][ \t]*)?{_BOLD}Phase[ \t]", re.I)
REQ_ID_SHAPE = re.compile(r"^[A-Z][A-Z0-9]*-\d+$", re.I)
_REQ_RANGE_OP = re.compile(r"^(?:[-–—]|\.{2,}|to|through|thru)$", re.I)

CLOSED_STATUS_WORD = r"\b(?:CLOSED|ARCHIVED|ABANDONED|SHIPPED|FAILED)\b"
CLOSED_STATUS_MARK = "✅|\U0001f5c4"
_MILESTONE_CLOSED = re.compile(f"{CLOSED_STATUS_WORD}|{CLOSED_STATUS_MARK}", re.I)
_MILESTONE_ACTIVE = re.compile(r"\b(?:STARTED|ACTIVE|WIP)\b|in\s+progress|🚧|🔄", re.I)


# -- models --------------------------------------------------------------------------------------


class PlanChecklistItem(BaseModel):
    """One ``- [ ] 01-01: description`` row under a phase's ``Plans:``."""

    id: str
    done: bool
    description: str = ""


class RoadmapPhase(BaseModel):
    """A phase section of the ROADMAP."""

    number: str
    name: str
    goal: str | None = None
    mode: str | None = None
    depends_on: str | None = None
    requirements: list[str] = Field(default_factory=list)
    requirements_line: str | None = None
    success_criteria: list[str] = Field(default_factory=list)
    plans_field: str | None = None
    plans: list[PlanChecklistItem] = Field(default_factory=list)
    inserted: bool = False
    checked: bool | None = None
    section: str = ""


class ChecklistEntry(BaseModel):
    """A ``- [ ] **Phase N: Name**`` entry of the phase list."""

    number: str
    checked: bool
    text: str


class ProgressRow(BaseModel):
    """A row of the ``## Progress`` table."""

    phase: str
    plans_complete: str = ""
    status: str = ""
    completed: str = ""
    milestone: str | None = None


class Roadmap(BaseModel):
    """The parsed active scope of a ROADMAP."""

    phases: list[RoadmapPhase] = Field(default_factory=list)
    checklist: list[ChecklistEntry] = Field(default_factory=list)
    progress: list[ProgressRow] = Field(default_factory=list)
    milestones: list[dict[str, str]] = Field(default_factory=list)

    def phase(self, number: str) -> RoadmapPhase | None:
        """The phase whose number equals ``number`` regardless of padding."""
        key = phase_key(number)
        for p in self.phases:
            if phase_key(p.number) == key:
                return p
        return None


# -- milestone scope ---------------------------------------------------------------------------


def _closed_heading(text: str) -> bool:
    return bool(_MILESTONE_CLOSED.search(text)) and not _MILESTONE_ACTIVE.search(text)


def is_closed_milestone_block(block: str) -> bool:
    """A ``<details>`` block whose summary says the milestone shipped (``✅``, ``SHIPPED``, ``complete`` ...)."""
    summary = re.search(r"<summary[^>]*>([\s\S]{0,1000}?)</summary>", block, re.I)
    if not summary:
        return False
    text = re.sub(r"<[^>]{0,200}>", "", summary.group(1))
    if _closed_heading(text):
        return True
    return bool(
        re.search(r"\bcomplete(?:d)?\b", text, re.I)
        and re.search(r"\bv\d+(?:\.\d+)*\b|\bmilestone\b", text, re.I)
        and not _MILESTONE_ACTIVE.search(text)
    )


def strip_shipped_milestones(content: str) -> str:
    """``content`` without any ``<details>`` block."""
    return strip_tagged_blocks(content, "details", allow_attributes=True)


def strip_closed_milestone_details(content: str) -> str:
    """``content`` without the ``<details>`` blocks that are closed milestones."""
    return re.sub(
        r"<details\b[^>]*>[\s\S]*?</details>",
        lambda m: "" if is_closed_milestone_block(m.group(0)) else m.group(0),
        content,
        flags=re.I,
    )


_MILESTONE_HEADING = re.compile(
    r"^(#{1,3})\s+(?!Phase\s+\S)([^\n]*(?:v\d+\.\d+|✅|📋|🚧|\bMilestone\b)[^\n]*)$", re.I | re.M
)


def list_milestone_headings(content: str) -> list[dict[str, str]]:
    """Milestone headings (``## v1.1 Name``, ``## ✅ v1.0 MVP (shipped)``) with their version and closed state."""
    out = []
    for m in _MILESTONE_HEADING.finditer(content):
        text = m.group(2).strip()
        version = re.search(r"\bv\d+(?:\.\d+)*", text, re.I)
        out.append(
            {
                "heading": text,
                "version": version.group(0) if version else "",
                "closed": "true" if _closed_heading(text) else "false",
            }
        )
    return out


def current_milestone_scope(roadmap: str, state_milestone: str | None = None) -> str:
    """The active milestone's part of the ROADMAP.

    Closed ``<details>`` blocks and closed-marked plain milestone sections are removed.  With
    ``state_milestone`` (STATE.md's ``milestone``) and a roadmap that has several milestone
    sections, only that milestone's section is kept.
    """
    content = strip_closed_milestone_details(roadmap)
    headings = list(_MILESTONE_HEADING.finditer(content))
    section_headings = [
        h
        for h in headings
        if re.search(r"v\d+(?:\.\d+)*", h.group(2), re.I)
        and len(h.group(1)) <= 2
        and not h.group(2).lstrip().startswith(("-", "*"))
    ]
    # A "## Milestones" bullet list is not a section; only headings that open a section count.
    if len(section_headings) < 1:
        return content
    keep: list[str] = []
    last = 0
    for i, h in enumerate(section_headings):
        end = section_headings[i + 1].start() if i + 1 < len(section_headings) else len(content)
        # a section ends at the next heading of the same or higher level that is a milestone heading
        text = h.group(2)
        closed = _closed_heading(text)
        wanted = False
        if state_milestone:
            wanted = (
                state_milestone.lower().lstrip("v") in text.lower().replace("v", "", 1)
                or state_milestone.lower() in text.lower()
            )
        else:
            wanted = not closed
        keep.append(
            (content[last : h.start()] if i == 0 else "") + (content[h.start() : end] if wanted else "")
        )
        last = end
    return "".join(keep)


# -- fields -------------------------------------------------------------------------------------


def extract_phase_field_multiline(section: str, label: str) -> str | None:
    """The value of ``**Label**: value`` with continuation lines joined (upstream ``extractPhaseFieldMultiline``)."""
    m = re.search(rf"^[ \t]*\*\*{re.escape(label)}(?::\*\*|\*\*\s*:?)\s*([^\n]+)", section, re.I | re.M)
    if not m:
        return None
    after = section[m.end() :]
    first = m.group(1).strip()
    if re.match(r"^(?:`{3,}|~{3,})", first):
        return None
    cont: list[str] = []
    for i, raw in enumerate(after.split("\n")):
        if i == 0 and not raw.strip():
            continue
        if not raw.strip():
            break
        if (
            re.match(r"^\s*[-*+]\s", raw)
            or re.match(r"^\s*\*\*[A-Za-z][A-Za-z ]*:?(\*\*)?:?\s", raw)
            or re.match(r"^\s*#{1,4}\s", raw)
            or re.match(r"^\s*\|", raw)
            or re.match(r"^\s*(?:`{3,}|~{3,})", raw)
        ):
            break
        cont.append(raw.strip())
    return " ".join([first, *cont]).strip() or None


def cited_req_ids(line: str | None) -> list[str]:
    """The REQ-IDs of a ``**Requirements**`` line: split on commas and whitespace, brackets removed (ranges are not expanded)."""
    if not line:
        return []
    tokens = [t.strip() for t in re.split(r"[,\s]+", re.sub(r"[\[\]]", "", line)) if t.strip()]
    return [t for t in tokens if REQ_ID_SHAPE.match(t)]


def requirements_line_warnings(phase: str, line: str) -> list[str]:
    """Warnings for a ``**Requirements**`` line that reads as a range between two ids (ranges are not expanded)."""
    tokens = [t for t in re.split(r"[,\s]+", re.sub(r"<!--[\s\S]*?-->", " ", line)) if t]
    cited = cited_req_ids(line)
    warnings = []
    for i, tok in enumerate(tokens):
        if (
            _REQ_RANGE_OP.match(tok)
            and 0 < i < len(tokens) - 1
            and REQ_ID_SHAPE.match(tokens[i - 1].strip("[]"))
            and REQ_ID_SHAPE.match(tokens[i + 1].strip("[]"))
        ):
            warnings.append(
                f"ROADMAP Phase {phase} **Requirements** line (`{line.strip()}`) contains what reads as a range between two cited REQ-IDs. "
                f"Range forms are not expanded, so no interior IDs were selected; the line selected: {', '.join(cited)}."
            )
            break
    return warnings


def _success_criteria(section: str) -> list[str]:
    m = re.search(
        r"^[ \t]*\*\*Success Criteria\*\*[^\n]*\n((?:[ \t]+\d+\.[^\n]*\n?|[ \t]*\n)+)", section, re.I | re.M
    )
    if not m:
        return []
    return [
        re.sub(r"^\s*\d+\.\s*", "", ln).strip() for ln in m.group(1).split("\n") if re.match(r"^\s*\d+\.", ln)
    ]


def _plan_checklist(section: str) -> list[PlanChecklistItem]:
    out = []
    for m in re.finditer(
        r"^[ \t]*-[ \t]*\[([ xX])\][ \t]*(?:\*\*)?(\d+[A-Z]?(?:\.\d+)*-\d+[\w.-]*?)(?:\*\*)?[:\s][ \t]*([^\n]*)$",
        section,
        re.M,
    ):
        out.append(
            PlanChecklistItem(
                id=m.group(2).rstrip(":"), done=m.group(1).lower() == "x", description=m.group(3).strip()
            )
        )
    return out


def phase_section_bounds(content: str, number: str) -> tuple[int, int] | None:
    """``(start, end)`` of the section of ``number`` in ``content`` (heading line to the next phase or same-level heading)."""
    src = phase_markdown_regex_source(number)
    pattern = re.compile(
        rf"^ {{0,3}}(#{{2,4}})\s*(?:\*\*|__)?\s*{_BRACKET_OR_LABEL}{src}{OPTIONAL_PHASE_TAG}\s*:", re.I | re.M
    )
    flags = mask_fenced_lines(content)
    for m in pattern.finditer(content):
        if flags[content.count("\n", 0, m.start())]:
            continue
        level = len(m.group(1))
        rest = content[m.start() :]
        end = len(content)
        nxt = _NEXT_PHASE_HEADING.search(rest)
        if nxt:
            end = m.start() + nxt.start()
        for h in re.finditer(rf"\n {{0,3}}(#{{1,{level}}})\s+\S", rest):
            cand = m.start() + h.start()
            if cand < end and cand > m.start():
                end = cand
                break
        return m.start(), end
    return None


def get_roadmap_phase_section(content: str, number: str) -> str | None:
    """The text of one phase's section, or ``None``."""
    bounds = phase_section_bounds(content, number)
    return None if bounds is None else content[bounds[0] : bounds[1]]


def phase_mode(content: str, number: str) -> str | None:
    """The phase's ``**Mode:**`` value, lower-cased (``mvp``), or ``None``."""
    section = get_roadmap_phase_section(content, number)
    if section is None:
        return None
    m = re.search(r"\*\*Mode(?::\*\*|\*\*:)\s*([^\n]+)", section, re.I)
    return m.group(1).strip().lower() if m else None


def parse_phase_sections(content: str) -> list[RoadmapPhase]:
    """Every phase section of ``content`` (outside fences), sentinel phases excluded."""
    flags = mask_fenced_lines(content)
    out: list[RoadmapPhase] = []
    seen: set[str] = set()
    for m in PHASE_HEADING_RE.finditer(content):
        if flags[content.count("\n", 0, m.start())]:
            continue
        number = m.group(1)
        if is_sentinel_phase_id(number):
            continue
        start = m.start()
        nxt = _NEXT_PHASE_HEADING.search(content[start + 1 :])
        end = start + 1 + nxt.start() if nxt else len(content)
        section = content[start:end]
        level = len(re.match(r"^ {0,3}(#+)", section).group(1))  # type: ignore[union-attr]
        for h in re.finditer(rf"\n {{0,3}}(#{{1,{level}}})\s+\S", section[1:]):
            section = section[: h.start() + 1]
            break
        raw_name = m.group(2)
        name = strip_inserted_marker(raw_name)
        goal = extract_phase_field_multiline(section, "Goal")
        mode_m = re.search(r"\*\*Mode(?::\*\*|\*\*:)\s*([^\n]+)", section, re.I)
        dep_m = re.search(r"\*\*Depends on(?::\*\*|\*\*:)\s*([^\n]+)", section, re.I)
        req_line = extract_phase_field_multiline(section, "Requirements")
        plans_m = re.search(r"^[ \t]*\*\*Plans(?::\*\*|\*\*:)\s*([^\n]*)", section, re.I | re.M)
        key = phase_key(number)
        if key in seen:
            continue
        seen.add(key)
        out.append(
            RoadmapPhase(
                number=number,
                name=name,
                goal=goal,
                mode=mode_m.group(1).strip().lower() if mode_m else None,
                depends_on=dep_m.group(1).strip() if dep_m else None,
                requirements=cited_req_ids(req_line),
                requirements_line=req_line,
                success_criteria=_success_criteria(section),
                plans_field=plans_m.group(1).strip() if plans_m else None,
                plans=_plan_checklist(section),
                inserted=bool(re.search(r"\(INSERTED\)\s*$", raw_name, re.I)),
                section=section,
            )
        )
    return out


def parse_checklist(content: str) -> list[ChecklistEntry]:
    """The checklist entries of the phase list (one per phase, first occurrence)."""
    out: list[ChecklistEntry] = []
    seen: set[str] = set()
    flags = mask_fenced_lines(content)
    for m in CHECKLIST_ENTRY_RE.finditer(content):
        if flags[content.count("\n", 0, m.start())]:
            continue
        number = m.group(2)
        if is_sentinel_phase_id(number):
            continue
        key = phase_key(number)
        if key in seen:
            continue
        seen.add(key)
        out.append(
            ChecklistEntry(number=number, checked=m.group(1).lower() == "x", text=m.group(3).strip(" :-–—*_"))
        )
    return out


def locate_progress_table(
    content: str, *, milestone: str | None = None
) -> tuple[Table, list[dict[str, str]]] | None:
    """The ``## Progress`` table (a table with ``Phase`` and ``Status`` columns) and its rows.

    A milestone-grouped table (a ``Milestone`` column) is sliced to ``milestone`` when one is given.
    """
    best: Table | None = None
    for table in find_tables(content, required=("Phase", "Status")):
        best = table
        head = content.split("\n")[max(0, table.header_line - 3) : table.header_line]
        if any(re.search(r"progress", ln, re.I) for ln in head):
            break
    if best is None:
        return None
    rows = best.rows
    if "Milestone" in best.columns and milestone:
        want = milestone.strip().lower().lstrip("v")
        rows = [r for r in rows if r.get("Milestone", "").strip().lower().lstrip("v") == want]
    return best, rows


def parse_progress_rows(content: str, *, milestone: str | None = None) -> list[ProgressRow]:
    """Rows of the progress table."""
    found = locate_progress_table(content, milestone=milestone)
    if found is None:
        return []
    _table, rows = found
    return [
        ProgressRow(
            phase=r.get("Phase", ""),
            plans_complete=r.get("Plans Complete", ""),
            status=r.get("Status", ""),
            completed=r.get("Completed", ""),
            milestone=r.get("Milestone"),
        )
        for r in rows
    ]


def parse_roadmap(content: str, *, state_milestone: str | None = None) -> Roadmap:
    """Parse the active scope of a ROADMAP.

    The ``phases`` come from phase sections; a phase listed only in the checklist or the progress
    table is synthesised with the name its entry gives.  Each phase's ``checked`` is its checklist box.
    """
    scope = current_milestone_scope(content, state_milestone)
    phases = parse_phase_sections(scope)
    checklist = parse_checklist(scope)
    by_key = {phase_key(c.number): c for c in checklist}
    for p in phases:
        entry = by_key.get(phase_key(p.number))
        p.checked = entry.checked if entry else None
    seen = {phase_key(p.number) for p in phases}
    progress = parse_progress_rows(scope, milestone=state_milestone)
    if not phases:
        for c in checklist:
            phases.append(RoadmapPhase(number=c.number, name=f"Phase {c.number}", checked=c.checked))
            seen.add(phase_key(c.number))
    for row in progress:
        token = re.match(r"^[A-Za-z]?\d\S*?(?=\.?(?:\s|$))", row.phase.strip())
        if token and phase_key(token.group(0)) not in seen and not is_sentinel_phase_id(token.group(0)):
            name = re.sub(r"^[A-Za-z]?\d\S*?\.?\s*", "", row.phase.strip()) or f"Phase {token.group(0)}"
            phases.append(RoadmapPhase(number=token.group(0), name=name))
            seen.add(phase_key(token.group(0)))
    return Roadmap(
        phases=phases, checklist=checklist, progress=progress, milestones=list_milestone_headings(content)
    )


# -- progress derivation ---------------------------------------------------------------------


class RoadmapProgress(BaseModel):
    """What the progress table says (``None`` when it says nothing countable)."""

    completed_phases: int | None = None
    total_phases: int | None = None
    total_plans: int | None = None


def derive_progress_from_roadmap(content: str, milestone: str | None = None) -> RoadmapProgress:
    """Completed and total phases and plans from the Progress table (idempotent: counts ``Complete`` rows)."""
    found = locate_progress_table(content, milestone=milestone)
    if found is None:
        return RoadmapProgress()
    _table, rows = found
    data = [
        r
        for r in rows
        if re.match(r"^\d", r.get("Phase", "").strip())
        and not is_sentinel_phase_id(r.get("Phase", "").strip())
    ]
    total = len(data) or None
    done = sum(1 for r in data if parse_roadmap_status_cell(r.get("Status")) == "complete") or None
    plans = 0
    for r in rows:
        m = re.search(r"(\d+)\s*/\s*(\d+)", (r.get("Plans Complete") or "").strip())
        if m:
            plans += int(m.group(2))
    return RoadmapProgress(completed_phases=done, total_phases=total, total_plans=plans or None)


# -- analyze -------------------------------------------------------------------------------------


class AnalyzedPhase(BaseModel):
    """One phase of :class:`RoadmapAnalysis`."""

    number: str
    name: str
    goal: str | None = None
    mode: str | None = None
    depends_on: str | None = None
    plan_count: int = 0
    summary_count: int = 0
    has_context: bool = False
    has_research: bool = False
    disk_status: str = "no_directory"
    roadmap_complete: bool = False
    directory: str | None = None
    status_error: str | None = None


class RoadmapAnalysis(BaseModel):
    """The derived position of a project (upstream ``roadmap analyze``)."""

    phases: list[AnalyzedPhase] = Field(default_factory=list)
    phase_count: int = 0
    completed_phases: int = 0
    total_plans: int = 0
    total_summaries: int = 0
    progress_percent: int | None = None
    current_phase: str | None = None
    next_phase: str | None = None
    checkbox_conflict: list[dict[str, Any]] = Field(default_factory=list)
    roadmap_record: dict[str, bool] | None = None
    missing_phase_details: list[str] | None = None
    milestones: list[dict[str, str]] = Field(default_factory=list)
    error: str | None = None


async def analyze_roadmap(tree: PlanningTree, *, state_milestone: str | None = None) -> RoadmapAnalysis:
    """Analyse ``.planning/ROADMAP.md`` against the phase directories.

    ``current_phase`` is the first phase whose disk status is planned, partial or executed;
    ``next_phase`` the first that is empty, absent, discussed or researched.  ``checkbox_conflict``
    lists phases whose checklist box disagrees with the disk.  A report with a status outside the
    closed set is carried as ``status_error`` of its phase (upstream fails the command with it).
    """
    content = await tree.read_planning("ROADMAP.md")
    if content is None:
        return RoadmapAnalysis(error="ROADMAP.md not found")
    roadmap = parse_roadmap(content, state_milestone=state_milestone)
    dirs = await tree.subdirs(tree.phases)
    analysis = RoadmapAnalysis(milestones=roadmap.milestones)
    first_error: str | None = None
    for phase in roadmap.phases:
        matches = match_phase_dirs(dirs, phase.number).matches
        item = AnalyzedPhase(
            number=phase.number,
            name=phase.name,
            goal=phase.goal,
            mode=phase.mode,
            depends_on=phase.depends_on,
            roadmap_complete=bool(phase.checked),
        )
        if matches:
            directory = f"{tree.phases}/{matches[0]}"
            scan = await scan_phase_plans(tree, directory)
            names = await tree.files(directory)
            item.directory = directory
            item.plan_count = scan.plan_count
            item.summary_count = scan.summary_count
            item.has_context = any(n == "CONTEXT.md" or n.endswith("-CONTEXT.md") for n in names)
            item.has_research = any(n == "RESEARCH.md" or n.endswith("-RESEARCH.md") for n in names)
            ps = await phase_status(tree, directory)
            if ps.status_error and first_error is None:
                first_error = ps.status_error
            item.status_error = ps.status_error
            item.disk_status = to_disk_status(
                ps.status, has_research=item.has_research, has_context=item.has_context
            )
        analysis.phases.append(item)
    phases = analysis.phases
    current = next((p for p in phases if p.disk_status in ("planned", "partial", "executed")), None)
    nxt = next(
        (p for p in phases if p.disk_status in ("empty", "no_directory", "discussed", "researched")), None
    )
    analysis.phase_count = len(phases)
    analysis.completed_phases = sum(1 for p in phases if p.disk_status == "complete")
    analysis.total_plans = sum(p.plan_count for p in phases)
    analysis.total_summaries = sum(p.summary_count for p in phases)
    analysis.progress_percent = clamp_percent(analysis.total_summaries, analysis.total_plans)
    analysis.current_phase = current.number if current else None
    analysis.next_phase = nxt.number if nxt else None
    detail_keys = {phase_key(p.number) for p in roadmap.phases if p.section}
    analysis.checkbox_conflict = [
        {
            "number": p.number,
            "roadmap_complete": p.roadmap_complete,
            "disk_status": p.disk_status,
            "plan_count": p.plan_count,
            "summary_count": p.summary_count,
        }
        for p, rp in zip(phases, roadmap.phases, strict=True)
        if rp.checked is not None and rp.checked != (p.disk_status == "complete")
    ]
    record: dict[str, bool] = {}
    for c in roadmap.checklist:
        k = phase_key(c.number)
        record[k] = record.get(k, True) and c.checked
    for row in roadmap.progress:
        token = re.match(r"^[A-Za-z]?\d\S*?(?=\.?(?:\s|$))", row.phase.strip())
        if token and not is_sentinel_phase_id(token.group(0)):
            k = phase_key(token.group(0))
            record[k] = record.get(k, True) and parse_roadmap_status_cell(row.status) == "complete"
    analysis.roadmap_record = record
    missing = [c.number for c in roadmap.checklist if phase_key(c.number) not in detail_keys]
    analysis.missing_phase_details = missing or None
    analysis.error = first_error
    return analysis


def next_incomplete_phase(analysis: RoadmapAnalysis) -> AnalyzedPhase | None:
    """The first phase whose disk status is not ``complete`` (the edge to the next phase of the flow)."""
    return next((p for p in analysis.phases if p.disk_status != "complete"), None)


# -- writers ---------------------------------------------------------------------------------


def _edit_phase_section(content: str, number: str, edit: Callable[[str], str]) -> str:
    bounds = phase_section_bounds(content, number)
    if bounds is None:
        return content
    return content[: bounds[0]] + edit(content[bounds[0] : bounds[1]]) + content[bounds[1] :]


def _write_plans_field(body: str, summary_count: int, plan_count: int) -> str:
    new = f"{summary_count}/{plan_count} plans complete"
    m = re.search(r"^([ \t]*\*\*Plans(?::\*\*|\*\*:)[ \t]*)([^\r\n]*)$", body, re.M | re.I) or re.search(
        r"^([ \t]*Plans:[ \t]*)([^\r\n]*)$", body, re.M
    )
    if not m:
        return body
    value = m.group(2)
    prefix = re.match(r"^(?:\d+\s*/\s*\d+\s+plans(?:\s+(?:complete|executed))?|\d+\s+plans?)", value, re.I)
    placeholder = re.match(r"^\[\s*Number of plans\b[\s\S]*\]$", value.strip(), re.I)
    if not prefix and not placeholder:
        return body
    rewritten = new + (value[prefix.end() :] if prefix else "")
    return body[: m.start(2)] + rewritten + body[m.end(2) :]


def mark_phase_complete_in_roadmap(
    content: str,
    number: str,
    *,
    today: str,
    plan_count: int,
    summary_count: int,
    summary_files: list[str],
    plan_files: list[str],
) -> tuple[str, bool]:
    """Tick the phase's checklist entry (``(completed YYYY-MM-DD)``), set its progress-table row and ``Plans:`` field, tick its plan rows.

    Returns ``(new content, phase_was_already_complete)``.  The Status cell is set to ``Complete``
    unless it already reads complete; the Completed cell keeps an existing ``YYYY-MM-DD``.
    """
    from gsd_langgraph.planning.plans import summary_pairs_with_any_plan

    src = phase_markdown_regex_source(number)
    unchecked = re.compile(
        rf"^(﻿?[ \t]*[-*][ \t]{{1,4}}\[) (\][ \t]*{_BOLD}Phase[ \t]+{src}{OPTIONAL_PHASE_TAG}[:\s][^\r\n]*)",
        re.I | re.M,
    )
    checked = re.compile(
        rf"^﻿?[ \t]*[-*][ \t]{{1,4}}\[[xX]\][ \t]*{_BOLD}Phase[ \t]+{src}{OPTIONAL_PHASE_TAG}[:\s]", re.M
    )
    already = any(checked.match(line) for line in content.split("\n"))
    cell_re = re.compile(rf"^{src}\.?(?:\s|$)", re.I)

    def row_match(row: dict[str, str]) -> bool:
        return bool(cell_re.match(row.get("Phase", "").strip()))

    if not already:
        found = locate_progress_table(content)
        if found is not None:
            already = any(
                row_match(r) and parse_roadmap_status_cell(r.get("Status")) == "complete" for r in found[1]
            )

    def mutate(text: str) -> str:
        lines = text.split("\n")
        flags = mask_fenced_lines(text)
        for i, line in enumerate(lines):
            if not flags[i] and unchecked.match(line):
                lines[i] = unchecked.sub(
                    lambda m: f"{m.group(1)}x{m.group(2)} (completed {today})", line, count=1
                )
        text = "\n".join(lines)
        found = locate_progress_table(text)
        if found is not None:
            table = found[0]
            for idx, row in enumerate(table.rows):
                if not row_match(row):
                    continue
                for column, value in (
                    ("Plans Complete", f" {summary_count}/{plan_count} "),
                    (
                        "Status",
                        lambda cur: (
                            cur
                            if parse_roadmap_status_cell(cur) == "complete"
                            else f" {to_roadmap_status_cell('COMPLETE').ljust(11)} "
                        ),
                    ),
                    (
                        "Completed",
                        lambda cur: cur if re.fullmatch(r"\d{4}-\d{2}-\d{2}", cur.strip()) else f" {today} ",
                    ),
                ):
                    if column in table.columns:
                        text = update_table_cell(text, table, idx, column, value)
                        refreshed = locate_progress_table(text)
                        if refreshed is not None:
                            table = refreshed[0]
                break
        return text

    def edit_section(body: str) -> str:
        body = _write_plans_field(body, summary_count, plan_count)
        for summary in summary_files:
            plan_id = summary.replace("-SUMMARY.md", "").replace("SUMMARY.md", "")
            if plan_id and summary_pairs_with_any_plan(plan_files, summary):
                body = tick_plan_row(body, plan_id)
        return body

    scope_start = 0
    updated = mutate(content)
    updated = _edit_phase_section(updated, number, edit_section)
    _ = scope_start
    return updated, already


def update_plan_progress(content: str, number: str, summary_count: int, plan_count: int) -> str:
    """Set the progress-table row of one phase to ``summary_count/plan_count`` and ``Planned`` / ``In Progress`` / ``Complete``."""
    found = locate_progress_table(content)
    if found is None:
        return content
    table, _rows = found
    cell_re = re.compile(rf"^{phase_markdown_regex_source(number)}\.?(?:\s|$)", re.I)
    status = (
        "Complete"
        if plan_count and summary_count >= plan_count
        else ("In Progress" if summary_count else "Planned")
    )
    for idx, row in enumerate(table.rows):
        if cell_re.match(row.get("Phase", "").strip()):
            content = update_table_cell(
                content, table, idx, "Plans Complete", f" {summary_count}/{plan_count} "
            )
            refreshed = locate_progress_table(content)
            if refreshed is not None and "Status" in refreshed[0].columns:
                content = update_table_cell(
                    content,
                    refreshed[0],
                    idx,
                    "Status",
                    lambda cur: (
                        cur
                        if parse_roadmap_status_cell(cur) == "complete" and status != "Complete"
                        else f" {status} "
                    ),
                )
            break
    return content


def phase_display_name(content: str | None, number: str | None) -> str | None:
    """The display name of a phase from the ROADMAP, with the ``(INSERTED)`` marker removed."""
    if not content or not number:
        return None
    for p in parse_phase_sections(content):
        if phase_key(p.number) == phase_key(number):
            return p.name
    for c in parse_checklist(content):
        if phase_key(c.number) == phase_key(number):
            return c.text or None
    return None


def roadmap_declared_phase_nums(content: str) -> list[int]:
    """Integer phase numbers the roadmap itself declares (a section heading or a checklist entry), sentinels excluded."""
    nums: set[int] = set()
    for m in PHASE_HEADING_RE.finditer(content):
        n = re.match(r"^\d+", m.group(1))
        if n and not is_sentinel_phase_id(m.group(1)):
            nums.add(int(n.group(0)))
    for c in parse_checklist(content):
        n = re.match(r"^\d+", c.number)
        if n and not is_sentinel_phase_id(c.number):
            nums.add(int(n.group(0)))
    return sorted(nums)


def add_phase(content: str, number: int | str, description: str) -> str:
    """Append a phase to the roadmap: a checklist entry, a section and a progress row (``phase add``).

    The section carries ``**Goal**: [To be planned]`` and ``**Depends on**`` the nearest earlier
    declared phase (``Nothing`` for the first).
    """
    declared = roadmap_declared_phase_nums(content)
    n = int(number) if isinstance(number, str) and number.isdigit() else number
    depends = "Nothing"
    if isinstance(n, int):
        earlier = [d for d in declared if d < n]
        if earlier:
            depends = f"Phase {max(earlier)}"
    block = f"\n### Phase {n}: {description}\n**Goal**: [To be planned]\n**Depends on**: {depends}\n**Plans**: 0 plans\n\nPlans:\n- [ ] TBD (run plan-phase {n} to break down)\n"
    entry = f"- [ ] **Phase {n}: {description}**"
    result = content
    checklist = list(CHECKLIST_ENTRY_RE.finditer(result))
    if checklist:
        last = checklist[-1]
        eol = result.find("\n", last.end())
        eol = len(result) if eol == -1 else eol
        result = result[:eol] + "\n" + entry + result[eol:]
    progress = locate_progress_table(result)
    if progress is not None:
        table = progress[0]
        lines = result.split("\n")
        row = (
            "| "
            + " | ".join(
                {
                    "Phase": f"{n}. {description}",
                    "Plans Complete": "0/0",
                    "Status": "Not started",
                    "Completed": "-",
                }.get(c, "")
                for c in table.columns
            )
            + " |"
        )
        lines.insert(table.last_line + 1, row)
        result = "\n".join(lines)
    prog_heading = re.search(r"^## Progress\b", result, re.M)
    if prog_heading:
        result = (
            result[: prog_heading.start()].rstrip("\n") + "\n" + block + "\n" + result[prog_heading.start() :]
        )
    else:
        result = result.rstrip("\n") + "\n" + block
    return result


def insert_phase(content: str, after: str, number: str, description: str) -> str:
    """Insert a decimal phase after ``after`` (``phase insert``): a ``### Phase N.M: Name (INSERTED)`` section and a checklist entry."""
    entry = f"- [ ] **Phase {number}: {description}** (INSERTED)"
    block = f"\n### Phase {number}: {description} (INSERTED)\n**Goal**: [Urgent work - to be planned]\n**Depends on**: Phase {after}\n**Plans**: 0 plans\n\nPlans:\n- [ ] TBD (run plan-phase {number} to break down)\n"
    result = content
    bounds = phase_section_bounds(result, after)
    if bounds is None:
        raise ValueError(f"Phase {after} not found in ROADMAP.md")
    result = result[: bounds[1]].rstrip("\n") + "\n" + block + result[bounds[1] :]
    src = phase_markdown_regex_source(after)
    pat = re.compile(
        rf"{_LINE_OPEN}\[[ xX]\][ \t]*{_BOLD}Phase[ \t]+{src}{OPTIONAL_PHASE_TAG}[:\s][^\r\n]*", re.I | re.M
    )
    m = pat.search(result)
    if m:
        eol = result.find("\n", m.end())
        eol = len(result) if eol == -1 else eol
        result = result[:eol] + "\n" + entry + result[eol:]
    return result


# -- wave annotation (roadmap annotate-dependencies) -------------------------------------------

GENERATED_MARK = " <!-- gsd:generated -->"
_ID_CHAR = "A-Za-z0-9_"
_PLANS_BLOCK_RE = re.compile(
    r"(?:^|\r?\n)(\*{0,2}Plans\*{0,2}:[^\r\n]*\r?\n)"
    r"((?:[ \t]*-\s*\[[ x]\][^\r\n]*\r?\n?"
    rf"|(?:[ \t]*\r?\n)+(?=[ \t]*-\s*\[[ x]\]\s*[{_ID_CHAR}.-]+?(?:-PLAN\.md|\.md|:|\s—))"
    r"|\s*\*\*Wave\s+\d+\*\*(?: \*\(blocked on Wave \d+ completion\)\*)?[ \t]*(?:\r?\n|\Z)(?=\s*-\s*\[[ x]\]))+)"
    r"(\s*\*\*Cross-cutting constraints:\*\*(" + re.escape(GENERATED_MARK) + r")?[ \t]*(?:\r?\n|\Z)"
    r"(?:[ \t]*-[ \t]+[^\r\n]*\r?\n?)*(?:[ \t]*\r?\n)?)?",
    re.I,
)
_PLAN_ID_RE = re.compile(rf"\[\s*[x ]\s*\]\s*([{_ID_CHAR}.-]+?)(?:-PLAN\.md|\.md|:|\s—)", re.I)
_VALID_PLAN_ID_RE = re.compile(rf"[{_ID_CHAR}][{_ID_CHAR}.-]*")
_BULLET_RE = re.compile(r"^\s*-\s+")
_CHECKBOX_LINE_RE = re.compile(r"^\s*-\s*\[[ x]\]", re.I)
_STRANDED_ROW_RE = re.compile(r"^[ \t]*[-*+][ \t]+\[[ \t]*[xX ]?[ \t]*\]")
_TRUTH_KEYS = ("statement", "title", "text", "name", "rule", "path", "provides")


@dataclass(frozen=True)
class PlanAnnotationData:
    """What the wave annotation reads of one PLAN: its id (the file name without ``-PLAN.md``), wave and ``must_haves.truths``."""

    plan_id: str
    wave: int
    truths: list[Any] = field(default_factory=list)


class RoadmapAnnotation(BaseModel):
    """The result of annotating a ROADMAP: the new ``content``, whether it changed, and what was reported.

    ``warnings`` are the lines upstream writes to stderr.
    """

    content: str
    updated: bool = False
    waves: int = 0
    cross_cutting_constraints: int = 0
    skipped: str | None = None
    stale_legacy_constraints: list[str] = Field(default_factory=list)
    dropped_generated_constraints: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class AnnotationOutcome(RoadmapAnnotation):
    """The result of :func:`annotate_dependencies`: a :class:`RoadmapAnnotation` or a decline (``reason`` and its ``disclosure``)."""

    phase: str = ""
    reason: str | None = None
    disclosure: str | None = None


def coerce_truth(truth: object) -> str:
    """A ``must_haves.truths`` item as text (upstream ``coerceTruthToString``): scalars as strings, maps by their first title-bearing key."""
    if truth is None:
        return ""
    if isinstance(truth, bool):
        return "true" if truth else "false"
    if isinstance(truth, str):
        return truth
    if isinstance(truth, int | float):
        return str(truth)
    if isinstance(truth, dict):
        for key in _TRUTH_KEYS:
            value = truth.get(key)
            if isinstance(value, str) and value.strip():
                return value
            if isinstance(value, bool):
                return "true" if value else "false"
            if isinstance(value, int | float):
                return str(value)
    return ""


def normalize_markdown_write(text: str) -> str:
    """The form a ``.md`` file is persisted in: LF line ends, blank-line runs collapsed outside the frontmatter, one trailing newline."""
    text = text.replace("\r\n", "\n")
    head = ""
    fence = re.match(r"---[ \t]*\n(?:[\s\S]*?\n)?---[ \t]*(?:\n|\Z)", text)
    if fence:
        head, text = text[: fence.end()], text[fence.end() :]
    return head + re.sub(r"\n{3,}", "\n\n", text).rstrip("\n") + "\n" if (head or text) else text


def _detect_eol(content: str) -> str:
    crlf = content.count("\r\n")
    bare = content.count("\n") - crlf
    return "\r\n" if bare == 0 or crlf >= bare else "\n"


def _split_eol(text: str) -> list[str]:
    return re.split(r"\r?\n", text)


def _stranded_row(rest: list[str]) -> str | None:
    for line in rest:
        if _STRANDED_ROW_RE.match(line):
            return line
        if re.match(r"#{1,6}\s", line) or (
            re.match(r"\S", line) and not re.match(r"(?:[-*+]\s|\*\*Wave\s+\d+\*\*)", line, re.I)
        ):
            return None
    return None


def annotate_roadmap(content: str, number: str, plans: list[PlanAnnotationData]) -> RoadmapAnnotation:
    """Annotate the plan list of phase ``number`` in ``content`` with wave headers and cross-cutting constraints.

    Port of the patch of upstream ``cmdRoadmapAnnotateDependencies``.  A bold ``**Wave N**`` header
    (``*(blocked on Wave M completion)*`` from the second on) precedes each wave group when there is
    more than one wave, and the ``must_haves.truths`` shared by two or more plans are listed under
    ``**Cross-cutting constraints:**``.  A re-run regenerates the annotation; an unchanged result is
    not an update.  A checklist row that the Plans-block grammar rejects leaves the file untouched and
    reports ``skipped = "unrecognised_checklist_row"``.  Writes are compared and persisted in the
    normalized form of :func:`normalize_markdown_write`.
    """
    from gsd_langgraph.planning.cli.args import diagnostic_token

    by_wave: dict[int, list[PlanAnnotationData]] = {}
    for plan in plans:
        by_wave.setdefault(plan.wave, []).append(plan)
    counts: dict[str, list[Any]] = {}
    for plan in plans:
        seen: set[str] = set()
        for truth in plan.truths:
            text = coerce_truth(truth).strip()
            key = text.lower()
            if not key or key in seen:
                continue
            seen.add(key)
            counts.setdefault(key, [0, text])[0] += 1
    cross = [text for count, text in counts.values() if count >= 2]
    result = RoadmapAnnotation(content=content, waves=len(by_wave), cross_cutting_constraints=len(cross))

    def warn(head: str, tail: str) -> None:
        result.warnings.append(
            f"[gsd-tools] WARNING: roadmap annotate-dependencies {head}{diagnostic_token(number)}{tail}"
        )

    eol = _detect_eol(content)
    heading = re.compile(
        rf"(#{{2,4}}\s*Phase\s+{phase_markdown_regex_source(number)}{OPTIONAL_PHASE_TAG}:[^\n]*)", re.I
    )
    phase_match = heading.search(content)
    if not phase_match:
        return result
    start = phase_match.start()
    following = re.search(r"\n#{2,4}\s+Phase\s+[0-9]", content[start:][1:], re.I)
    end = start + 1 + following.start() if following else len(content)
    section = content[start:end]

    block = _PLANS_BLOCK_RE.search(section)
    if not block:
        return result
    header, existing = block.group(1), block.group(2)
    list_lines = [ln for ln in _split_eol(existing) if _CHECKBOX_LINE_RE.match(ln)]
    if not list_lines:
        return result
    old_block = _split_eol(block.group(3)) if block.group(3) else []
    stranded = None if block.group(3) else _stranded_row(_split_eol(section[block.end() :]))
    if stranded is not None:
        warn(
            f"skipped — unrecognised checklist row {diagnostic_token(stranded.strip())} splits the Plans list of phase ",
            ".\n",
        )
        result.skipped = "unrecognised_checklist_row"
        return result

    plan_by_id: dict[str, PlanAnnotationData] = {}
    for plan in plans:
        plan_by_id.setdefault(plan.plan_id, plan)
    lines_by_wave: dict[int, list[str]] = {}
    for line in list_lines:
        found = _PLAN_ID_RE.search(line)
        plan_id = found.group(1) if found else None
        if plan_id and not _VALID_PLAN_ID_RE.fullmatch(plan_id):
            continue
        entry = plan_by_id.get(plan_id) if plan_id else None
        lines_by_wave.setdefault(entry.wave if entry else 1, []).append(line)

    out: list[str] = []
    waves = sorted(lines_by_wave)
    for i, wave in enumerate(waves):
        if len(waves) > 1:
            dep = f" *(blocked on Wave {waves[i - 1]} completion)*" if i > 0 else ""
            out.append(f"**Wave {wave}**{dep}")
        out.extend(lines_by_wave[wave])
        if i < len(waves) - 1:
            out.append("")
    if cross:
        out.extend(["", f"**Cross-cutting constraints:**{GENERATED_MARK}"])
        out.extend(f"- {text}" for text in cross)
        out.append("")

    if block.group(3):
        unknown = [
            ln
            for ln in old_block
            if _BULLET_RE.match(ln) and _BULLET_RE.sub("", ln, count=1).strip().lower() not in counts
        ]
        texts = [_BULLET_RE.sub("", ln, count=1).strip() for ln in unknown]
        names = "; ".join(diagnostic_token(t) for t in texts)
        if unknown and block.group(4):
            result.dropped_generated_constraints = texts
            warn(
                f"dropped {len(unknown)} bullet(s) under the generated constraints heading that match no current plan truth in phase ",
                f": {names} — put your own bullets after a blank line.\n",
            )
        elif unknown:
            if not cross:
                out.append("")
            out.extend(unknown)
            result.stale_legacy_constraints = texts
            warn(
                f"kept {len(unknown)} bullet(s) under a pre-#5321 constraints block that match no current plan truth in phase ",
                f": {names} — delete any that are stale.\n",
            )
    if len(old_block) > 2 and not old_block[-2].strip() and out[-1] != "":
        out.append("")

    leading = re.match(r"\r?\n", block.group(0))
    new_section = section.replace(
        block.group(0), (leading.group(0) if leading else "") + header + eol.join(out) + eol, 1
    )
    updated = content[:start] + new_section + content[end:]
    if normalize_markdown_write(updated) != normalize_markdown_write(content):
        result.content = normalize_markdown_write(updated)
        result.updated = True
    return result


def _js_parse_int(value: object) -> int:
    found = re.match(r"\s*([+-]?\d+)", str(value))
    return int(found.group(1)) if found else 0


async def read_plan_annotation_data(
    tree: PlanningTree, directory: str, plan_files: list[str]
) -> list[PlanAnnotationData]:
    """The wave and truths of each readable plan of a phase directory (an unreadable plan is skipped)."""
    from gsd_langgraph.planning.frontmatter import (
        FrontmatterRefused,
        extract_frontmatter,
        parse_must_haves_block,
    )

    data: list[PlanAnnotationData] = []
    for plan_file in plan_files:
        text = await tree.read(f"{directory}/{plan_file}")
        if text is None:
            continue
        try:
            wave = _js_parse_int(extract_frontmatter(text).get("wave", "")) or 1
        except FrontmatterRefused:
            continue
        plan_id = re.sub(r"PLAN\.md$", "", re.sub(r"-PLAN\.md$", "", plan_file, flags=re.I), flags=re.I)
        data.append(PlanAnnotationData(plan_id, wave, parse_must_haves_block(text, "truths")))
    return data


async def annotate_dependencies(
    tree: PlanningTree,
    number: str,
    *,
    locate: Callable[[str], Awaitable[tuple[str, list[str]] | None]] | None = None,
) -> AnnotationOutcome:
    """``roadmap annotate-dependencies``: annotate the ROADMAP plan list of phase ``number`` from its PLAN frontmatter and write it.

    ``locate`` maps the phase number to its directory and plan files (``None`` when the phase does not
    exist); by default the phase is found under ``phases/``.  A ROADMAP, phase or plan list that is
    missing is a decline: the outcome carries ``reason`` and the ``disclosure`` upstream writes to stderr.
    """
    from gsd_langgraph.planning.cli.args import diagnostic_token

    def declined(reason: str, disclosure: str) -> AnnotationOutcome:
        return AnnotationOutcome(
            content="",
            phase=number,
            reason=reason,
            disclosure=f"roadmap annotate-dependencies skipped — {disclosure}",
        )

    roadmap_path = tree.path("ROADMAP.md")
    content = await tree.read(roadmap_path)
    if content is None:
        return declined("ROADMAP.md not found", "ROADMAP.md not found.")
    if locate is None:
        from gsd_langgraph.planning.phase import find_phase

        async def locate(phase: str) -> tuple[str, list[str]] | None:
            info = await find_phase(tree, phase)
            return (info.directory or "", info.plans) if info.found else None

    located = await locate(number)
    token = diagnostic_token(number)
    if located is None:
        return declined(f"phase {number} not found", f"phase {token} not found.")
    directory, plan_files = located
    if not plan_files:
        return declined(f"phase {number} has no plans", f"phase {token} has no plans.")
    plans = await read_plan_annotation_data(tree, directory, plan_files)
    if not plans:
        return declined(
            "could not read plan frontmatter", "could not read plan frontmatter for any plan in this phase."
        )
    annotation = annotate_roadmap(content, number, plans)
    if annotation.updated:
        await tree.write(roadmap_path, annotation.content)
    return AnnotationOutcome(**annotation.model_dump(), phase=number)


__all__ = [
    n
    for n in globals()
    if not n.startswith("_")
    and n not in {"annotations", "Any", "Callable", "Awaitable", "dataclass", "field"}
]
_ = (compare_phase_num, extract_phase_token, normalize_phase_name, extract_tagged_blocks)
