"""Plan coverage: requirements, decisions, threat ids, post-planning gaps.

* :func:`requirements_coverage` is the plan-phase gate "every phase REQ-ID is in a plan".
* :func:`gap_analysis` is upstream's post-planning gap analysis (``gap-checker``, #2493): REQ-IDs of
  REQUIREMENTS.md and D-IDs of CONTEXT.md against the text of the phase's plans, matched with word
  boundaries (``REQ-1`` never matches ``REQ-10``), as a ``Source | Item | Status`` table.
* :func:`find_duplicate_threat_ids` is the threat-ID uniqueness rule (#4683): a ``T-{phase}-NN`` row
  claimed by more than one live plan stops execution before dispatch.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from gsd_langgraph.planning.decisions import extract_decisions
from gsd_langgraph.planning.frontmatter import extract_frontmatter
from gsd_langgraph.planning.markdown import is_separator_row
from gsd_langgraph.planning.tree import PlanningTree

_THREAT_MODEL_BLOCK = re.compile(r"<threat_model>([\s\S]*?)</threat_model>", re.I)
_THREAT_ROW = re.compile(r"^[^\S\n]*\|[^\S\n]*(T-\d+(?:\.\d+)?-\d+)[^\S\n]*\|")


def extract_threat_register_ids(content: str) -> list[str]:
    """The ``T-NN-NN`` ids of the first cells of ``<threat_model>`` register rows (fenced code is prose, not a register)."""
    lines: list[str] = []
    in_fence = False
    for line in re.split(r"\r?\n", content):
        if re.match(r"^\s*(?:```|~~~)", line):
            in_fence = not in_fence
            lines.append("")
            continue
        lines.append("" if in_fence else line)
    ids: list[str] = []
    for block in _THREAT_MODEL_BLOCK.finditer("\n".join(lines)):
        for line in block.group(1).split("\n"):
            row = _THREAT_ROW.match(line)
            if row:
                ids.append(row.group(1))
    return ids


class ThreatDuplicate(BaseModel):
    """A threat id and the plan files that claim it."""

    id: str
    plans: list[str]


async def find_duplicate_threat_ids(tree: PlanningTree, phase_dir: str | None) -> list[ThreatDuplicate]:
    """Threat ids claimed by more than one live plan of the phase (superseded plans never hold ids)."""
    if not phase_dir:
        return []
    from gsd_langgraph.planning.plans import scan_phase_plans

    scan = await scan_phase_plans(tree, phase_dir)
    owners: dict[str, list[str]] = {}
    for plan_file in scan.plan_files:
        text = await tree.read(f"{phase_dir}/{plan_file}")
        if text is None:
            continue
        for tid in extract_threat_register_ids(text):
            claimed = owners.setdefault(tid, [])
            if plan_file not in claimed:
                claimed.append(plan_file)
    return [ThreatDuplicate(id=i, plans=sorted(p)) for i, p in sorted(owners.items()) if len(p) > 1]


def threat_id_report(duplicates: list[ThreatDuplicate], phase: str) -> str:
    """The hard-stop report of the threat-ID gate (execution is never offered anyway)."""
    rows = "\n".join(f"{d.id} — claimed by {', '.join(d.plans)}" for d in duplicates)
    return (
        "### GSD ► THREAT ID DUPLICATES — EXECUTION BLOCKED (#4683)\n\n"
        f"{rows}\n\n"
        "Threat IDs must be unique within a phase. Renumber the newer plans' registers to continue after the phase's highest in-use "
        f"`T-{{phase}}-NN` (see planner-gap-closure.md §9), then re-run /gsd:execute-phase {phase}."
    )


# -- requirements coverage ---------------------------------------------------------------------


class RequirementsCoverage(BaseModel):
    """Which of a phase's REQ-IDs some plan declares."""

    phase_req_ids: list[str] = Field(default_factory=list)
    covered: list[str] = Field(default_factory=list)
    uncovered: list[str] = Field(default_factory=list)

    @property
    def complete(self) -> bool:
        """True when every phase requirement is declared by a plan."""
        return not self.uncovered


def _fm_req_ids(text: str) -> list[str]:
    fm = extract_frontmatter(text).get("requirements")
    if isinstance(fm, list):
        return [str(x).strip() for x in fm if str(x).strip()]
    if isinstance(fm, str):
        return [t for t in re.split(r"[,\s]+", re.sub(r"[\[\]]", "", fm)) if t]
    return []


async def requirements_coverage(
    tree: PlanningTree, phase_dir: str, phase_req_ids: list[str]
) -> RequirementsCoverage:
    """Every phase REQ-ID must appear in the ``requirements`` frontmatter of at least one plan (case-insensitive)."""
    from gsd_langgraph.planning.plans import scan_phase_plans

    scan = await scan_phase_plans(tree, phase_dir)
    declared: set[str] = set()
    for plan_file in scan.plan_files:
        declared.update(i.lower() for i in _fm_req_ids(await tree.read(f"{phase_dir}/{plan_file}") or ""))
    wanted = [i for i in phase_req_ids if i.upper() != "TBD"]
    return RequirementsCoverage(
        phase_req_ids=wanted,
        covered=[i for i in wanted if i.lower() in declared],
        uncovered=[i for i in wanted if i.lower() not in declared],
    )


# -- gap analysis --------------------------------------------------------------------------------

_ID = r"[A-Z][A-Z0-9]*-[A-Za-z0-9_-]+"
_PHASE_REQ_ID_SHAPE = re.compile(r"^[A-Z][A-Z0-9]*-\d+$", re.I)
_PHASE_REQ_RANGE = re.compile(r"^([A-Z][A-Z0-9]*-)(\d+)\.\.([A-Z][A-Z0-9]*-)(\d+)$", re.I)
MAX_PHASE_REQ_RANGE = 100


def parse_requirements_md(req_md: str | None) -> list[tuple[str, str]]:
    """``(id, text)`` of the checkbox bullets ``- [ ] **ID**: text`` and the first-cell ids of table rows."""
    if not req_md:
        return []
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for m in re.finditer(rf"^[ \t]*[-*+][ \t]+\[[ xX]\][ \t]+\*\*({_ID})\*\*[ \t]*(.*)$", req_md, re.M):
        if m.group(1) not in seen:
            seen.add(m.group(1))
            out.append((m.group(1), re.sub(r"^\s*[—–:-]\s*", "", m.group(2)).strip()))
    lines = req_md.split("\n")
    for i, line in enumerate(lines):
        if "|" not in line or is_separator_row(line):
            continue
        if i + 1 < len(lines) and is_separator_row(lines[i + 1]):
            continue
        tm = re.match(rf"^\s*\|\s*({_ID})\s*\|", line)
        if tm and tm.group(1) not in seen:
            seen.add(tm.group(1))
            out.append((tm.group(1), ""))
    return out


def normalize_phase_req_ids(raw: object) -> list[str] | None:
    """Ids from a ``--phase-req-ids`` value; ``None`` for empty, ``null``, ``tbd`` or ``none``; ``REQ-01..REQ-03`` ranges are expanded (capped at 100)."""
    if raw is None:
        return None
    v = re.sub(r"[\"'\[\]()]", "", str(raw)).strip()
    if v == "" or re.fullmatch(r"(null|tbd|none)", v, re.I):
        return None
    expanded: list[str] = []
    for tok in (t for t in re.split(r"[\s,]+", v) if t):
        m = _PHASE_REQ_RANGE.match(tok)
        if (
            m
            and m.group(1).upper() == m.group(3).upper()
            and len(m.group(2)) == len(m.group(4))
            and int(m.group(2)) <= int(m.group(4))
            and int(m.group(4)) - int(m.group(2)) + 1 <= MAX_PHASE_REQ_RANGE
        ):
            expanded.extend(
                f"{m.group(1)}{n:0{len(m.group(2))}d}" for n in range(int(m.group(2)), int(m.group(4)) + 1)
            )
        else:
            expanded.append(tok)
    ids = [t for t in expanded if _PHASE_REQ_ID_SHAPE.match(t)]
    return ids or None


class GapRow(BaseModel):
    """A row of the gap table."""

    source: str
    item: str
    status: str


class GapResult(BaseModel):
    """Outcome of :func:`gap_analysis`."""

    enabled: bool = True
    rows: list[GapRow] = Field(default_factory=list)
    table: str = ""
    summary: str = ""
    covered: int = 0
    uncovered: int = 0
    total: int = 0
    unreadable: list[dict[str, str]] = Field(default_factory=list)


def _natural_key(s: str) -> str:
    return re.sub(r"(\d+)", lambda m: m.group(1).rjust(8, "0"), s)


def _sort_rows(rows: list[GapRow]) -> list[GapRow]:
    order = {"REQUIREMENTS.md": 0, "CONTEXT.md": 1}
    return sorted(rows, key=lambda r: (order.get(r.source, 99), _natural_key(r.item)))


def format_gap_table(rows: list[GapRow]) -> str:
    """The ``## Post-Planning Gap Analysis`` table."""
    if not rows:
        return "## Post-Planning Gap Analysis\n\nNo requirements or decisions to check.\n"
    ticks = {"Covered": "✓ Covered", "Missing from REQUIREMENTS.md": "⚠ Missing from REQUIREMENTS.md"}
    body = "\n".join(f"| {r.source} | {r.item} | {ticks.get(r.status, '✗ Not covered')} |" for r in rows)
    return (
        f"## Post-Planning Gap Analysis\n\n| Source | Item | Status |\n|--------|------|--------|\n{body}\n"
    )


async def gap_analysis(
    tree: PlanningTree, phase_dir: str, *, phase_req_ids: object = None, enabled: bool = True
) -> GapResult:
    """Post-planning gap analysis of a phase (``workflow.post_planning_gaps``, default true)."""
    if not enabled:
        return GapResult(
            enabled=False,
            summary="workflow.post_planning_gaps disabled — skipping post-planning gap analysis",
        )
    from gsd_langgraph.planning.plans import scan_phase_plans

    unreadable: list[dict[str, str]] = []
    wanted = normalize_phase_req_ids(phase_req_ids)
    req_md = await tree.read_planning("REQUIREMENTS.md")
    reqs = parse_requirements_md(req_md)
    ghost: list[str] = []
    if phase_req_ids is not None:
        if wanted is None:
            reqs = []
        else:
            found = {i for i, _ in reqs}
            reqs = [(i, t) for i, t in reqs if i in set(wanted)]
            ghost = [i for i in wanted if i not in found]
    files = await tree.files(phase_dir)
    ctx_name = next((f for f in files if f.endswith("-CONTEXT.md") or f == "CONTEXT.md"), None)
    ctx_text = await tree.read(f"{phase_dir}/{ctx_name}") if ctx_name else ""
    extraction = extract_decisions(ctx_text or "")
    scan = await scan_phase_plans(tree, phase_dir)
    if not scan.readable and not await tree.exists(phase_dir):
        unreadable.append({"reason": "the directory could not be listed", "span": phase_dir})
    plan_text = "\n".join([await tree.read(f"{phase_dir}/{f}") or "" for f in scan.plan_files])
    items = [("REQUIREMENTS.md", i) for i, _ in reqs] + [("CONTEXT.md", d.id) for d in extraction.decisions]
    mismatch = "## Post-Planning Gap Analysis\n\nextracted 0 of N — possible format mismatch in CONTEXT.md decisions block.\n"
    if extraction.outcome == "could-not-parse" and not items and not ghost:
        return GapResult(
            table=mismatch, summary="extracted 0 of N — possible format mismatch", unreadable=unreadable
        )
    if not items and not ghost:
        return GapResult(
            table=format_gap_table([]), summary="no requirements or decisions to check", unreadable=unreadable
        )
    rows = _sort_rows(
        [
            GapRow(
                source=s,
                item=i,
                status="Covered" if re.search(rf"\b{re.escape(i)}\b", plan_text) else "Not covered",
            )
            for s, i in items
        ]
        + [GapRow(source="REQUIREMENTS.md", item=i, status="Missing from REQUIREMENTS.md") for i in ghost]
    )
    covered = sum(1 for r in rows if r.status == "Covered")
    uncovered = len(rows) - covered
    summary = (
        f"✓ All {len(rows)} items covered by plans"
        if uncovered == 0
        else f"⚠ {uncovered} of {len(rows)} items not covered by any plan"
    )
    table = format_gap_table(rows) + "\n" + summary + "\n"
    if extraction.outcome == "could-not-parse":
        table += "\n" + mismatch
        summary += "; extracted 0 of N — possible format mismatch"
    return GapResult(
        rows=rows,
        table=table,
        summary=summary,
        covered=covered,
        uncovered=uncovered,
        total=len(rows),
        unreadable=unreadable,
    )
