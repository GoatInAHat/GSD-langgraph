"""REQUIREMENTS.md: checkboxes, the traceability table, completion and revert.

Port of upstream ``milestone.cmdRequirementsMarkComplete`` and ``cmdRequirementsRevertPhase`` (the
rule of ``references/execute-phase-requirement-revert.md``: a ``gaps_found`` verdict must not leave
this phase's requirements ``Complete``, and only this phase's ids are touched), ``ready-ids`` and the
coverage of requirement ids by plans.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

from gsd_langgraph.planning.frontmatter import extract_frontmatter
from gsd_langgraph.planning.markdown import Table, find_tables, update_table_cell

REQ_ID = re.compile(r"[A-Z][A-Z0-9]*-\d+")


def parse_req_ids(raw: Sequence[str] | str) -> list[str]:
    """Ids from ``REQ-01,REQ-02``, ``[REQ-01 REQ-02]`` or a list of such strings."""
    text = " ".join(raw) if not isinstance(raw, str) else raw
    return [t.strip() for t in re.split(r"[,\s]+", re.sub(r"[\[\]]", "", text)) if t.strip()]


def _traceability_tables(content: str) -> list[Table]:
    out = []
    for table in find_tables(content):
        first = table.columns[0].strip().lower() if table.columns else ""
        if "status" in [c.lower() for c in table.columns] and (
            first in ("requirement", "requirement id", "req-id", "req id", "reqid", "id")
            or first.startswith("req")
        ):
            out.append(table)
    return out


def _row_matches(row_value: str, req_id: str) -> bool:
    return row_value.strip().lower() == req_id.lower()


def _update_status(content: str, req_id: str, transform) -> tuple[str, bool, bool]:  # type: ignore[no-untyped-def]
    """Apply ``transform(current)`` to the Status cell of the row of ``req_id``; returns ``(content, row_found, changed)``."""
    for table in _traceability_tables(content):
        first = table.columns[0]
        status_col = next(c for c in table.columns if c.lower() == "status")
        for idx, row in enumerate(table.rows):
            if _row_matches(row.get(first, ""), req_id):
                cell = row.get(status_col, "")
                new = transform(f" {cell} ")
                if new.strip() != cell.strip():
                    return update_table_cell(content, table, idx, status_col, new), True, True
                return content, True, False
    return content, False, False


def traceability_row_exists(content: str, req_id: str) -> bool:
    """True when the traceability table has a row for ``req_id`` (whether or not it has a Status column)."""
    for table in find_tables(content):
        for row in table.rows:
            if row and _row_matches(next(iter(row.values()), ""), req_id):
                return True
    return False


class MarkCompleteResult(BaseModel):
    """Outcome of :func:`mark_requirements_complete`."""

    content: str
    updated: bool = False
    marked_complete: list[str] = Field(default_factory=list)
    already_complete: list[str] = Field(default_factory=list)
    not_found: list[str] = Field(default_factory=list)
    table_unmatched: list[str] = Field(default_factory=list)
    total: int = 0


def mark_requirements_complete(content: str, req_ids: Sequence[str]) -> MarkCompleteResult:
    """Tick the checkbox of each id and set its traceability Status to ``Complete`` (from ``Pending`` / ``In Progress`` / ``Gaps Found``).

    When a traceability row exists but its Status was not changeable the checkbox flip is undone,
    so the two surfaces never disagree.
    """
    ids = parse_req_ids(list(req_ids))
    marked, already, missing, unmatched = [], [], [], []
    has_table = (
        re.search(r"^\|\s*(?:Requirement(?:\s*ID)?|REQ[-\s]?ID)\s*\|", content, re.I | re.M) is not None
    )
    for rid in ids:
        before = content
        box = re.compile(rf"(-\s*\[)[ ](\]\s*\*\*{re.escape(rid)}\*\*)", re.I)
        flipped_text = box.sub(r"\1x\2", content)
        flipped = flipped_text != before
        if flipped:
            content = flipped_text
        table_hit = {"v": False}

        def to_complete(current: str, _hit: dict[str, bool] = table_hit) -> str:
            if re.fullmatch(r"(?:pending|in progress|gaps found)", current.strip(), re.I):
                _hit["v"] = True
                return " Complete "
            return current

        content, row_found, _ = _update_status(content, rid, to_complete)
        checkbox_hit = flipped
        if flipped and row_found and not table_hit["v"]:
            content = before
            checkbox_hit = False
        current_cell = ""

        def probe(current: str) -> str:
            nonlocal current_cell
            current_cell = current
            return current

        _, has_row, _ = _update_status(content, rid, probe)
        done_box = re.search(rf"-\s*\[x\]\s*\*\*{re.escape(rid)}\*\*", content, re.I) is not None
        done_table = has_row and current_cell.strip().lower() == "complete"
        row_exists = has_table and has_row
        id_updated = table_hit["v"] if row_exists else (checkbox_hit or table_hit["v"])
        if id_updated:
            marked.append(rid)
        elif done_table or (done_box and not has_table):
            already.append(rid)
        elif not done_box and not done_table:
            missing.append(rid)
        if has_table and done_box and not has_row and not traceability_row_exists(content, rid):
            unmatched.append(rid)
    return MarkCompleteResult(
        content=content,
        updated=bool(marked),
        marked_complete=marked,
        already_complete=already,
        not_found=missing,
        table_unmatched=unmatched,
        total=len(ids),
    )


class RevertResult(BaseModel):
    """Outcome of :func:`revert_phase_requirements`."""

    content: str
    reverted: list[str] = Field(default_factory=list)
    unchanged: list[str] = Field(default_factory=list)
    total: int = 0


def revert_phase_requirements(content: str, req_ids: Sequence[str]) -> RevertResult:
    """Revert this phase's requirement ids out of ``Complete``: the checkbox is unticked and a ``Complete`` Status becomes ``Gaps Found``.

    Only the given ids are touched, so another phase's ``Complete`` row is never reverted.
    """
    ids = parse_req_ids(list(req_ids))
    reverted: list[str] = []
    unchanged: list[str] = []
    for rid in ids:
        did = False
        box = re.compile(rf"(-\s*\[)x(\]\s*\*\*{re.escape(rid)}\*\*)", re.I)
        after = box.sub(r"\1 \2", content)
        if after != content:
            content = after
            did = True
        hit = {"v": False}

        def to_gaps(current: str, _hit: dict[str, bool] = hit) -> str:
            if re.fullmatch(r"complete", current.strip(), re.I):
                _hit["v"] = True
                return " Gaps Found "
            return current

        content, _found, _changed = _update_status(content, rid, to_gaps)
        did = did or hit["v"]
        (reverted if did else unchanged).append(rid)
    return RevertResult(content=content, reverted=reverted, unchanged=unchanged, total=len(ids))


def ready_requirement_ids(
    plan_file: str, req_ids: Sequence[str], sibling_plans: dict[str, str], summarized: set[str]
) -> dict[str, list[str]]:
    """Which of ``req_ids`` may be marked complete now: those no *other* plan of the phase declares while still lacking a SUMMARY.

    ``sibling_plans`` maps plan file to text; ``summarized`` holds the plan files that have a SUMMARY.
    """
    ready: list[str] = []
    blocked: list[str] = []
    for rid in parse_req_ids(list(req_ids)):
        blocked_by_sibling = False
        for name, text in sibling_plans.items():
            if name == plan_file:
                continue
            fm = extract_frontmatter(text).get("requirements")
            declared = (
                [str(x).strip() for x in fm]
                if isinstance(fm, list)
                else parse_req_ids(fm)
                if isinstance(fm, str)
                else []
            )
            if any(d.lower() == rid.lower() for d in declared) and name not in summarized:
                blocked_by_sibling = True
                break
        (blocked if blocked_by_sibling else ready).append(rid)
    return {"ready": ready, "blocked": blocked}


def body_requirement_ids(content: str) -> list[str]:
    """``**REQ-01**`` ids of the active (non-deferred) body, for the unregistered-id warning of phase completion."""
    ids: list[str] = []
    in_fence = False
    deferred_depth = 0
    for line in re.split(r"\r?\n", content):
        if re.match(r"^\s*(?:```|~~~)", line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        h = re.match(r"^(#{1,6})\s+(.*)", line)
        if h:
            depth, text = len(h.group(1)), h.group(2)
            if deferred_depth > 0 and depth > deferred_depth:
                continue
            deferred_depth = depth if re.search(r"\b(?:deferred|backlog|future)\b", text, re.I) else 0
            continue
        if deferred_depth > 0:
            continue
        for m in re.finditer(r"\*\*([A-Z][A-Z0-9]*-\d+)\*\*", line):
            if m.group(1) not in ids:
                ids.append(m.group(1))
    return ids


def traceability_req_ids(content: str) -> set[str]:
    """The ids in the Traceability section's table rows."""
    m = re.search(r"^#{1,6}\s+Traceability\b", content, re.I | re.M)
    section = content[m.start() :] if m else ""
    return set(re.findall(r"\|\s*([A-Z][A-Z0-9]*-\d+)\s*\|", section))
