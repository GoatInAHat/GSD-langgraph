"""The phase status ladder and its projections.

Port of upstream ``phase-status``: ``phase_status_from_facts`` is the ladder (first rung that
matches wins), and the ``to_*`` functions are its projections onto the vocabularies of the ROADMAP
progress table, ``roadmap analyze``'s ``disk_status``, ``init``'s ``completion_status`` and
``init progress``'s ``status``.
"""

from __future__ import annotations

import re
from typing import Literal

PhaseStatus = Literal["NOT_STARTED", "PLANNED", "IN_PROGRESS", "EXECUTED", "NEEDS_REVIEW", "COMPLETE"]
LADDER: tuple[PhaseStatus, ...] = (
    "NOT_STARTED",
    "PLANNED",
    "IN_PROGRESS",
    "EXECUTED",
    "NEEDS_REVIEW",
    "COMPLETE",
)
WireStatus = Literal["complete", "in_progress", "pending"]
DiskStatus = Literal[
    "complete", "executed", "partial", "planned", "researched", "discussed", "empty", "no_directory"
]

ROADMAP_STATUS_TOKEN = {
    "NOT_STARTED": "Not started",
    "PLANNED": "Planned",
    "IN_PROGRESS": "In Progress",
    "COMPLETE": "Complete",
    "DEFERRED": "Deferred",
}


def _assert_status(value: object, where: str) -> None:
    if value not in LADDER:
        raise TypeError(f"{where}: {value!r} is not a PHASE_STATUS value")


def phase_status_from_facts(
    *, plan_count: int, summary_count: int, complete: bool, verification_status: str | None
) -> PhaseStatus:
    """The ladder: complete, then by plans and summaries, then ``human_needed`` -> NEEDS_REVIEW, else EXECUTED."""
    if plan_count < 0 or summary_count < 0:
        raise TypeError("phase_status_from_facts: counts must be non-negative integers")
    if complete:
        return "COMPLETE"
    if plan_count == 0:
        return "NOT_STARTED"
    if summary_count == 0:
        return "PLANNED"
    if summary_count < plan_count:
        return "IN_PROGRESS"
    if verification_status == "human_needed":
        return "NEEDS_REVIEW"
    return "EXECUTED"


def fold_phase_statuses(a: PhaseStatus, b: PhaseStatus) -> PhaseStatus:
    """The further-along rung of two statuses (directories that collide on one phase key, #2408)."""
    _assert_status(a, "fold_phase_statuses")
    _assert_status(b, "fold_phase_statuses")
    return a if LADDER.index(a) >= LADDER.index(b) else b


_DISPLAY = {
    "NOT_STARTED": "Not Started",
    "PLANNED": "Planned",
    "IN_PROGRESS": "In Progress",
    "EXECUTED": "Executed",
    "NEEDS_REVIEW": "Needs Review",
    "COMPLETE": "Complete",
}


def to_display_label(
    status: PhaseStatus, pending_word: Literal["Pending", "Not Started"] = "Not Started"
) -> str:
    """The label ``progress`` and ``stats`` show."""
    _assert_status(status, "to_display_label")
    return pending_word if status == "NOT_STARTED" else _DISPLAY[status]


def to_wire_status(status: PhaseStatus) -> WireStatus:
    """``complete``, ``pending`` (nothing planned) or ``in_progress`` (every rung between)."""
    _assert_status(status, "to_wire_status")
    if status == "COMPLETE":
        return "complete"
    if status == "NOT_STARTED":
        return "pending"
    return "in_progress"


def to_roadmap_status_cell(status: PhaseStatus) -> str:
    """The word a ROADMAP writer puts in the Status cell."""
    _assert_status(status, "to_roadmap_status_cell")
    if status == "COMPLETE":
        return ROADMAP_STATUS_TOKEN["COMPLETE"]
    if status == "PLANNED":
        return ROADMAP_STATUS_TOKEN["PLANNED"]
    if status == "NOT_STARTED":
        return ROADMAP_STATUS_TOKEN["NOT_STARTED"]
    return ROADMAP_STATUS_TOKEN["IN_PROGRESS"]


def to_disk_status(status: PhaseStatus, *, has_research: bool, has_context: bool) -> DiskStatus:
    """``roadmap analyze``'s ``disk_status``."""
    _assert_status(status, "to_disk_status")
    if status == "COMPLETE":
        return "complete"
    if status in ("NEEDS_REVIEW", "EXECUTED"):
        return "executed"
    if status == "IN_PROGRESS":
        return "partial"
    if status == "PLANNED":
        return "planned"
    if has_research:
        return "researched"
    if has_context:
        return "discussed"
    return "empty"


def to_completion_status(status: PhaseStatus) -> Literal["complete", "executed", "incomplete"]:
    """``init``'s ``completion_status``."""
    _assert_status(status, "to_completion_status")
    if status == "COMPLETE":
        return "complete"
    if status in ("EXECUTED", "NEEDS_REVIEW"):
        return "executed"
    return "incomplete"


def to_progress_status(status: PhaseStatus, *, has_research: bool) -> str:
    """``init progress``'s per-phase ``status``."""
    _assert_status(status, "to_progress_status")
    if status == "COMPLETE":
        return "complete"
    if status in ("NEEDS_REVIEW", "EXECUTED"):
        return "executed"
    if status in ("IN_PROGRESS", "PLANNED"):
        return "in_progress"
    return "researched" if has_research else "pending"


_CELL_TOKEN = re.compile(r"^(not\s+started|planned|in\s+progress|complete|deferred)(?!\w)", re.I)
_TOKEN_BY_KEY = {
    "not started": "Not started",
    "planned": "Planned",
    "in progress": "In Progress",
    "complete": "Complete",
    "deferred": "Deferred",
}


def match_roadmap_status_cell(cell: object) -> tuple[str, str] | None:
    """``(canonical token, matched text)`` of the leading token of a Status cell, or ``None``."""
    if not isinstance(cell, str):
        return None
    m = _CELL_TOKEN.match(cell.strip())
    if not m:
        return None
    return _TOKEN_BY_KEY[re.sub(r"\s+", " ", m.group(1).lower())], m.group(1)


def parse_roadmap_status_cell(cell: object) -> WireStatus:
    """A Status cell as a wire value; an unrecognised cell reads ``pending``."""
    m = match_roadmap_status_cell(cell)
    if m is None:
        return "pending"
    if m[0] == "Complete":
        return "complete"
    if m[0] in ("In Progress", "Planned"):
        return "in_progress"
    return "pending"


def clamp_percent(completed: int, total: int) -> int:
    """Percent clamped to 100; a non-positive denominator reads 0."""
    if not total or total <= 0:
        return 0
    return min(100, round_half_up(completed / total * 100))


def round_half_up(x: float) -> int:
    """JavaScript's ``Math.round``: halves round up."""
    import math

    return math.floor(x + 0.5)


def progress_bar_filled_cells(percent: float | None, width: int) -> int:
    """Filled cells of a progress bar; a full bar is reserved for an actual 100."""
    cells = int(width) if isinstance(width, (int, float)) and width > 0 else 0
    if cells == 0 or percent is None:
        return 0
    clamped = max(0.0, min(100.0, float(percent)))
    if clamped >= 100:
        return cells
    return min(round_half_up(clamped / 100 * cells), cells - 1)


def render_progress_bar(percent: float | None, width: int) -> str:
    """The glyph run of a progress bar (``█`` filled, ``░`` empty)."""
    filled = progress_bar_filled_cells(percent, width)
    cells = int(width) if width and width > 0 else 0
    return "█" * filled + "░" * (cells - filled)
