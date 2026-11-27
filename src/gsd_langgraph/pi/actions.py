"""The owner's milestone actions of the gsd-pi edition (port of ``milestone-actions.ts``).

Each returns the row operations of the action.  A caller applies them to a thread's rows by
passing them as the ``rows`` input of the auto graph (the ``rows`` channel applies a list of
operations), or to rows it holds with :func:`~gsd_langgraph.pi.state.apply_ops`.
"""

from __future__ import annotations

from datetime import UTC, datetime

from gsd_langgraph.pi.derive import milestone_complete
from gsd_langgraph.pi.state import PiRows, RowOp, patch

DEFAULT_PARK_REASON = "Parked via /gsd park"
"""The reason ``/gsd park`` records when none is given (``commands/handlers/workflow.ts:738``)."""


def park_milestone(
    rows: PiRows, milestone_id: str, reason: str = DEFAULT_PARK_REASON, *, parked_at: str | None = None
) -> list[RowOp]:
    """``parkMilestone``: the milestone leaves the run with its work kept, until it is unparked.

    A parked milestone is skipped by the derivation of the active milestone.  Raises
    :class:`ValueError` for a milestone that is not in the rows, already parked, or complete, where
    upstream's call returns false.
    """
    milestone = rows.milestones.get(milestone_id)
    if milestone is None:
        raise ValueError(f"Could not park {milestone_id}: milestone not found.")
    if milestone.parked:
        raise ValueError(f"{milestone_id} is already parked.")
    if milestone_complete(milestone):
        raise ValueError(f"Could not park {milestone_id}: the milestone is complete.")
    when = parked_at or datetime.now(UTC).isoformat().replace("+00:00", "Z")
    return [patch("milestones", milestone_id, parked=True, park_reason=reason, parked_at=when)]


def unpark_milestone(rows: PiRows, milestone_id: str) -> list[RowOp]:
    """``unparkMilestone``: a parked milestone returns to the run.

    Raises :class:`ValueError` for a milestone that is not parked, where upstream's call returns false.
    """
    milestone = rows.milestones.get(milestone_id)
    if milestone is None or not milestone.parked:
        raise ValueError(f"{milestone_id} is not parked.")
    return [patch("milestones", milestone_id, parked=False, park_reason="", parked_at="")]


__all__ = ["DEFAULT_PARK_REASON", "park_milestone", "unpark_milestone"]
