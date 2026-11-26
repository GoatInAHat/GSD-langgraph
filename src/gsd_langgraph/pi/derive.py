"""Derivation of a gsd-pi project's position from its rows (port of ``state/derive/from-db.ts``).

The phase is derived from the rows on every iteration of the auto loop, first match wins, in the
order of ``deriveStateFromDb`` (``from-db.ts:378-628``) and its helpers.  The messages are
upstream's ``nextAction`` texts, so that a stop shows what upstream would have shown.
"""

from __future__ import annotations

from gsd_langgraph.config import PiConfig
from gsd_langgraph.pi.gates import pending_gates
from gsd_langgraph.pi.state import Milestone, PiRows, Position, Slice, Task

PHASES = (
    "needs-discussion",
    "pre-planning",
    "planning",
    "refining",
    "evaluating-gates",
    "executing",
    "replanning-slice",
    "escalating-task",
    "summarizing",
    "validating-milestone",
    "completing-milestone",
    "complete",
    "blocked",
)


def milestone_order(rows: PiRows) -> list[Milestone]:
    """Milestones in project sequence (``meta.milestone_order`` when set, else by id); discarded ones dropped."""
    order = rows.meta.get("milestone_order")
    items = [m for m in rows.milestones.values() if not m.discarded]
    if isinstance(order, list):
        index = {mid: i for i, mid in enumerate(order)}
        items.sort(key=lambda m: (index.get(m.id, len(index)), m.id))
    else:
        items.sort(key=lambda m: m.id)
    return items


def milestone_complete(m: Milestone) -> bool:
    """A milestone counts as complete when closed or its status says so."""
    return m.closed or m.status in ("complete", "done")


def _title(m: Milestone) -> str:
    return m.title or m.id


def _select_active(rows: PiRows, milestones: list[Milestone]) -> Milestone | None:
    done = {m.id for m in milestones if milestone_complete(m)}
    for m in milestones:
        if m.id in done or m.parked:
            continue
        if all(dep in done for dep in m.depends_on):
            return m
    return None


def _no_active(rows: PiRows, milestones: list[Milestone]) -> Position:
    pending = [m for m in milestones if not milestone_complete(m) and not m.parked]
    parked = [m for m in milestones if m.parked]
    if pending:
        details = [
            f"{m.id} is waiting on unmet deps: {', '.join(m.depends_on)}" for m in pending if m.depends_on
        ]
        if details:
            return Position(
                phase="blocked",
                next_action="Resolve milestone dependencies before proceeding.",
                blockers=details,
            )
        ids = ", ".join(m.id for m in pending)
        return Position(
            phase="pre-planning",
            next_action=(
                f"Found queued milestone(s) with no planning content and no dependencies ({ids}) — likely "
                "orphaned rows. Run /gsd doctor fix to repair them, or /gsd to plan a milestone."
            ),
        )
    if parked:
        ids = ", ".join(m.id for m in parked)
        return Position(
            phase="pre-planning",
            next_action=f"All remaining milestones are parked ({ids}). Run /gsd unpark <id> or create a new milestone.",
        )
    last = milestones[-1]
    return Position(
        phase="complete",
        milestone=last.id,
        milestone_title=_title(last),
        next_action="All milestones complete.",
    )


def validation_verdict(m: Milestone) -> str | None:
    """The milestone's recorded validation verdict (``pass``, ``needs-attention``, ``needs-remediation``) or waiver."""
    if not m.validation:
        return None
    verdict = str(m.validation.get("verdict", "")).strip().lower()
    return verdict or None


def _all_slices_done(m: Milestone) -> Position:
    verdict = validation_verdict(m)
    base = {"milestone": m.id, "milestone_title": _title(m)}
    if verdict is None:
        return Position(
            phase="validating-milestone", next_action=f"Validate milestone {m.id} before completion.", **base
        )
    if verdict == "needs-attention":
        return Position(
            phase="blocked",
            next_action=f"Resolve {m.id} validation attention before proceeding.",
            blockers=[
                f"Milestone {m.id} validation needs attention: resolve the reviewers' findings, then re-validate."
            ],
            **base,
        )
    if verdict == "needs-remediation":
        return Position(
            phase="blocked",
            next_action=f"Resolve {m.id} remediation before proceeding.",
            blockers=[
                f"Milestone {m.id} validation needs remediation: add remediation slices with gsd_reassess_roadmap."
            ],
            **base,
        )
    return Position(
        phase="completing-milestone",
        next_action=f"All slices complete in {m.id}. Write milestone summary.",
        **base,
    )


def _active_slice(slices: list[Slice]) -> Slice | None:
    satisfied = {s.id for s in slices if s.done}
    for s in slices:
        if s.done:
            continue
        if all(dep in satisfied for dep in s.depends):
            return s
    return None


def _pending_escalation(tasks: list[Task]) -> Task | None:
    for t in tasks:
        esc = t.escalation
        if esc and not esc.get("resolved") and esc.get("pending", True):
            return t
    return None


def derive_position(rows: PiRows, config: PiConfig | None = None) -> Position:
    """The derived position of the project: phase, active milestone, slice and task, next action.

    A pure function of the rows (``config`` is accepted for callers that pass it; upstream's
    derivation reads no preference).
    """
    milestones = milestone_order(rows)
    if not milestones:
        return Position(phase="pre-planning", next_action="No milestones found. Run /gsd to create one.")
    active = _select_active(rows, milestones)
    if active is None:
        return _no_active(rows, milestones)
    mid = active.id
    base = {"milestone": mid, "milestone_title": _title(active)}
    slices = rows.milestone_slices(mid)
    if not slices:
        has_draft = rows.has_artifact(mid, None, "CONTEXT-DRAFT") and not rows.has_artifact(
            mid, None, "CONTEXT"
        )
        if has_draft:
            return Position(
                phase="needs-discussion", next_action=f"Discuss draft context for milestone {mid}.", **base
            )
        return Position(phase="pre-planning", next_action=f"Plan milestone {mid}.", **base)
    if all(s.done for s in slices):
        return _all_slices_done(active)
    current = _active_slice(slices)
    if current is None:
        return Position(
            phase="blocked",
            next_action="Resolve dependency blockers or plan next slice.",
            blockers=["No slice eligible — check dependency ordering"],
            **base,
        )
    sid = current.id
    sbase = {**base, "slice": sid, "slice_title": current.title or sid}
    if current.is_sketch:
        return Position(
            phase="refining",
            next_action=f"Refine sketch slice {sid} ({current.title}) using prior slice context.",
            **sbase,
        )
    tasks = rows.slice_tasks(mid, sid)
    active_task = next((t for t in tasks if not t.done), None)
    if active_task is None and tasks:
        return Position(
            phase="summarizing",
            next_action=f"All tasks done in {sid}. Write slice summary and complete slice.",
            **sbase,
        )
    if active_task is None:
        return Position(
            phase="planning",
            next_action=f"Slice {sid} has no DB tasks. Plan slice tasks before execution.",
            **sbase,
        )
    tbase = {**sbase, "task": active_task.id, "task_title": active_task.title or active_task.id}
    gates = pending_gates(rows, mid, sid, "gate-evaluate")
    if gates:
        return Position(
            phase="evaluating-gates",
            next_action=f"Evaluate {len(gates)} quality gate(s) for {sid} before execution.",
            **sbase,
        )
    blocker = next((t for t in tasks if t.done and t.blocker_discovered), None)
    if blocker is not None:
        if blocker.blocker_source == "out-of-surface-tool":
            guidance = (
                f"Task {blocker.id} in slice {sid} needs a tool outside its unit surface (out-of-surface-tool); "
                "widen the surface or resolve the blocker before continuing."
            )
            return Position(phase="escalating-task", next_action=guidance, blockers=[guidance], **tbase)
        if not current.replan_history:
            return Position(
                phase="replanning-slice",
                next_action=f"Task {blocker.id} reported blocker_discovered. Replan slice {sid} before continuing.",
                blockers=[f"Task {blocker.id} discovered a blocker requiring slice replan"],
                **tbase,
            )
    escalating = _pending_escalation(tasks)
    if escalating is not None:
        return Position(
            phase="escalating-task",
            next_action=(
                f"Run /gsd escalate show {escalating.id} to review, then /gsd escalate resolve {escalating.id} "
                "<choice> to proceed."
            ),
            blockers=[f"Task {escalating.id} requires a user decision before the loop can proceed"],
            **tbase,
        )
    if blocker is None and current.replan_triggered and not current.replan_history:
        return Position(
            phase="replanning-slice",
            next_action=f"Triage replan triggered for slice {sid}. Replan before continuing.",
            blockers=["Triage replan trigger detected — slice replan required"],
            **tbase,
        )
    return Position(
        phase="executing",
        next_action=f"Execute {active_task.id}: {active_task.title} in slice {sid}.",
        **tbase,
    )


__all__ = ["PHASES", "derive_position", "milestone_complete", "milestone_order", "validation_verdict"]
