"""The ``gsd_*`` tools of the gsd-pi edition, over typed rows (D5).

Units never write planning files directly: they call these tools, which validate their arguments
with upstream's schema and normalisers (:mod:`gsd_langgraph.pi.args`), refuse as upstream's
handlers refuse (``tools/*.ts``, ``tools/workflow-tool-executors.ts``; the refusal wording is
upstream's, quoted in the code with its source line), compute row operations, render the affected
``.gsd/`` files through the workspace, and return the operations as the ``artifact`` of their
``ToolMessage`` (see :mod:`gsd_langgraph.pi.state`).  A refusal is a ``ToolException``: the model
reads the message, the call records no operation.

A tool sees the rows the unit started with plus the operations of the tool calls already made in
the same agent run (read from the agent's messages, so that a run resumed after a crash sees the
same rows), plus those of calls made earlier in this process for calls of the same turn.

Not ported: upstream's lifecycle leases, attempts and recovery receipts, the structured
verification-evidence gates of ``gsd_validate_milestone`` and the source-revision snapshot, the
repository registry (``targetRepositories``), the npm-registry validation of task descriptions and
the shell-check of ``verify`` commands.  Those depend on the harness's database and runtime, and the
port records them as not carried (section 5 of the design, item 8).
"""

from __future__ import annotations

import datetime
import hashlib
import json
import keyword
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any

from langchain_core.messages import BaseMessage
from langchain_core.tools import BaseTool, InjectedToolCallId, StructuredTool, ToolException
from langgraph.prebuilt import InjectedState
from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model
from pydantic.fields import FieldInfo

from gsd_langgraph.config import PiConfig
from gsd_langgraph.pi import paths
from gsd_langgraph.pi.args import args_model, tool_description
from gsd_langgraph.pi.gates import (
    close_gates_from_evidence,
    close_task_gates,
    close_validation_gates,
    owner_of,
    pending_gates,
    seed_slice_gates,
    seed_task_gates,
)
from gsd_langgraph.pi.render import render_slice_summary, render_task_summary, render_uat, write_projection
from gsd_langgraph.pi.state import (
    Artifact,
    Capture,
    Checkpoint,
    Decision,
    ExecEvidence,
    Gate,
    Milestone,
    PiRows,
    Requirement,
    RowOp,
    Slice,
    Task,
    add,
    apply_ops,
    artifact_key,
    delete,
    gate_key,
    ops_from_messages,
    patch,
    put,
    set_meta,
)
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.workspace.protocol import Workspace

ROW_OPS = "gsd_row_ops"


def iso_now() -> str:
    """The current UTC time as JavaScript's ``Date.prototype.toISOString`` writes it (upstream's completion times)."""
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass
class ToolScope:
    """What the ``gsd_*`` tools of one agent run are bound to."""

    workspace: Workspace
    prompts: PromptRegistry
    config: PiConfig
    base_rows: PiRows
    unit_type: str = ""
    milestone: str | None = None
    slice: str | None = None
    task: str | None = None
    command_timeout: float = 600.0
    recent: dict[str, list[RowOp]] = field(default_factory=dict)
    now: Callable[[], str] = iso_now


class Refusal(ToolException):
    """A refusal of a ``gsd_*`` tool; its message is what the model reads."""


Handler = Callable[[Any, PiRows, ToolScope], Awaitable[tuple[str, list[RowOp]]]]
_HANDLERS: dict[str, Handler] = {}


def _handler(name: str) -> Callable[[Handler], Handler]:
    def wrap(fn: Handler) -> Handler:
        _HANDLERS[name] = fn
        return fn

    return wrap


def _s(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _next_id(prefix: str, existing: Sequence[str], width: int = 3) -> str:
    numbers = [int(m.group(1)) for k in existing if (m := re.fullmatch(rf"{prefix}(\d+)", k))]
    return f"{prefix}{(max(numbers) if numbers else 0) + 1:0{width}d}"


def _dump(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(exclude_none=True)


# ------------------------------------------------------------------------------------ artifacts
_ARTIFACT_ROOT_FILES = {"PROJECT", "PROJECT-DRAFT", "REQUIREMENTS", "REQUIREMENTS-DRAFT"}


@_handler("gsd_summary_save")
async def _summary_save(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    kind = args.artifact_type
    mid, sid, tid = _s(args.milestone_id) or None, _s(args.slice_id) or None, _s(args.task_id) or None
    ops: list[RowOp] = []
    if kind in _ARTIFACT_ROOT_FILES:
        mid = sid = tid = None
        if kind == "REQUIREMENTS" and not any(
            r.status.lower() == "active" for r in rows.requirements.values()
        ):
            # workflow-tool-executors.ts:744
            raise Refusal(
                "Error: Cannot save REQUIREMENTS artifact — no active requirements found in the database. Call "
                "gsd_requirement_save for each requirement before calling gsd_summary_save(REQUIREMENTS)."
            )
    elif not mid:
        raise Refusal(f"Error saving artifact: milestone_id is required for artifact_type {kind}")
    if mid and mid not in rows.milestones:
        ops.append(put("milestones", mid, Milestone(id=mid, status="active")))
        ops.append(set_meta("milestone_order", [*_milestone_order(rows), mid]))
    if (
        sid
        and mid
        and f"{mid}/{sid}" not in rows.slices
        and kind not in ("RESEARCH", "CONTEXT", "CONTEXT-DRAFT")
    ):
        raise Refusal(f"Error saving artifact: slice {mid}/{sid} not found")
    path = paths.artifact_path(mid, sid, tid, kind)
    content = args.content
    ops.append(
        put(
            "artifacts",
            artifact_key(mid, sid, tid, kind),
            Artifact(
                milestone_id=mid, slice_id=sid, task_id=tid, artifact_type=kind, path=path, content=content
            ),
        )
    )
    if kind == "CONTEXT" and mid:
        ops.append(delete("artifacts", artifact_key(mid, sid, tid, "CONTEXT-DRAFT")))
    if kind in ("PROJECT", "REQUIREMENTS"):
        ops.append(set_meta(f"setup/{kind.lower()}", True))
    # workflow-tool-executors.ts:982
    return f"Saved {kind} artifact to {path}", ops


def _milestone_order(rows: PiRows) -> list[str]:
    order = rows.meta.get("milestone_order")
    return list(order) if isinstance(order, list) else sorted(rows.milestones)


@_handler("gsd_decision_save")
async def _decision_save(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    did = _next_id("D", list(rows.decisions))
    ops: list[RowOp] = []
    if args.supersedes:
        old = rows.decisions.get(args.supersedes)
        if old is None or old.superseded_by:
            raise Refusal(f"Error saving decision: {args.supersedes} is not an active decision")
        ops.append(patch("decisions", old.id, superseded_by=did))
    data = _dump(args)
    data.update(id=did, when_context=data.get("when_context") or (scope.milestone or ""))
    ops.append(put("decisions", did, Decision.model_validate(data)))
    return f"Saved decision {did}", ops


@_handler("gsd_requirement_save")
async def _requirement_save(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    rid = _next_id("R", list(rows.requirements))
    data = _dump(args)
    data["id"] = rid
    data.setdefault("status", "active")
    return f"Saved requirement {rid}", [put("requirements", rid, Requirement.model_validate(data))]


@_handler("gsd_requirement_update")
async def _requirement_update(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    if args.id not in rows.requirements:
        raise Refusal(f"Error updating requirement: requirement {args.id} not found")
    fields = {k: v for k, v in _dump(args).items() if k != "id"}
    return f"Updated requirement {args.id}", [patch("requirements", args.id, **fields)]


@_handler("gsd_milestone_generate_id")
async def _milestone_generate_id(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    reserved = list(rows.meta.get("reserved_milestones") or [])
    mid = _next_id("M", [*rows.milestones, *reserved])
    return mid, [set_meta("reserved_milestones", [*reserved, mid])]


@_handler("gsd_milestone_set_dependencies")
async def _set_dependencies(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    mid = str(args.milestoneId)
    ops: list[RowOp] = []
    if mid not in rows.milestones:
        ops += [
            put("milestones", mid, Milestone(id=mid, status="queued")),
            set_meta("milestone_order", [*_milestone_order(rows), mid]),
        ]
    ops.append(patch("milestones", mid, depends_on=list(args.dependsOn)))
    return f"Set dependencies of {mid}: {', '.join(args.dependsOn) or '(none)'}", ops


@_handler("gsd_research_decision_save")
async def _research_decision(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    return f"Saved research decision: {args.decision}", [set_meta("research_decision", args.decision)]


@_handler("gsd_checkpoint_save")
async def _checkpoint_save(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    seq = len(rows.checkpoints) + 1
    entity = "/".join(p for p in (args.milestoneId, args.sliceId, args.taskId) if p)
    data = Checkpoint(
        milestone_id=args.milestoneId,
        slice_id=args.sliceId or "",
        task_id=args.taskId or "",
        kind=args.kind,
        confirmed_context=args.confirmedContext,
        unresolved=args.unresolved or "",
        evidence=args.evidence or "",
        next_action=args.nextAction,
    )
    ops: list[RowOp] = [put("checkpoints", f"{entity}#{seq}", data)]
    if args.milestoneId not in rows.milestones:
        ops += [
            put("milestones", args.milestoneId, Milestone(id=args.milestoneId, status="queued")),
            set_meta("milestone_order", [*_milestone_order(rows), args.milestoneId]),
        ]
    # workflow-tool-executors.ts:2756
    return f"Saved {args.kind} checkpoint {seq} for {entity}.", ops


@_handler("gsd_capture_resolve")
async def _capture_resolve(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    capture = rows.captures.get(args.captureId)
    if capture is None:
        raise Refusal(f"Error resolving capture: capture {args.captureId} not found")
    ops: list[RowOp] = [
        patch(
            "captures",
            capture.id,
            status="resolved",
            classification=args.classification,
            resolution=args.resolution,
            rationale=args.rationale,
            resolved_at=scope.now(),
            resolved_in_milestone=scope.milestone or "",
        )
    ]
    if args.classification == "replan" and scope.milestone and scope.slice:
        ops.append(patch("slices", f"{scope.milestone}/{scope.slice}", replan_triggered=True))
    if args.classification == "stop":
        ops.append(set_meta("stop_requested", args.resolution))
    return f"Resolved capture {capture.id}: {args.classification}", ops


# ------------------------------------------------------------------------------------ planning
def _plan_milestone_errors(args: Any, progressive: bool) -> str | None:
    """The input checks of ``plan-milestone.ts:105-178``, with upstream's messages."""
    slices = args.slices or []
    if not slices:
        return "slices must be a non-empty array"
    seen: set[str] = set()
    for i, s in enumerate(slices):
        if not _nonempty(s.sliceId):
            return f"slices[{i}].sliceId must be a non-empty string"
        if s.sliceId in seen:
            return f"slices[{i}].sliceId must be unique"
        seen.add(s.sliceId)
        if not _nonempty(s.title):
            return f"slices[{i}].title must be a non-empty string"
        if not _nonempty(s.risk):
            return f"slices[{i}].risk must be a non-empty string"
        if any(not re.fullmatch(r"S\d+", d.strip("[] ")) for d in (s.depends or [])):
            return f'slices[{i}].depends must be an array of valid slice IDs (e.g. "S01")'
        if not _nonempty(s.demo):
            return f"slices[{i}].demo must be a non-empty string"
        if not _nonempty(s.goal):
            return f"slices[{i}].goal must be a non-empty string"
        if getattr(s, "isSketch", None) and not _nonempty(getattr(s, "sketchScope", None)):
            return f"slices[{i}].sketchScope must be a non-empty string when isSketch is true"
    return None


@_handler("gsd_plan_milestone")
async def _plan_milestone(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    mid = args.milestoneId
    existing = rows.milestones.get(mid)
    if existing is not None and existing.closed:
        raise Refusal(
            f"Error planning milestone: cannot plan a closed milestone: {mid} (status: {existing.status})"
        )
    error = _plan_milestone_errors(
        args,
        bool(scope.config.phases.model_extra and scope.config.phases.model_extra.get("progressive_planning")),
    )
    if error:
        raise Refusal(f"Error planning milestone: {error}")
    data = _dump(args)
    fields: dict[str, Any] = {
        "id": mid,
        "title": args.title,
        "vision": args.vision,
        "status": "active",
        "success_criteria": data.get("successCriteria") or (existing.success_criteria if existing else []),
        "key_risks": data.get("keyRisks") or [],
        "proof_strategy": data.get("proofStrategy") or [],
        "verification_contract": data.get("verificationContract") or "",
        "verification_integration": data.get("verificationIntegration") or "",
        "verification_operational": data.get("verificationOperational") or "",
        "verification_uat": data.get("verificationUat") or "",
        "definition_of_done": data.get("definitionOfDone") or [],
        "requirement_coverage": data.get("requirementCoverage") or "",
        "boundary_map_markdown": data.get("boundaryMapMarkdown") or "",
        "horizontal_checklist": data.get("horizontalChecklist") or "",
        "depends_on": data.get("dependsOn") or (existing.depends_on if existing else []),
    }
    base = existing.model_dump(by_alias=True) if existing else {}
    ops: list[RowOp] = [put("milestones", mid, Milestone.model_validate({**base, **fields}))]
    if existing is None:
        ops.append(set_meta("milestone_order", [*_milestone_order(rows), mid]))
    order: list[str] = []
    for s in args.slices:
        key = f"{mid}/{s.sliceId}"
        old = rows.slices.get(key)
        sdata = _dump(s)
        if old is not None and old.done:
            order.append(s.sliceId)
            continue
        row = Slice(
            milestone_id=mid,
            id=s.sliceId,
            title=s.title,
            risk=s.risk,
            depends=[d.strip("[] ") for d in (s.depends or [])],
            demo=s.demo,
            goal=s.goal,
            success_criteria=sdata.get("successCriteria") or "",
            proof_level=sdata.get("proofLevel") or "",
            integration_closure=sdata.get("integrationClosure") or "",
            observability_impact=sdata.get("observabilityImpact") or "",
            is_sketch=bool(sdata.get("isSketch")),
            sketch_scope=sdata.get("sketchScope") or "",
            status=old.status if old else "pending",
            planned=old.planned if old else False,
        )
        ops.append(put("slices", key, row))
        order.append(s.sliceId)
    ops.append(set_meta(f"slice_order/{mid}", order))
    return f"Planned milestone {mid} ({len(order)} slice(s))", ops


def _task_errors(tasks: Sequence[Any]) -> str | None:
    """``plan-slice.ts:110-150``."""
    seen: set[str] = set()
    for i, t in enumerate(tasks):
        if not _nonempty(t.taskId):
            return f"tasks[{i}].taskId must be a non-empty string"
        if t.taskId in seen:
            return f"tasks[{i}].taskId must be unique"
        seen.add(t.taskId)
        if not _nonempty(t.title):
            return f"tasks[{i}].title must be a non-empty string"
        if not _nonempty(t.description):
            return f"tasks[{i}].description must be a non-empty string"
        if not _nonempty(t.estimate):
            return f"tasks[{i}].estimate must be a non-empty string"
        if not _nonempty(t.verify):
            return f"tasks[{i}].verify must be a non-empty string"
        if getattr(t, "observabilityImpact", None) is not None and not _nonempty(t.observabilityImpact):
            return f"tasks[{i}].observabilityImpact must be a non-empty string when provided"
    return None


def _task_row(mid: str, sid: str, t: Any, old: Task | None = None) -> Task:
    base = old.model_dump(by_alias=True) if old else {}
    return Task.model_validate(
        {
            **base,
            "milestone_id": mid,
            "slice_id": sid,
            "id": t.taskId,
            "title": t.title,
            "description": t.description,
            "estimate": t.estimate,
            "files": list(t.files or []),
            "verify": t.verify,
            "inputs": list(t.inputs or []),
            "expected_output": list(t.expectedOutput or []),
            "required_workflow_tools": list(getattr(t, "requiredWorkflowTools", None) or []),
            "observability_impact": getattr(t, "observabilityImpact", None) or "",
            "status": "pending",
            "recovery": None,
        }
    )


@_handler("gsd_plan_slice")
async def _plan_slice(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    mid, sid = args.milestoneId, args.sliceId
    milestone = rows.milestones.get(mid)
    if milestone is None:  # plan-slice.ts:501
        raise Refusal(f"Error planning slice: milestone not found: {mid}")
    if milestone.closed:  # plan-slice.ts:504
        raise Refusal(
            f"Error planning slice: cannot plan slice in a closed milestone: {mid} (status: {milestone.status})"
        )
    key = f"{mid}/{sid}"
    slice_ = rows.slices.get(key)
    if slice_ is not None and slice_.done:  # plan-slice.ts:522
        raise Refusal(
            f"Error planning slice: cannot re-plan slice {sid}: it is already complete — use gsd_slice_reopen first"
        )
    tasks = list(args.tasks or [])
    error = _task_errors(tasks)
    if error:
        raise Refusal(f"Error planning slice: {error}")
    existing = {t.id: t for t in rows.slice_tasks(mid, sid)}
    if tasks:
        incoming = {t.taskId for t in tasks}
        for t in tasks:
            if t.taskId in existing and existing[t.taskId].done:
                raise Refusal(
                    f"Error planning slice: cannot re-plan completed task {t.taskId} — use gsd_task_reopen first"
                )
        for tid, old in existing.items():
            if tid not in incoming and old.done:  # plan-slice.ts:608
                raise Refusal(f"Error planning slice: cannot remove completed task {tid}")
    base = slice_.model_dump(by_alias=True) if slice_ else {"milestone_id": mid, "id": sid, "title": sid}
    update = {
        "goal": args.goal,
        "success_criteria": args.successCriteria or "",
        "proof_level": args.proofLevel or "",
        "integration_closure": args.integrationClosure or "",
        "observability_impact": args.observabilityImpact or "",
        "planned": True,
    }
    if tasks:
        update["is_sketch"] = False
    ops: list[RowOp] = [put("slices", key, Slice.model_validate({**base, **update}))]
    if slice_ is None:
        order = list(rows.meta.get(f"slice_order/{mid}") or [s.id for s in rows.milestone_slices(mid)])
        ops.append(set_meta(f"slice_order/{mid}", [*order, sid]))
    if tasks:
        for tid in existing:
            if tid not in {t.taskId for t in tasks}:
                ops.append(delete("tasks", f"{key}/{tid}"))
        for t in tasks:
            ops.append(put("tasks", f"{key}/{t.taskId}", _task_row(mid, sid, t, existing.get(t.taskId))))
    gate_config = dict(scope.config.gate_evaluation)
    ops += seed_slice_gates(rows, mid, sid, [t.taskId for t in tasks], gate_config)
    warning = "" if tasks or existing else " (no tasks yet — call gsd_plan_task for each task)"
    # workflow-tool-executors.ts:2659
    return f"Planned slice {sid} ({mid}){warning}", ops


@_handler("gsd_plan_task")
async def _plan_task(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    mid, sid, tid = args.milestoneId, args.sliceId, args.taskId
    slice_ = rows.slices.get(f"{mid}/{sid}")
    if slice_ is None:
        raise Refusal(f"Error planning task: slice not found: {mid}/{sid}")
    if slice_.done:  # plan-task.ts:270
        raise Refusal(
            f"Error planning task: cannot plan task in a closed slice: {sid} (status: {slice_.status})"
        )
    old = rows.tasks.get(f"{mid}/{sid}/{tid}")
    if old is not None and old.done:  # plan-task.ts:286
        raise Refusal(
            f"Error planning task: cannot re-plan task {tid}: it is already complete — use gsd_task_reopen first"
        )
    if args.observabilityImpact is not None and not _nonempty(args.observabilityImpact):  # plan-task.ts:162
        raise Refusal("Error planning task: observabilityImpact must be a non-empty string when provided")
    ops: list[RowOp] = [put("tasks", f"{mid}/{sid}/{tid}", _task_row(mid, sid, args, old))]
    ops.append(patch("slices", f"{mid}/{sid}", is_sketch=False, planned=True))
    if dict(scope.config.gate_evaluation).get("task_gates") is not False:
        ops += seed_task_gates(rows, mid, sid, tid)
    return f"Planned task {tid} ({sid}/{mid})", ops


# ------------------------------------------------------------------------------------ completion
_OUT_OF_SURFACE = "out-of-surface-tool"


@_handler("gsd_task_complete")
async def _task_complete(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    mid, sid, tid = args.milestoneId, args.sliceId, args.taskId
    key = f"{mid}/{sid}/{tid}"
    task = rows.tasks.get(key)
    if task is None:
        raise Refusal(f"Error completing task: task not found: {key}")
    if task.done:
        raise Refusal(f"Error completing task: task {tid} is already complete — use gsd_task_reopen first")
    if not _nonempty(args.verification) and not args.verificationEvidence and not args.blockerDiscovered:
        # workflow-tool-executors.ts:1182
        raise Refusal(
            "Error completing task: verification is required unless verificationEvidence is provided or "
            "blockerDiscovered is true."
        )
    summary = _dump(args)
    blocker = bool(args.blockerDiscovered)
    text = f"{summary.get('narrative', '')}\n{summary.get('knownIssues', '')}"
    source = _OUT_OF_SURFACE if blocker and _OUT_OF_SURFACE in text else ""
    escalation = None
    if (
        args.escalation is not None
        and scope.config.phases.model_extra
        and scope.config.phases.model_extra.get("mid_execution_escalation")
    ):
        escalation = {
            **_dump(args.escalation),
            "pending": not args.escalation.continueWithDefault,
            "resolved": False,
        }
    updated = task.model_copy(
        update={
            "status": "complete",
            "summary": summary,
            "blocker_discovered": blocker,
            "blocker_source": source,
            "escalation": escalation,
            "reopen_reason": "",
        }
    )
    updated = updated.model_copy(update={"full_summary_md": render_task_summary(updated, scope.prompts)})
    ops: list[RowOp] = [put("tasks", key, updated)]
    ops += close_task_gates(scope.prompts, pending_gates(rows, mid, sid, "execute-task", tid), summary)
    return f"Completed task {tid} ({sid}/{mid})", ops


@_handler("gsd_slice_complete")
async def _slice_complete(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    mid, sid = args.milestoneId, args.sliceId
    if not _nonempty(sid):  # complete-slice.ts:292
        raise Refusal("Error completing slice: sliceId is required and must be a non-empty string")
    if not _nonempty(mid):  # complete-slice.ts:295
        raise Refusal("Error completing slice: milestoneId is required and must be a non-empty string")
    key = f"{mid}/{sid}"
    slice_ = rows.slices.get(key)
    if slice_ is None:
        raise Refusal(f"Error completing slice: slice not found: {key}")
    if slice_.done:
        raise Refusal(f"Error completing slice: slice {sid} is already complete")
    open_tasks = [t.id for t in rows.slice_tasks(mid, sid) if not t.done]
    if open_tasks:
        raise Refusal(f"Error completing slice: tasks not complete: {', '.join(open_tasks)}")
    summary = _dump(args)
    updated = slice_.model_copy(
        update={
            "status": "complete",
            "summary": summary,
            "uat_content": args.uatContent,
            "completed_at": scope.now(),
        }
    )
    updated = updated.model_copy(
        update={
            "full_summary_md": render_slice_summary(updated, scope.prompts),
            "full_uat_md": render_uat(updated, scope.prompts),
        }
    )
    ops: list[RowOp] = [put("slices", key, updated)]
    gates = pending_gates(rows, mid, sid, "complete-slice")
    ops += close_gates_from_evidence(scope.prompts, gates, updated.full_summary_md)
    for entry in args.requirementsValidated or []:
        if entry.id in rows.requirements:
            ops.append(patch("requirements", entry.id, status="validated", validation=entry.proof))
    # workflow-tool-executors.ts:1963
    return f"Completed slice {sid} ({mid}).", ops


@_handler("gsd_task_reopen")
async def _task_reopen(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    key = f"{args.milestoneId}/{args.sliceId}/{args.taskId}"
    task = rows.tasks.get(key)
    if task is None:
        raise Refusal(f"Error reopening task: task not found: {key}")
    if not task.done:
        raise Refusal(f"Error reopening task: task {args.taskId} is not complete")
    ops: list[RowOp] = [
        patch(
            "tasks",
            key,
            status="pending",
            summary=None,
            full_summary_md="",
            reopen_reason=args.reason,
            blocker_discovered=False,
        )
    ]
    for gate in rows.slice_gates(args.milestoneId, args.sliceId):
        if gate.task_id == args.taskId:
            ops.append(
                patch(
                    "gates",
                    gate_key(gate.milestone_id, gate.slice_id, gate.gate_id, gate.task_id),
                    status="pending",
                    verdict="",
                    findings="",
                    rationale="",
                )
            )
    # workflow-tool-executors.ts:1392
    return f"Reopened task {args.taskId} ({args.sliceId}/{args.milestoneId})", ops


@_handler("gsd_replan_slice")
async def _replan_slice(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    mid, sid = args.milestoneId, args.sliceId
    key = f"{mid}/{sid}"
    milestone = rows.milestones.get(mid)
    slice_ = rows.slices.get(key)
    if milestone is None or milestone.closed:  # replan-slice.ts:291
        status = milestone.status if milestone else "missing"
        raise Refusal(
            f"Error replanning slice: cannot replan a slice in a closed milestone: {mid} (status: {status})"
        )
    if slice_ is None:
        raise Refusal(f"Error replanning slice: slice not found: {key}")
    if slice_.done:  # replan-slice.ts:317
        raise Refusal(
            f"Error replanning slice: cannot replan completed slice {sid} — use gsd_slice_reopen first"
        )
    blocker = rows.tasks.get(f"{key}/{args.blockerTaskId}")
    if blocker is None:  # replan-slice.ts:326
        raise Refusal(f"Error replanning slice: blockerTaskId not found: {mid}/{sid}/{args.blockerTaskId}")
    updated_ids = [t.taskId for t in args.updatedTasks]
    overlap = set(updated_ids) & set(args.removedTaskIds)
    if overlap:  # replan-slice.ts:155
        raise Refusal(f"Error replanning slice: task {sorted(overlap)[0]} cannot be both updated and removed")
    tasks = {t.id: t for t in rows.slice_tasks(mid, sid)}
    ops: list[RowOp] = []
    for t in args.updatedTasks:
        old = tasks.get(t.taskId)
        if old is not None and old.done:  # replan-slice.ts:357
            raise Refusal(f"Error replanning slice: cannot modify completed task {t.taskId}")
        ops.append(put("tasks", f"{key}/{t.taskId}", _task_row(mid, sid, t, old)))
        ops += (
            seed_task_gates(rows, mid, sid, t.taskId)
            if dict(scope.config.gate_evaluation).get("task_gates") is not False
            else []
        )
    for tid in args.removedTaskIds:
        old = tasks.get(tid)
        if old is None:  # replan-slice.ts:384
            raise Refusal(f"Error replanning slice: removed task not found: {mid}/{sid}/{tid}")
        if old.done:
            raise Refusal(f"Error replanning slice: cannot modify completed task {tid}")
        ops.append(delete("tasks", f"{key}/{tid}"))
    history = [
        *slice_.replan_history,
        {
            "blockerTaskId": args.blockerTaskId,
            "blockerDescription": args.blockerDescription,
            "whatChanged": args.whatChanged,
        },
    ]
    ops.append(patch("slices", key, replan_history=history, replan_triggered=False))
    replan_md = (
        f"# {sid} Replan\n\n**Blocker:** {args.blockerTaskId} — {args.blockerDescription}\n\n"
        f"## What Changed\n\n{args.whatChanged}\n"
    )
    ops.append(
        put(
            "artifacts",
            artifact_key(mid, sid, None, "REPLAN"),
            Artifact(
                milestone_id=mid,
                slice_id=sid,
                artifact_type="REPLAN",
                path=paths.slice_file(mid, sid, "REPLAN"),
                content=replan_md,
            ),
        )
    )
    # workflow-tool-executors.ts:2839
    return f"Replanned slice {sid} ({mid})", ops


@_handler("gsd_replan_task")
async def _replan_task(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    key = f"{args.milestoneId}/{args.sliceId}/{args.taskId}"
    old = rows.tasks.get(key)
    if old is None:
        raise Refusal(f"Error replanning task: task not found: {key}")
    if old.done:
        raise Refusal(
            f"Error replanning task: cannot re-plan task {args.taskId}: it is already complete — use gsd_task_reopen first"
        )
    row = _task_row(args.milestoneId, args.sliceId, args, old)
    # workflow-tool-executors.ts:2704
    return f"Replanned task {args.taskId} ({args.sliceId}/{args.milestoneId})", [put("tasks", key, row)]


@_handler("gsd_reassess_roadmap")
async def _reassess(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    mid = args.milestoneId
    milestone = rows.milestones.get(mid)
    if milestone is None:
        raise Refusal(f"Error reassessing roadmap: milestone not found: {mid}")
    if milestone.closed:
        raise Refusal(f"Error reassessing roadmap: cannot reassess a closed milestone: {mid}")
    changes = args.sliceChanges
    ops: list[RowOp] = []
    order = [s.id for s in rows.milestone_slices(mid)]
    for s in changes.modified:
        key = f"{mid}/{s.sliceId}"
        old = rows.slices.get(key)
        if old is None:
            raise Refusal(f"Error reassessing roadmap: slice not found: {key}")
        if old.done:
            raise Refusal(f"Error reassessing roadmap: cannot modify completed slice {s.sliceId}")
        fields: dict[str, Any] = {"title": s.title}
        if s.risk is not None:
            fields["risk"] = s.risk
        if s.depends is not None:
            fields["depends"] = list(s.depends)
        if s.demo is not None:
            fields["demo"] = s.demo
        ops.append(patch("slices", key, **fields))
    for s in changes.added:
        key = f"{mid}/{s.sliceId}"
        if key in rows.slices:
            raise Refusal(f"Error reassessing roadmap: slice {s.sliceId} already exists")
        ops.append(
            put(
                "slices",
                key,
                Slice(
                    milestone_id=mid,
                    id=s.sliceId,
                    title=s.title,
                    risk=s.risk or "medium",
                    depends=list(s.depends or []),
                    demo=s.demo or "",
                ),
            )
        )
        order.append(s.sliceId)
    for sid in changes.removed:
        old = rows.slices.get(f"{mid}/{sid}")
        if old is None:
            raise Refusal(f"Error reassessing roadmap: slice not found: {mid}/{sid}")
        if old.done:
            raise Refusal(f"Error reassessing roadmap: cannot remove completed slice {sid}")
        ops.append(delete("slices", f"{mid}/{sid}"))
        order = [o for o in order if o != sid]
    ops.append(set_meta(f"slice_order/{mid}", order))
    corrections = args.metadataCorrections
    if corrections is not None and corrections.milestone is not None:
        m = _dump(corrections.milestone)
        mapping = {
            "successCriteria": "success_criteria",
            "verificationContract": "verification_contract",
            "verificationIntegration": "verification_integration",
            "verificationOperational": "verification_operational",
            "verificationUat": "verification_uat",
            "definitionOfDone": "definition_of_done",
            "requirementCoverage": "requirement_coverage",
            "boundaryMapMarkdown": "boundary_map_markdown",
        }
        ops.append(patch("milestones", mid, **{mapping[k]: v for k, v in m.items() if k in mapping}))
    structural = bool(changes.added or changes.modified or changes.removed)
    # reassess-roadmap.ts:292: a structural change or a milestone metadata correction withdraws the validation.
    if milestone.validation and (
        structural or (corrections is not None and corrections.milestone is not None)
    ):
        remediated = changes.added and milestone.validation.get("verdict") == "needs-remediation"
        rounds = milestone.remediation_rounds + (1 if remediated else 0)
        ops.append(patch("milestones", mid, validation=None, remediation_rounds=rounds))
    done_slice = args.completedSliceId
    path = paths.slice_file(mid, done_slice, "ASSESSMENT")
    ops.append(
        put(
            "artifacts",
            artifact_key(mid, done_slice, None, "ASSESSMENT"),
            Artifact(
                milestone_id=mid,
                slice_id=done_slice,
                artifact_type="ASSESSMENT",
                path=path,
                content=f"# {done_slice} Assessment\n\n**Verdict:** {args.verdict}\n\n{args.assessment}\n",
            ),
        )
    )
    ops.append(add(f"reassessed:{mid}/{done_slice}"))
    # workflow-tool-executors.ts:2186
    return f"Reassessed roadmap for milestone {mid} after {done_slice}", ops


@_handler("gsd_validate_milestone")
async def _validate(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    mid = args.milestoneId
    if not _nonempty(mid):  # validate-milestone.ts:372
        raise Refusal("Error validating milestone: milestoneId is required and must be a non-empty string")
    milestone = rows.milestones.get(mid)
    if milestone is None:
        raise Refusal(f"Error validating milestone: milestone not found: {mid}")
    ops: list[RowOp] = [patch("milestones", mid, validation=_dump(args))]
    ops += close_validation_gates(scope.prompts, mid, "", args.verdict)
    return f"Validated milestone {mid}: verdict={args.verdict}", ops


@_handler("gsd_complete_milestone")
async def _complete_milestone(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    mid = args.milestoneId
    if not _nonempty(mid):  # complete-milestone.ts:210
        raise Refusal("Error completing milestone: milestoneId is required and must be a non-empty string")
    if not _nonempty(args.title):  # complete-milestone.ts:213
        raise Refusal("Error completing milestone: title is required and must be a non-empty string")
    milestone = rows.milestones.get(mid)
    if milestone is None:
        raise Refusal(f"Error completing milestone: milestone not found: {mid}")
    if milestone.closed:
        raise Refusal(f"Error completing milestone: milestone {mid} is already complete")
    if args.verificationPassed is not True:
        raise Refusal(
            "Error completing milestone: verificationPassed must be true — record the verification failure instead"
        )
    open_slices = [s.id for s in rows.milestone_slices(mid) if not s.done]
    if open_slices:
        raise Refusal(f"Error completing milestone: slices not complete: {', '.join(open_slices)}")
    return (
        f"Milestone {mid} closeout recorded.",
        [
            patch(
                "milestones",
                mid,
                closed=True,
                status="complete",
                summary=_dump(args),
                completed_at=scope.now(),
            )
        ],
    )


@_handler("gsd_save_gate_result")
async def _save_gate(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    mid = args.milestoneId or scope.milestone or ""
    sid = args.sliceId or scope.slice or ""
    gid = str(args.gateId).upper()
    if owner_of(gid) is None:
        raise Refusal(f'Error saving gate result: unknown gate id "{args.gateId}"')
    if args.verdict not in ("pass", "flag", "omitted"):
        raise Refusal(
            f"Error saving gate result: verdict must be one of: pass, flag, omitted (got {args.verdict})"
        )
    if owner_of(gid) != "gate-evaluate":
        raise Refusal(
            f"Error saving gate result: gate {gid} is owned by {owner_of(gid)} and is closed by that unit's closing tool, "
            "not gsd_save_gate_result"
        )
    key = gate_key(mid, sid, gid, args.taskId or "")
    gate = rows.gates.get(key) or Gate(milestone_id=mid, slice_id=sid, gate_id=gid, task_id=args.taskId or "")
    row = gate.model_copy(
        update={
            "status": "complete",
            "verdict": args.verdict,
            "rationale": args.rationale,
            "findings": args.findings or "",
        }
    )
    # workflow-tool-executors.ts:2294
    return f"Gate {gid} result saved: verdict={args.verdict}", [put("gates", key, row)]


@_handler("gsd_uat_result_save")
async def _uat_result_save(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    mid = args.milestoneId or scope.milestone
    sid = args.sliceId or scope.slice
    key = f"{mid}/{sid}"
    if not mid or not sid or key not in rows.slices:
        raise Refusal(f"Error saving UAT result: slice not found: {key}")
    verdict = (args.verdict or "").upper()
    if verdict not in ("PASS", "FAIL", "PARTIAL"):
        raise Refusal("Error saving UAT result: verdict must be one of: PASS, FAIL, PARTIAL")
    checks = [_dump(c) for c in (args.checks or [])]
    if not checks:
        raise Refusal("Error saving UAT result: checks must be a non-empty array")
    result = {
        "verdict": verdict,
        "uatType": args.uatType or "artifact-driven",
        "checks": checks,
        "notes": args.notes or "",
    }
    lines = [
        f"# {sid} UAT Assessment",
        "",
        f"**Verdict:** {verdict}",
        f"**UAT mode:** {result['uatType']}",
        "",
        "| Check | Mode | Result | Notes |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {c['id']}: {c['description']} | {c['mode']} | {c['result']} | {c.get('notes', '')} |"
        for c in checks
    ]
    path = paths.slice_file(mid, sid, "ASSESSMENT")
    return f"Saved UAT result for {mid}/{sid}: verdict={verdict}", [
        patch("slices", key, uat_result=result),
        put(
            "artifacts",
            artifact_key(mid, sid, None, "ASSESSMENT"),
            Artifact(
                milestone_id=mid,
                slice_id=sid,
                artifact_type="ASSESSMENT",
                path=path,
                content="\n".join(lines) + "\n",
            ),
        ),
    ]


# ---------------------------------------------------------------------------------- read tools
@_handler("gsd_project_snapshot")
async def _project_snapshot(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    snapshot = {
        "milestones": [
            {
                "id": m.id,
                "title": m.title,
                "status": m.status,
                "closed": m.closed,
                "dependsOn": m.depends_on,
                "slices": [
                    {"id": s.id, "title": s.title, "status": s.status} for s in rows.milestone_slices(m.id)
                ],
            }
            for m in rows.milestones.values()
        ],
        "requirements": {r.id: r.status for r in rows.requirements.values()},
        "decisions": len(rows.decisions),
    }
    return json.dumps(snapshot, indent=2), []


async def _milestone_status(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    m = rows.milestones.get(args.milestoneId)
    if m is None:  # workflow-tool-executors.ts:2908
        return f"Milestone {args.milestoneId} not found in database.", []
    out = {
        "id": m.id,
        "title": m.title,
        "status": m.status,
        "closed": m.closed,
        "dependsOn": m.depends_on,
        "slices": [
            {
                "id": s.id,
                "title": s.title,
                "status": s.status,
                "isSketch": s.is_sketch,
                "tasks": {
                    "total": len(rows.slice_tasks(m.id, s.id)),
                    "done": sum(t.done for t in rows.slice_tasks(m.id, s.id)),
                },
            }
            for s in rows.milestone_slices(m.id)
        ],
    }
    return json.dumps(out, indent=2), []


class _MilestoneStatusArgs(BaseModel):
    milestoneId: str = Field(..., description="Milestone ID to query (e.g. M001)")


class _CaptureThoughtArgs(BaseModel):
    category: str = Field(..., description="Memory category")
    content: str = Field(..., description="The memory text (1–3 sentences, no secrets)")
    confidence: float | None = Field(None, description="0.1–0.99, default 0.8")
    tags: list[str] | None = Field(None, description="Free-form tags (reserved for future use)")
    scope: str | None = Field(None, description="Scope name (reserved for future use; defaults to project)")
    structuredFields: dict[str, Any] | None = Field(
        None,
        description=(
            "Optional structured payload preserved alongside content (ADR-013). Use for decisions to retain "
            "scope/decision/choice/rationale/made_by/revisable. Omit for plain captures."
        ),
    )


class _MemoryQueryArgs(BaseModel):
    query: str = Field(..., description="Keyword query (2+ char terms)")
    k: int | None = Field(None, description="Max results (default 10, max 50)")
    category: str | None = Field(None, description="Restrict results to a single category")
    scope: str | None = Field(
        None, description="Only include memories with this scope (e.g. 'project', 'global')"
    )
    tag: str | None = Field(None, description="Only include memories tagged with this value")
    include_superseded: bool | None = Field(None, description="Include superseded memories (default false)")
    reinforce_hits: bool | None = Field(
        None, description="Increment hit_count on returned memories (default false)"
    )


async def _capture_thought(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    prefix = {"rule": "K", "pattern": "P", "gotcha": "L"}.get(args.category, "MEM")
    mem_id = _next_id(prefix, list(rows.memories), 3)
    row = {"id": mem_id, **_dump(args), "scope": args.scope or "project"}
    return f"Captured {args.category} memory {mem_id}", [
        {"op": "put", "table": "memories", "key": mem_id, "row": row}
    ]


async def _memory_query(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    terms = [t for t in re.findall(r"\w+", args.query.lower()) if len(t) >= 2]
    scored = []
    for mem in rows.memories.values():
        if args.category and mem.get("category") != args.category:
            continue
        if args.scope and mem.get("scope") != args.scope:
            continue
        text = str(mem.get("content", "")).lower()
        hits = sum(term in text for term in terms)
        if hits:
            scored.append((hits, float(mem.get("confidence") or 0.8), mem))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    k = min(int(args.k or 10), 50)
    found = [
        {"id": m["id"], "category": m.get("category"), "content": m.get("content")} for _, _, m in scored[:k]
    ]
    return json.dumps(found, indent=2) if found else "No matching memories.", []


# ------------------------------------------------------------------------------------- exec tools
_RUNTIMES = {
    "bash": "bash",
    "sh": "bash",
    "shell": "bash",
    "node": "node",
    "js": "node",
    "nodejs": "node",
    "python": "python3",
    "py": "python3",
    "python3": "python3",
}


class _ExecArgs(BaseModel):
    runtime: str | None = Field(
        None,
        description="Optional interpreter. Defaults to bash. Supported: bash, node, python; sh/shell, js/nodejs, and py/python3 aliases are accepted.",
    )
    script: str | None = Field(
        None, description="Script body. Keep output small (log the finding, not the data)."
    )
    command: str | None = Field(
        None, description="Alias for script; defaults to bash when runtime is omitted."
    )
    cmd: str | None = Field(None, description="Short alias for script.")
    code: str | None = Field(None, description="Alias for script, useful for node/python snippets.")
    purpose: str | None = Field(
        None,
        description='Short label shown in the UI and recorded in meta.json. Start with an action verb and name the target — e.g. "count failing tests", "grep API routes".',
    )
    timeout_ms: float | None = Field(
        None, description="Per-invocation timeout (ms). Capped at 3600000 (1 hour). Default from preferences."
    )


class _UatExecArgs(_ExecArgs):
    milestoneId: str = Field(..., description="Milestone ID (e.g. M001)")
    sliceId: str = Field(..., description="Slice ID (e.g. S01)")
    checkId: str = Field(..., description="Stable check ID from the UAT spec (e.g. UAT-01)")
    intent: str = Field(
        ...,
        description="UAT command intent. Use one canonical value: uat-artifact-check, uat-runtime-check, uat-browser-check, uat-service-start, or uat-log-inspection.",
    )
    expected: str | None = Field(None, description="Expected outcome for this UAT check.")


class _ExecSearchArgs(BaseModel):
    query: str | None = Field(
        None, description="Substring matched against id and purpose (case-insensitive)."
    )
    runtime: str | None = Field(None, description="Restrict to one runtime: bash, node, or python.")
    failing_only: bool | None = Field(None, description="Only non-zero exit codes and timeouts.")
    limit: int | None = Field(None, description="Max results (default 20, cap 200)")


class _NoArgs(BaseModel):
    pass


def _quote(script: str) -> str:
    return "'" + script.replace("'", "'\\''") + "'"


async def _exec(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    script = args.script or args.command or args.cmd or args.code
    if not script:
        raise Refusal("Error: gsd_exec requires script (or command, cmd, code)")
    runtime = _RUNTIMES.get((args.runtime or "bash").lower())
    if runtime is None:
        raise Refusal(f"Error: unsupported runtime {args.runtime}; supported: bash, node, python")
    command = (
        script
        if runtime == "bash"
        else f"{runtime} -c {_quote(script)}"
        if runtime == "python3"
        else f"node -e {_quote(script)}"
    )
    timeout = min((args.timeout_ms or scope.command_timeout * 1000) / 1000, 3600.0)
    result = await scope.workspace.run(command, timeout=timeout)
    eid = "exec-" + hashlib.sha256(f"{len(rows.evidence)}:{script}".encode()).hexdigest()[:10]
    evidence = ExecEvidence(
        id=eid,
        command=script,
        exit_code=result.exit_code,
        stdout=result.stdout[-4000:],
        stderr=result.stderr[-2000:],
        purpose=args.purpose or "",
        milestone_id=getattr(args, "milestoneId", "") or "",
        slice_id=getattr(args, "sliceId", "") or "",
        intent=getattr(args, "intent", "") or "",
    )
    digest = {
        "id": eid,
        "exitCode": result.exit_code,
        "timedOut": result.timed_out,
        "stdout": result.stdout[-1500:],
        "stderr": result.stderr[-800:],
    }
    return json.dumps(digest, indent=2), [put("evidence", eid, evidence)]


async def _exec_search(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    out = []
    for ev in reversed(list(rows.evidence.values())):
        if args.query and args.query.lower() not in f"{ev.id} {ev.purpose}".lower():
            continue
        if args.failing_only and ev.exit_code == 0:
            continue
        out.append(
            {"id": ev.id, "purpose": ev.purpose, "exitCode": ev.exit_code, "command": ev.command[:200]}
        )
    return json.dumps(out[: min(int(args.limit or 20), 200)], indent=2), []


async def _resume(args: Any, rows: PiRows, scope: ToolScope) -> tuple[str, list[RowOp]]:
    recent = list(rows.evidence.values())[-5:]
    lines = ["# Last snapshot", "", "## Recent gsd_exec runs"] + [
        f"- {e.id} exit={e.exit_code} {e.purpose or e.command[:80]}" for e in recent
    ]
    return "\n".join(lines), []


_EXTRA: dict[str, tuple[type[BaseModel], Handler, str]] = {
    # bootstrap/query-tools.ts:129
    "gsd_milestone_status": (
        _MilestoneStatusArgs,
        _milestone_status,
        "Read the current status of a milestone and all its slices from the GSD database. Returns milestone metadata "
        "(including `dependsOn`, the persisted milestone dependencies), per-slice status, and task counts per slice. Use "
        "this instead of querying .gsd/gsd.db directly via sqlite3 or better-sqlite3.",
    ),
    # bootstrap/memory-tools.ts:24
    "capture_thought": (
        _CaptureThoughtArgs,
        _capture_thought,
        "Record a durable piece of project knowledge (decision, convention, gotcha, pattern, rule, preference, or "
        "environment detail) into the GSD memory store. Rule, pattern and gotcha captures get a K/P/L id and appear in "
        "KNOWLEDGE.md at once. Use sparingly — one memory per genuinely reusable insight, not per task.",
    ),
    # bootstrap/memory-tools.ts:78
    "memory_query": (
        _MemoryQueryArgs,
        _memory_query,
        "Search the GSD memory store for relevant memories. Phase 1 uses keyword matching ranked by confidence and "
        "reinforcement; future phases add semantic (embedding) retrieval.",
    ),
    # bootstrap/exec-tools.ts:87
    "gsd_exec": (
        _ExecArgs,
        _exec,
        "Run a short script (bash/node/python) in a subprocess. Capped stdout/stderr and metadata persist to "
        ".gsd/exec/<id>.{stdout,stderr,meta.json}; only a short digest returns in context. Use this instead of reading "
        "many files or emitting large tool outputs — e.g. have the script count/grep/summarize and log the finding.",
    ),
    # bootstrap/exec-tools.ts:29
    "gsd_uat_exec": (
        _UatExecArgs,
        _exec,
        "Run a UAT-scoped bash/node/python check with milestone/slice/check metadata. Uses the same capped .gsd/exec "
        "evidence store as gsd_exec, but rejects commands that mutate dependencies, git state, credentials, or "
        "destructive files.",
    ),
    # bootstrap/exec-tools.ts:154
    "gsd_exec_search": (
        _ExecSearchArgs,
        _exec_search,
        "List prior gsd_exec runs (most recent first) from .gsd/exec/*.meta.json. Useful for rediscovering the "
        "stdout_path of an earlier run without re-executing it. Read-only.",
    ),
    # bootstrap/exec-tools.ts:185
    "gsd_resume": (
        _NoArgs,
        _resume,
        "Return the contents of .gsd/last-snapshot.md — a ≤2 KB digest of top memories, recent gsd_exec runs, and "
        "active context, written automatically on session_before_compact. Use this after compaction or session "
        "resume to re-orient quickly.",
    ),
}
_EXTRA["gsd_capture_thought"] = _EXTRA["capture_thought"]

TOOL_NAMES: tuple[str, ...] = (*_HANDLERS, *_EXTRA)
"""Every tool this module provides."""


# -------------------------------------------------------------------------------------- binding
def current_rows(scope: ToolScope, messages: Sequence[BaseMessage]) -> PiRows:
    """The rows a tool call sees: the unit's base rows, then this run's earlier tool operations."""
    ops = ops_from_messages(messages)
    seen = {m.tool_call_id for m in messages if getattr(m, "tool_call_id", None)}  # type: ignore[attr-defined]
    for call_id, call_ops in scope.recent.items():
        if call_id not in seen:
            ops.extend(call_ops)
    return apply_ops(scope.base_rows, ops)


_INJECTED_NAMES = frozenset({"runtime", "state", "tool_call_id"})
"""Argument names that LangChain's tool node fills itself (``runtime`` is its ``ToolRuntime``)."""


class _CallArgs(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


def _call_model(name: str, model: type[BaseModel]) -> tuple[type[BaseModel], dict[str, str]]:
    """The tool's input model: ``model`` with every argument the tool node would take over renamed.

    Upstream's ``runtime`` argument of ``gsd_exec`` would receive LangChain's ``ToolRuntime``, and a
    keyword such as ``class`` is no parameter name; such a field gets a Python name with upstream's
    name as its alias.  Returns the model and the map from Python names back to upstream's names.
    """
    renamed = {
        f"{field}_": field
        for field in model.model_fields
        if keyword.iskeyword(field) or field in _INJECTED_NAMES
    }
    extra: dict[str, Any] = {
        "state": (Annotated[Any, InjectedState], None),
        "tool_call_id": (Annotated[str, InjectedToolCallId], ""),
    }
    if not renamed:
        return create_model(f"{name}_args", __base__=model, **extra), {}
    back = {upstream: python for python, upstream in renamed.items()}
    fields: dict[str, Any] = {
        back.get(field, field): (
            info.annotation,
            FieldInfo.merge_field_infos(info, Field(alias=field)) if field in back else info,
        )
        for field, info in model.model_fields.items()
    }
    return create_model(f"{name}_args", __base__=_CallArgs, **fields, **extra), renamed


def _make(
    name: str, model: type[BaseModel], handler: Handler, description: str, scope: ToolScope
) -> BaseTool:
    injected, renamed = _call_model(name, model)

    async def run(state: Any = None, tool_call_id: str = "", **kwargs: Any) -> tuple[str, dict[str, Any]]:
        kwargs = {renamed.get(key, key): value for key, value in kwargs.items()}
        messages = list((state or {}).get("messages", [])) if isinstance(state, Mapping) else []
        rows = current_rows(scope, messages)
        try:
            args = model.model_validate(kwargs)
        except ValidationError as error:
            raise Refusal(f"Validation failed for tool {name}: {error}") from None
        text, ops = await handler(args, rows, scope)
        after = apply_ops(rows, ops)
        if ops:
            await write_projection(scope.workspace, rows, after, prompts=scope.prompts)
        scope.recent[tool_call_id] = list(ops)
        return text, {ROW_OPS: list(ops)}

    tool = _RowTool.from_function(
        coroutine=run,
        name=name,
        description=description,
        args_schema=injected,
        response_format="content_and_artifact",
        handle_tool_error=True,
    )
    tool.call_schema = model
    return tool


class _RowTool(StructuredTool):
    """A ``gsd_*`` tool whose schema for the model is its argument model itself.

    LangChain derives a tool's call schema from the model's ``__init__`` signature, which leaves out a
    field whose name is a Python keyword (upstream's ``class`` of ``gsd_requirement_save``); the
    argument model's own JSON schema keeps every field under upstream's name.
    """

    call_schema: Any = None

    @property
    def tool_call_schema(self) -> Any:
        return self.call_schema if self.call_schema is not None else super().tool_call_schema


def gsd_tools(names: Sequence[str], scope: ToolScope) -> list[BaseTool]:
    """The ``gsd_*`` tools (and ``memory_query``, ``capture_thought``, ``gsd_exec`` ...) named, bound to ``scope``."""
    out: list[BaseTool] = []
    for name in names:
        if name in _HANDLERS:
            out.append(
                _make(
                    name,
                    args_model(name, scope.prompts),
                    _HANDLERS[name],
                    tool_description(name, scope.prompts),
                    scope,
                )
            )
        elif name in _EXTRA:
            model, handler, description = _EXTRA[name]
            out.append(_make(name, model, handler, description, scope))
    return out


async def call_tool(
    name: str, arguments: Mapping[str, Any], rows: PiRows, scope: ToolScope
) -> tuple[str, list[RowOp]]:
    """Run one tool's handler directly (for code nodes and tests): validate, handle, return text and operations."""
    if name in _HANDLERS:
        model = args_model(name, scope.prompts)
        handler = _HANDLERS[name]
    else:
        model, handler, _ = _EXTRA[name]
    return await handler(model.model_validate(dict(arguments)), rows, scope)


def new_capture(text: str, index: int) -> Capture:
    """A capture row for a caller-supplied thought (``CAP-xxxxxxxx`` ids as upstream)."""
    return Capture(id="CAP-" + hashlib.sha256(f"{index}:{text}".encode()).hexdigest()[:8], text=text)


__all__ = [
    "ROW_OPS",
    "TOOL_NAMES",
    "Refusal",
    "ToolScope",
    "call_tool",
    "current_rows",
    "gsd_tools",
    "iso_now",
    "new_capture",
]
