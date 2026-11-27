"""Typed state of the gsd-pi edition: the rows that upstream keeps in its SQLite database (D5).

Upstream's ``gsd_*`` tools write rows of milestones, slices, tasks, quality gates, requirements,
decisions, artifacts, captures, overrides and checkpoints, and render ``.gsd/`` markdown from them.
Here the rows are one pydantic value, :class:`PiRows`, held in the graph state channel ``rows``.
Nothing writes it directly: every change is a list of typed row operations (:data:`RowOp`) and the
channel's reducer, :func:`merge_rows`, applies them in order.  Parallel ``Send`` children each
return their own operations, so they never overwrite each other's rows.

A ``gsd_*`` tool runs inside an agent, whose state is not the unit graph's state, so a tool returns
its operations as the ``artifact`` of its ``ToolMessage``; the unit node collects the artifacts of
its agent's messages (:func:`ops_from_messages`) and returns them under ``rows``.  The tools of one
agent run see the rows of the run as the rows the node started with plus the operations of the
earlier tool calls of that run (:func:`rows_with_messages`), which is what upstream's database
transaction order gives.
"""

from __future__ import annotations

import operator
from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import BaseMessage, ToolMessage
from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from gsd_langgraph.core.state import AnsweredQuestion, BlockedInfo, HookReport, merge_dicts, merge_lists

# ---------------------------------------------------------------------------------------- rows
_CFG = ConfigDict(extra="allow", frozen=True)


class Requirement(BaseModel):
    """A requirement row (``R###``) of ``REQUIREMENTS.md``."""

    model_config = _CFG
    id: str
    cls: str = Field("", alias="class")
    description: str = ""
    why: str = ""
    source: str = ""
    status: str = "active"
    primary_owner: str = ""
    supporting_slices: str = ""
    validation: str = ""
    notes: str = ""


class Decision(BaseModel):
    """A decision row (``D###``) of the append-only ``DECISIONS.md``."""

    model_config = _CFG
    id: str
    scope: str = ""
    decision: str = ""
    choice: str = ""
    rationale: str = ""
    revisable: str = "Yes"
    when_context: str = ""
    made_by: str = "agent"
    supersedes: str = ""
    superseded_by: str = ""
    impacts: list[dict[str, Any]] = Field(default_factory=list)


class Artifact(BaseModel):
    """A saved artifact (``gsd_summary_save``): its scope, type, rendered path and content."""

    model_config = _CFG
    milestone_id: str | None = None
    slice_id: str | None = None
    task_id: str | None = None
    artifact_type: str
    path: str
    content: str


class Milestone(BaseModel):
    """A milestone row."""

    model_config = _CFG
    id: str
    title: str = ""
    vision: str = ""
    status: str = "active"
    closed: bool = False
    discarded: bool = False
    parked: bool = False
    park_reason: str = ""
    parked_at: str = ""
    depends_on: list[str] = Field(default_factory=list)
    success_criteria: list[str] = Field(default_factory=list)
    key_risks: list[Any] = Field(default_factory=list)
    proof_strategy: list[Any] = Field(default_factory=list)
    verification_contract: str = ""
    verification_integration: str = ""
    verification_operational: str = ""
    verification_uat: str = ""
    definition_of_done: list[str] = Field(default_factory=list)
    requirement_coverage: str = ""
    boundary_map_markdown: str = ""
    horizontal_checklist: str = ""
    validation: dict[str, Any] | None = None
    summary: dict[str, Any] | None = None
    completed_at: str = ""
    remediation_rounds: int = 0


class Slice(BaseModel):
    """A slice row of a milestone."""

    model_config = _CFG
    milestone_id: str
    id: str
    title: str = ""
    risk: str = "medium"
    depends: list[str] = Field(default_factory=list)
    demo: str = ""
    goal: str = ""
    success_criteria: str = ""
    proof_level: str = ""
    integration_closure: str = ""
    observability_impact: str = ""
    is_sketch: bool = False
    sketch_scope: str = ""
    status: str = "pending"
    planned: bool = False
    summary: dict[str, Any] | None = None
    full_summary_md: str = ""
    uat_content: str = ""
    full_uat_md: str = ""
    completed_at: str = ""
    replan_history: list[dict[str, Any]] = Field(default_factory=list)
    replan_triggered: bool = False
    assessment: dict[str, Any] | None = None
    uat_result: dict[str, Any] | None = None

    @property
    def done(self) -> bool:
        """A closed slice (``complete`` or ``skipped``)."""
        return self.status in ("complete", "done", "skipped")


_CAMEL = ConfigDict(extra="allow", frozen=True, populate_by_name=True, alias_generator=to_camel)


class RecoveryCheckpoint(BaseModel):
    """The work checkpoint a pending task recovery resumes from (``PendingTaskRecoveryContext.checkpoint``)."""

    model_config = _CAMEL
    checkpoint_id: str = ""
    confirmed_context: str = ""
    unresolved_summary: str = ""
    suggested_next_action: str = ""
    evidence_summary: str = ""


class TaskRecovery(BaseModel):
    """A pending recovery action of a task (``PendingTaskRecoveryContext`` of ``task-recovery-domain-operation.ts``).

    Upstream's database writes it when a task attempt fails; here it is a row a caller (or a recovery
    policy of its own) sets on the task.  ``execute-task`` and ``replan-task`` render it as the
    ``## Durable Task Recovery`` block of ``renderTaskRecoveryDispatchContext``.  Field names are
    accepted in upstream's camelCase too.
    """

    model_config = _CAMEL
    action: Literal["retry", "repair", "remediate", "replan", "continue"] = "retry"
    recovery_action_id: str = ""
    attempt_id: str = ""
    result_id: str = ""
    failure_kind: str = ""
    summary: str = ""
    rationale: str = ""
    checkpoint: RecoveryCheckpoint = Field(default_factory=RecoveryCheckpoint)
    evidence: Any = Field(default_factory=dict)
    resume_authorized: bool = False
    replan_completed: bool = False


class ReworkFinding(BaseModel):
    """A blocking rework finding of a task (``getBlockingReworkFindingsForTask``); pending ones are rendered."""

    model_config = _CFG
    finding_id: str
    severity: str = "blocking"
    status: str = "pending"
    description: str = ""
    required_fix: str = ""
    verification_commands: list[str] = Field(default_factory=list)


class Task(BaseModel):
    """A task row of a slice."""

    model_config = _CFG
    milestone_id: str
    slice_id: str
    id: str
    title: str = ""
    description: str = ""
    estimate: str = ""
    files: list[str] = Field(default_factory=list)
    verify: str = ""
    inputs: list[str] = Field(default_factory=list)
    expected_output: list[str] = Field(default_factory=list)
    required_workflow_tools: list[str] = Field(default_factory=list)
    observability_impact: str = ""
    status: str = "pending"
    summary: dict[str, Any] | None = None
    full_summary_md: str = ""
    blocker_discovered: bool = False
    blocker_source: str = ""
    escalation: dict[str, Any] | None = None
    reopen_reason: str = ""
    recovery: TaskRecovery | None = None
    rework_findings: list[ReworkFinding] = Field(default_factory=list)

    @property
    def done(self) -> bool:
        """A closed task."""
        return self.status in ("complete", "done")


class Gate(BaseModel):
    """A quality-gate row (``Q3``-``Q8``, ``MV01``-``MV04``)."""

    model_config = _CFG
    milestone_id: str
    slice_id: str = ""
    gate_id: str
    scope: Literal["slice", "task", "milestone"] = "slice"
    task_id: str = ""
    status: Literal["pending", "complete"] = "pending"
    verdict: str = ""
    rationale: str = ""
    findings: str = ""


class Capture(BaseModel):
    """A thought a person captured during a run (``/gsd capture`` upstream; a caller's input here)."""

    model_config = _CFG
    id: str
    text: str
    status: Literal["pending", "resolved"] = "pending"
    classification: str = ""
    resolution: str = ""
    rationale: str = ""
    captured_at: str = ""
    resolved_at: str = ""
    resolved_in_milestone: str = ""


class Override(BaseModel):
    """An override of an earlier decision (``/gsd steer`` upstream; a caller's input here).

    ``issued_at`` and ``applied_at`` are upstream's ``timestamp`` and ``appliedAt`` (the unit that
    was running when the override was issued), rendered by ``formatOverridesSection``.
    """

    model_config = _CFG
    id: str
    content: str
    milestone_id: str = ""
    resolved: bool = False
    issued_at: str = ""
    applied_at: str = ""


class Checkpoint(BaseModel):
    """A checkpoint row (``gsd_checkpoint_save``)."""

    model_config = _CFG
    milestone_id: str
    slice_id: str = ""
    task_id: str = ""
    kind: str = ""
    confirmed_context: str = ""
    unresolved: str = ""
    evidence: str = ""
    next_action: str = ""
    created_at: str = ""


class ExecEvidence(BaseModel):
    """A command run through ``gsd_exec`` / ``gsd_uat_exec`` with its outcome."""

    model_config = _CFG
    id: str
    command: str
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    purpose: str = ""
    milestone_id: str = ""
    slice_id: str = ""
    intent: str = ""


TABLES = (
    "milestones",
    "slices",
    "tasks",
    "gates",
    "requirements",
    "decisions",
    "artifacts",
    "captures",
    "overrides",
    "checkpoints",
    "evidence",
    "memories",
    "counters",
    "meta",
)
Table = Literal[
    "milestones",
    "slices",
    "tasks",
    "gates",
    "requirements",
    "decisions",
    "artifacts",
    "captures",
    "overrides",
    "checkpoints",
    "evidence",
    "memories",
    "counters",
    "meta",
]
_MODELS: dict[str, type[BaseModel]] = {
    "milestones": Milestone,
    "slices": Slice,
    "tasks": Task,
    "gates": Gate,
    "requirements": Requirement,
    "decisions": Decision,
    "artifacts": Artifact,
    "captures": Capture,
    "overrides": Override,
    "checkpoints": Checkpoint,
    "evidence": ExecEvidence,
}


class PiRows(BaseModel):
    """Every row of a gsd-pi project, keyed as upstream keys them.

    Keys: milestones ``M001``; slices ``M001/S01``; tasks ``M001/S01/T01``; gates
    ``M001/S01/Q3`` (slice), ``M001/S01/T01/Q5`` (task), ``M001/MV01`` (milestone); artifacts
    ``<scope>/<TYPE>``; the rest by their own ids.  ``counters`` holds upstream's retry counters by
    name and unit; ``meta`` holds project-wide values (the research decision, the setup stages).
    """

    model_config = ConfigDict(frozen=True)
    milestones: dict[str, Milestone] = Field(default_factory=dict)
    slices: dict[str, Slice] = Field(default_factory=dict)
    tasks: dict[str, Task] = Field(default_factory=dict)
    gates: dict[str, Gate] = Field(default_factory=dict)
    requirements: dict[str, Requirement] = Field(default_factory=dict)
    decisions: dict[str, Decision] = Field(default_factory=dict)
    artifacts: dict[str, Artifact] = Field(default_factory=dict)
    captures: dict[str, Capture] = Field(default_factory=dict)
    overrides: dict[str, Override] = Field(default_factory=dict)
    checkpoints: dict[str, Checkpoint] = Field(default_factory=dict)
    evidence: dict[str, ExecEvidence] = Field(default_factory=dict)
    memories: dict[str, dict[str, Any]] = Field(default_factory=dict)
    counters: dict[str, int] = Field(default_factory=dict)
    meta: dict[str, Any] = Field(default_factory=dict)

    # -- queries ------------------------------------------------------------------------------
    def milestone_slices(self, mid: str) -> list[Slice]:
        """The slices of a milestone in roadmap order (insertion order of the planning tools)."""
        order = self.meta.get(f"slice_order/{mid}")
        rows = [s for k, s in self.slices.items() if k.startswith(f"{mid}/")]
        if isinstance(order, list):
            index = {sid: i for i, sid in enumerate(order)}
            rows.sort(key=lambda s: (index.get(s.id, len(index)), s.id))
        else:
            rows.sort(key=lambda s: s.id)
        return rows

    def slice_tasks(self, mid: str, sid: str) -> list[Task]:
        """The tasks of a slice in id order."""
        rows = [t for k, t in self.tasks.items() if k.startswith(f"{mid}/{sid}/")]
        return sorted(rows, key=lambda t: _id_number(t.id))

    def artifact(self, mid: str | None, sid: str | None, tid: str | None, kind: str) -> Artifact | None:
        """The saved artifact of a scope and type."""
        return self.artifacts.get(artifact_key(mid, sid, tid, kind))

    def has_artifact(self, mid: str | None, sid: str | None, kind: str) -> bool:
        """Whether an artifact of the scope and type was saved (upstream's ``hasSavedArtifact``)."""
        return artifact_key(mid, sid, None, kind) in self.artifacts

    def slice_gates(self, mid: str, sid: str) -> list[Gate]:
        """The gate rows of a slice (slice- and task-scoped)."""
        return [g for k, g in self.gates.items() if k.startswith(f"{mid}/{sid}/")]

    def counter(self, name: str, key: str = "") -> int:
        """An upstream retry counter."""
        return self.counters.get(f"{name}:{key}", 0)


def _id_number(value: str) -> tuple[int, str]:
    digits = "".join(ch for ch in value if ch.isdigit())
    return (int(digits) if digits else 0, value)


def artifact_key(mid: str | None, sid: str | None, tid: str | None, kind: str) -> str:
    """The key of an artifact row."""
    scope = "/".join(p for p in (mid, sid, tid) if p) or "PROJECT"
    return f"{scope}/{kind}"


def gate_key(mid: str, sid: str, gate_id: str, task_id: str = "") -> str:
    """The key of a gate row."""
    if not sid:
        return f"{mid}/{gate_id}"
    return f"{mid}/{sid}/{task_id}/{gate_id}" if task_id else f"{mid}/{sid}/{gate_id}"


# ---------------------------------------------------------------------------------- row operations
class RowOp(TypedDict, total=False):
    """One row operation.

    ``op``: ``"put"`` replaces the row at ``key`` with ``row``; ``"patch"`` merges ``fields`` into
    the existing row (creating nothing); ``"delete"`` removes it; ``"add"`` adds ``delta`` to the
    counter ``key``; ``"set"`` sets ``meta[key]`` to ``value``.
    """

    op: Literal["put", "patch", "delete", "add", "set"]
    table: Table
    key: str
    row: dict[str, Any]
    fields: dict[str, Any]
    delta: int
    value: Any


def put(table: Table, key: str, row: BaseModel | Mapping[str, Any]) -> RowOp:
    """A ``put`` operation."""
    data = row.model_dump(by_alias=True) if isinstance(row, BaseModel) else dict(row)
    return {"op": "put", "table": table, "key": key, "row": data}


def patch(table: Table, key: str, **fields: Any) -> RowOp:
    """A ``patch`` operation."""
    return {"op": "patch", "table": table, "key": key, "fields": fields}


def delete(table: Table, key: str) -> RowOp:
    """A ``delete`` operation."""
    return {"op": "delete", "table": table, "key": key}


def add(key: str, delta: int = 1) -> RowOp:
    """Add ``delta`` to a counter."""
    return {"op": "add", "table": "counters", "key": key, "delta": delta}


def set_meta(key: str, value: Any) -> RowOp:
    """Set a project-wide value."""
    return {"op": "set", "table": "meta", "key": key, "value": value}


def apply_ops(rows: PiRows, ops: Iterable[RowOp]) -> PiRows:
    """The rows after ``ops``, applied in order (a pure function)."""
    tables: dict[str, dict[str, Any]] = {name: dict(getattr(rows, name)) for name in TABLES}
    for op in ops:
        table = op["table"]
        key = op["key"]
        kind = op["op"]
        target = tables[table]
        if kind == "put":
            model = _MODELS.get(table)
            target[key] = model.model_validate(op["row"]) if model else dict(op["row"])
        elif kind == "patch":
            if key not in target:
                continue
            current = target[key]
            if isinstance(current, BaseModel):
                target[key] = current.model_validate({**current.model_dump(by_alias=True), **op["fields"]})
            else:
                target[key] = {**current, **op["fields"]}
        elif kind == "delete":
            target.pop(key, None)
        elif kind == "add":
            target[key] = int(target.get(key, 0)) + int(op.get("delta", 1))
        elif kind == "set":
            target[key] = op.get("value")
    return PiRows(**tables)


def merge_rows(current: PiRows | None, update: PiRows | Sequence[RowOp] | None) -> PiRows:
    """Reducer of the ``rows`` channel: a :class:`PiRows` replaces, a list of operations applies."""
    base = current if current is not None else PiRows()
    if update is None:
        return base
    if isinstance(update, PiRows):
        return update
    if isinstance(update, Mapping):
        return PiRows.model_validate(update)
    return apply_ops(base, update)


def ops_from_messages(messages: Sequence[BaseMessage]) -> list[RowOp]:
    """The row operations carried by the ``gsd_*`` tool messages of an agent run, in order."""
    out: list[RowOp] = []
    for message in messages:
        if isinstance(message, ToolMessage) and message.status != "error":
            artifact = getattr(message, "artifact", None)
            if isinstance(artifact, Mapping) and isinstance(artifact.get("gsd_row_ops"), list):
                out.extend(artifact["gsd_row_ops"])
    return out


def rows_with_messages(base: PiRows, messages: Sequence[BaseMessage]) -> PiRows:
    """``base`` with the operations of the tool calls already made in an agent run."""
    return apply_ops(base, ops_from_messages(messages))


# ------------------------------------------------------------------------------- graph state
class Position(BaseModel):
    """The derived position of a project (``derive_position``), upstream's ``GSDState`` essentials."""

    model_config = ConfigDict(frozen=True)
    phase: str
    milestone: str | None = None
    milestone_title: str = ""
    slice: str | None = None
    slice_title: str = ""
    task: str | None = None
    task_title: str = ""
    next_action: str = ""
    blockers: list[str] = Field(default_factory=list)


class UnitRequest(BaseModel):
    """A unit the dispatch table selected: its type, id and the values its prompt builder takes."""

    model_config = ConfigDict(frozen=True)
    unit_type: str
    unit_id: str
    milestone: str | None = None
    slice: str | None = None
    task: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    rule: str = ""


class PiState(TypedDict, total=False):
    """State of the auto graph (``build_auto_graph``) and of every unit graph."""

    rows: Annotated[PiRows, merge_rows]
    position: Position
    phase: str
    unit: UnitRequest
    iteration: int
    last_units: list[str]
    stopped_reason: str
    spec: str
    vision: str
    new_milestone: bool
    validate_milestone: str | None
    answers: Annotated[list[AnsweredQuestion], operator.add]
    unit_outcome: dict[str, Any]
    child: dict[str, Any]
    reviews: Annotated[dict[str, Any], merge_dicts]
    round: int
    contributions: Annotated[dict[str, list[str]], merge_lists]
    hook_reports: Annotated[list[HookReport], operator.add]
    blocked: BlockedInfo | None


class AutoInput(TypedDict, total=False):
    """Input of :func:`gsd_langgraph.pi.build_auto_graph`.

    ``spec`` is the specification document of a headless start (upstream's ``--auto`` seed),
    ``vision`` the person's opening statement of an interactive start; ``rows`` the rows of an
    existing project (a caller resuming work kept in another thread), or a list of row operations
    applied to the thread's rows (:func:`~gsd_langgraph.pi.actions.park_milestone`); ``captures`` and
    ``overrides`` are thoughts and overrides a caller adds between runs (upstream's ``/gsd capture``
    and ``/gsd steer``).  ``new_milestone`` starts a further milestone of an existing project from
    ``spec`` (upstream's headless ``new-milestone --context``).  ``validate_milestone`` validates a
    milestone now, whatever its phase (upstream's ``/gsd validate-milestone``; ``""`` names the
    active milestone).  ``spec``, ``new_milestone`` and ``validate_milestone`` act once, on the
    invocation that carries them.
    """

    spec: str
    vision: str
    rows: PiRows | list[RowOp]
    captures: list[str]
    overrides: list[str]
    new_milestone: bool
    validate_milestone: str


class AutoOutput(TypedDict, total=False):
    """Output of the auto graph: the derived phase at the end and why the loop stopped."""

    phase: str
    stopped_reason: str
    rows: PiRows
    position: Position
    answers: list[AnsweredQuestion]


__all__ = [
    "Artifact",
    "AutoInput",
    "AutoOutput",
    "Capture",
    "Checkpoint",
    "Decision",
    "ExecEvidence",
    "Gate",
    "Milestone",
    "Override",
    "PiRows",
    "PiState",
    "Position",
    "Requirement",
    "RowOp",
    "Slice",
    "Task",
    "UnitRequest",
    "add",
    "apply_ops",
    "artifact_key",
    "delete",
    "gate_key",
    "merge_rows",
    "ops_from_messages",
    "patch",
    "put",
    "rows_with_messages",
    "set_meta",
]
