"""The dispatch table of the auto loop (port of ``auto-dispatch.ts:594-1582`` and ``milestone-closeout.ts``).

An ordered rule list picks what runs next from the derived position, first match wins.  A rule
returns a :class:`Dispatch` (a unit to run), a :class:`Heal` (projection work, after which matching
continues), a :class:`Stop` (the loop pauses for a person, with upstream's reason), a :class:`Skip`
(the rule did its work and the loop derives again), or ``None`` to fall through.  The rules keep
upstream's names and order; the stop reasons are upstream's texts.

Rules that read the harness (MCP transport, browser daemons, leases, the stored retries of the
harness's dispatch table) are reduced to what the rows hold: the commit-repair retry and the
pre-execution stored retry are the counters the post-unit step writes.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from gsd_langgraph.config import PiConfig
from gsd_langgraph.pi.derive import validation_verdict
from gsd_langgraph.pi.gates import pending_gates
from gsd_langgraph.pi.state import PiRows, Position, RowOp, Slice, UnitRequest, patch, put
from gsd_langgraph.workspace.protocol import GitWorkspace, Workspace

MAX_REWRITE_ATTEMPTS = 3  # auto-dispatch.ts:537
MAX_UAT_ATTEMPTS = 3  # auto-dispatch.ts:544
_UAT_RUNTIME_MODES = {"browser-executable", "runtime-executable", "live-runtime", "mixed"}
_UAT_PARTIAL_OK = {"human-experience", "mixed", "live-runtime"}


@dataclass(frozen=True)
class Dispatch:
    """Run a unit."""

    unit: UnitRequest
    ops: tuple[RowOp, ...] = ()


@dataclass(frozen=True)
class Heal:
    """Re-render a missing projection, then match again (``auto-dispatch.ts:1443``)."""

    milestone: str
    slice: str
    rule: str = ""


@dataclass(frozen=True)
class Stop:
    """Pause the loop; ``reason`` is upstream's text, ``question`` the id of the question asked when a person can answer."""

    reason: str
    level: str = "warning"
    question: str | None = None
    rule: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    final: bool = False


@dataclass(frozen=True)
class Skip:
    """The rule wrote rows (``ops``) instead of dispatching; derive again."""

    ops: tuple[RowOp, ...] = ()
    rule: str = ""


Decision = Dispatch | Heal | Stop | Skip


@dataclass
class DispatchContext:
    """What the rules read."""

    position: Position
    rows: PiRows
    config: PiConfig
    workspace: Workspace
    preview: bool = False

    @property
    def mid(self) -> str:
        return self.position.milestone or ""

    @property
    def phases(self) -> dict[str, Any]:
        data = self.config.phases.model_dump(exclude_none=True)
        data.update(self.config.phases.model_extra or {})
        return data


Rule = Callable[[DispatchContext], Awaitable[Decision | None]]


def _unit(
    unit_type: str,
    ctx: DispatchContext,
    unit_id: str,
    *,
    slice_: str | None = None,
    task: str | None = None,
    rule: str = "",
    **params: Any,
) -> Dispatch:
    return Dispatch(
        UnitRequest(
            unit_type=unit_type,
            unit_id=unit_id,
            milestone=ctx.mid or None,
            slice=slice_,
            task=task,
            params=params,
            rule=rule,
        )
    )


def _missing_slice(ctx: DispatchContext) -> Stop:
    # auto-dispatch.ts:379
    return Stop(
        f'{ctx.mid}: phase "{ctx.position.phase}" has no active slice — run /gsd doctor.', level="error"
    )


async def escalating_task(ctx: DispatchContext) -> Decision | None:
    """``escalating-task → pause-for-escalation``."""
    if ctx.position.phase != "escalating-task":
        return None
    if not ctx.position.slice:
        return _missing_slice(ctx)
    reason = ctx.position.next_action or (
        f"{ctx.mid}: task escalation awaits user resolution. Run /gsd escalate list to see pending items."
    )
    return Stop(reason, level="info", question="pi.escalation", rule="escalating-task")


async def rewrite_docs(ctx: DispatchContext) -> Decision | None:
    """``rewrite-docs (override gate)``."""
    pending = [o for o in ctx.rows.overrides.values() if not o.resolved]
    if not pending:
        return None
    if ctx.rows.counter("rewrite") >= MAX_REWRITE_ATTEMPTS:
        return Skip(tuple(patch("overrides", o.id, resolved=True) for o in pending), rule="rewrite-docs")
    unit_id = f"{ctx.mid}/{ctx.position.slice}" if ctx.position.slice else ctx.mid
    out = _unit("rewrite-docs", ctx, unit_id or "PROJECT", slice_=ctx.position.slice, rule="rewrite-docs")
    return Dispatch(out.unit, ({"op": "add", "table": "counters", "key": "rewrite:", "delta": 1},))


async def commit_repair(ctx: DispatchContext) -> Decision | None:
    """``stored retry → execute-task (commit repair)``: a task whose post-unit verification sent it back."""
    sid = ctx.position.slice
    if not sid:
        return None
    retry = ctx.rows.meta.get(f"retry/execute-task/{ctx.mid}/{sid}")
    if not retry:
        return None
    tid = str(retry)
    return _unit(
        "execute-task",
        ctx,
        f"{ctx.mid}/{sid}/{tid}",
        slice_=sid,
        task=tid,
        rule="commit-repair",
        retry=ctx.rows.meta.get(f"retry/verification/{ctx.mid}/{sid}/{tid}") or {},
    )


async def summarizing(ctx: DispatchContext) -> Decision | None:
    """``summarizing → complete-slice``."""
    if ctx.position.phase != "summarizing":
        return None
    if not ctx.position.slice:
        return _missing_slice(ctx)
    sid = ctx.position.slice
    return _unit("complete-slice", ctx, f"{ctx.mid}/{sid}", slice_=sid, rule="summarizing")


def uat_mode(uat_content: str) -> str:
    """The declared UAT mode (``- UAT mode: <mode>`` under ``## UAT Type``), default ``artifact-driven``."""
    match = re.search(r"^##\s*UAT Type\s*$(.*?)(?=^##\s|\Z)", uat_content, re.MULTILINE | re.DOTALL)
    if match:
        mode = re.search(r"^-\s*UAT mode:\s*([a-z-]+)", match.group(1), re.MULTILINE)
        if mode:
            return mode.group(1)
    return "artifact-driven"


def acceptable_uat(verdict: str, mode: str) -> bool:
    """``isAcceptableUatVerdict`` (``verdict-parser.ts:111``)."""
    v = verdict.lower()
    return v == "pass" or (v == "partial" and mode in _UAT_PARTIAL_OK)


def _needs_run_uat(ctx: DispatchContext, retry_non_pass: bool) -> tuple[Slice, str] | None:
    """``checkNeedsRunUat`` (``uat-dispatch.ts:157-228``): the latest completed slice whose UAT should run."""
    completed = [s for s in ctx.rows.milestone_slices(ctx.mid) if s.status == "complete"]
    for s in reversed(completed):
        if not s.uat_content.strip():
            continue
        mode = uat_mode(s.uat_content)
        if not ctx.config.uat_dispatch and mode not in _UAT_RUNTIME_MODES:
            continue
        if s.uat_result:
            if retry_non_pass and not acceptable_uat(str(s.uat_result.get("verdict", "")), mode):
                return s, mode
            continue
        return s, mode
    return None


async def run_uat(ctx: DispatchContext) -> Decision | None:
    """``run-uat (post-completion)``."""
    if not ctx.mid:
        return None
    found = _needs_run_uat(ctx, ctx.position.phase == "completing-milestone")
    if found is None:
        return None
    s, mode = found
    attempts = ctx.rows.counter("uat_attempts", f"{ctx.mid}/{s.id}")
    if attempts >= MAX_UAT_ATTEMPTS:
        return Stop(
            f"Cannot dispatch run-uat for {ctx.mid}/{s.id}: retry limit reached after {attempts} attempt(s) without a "
            "PASS assessment. Fix the underlying UAT/tool issue, reset the retry counter, then run /gsd auto.",
            rule="run-uat",
        )
    unit = _unit("run-uat", ctx, f"{ctx.mid}/{s.id}", slice_=s.id, rule="run-uat", uat_type=mode)
    return Dispatch(
        unit.unit, ({"op": "add", "table": "counters", "key": f"uat_attempts:{ctx.mid}/{s.id}", "delta": 1},)
    )


async def reassess_roadmap(ctx: DispatchContext) -> Decision | None:
    """``reassess-roadmap (post-completion)``: opt-in through ``phases.reassess_after_slice``."""
    phases = ctx.phases
    if phases.get("skip_reassess") or not phases.get("reassess_after_slice", False) or not ctx.mid:
        return None
    slices = ctx.rows.milestone_slices(ctx.mid)
    completed = [s.id for s in slices if s.status == "complete"]
    if not completed or not any(not s.done for s in slices):
        return None
    last = completed[-1]
    if ctx.rows.counters.get(f"reassessed:{ctx.mid}/{last}"):
        return None
    return _unit(
        "reassess-roadmap",
        ctx,
        f"{ctx.mid}/{last}",
        slice_=last,
        rule="reassess-roadmap",
        completed_slice=last,
    )


def _deep(ctx: DispatchContext) -> bool:
    return ctx.config.planning_depth == "deep"


def _pending_deep_stage(ctx: DispatchContext) -> bool:
    if not _deep(ctx):
        return False
    return (
        not ctx.rows.meta.get("setup/project")
        or not ctx.rows.meta.get("setup/requirements")
        or (ctx.rows.meta.get("research_decision") == "research" and not ctx.rows.meta.get("setup/research"))
    )


async def needs_discussion(ctx: DispatchContext) -> Decision | None:
    """``needs-discussion → discuss-milestone``."""
    if ctx.position.phase != "needs-discussion" or _pending_deep_stage(ctx):
        return None
    return _unit("discuss-milestone", ctx, ctx.mid, rule="needs-discussion")


async def deep_workflow_preferences(ctx: DispatchContext) -> Decision | None:
    """``deep: pre-planning (no workflow prefs) → workflow-preferences``: in-process defaults, no agent."""
    if not _deep(ctx) or ctx.position.phase not in ("pre-planning", "needs-discussion"):
        return None
    if ctx.rows.meta.get("setup/workflow-preferences"):
        return None
    return Skip(
        ({"op": "set", "table": "meta", "key": "setup/workflow-preferences", "value": True},),
        rule="deep-prefs",
    )


async def deep_project(ctx: DispatchContext) -> Decision | None:
    """``deep: pre-planning (no PROJECT) → discuss-project``."""
    if (
        not _deep(ctx)
        or ctx.position.phase not in ("pre-planning", "needs-discussion")
        or ctx.rows.meta.get("setup/project")
    ):
        return None
    return _unit("discuss-project", ctx, "PROJECT", rule="deep-project")


async def deep_requirements(ctx: DispatchContext) -> Decision | None:
    """``deep: pre-planning (no REQUIREMENTS) → discuss-requirements``."""
    if not _deep(ctx) or ctx.position.phase not in ("pre-planning", "needs-discussion"):
        return None
    if not ctx.rows.meta.get("setup/project") or ctx.rows.meta.get("setup/requirements"):
        return None
    return _unit("discuss-requirements", ctx, "REQUIREMENTS", rule="deep-requirements")


async def deep_research(ctx: DispatchContext) -> Decision | None:
    """``deep: pre-planning (research approved, files missing) → research-project``."""
    if not _deep(ctx) or ctx.position.phase not in ("pre-planning", "needs-discussion"):
        return None
    if ctx.rows.meta.get("research_decision") != "research" or ctx.rows.meta.get("setup/research"):
        return None
    if ctx.rows.meta.get("setup/research-blocked"):
        return Stop(
            "All four project research dimensions are blockers; no usable research exists.",
            rule="deep-research",
        )
    return _unit("research-project", ctx, "RESEARCH-PROJECT", rule="deep-research")


async def pre_planning_discuss(ctx: DispatchContext) -> Decision | None:
    """``pre-planning (no context) → discuss-milestone``."""
    if ctx.position.phase != "pre-planning" or not ctx.mid:
        return None
    if ctx.rows.has_artifact(ctx.mid, None, "CONTEXT") or _deep(ctx):
        return None
    return _unit("discuss-milestone", ctx, ctx.mid, rule="pre-planning-discuss")


async def pre_planning_research(ctx: DispatchContext) -> Decision | None:
    """``pre-planning (no research) → research-milestone``."""
    if ctx.position.phase != "pre-planning" or not ctx.mid:
        return None
    if ctx.phases.get("skip_research") or ctx.rows.has_artifact(ctx.mid, None, "RESEARCH"):
        return None
    return _unit("research-milestone", ctx, ctx.mid, rule="pre-planning-research")


async def pre_planning_plan(ctx: DispatchContext) -> Decision | None:
    """``pre-planning (has research) → plan-milestone``."""
    if ctx.position.phase != "pre-planning" or not ctx.mid:
        return None
    return _unit("plan-milestone", ctx, ctx.mid, rule="pre-planning-plan")


async def require_slice_discussion(ctx: DispatchContext) -> Decision | None:
    """``planning (require_slice_discussion) → pause for discussion``."""
    if (
        ctx.position.phase != "planning"
        or not ctx.phases.get("require_slice_discussion")
        or not ctx.position.slice
    ):
        return None
    sid = ctx.position.slice
    if ctx.rows.has_artifact(ctx.mid, sid, "CONTEXT"):
        return None
    return Stop(
        f"Slice {sid} requires discussion before planning (require_slice_discussion is enabled). Run /gsd discuss to "
        "discuss this slice, then /gsd auto to resume.",
        question="pi.slice_discussion",
        rule="require-slice-discussion",
        data={"slice": sid},
    )


async def parallel_research(ctx: DispatchContext) -> Decision | None:
    """``planning (multiple slices need research) → parallel-research-slices``."""
    phases = ctx.phases
    if ctx.position.phase != "planning" or phases.get("skip_research") or phases.get("skip_slice_research"):
        return None
    slices = ctx.rows.milestone_slices(ctx.mid)
    done = {s.id for s in slices if s.done}
    ready = [
        s
        for s in slices
        if not s.done
        and not ctx.rows.has_artifact(ctx.mid, s.id, "RESEARCH")
        and all(d in done for d in s.depends)
    ]
    if len(ready) < 2 or ctx.rows.meta.get(f"recovery-block/{ctx.mid}/parallel-research"):
        return None
    return _unit(
        "parallel-research-slices",
        ctx,
        f"{ctx.mid}/parallel-research",
        rule="parallel-research",
        slices=[s.id for s in ready],
    )


async def research_slice(ctx: DispatchContext) -> Decision | None:
    """``planning (no research) → research-slice``."""
    phases = ctx.phases
    if ctx.position.phase != "planning" or phases.get("skip_research") or phases.get("skip_slice_research"):
        return None
    if not ctx.position.slice:
        return _missing_slice(ctx)
    sid = ctx.position.slice
    if ctx.rows.has_artifact(ctx.mid, sid, "RESEARCH"):
        return None
    return _unit("research-slice", ctx, f"{ctx.mid}/{sid}", slice_=sid, rule="research-slice")


async def refining(ctx: DispatchContext) -> Decision | None:
    """``refining → refine-slice`` (or plan-slice with the sketch scope as a soft hint when progressive planning is off)."""
    if ctx.position.phase != "refining":
        return None
    if not ctx.position.slice:
        return _missing_slice(ctx)
    sid = ctx.position.slice
    if not ctx.phases.get("progressive_planning"):
        return _unit(
            "plan-slice", ctx, f"{ctx.mid}/{sid}", slice_=sid, rule="refining-downgrade", soft_scope=True
        )
    return _unit("refine-slice", ctx, f"{ctx.mid}/{sid}", slice_=sid, rule="refining")


async def planning(ctx: DispatchContext) -> Decision | None:
    """``planning → plan-slice``."""
    if ctx.position.phase != "planning":
        return None
    if not ctx.position.slice:
        return _missing_slice(ctx)
    sid = ctx.position.slice
    return _unit("plan-slice", ctx, f"{ctx.mid}/{sid}", slice_=sid, rule="planning")


async def stored_planning_retry(ctx: DispatchContext) -> Decision | None:
    """``stored retry → plan-slice / refine-slice``: the pre-execution checks refused the plan."""
    if ctx.position.phase not in ("evaluating-gates", "executing") or not ctx.position.slice:
        return None
    sid = ctx.position.slice
    retry = ctx.rows.meta.get(f"retry/plan/{ctx.mid}/{sid}")
    if not retry:
        return None
    unit_type = "refine-slice" if retry == "refine-slice" else "plan-slice"
    return _unit(
        unit_type,
        ctx,
        f"{ctx.mid}/{sid}",
        slice_=sid,
        rule="stored-plan-retry",
        retry=ctx.rows.meta.get(f"retry/plan-findings/{ctx.mid}/{sid}") or {},
    )


async def evaluating_gates(ctx: DispatchContext) -> Decision | None:
    """``evaluating-gates → gate-evaluate`` (pending gates are marked omitted when gate evaluation is off)."""
    if ctx.position.phase != "evaluating-gates":
        return None
    if not ctx.position.slice:
        return _missing_slice(ctx)
    sid = ctx.position.slice
    pending = pending_gates(ctx.rows, ctx.mid, sid, "gate-evaluate")
    if not dict(ctx.config.gate_evaluation).get("enabled"):
        from gsd_langgraph.pi.state import gate_key

        return Skip(
            tuple(
                put(
                    "gates",
                    gate_key(g.milestone_id, g.slice_id, g.gate_id, g.task_id),
                    g.model_copy(
                        update={
                            "status": "complete",
                            "verdict": "omitted",
                            "rationale": "gate evaluation disabled",
                        }
                    ),
                )
                for g in pending
            ),
            rule="evaluating-gates",
        )
    if not pending:
        return Skip(rule="evaluating-gates")
    ids = [g.gate_id for g in pending]
    return _unit(
        "gate-evaluate",
        ctx,
        f"{ctx.mid}/{sid}/gates+{','.join(ids)}",
        slice_=sid,
        rule="evaluating-gates",
        gates=ids,
    )


async def replanning_slice(ctx: DispatchContext) -> Decision | None:
    """``replanning-slice → replan-slice``."""
    if ctx.position.phase != "replanning-slice":
        return None
    if not ctx.position.slice:
        return _missing_slice(ctx)
    sid = ctx.position.slice
    s = ctx.rows.slices.get(f"{ctx.mid}/{sid}")
    return _unit(
        "replan-slice",
        ctx,
        f"{ctx.mid}/{sid}",
        slice_=sid,
        rule="replanning-slice",
        replans_before=len(s.replan_history) if s else 0,
    )


async def replan_task(ctx: DispatchContext) -> Decision | None:
    """``executing → replan-task recovery``."""
    if ctx.position.phase != "executing" or not ctx.position.slice or not ctx.position.task:
        return None
    task = ctx.rows.tasks.get(f"{ctx.mid}/{ctx.position.slice}/{ctx.position.task}")
    if (
        task is None
        or task.recovery is None
        or task.recovery.action != "replan"
        or task.recovery.replan_completed
    ):
        return None
    return _unit(
        "replan-task",
        ctx,
        f"{ctx.mid}/{ctx.position.slice}/{task.id}",
        slice_=ctx.position.slice,
        task=task.id,
        rule="replan-task",
    )


async def remediation_task(ctx: DispatchContext) -> Decision | None:
    """``executing → remediation-task``: an open remediation task the post-unit step linked."""
    if ctx.position.phase != "executing":
        return None
    link = ctx.rows.meta.get(f"remediation/{ctx.mid}")
    if not link:
        return None
    sid, tid = str(link).split("/", 1)
    task = ctx.rows.tasks.get(f"{ctx.mid}/{sid}/{tid}")
    if task is None or task.done:
        return None
    return _unit("execute-task", ctx, f"{ctx.mid}/{sid}/{tid}", slice_=sid, task=tid, rule="remediation-task")


def _ready_tasks(rows: PiRows, mid: str, sid: str) -> list[str]:
    """``deriveTaskGraph`` + ``getReadyTasks``: tasks whose inputs are produced by done tasks or already exist."""
    tasks = rows.slice_tasks(mid, sid)
    produced_by = {out: t.id for t in tasks for out in t.expected_output}
    done = {t.id for t in tasks if t.done}
    ready = []
    for t in tasks:
        if t.done:
            continue
        deps = {produced_by[i] for i in t.inputs if i in produced_by and produced_by[i] != t.id}
        if deps <= done:
            ready.append(t.id)
    return ready


def _non_conflicting(rows: PiRows, mid: str, sid: str, ready: Sequence[str], max_parallel: int) -> list[str]:
    """``chooseNonConflictingSubset``: ready tasks whose outputs do not overlap, at most ``max_parallel``."""
    chosen: list[str] = []
    outputs: set[str] = set()
    for tid in ready:
        task = rows.tasks[f"{mid}/{sid}/{tid}"]
        mine = set(task.expected_output) | set(task.files)
        if mine & outputs:
            continue
        chosen.append(tid)
        outputs |= mine
        if len(chosen) >= max_parallel:
            break
    return chosen


async def reactive_execute(ctx: DispatchContext) -> Decision | None:
    """``executing → reactive-execute (parallel dispatch)``: default-on with 3 ready tasks, 2 when enabled explicitly."""
    if ctx.position.phase != "executing" or not ctx.position.task or not ctx.position.slice:
        return None
    reactive = dict(ctx.config.reactive_execution)
    if reactive.get("enabled") is False:
        return None
    sid = ctx.position.slice
    if ctx.rows.meta.get(f"recovery-block/{ctx.mid}/{sid}/reactive"):
        return None
    max_parallel = int(reactive.get("max_parallel", 2))
    minimum = 2 if reactive.get("enabled") is True else 3
    if max_parallel <= 1 or len(ctx.rows.slice_tasks(ctx.mid, sid)) < 2:
        return None
    ready = _ready_tasks(ctx.rows, ctx.mid, sid)
    if len(ready) < minimum:
        return None
    selected = _non_conflicting(ctx.rows, ctx.mid, sid, ready, max_parallel)
    if len(selected) <= 1:
        return None
    return _unit(
        "reactive-execute",
        ctx,
        f"{ctx.mid}/{sid}/reactive+{','.join(selected)}",
        slice_=sid,
        rule="reactive-execute",
        tasks=selected,
    )


async def projection_heal(ctx: DispatchContext) -> Decision | None:
    """``executing → execute-task (render missing plan projection)``: re-render a missing slice PLAN, then continue."""
    if ctx.position.phase != "executing" or not ctx.position.task:
        return None
    if not ctx.position.slice:
        return _missing_slice(ctx)
    from gsd_langgraph.pi.paths import slice_file

    if ctx.preview or await ctx.workspace.exists(slice_file(ctx.mid, ctx.position.slice, "PLAN")):
        return None
    return Heal(ctx.mid, ctx.position.slice, rule="projection-heal")


async def executing(ctx: DispatchContext) -> Decision | None:
    """``executing → execute-task``."""
    if ctx.position.phase != "executing":
        return None
    if not ctx.position.slice:
        return _missing_slice(ctx)
    if not ctx.position.task:
        return None
    sid, tid = ctx.position.slice, ctx.position.task
    return _unit("execute-task", ctx, f"{ctx.mid}/{sid}/{tid}", slice_=sid, task=tid, rule="executing")


async def validating(ctx: DispatchContext) -> Decision | None:
    """``validating-milestone → validate-milestone`` (a waiver when ``skip_milestone_validation``).

    A stored retry of validate-milestone is dispatched also from the blocked state its verdict derives,
    as upstream's loop runs the unit again on a post-unit ``retry`` without deriving a new position.
    """
    stored = ctx.rows.meta.get(f"retry/unit/validate-milestone/{ctx.mid}") if ctx.mid else None
    if ctx.position.phase == "blocked" and stored:
        return _unit("validate-milestone", ctx, ctx.mid, rule="validating-milestone", retry=stored)
    if ctx.position.phase != "validating-milestone":
        return None
    if ctx.phases.get("skip_milestone_validation"):
        waiver = {
            "verdict": "pass",
            "waived": True,
            "verdictRationale": "milestone validation waived by preference",
        }
        return Skip((patch("milestones", ctx.mid, validation=waiver),), rule="validating-waiver")
    return _unit(
        "validate-milestone",
        ctx,
        ctx.mid,
        rule="validating-milestone",
        retry=ctx.rows.meta.get(f"retry/unit/validate-milestone/{ctx.mid}") or {},
    )


async def closeout_preflight(workspace: Workspace, mid: str) -> Stop | None:
    """``commitPendingMilestoneCloseoutChanges`` (``auto-dispatch.ts:246-291``) through :class:`GitWorkspace`.

    Outside a repository (a workspace that is not a :class:`GitWorkspace`, or one whose ``git``
    probe fails) the preflight is skipped, as upstream skips it when ``nativeIsRepo`` is false.
    """
    if not isinstance(workspace, GitWorkspace):
        return None
    probe = await workspace.run("git rev-parse --is-inside-work-tree")
    if probe.exit_code != 0:
        return None
    status = await workspace.run("git status --porcelain")
    if status.exit_code != 0:
        return Stop(
            f"Cannot complete milestone {mid}: failed to evaluate unresolved Git conflicts. Resolve Git/worktree state "
            "manually before closing.",
            level="error",
        )
    unmerged = [
        line[3:]
        for line in status.stdout.splitlines()
        if line[:2] in ("UU", "AA", "DD", "AU", "UA", "DU", "UD")
    ]
    if unmerged:
        return Stop(
            f"Cannot complete milestone {mid}: unresolved Git conflicts detected in {', '.join(unmerged)}. Resolve "
            "conflicts before closing.",
            level="error",
        )
    if not status.stdout.strip():
        return None
    try:
        await workspace.commit(f"chore({mid}): commit pending changes before milestone closeout", ())
    except Exception as error:
        return Stop(
            f"Cannot complete milestone {mid}: failed to commit pending changes before closing: {error}."
        )
    after = await workspace.run("git status --porcelain")
    if after.stdout.strip():
        return Stop(
            f"Cannot complete milestone {mid}: uncommitted changes remain after the pre-completion commit. Commit or "
            "stash before closing."
        )
    return None


def closeout_proof(rows: PiRows, mid: str) -> str | None:
    """The closeout consistency gate (``milestone-closeout-proof.ts``): a reason when the proof fails, else ``None``."""
    m = rows.milestones.get(mid)
    if m is None:
        return f"Milestone {mid} closeout proof failed: the milestone row is missing."
    open_slices = [s.id for s in rows.milestone_slices(mid) if not s.done]
    if open_slices:
        return (
            f"Milestone {mid} closeout proof failed: slices not closed: {', '.join(open_slices)}. Recovery reason: "
            "open-slices. Resolve the canonical DB state and run /gsd auto to retry."
        )
    if validation_verdict(m) not in ("pass", None) and not (m.validation or {}).get("waived"):
        return (
            f"Milestone {mid} closeout proof failed: validation verdict is {validation_verdict(m)}. Recovery reason: "
            "validation-not-pass. Resolve the canonical DB state and run /gsd auto to retry."
        )
    return None


async def completing(ctx: DispatchContext) -> Decision | None:
    """``completing-milestone → complete-milestone`` with the closeout guard and its preflight."""
    if ctx.position.phase != "completing-milestone":
        return None
    m = ctx.rows.milestones.get(ctx.mid)
    if m is not None and m.closed:
        return Skip(rule="completing-milestone")
    if not ctx.preview:
        stop = await closeout_preflight(ctx.workspace, ctx.mid)
        if stop is not None:
            return stop
    if ctx.config.uat_dispatch:
        for s in ctx.rows.milestone_slices(ctx.mid):
            if s.status != "complete":
                continue
            result = s.uat_result
            if not result:
                return Stop(f"Cannot complete milestone {ctx.mid}: slice {s.id} has no UAT sign-off verdict.")
            if not acceptable_uat(str(result.get("verdict", "")), str(result.get("uatType", ""))):
                return Stop(
                    f"Cannot complete milestone {ctx.mid}: slice {s.id} UAT verdict is {result.get('verdict')}."
                )
    reason = closeout_proof(ctx.rows, ctx.mid)
    if reason:
        return Stop(reason)
    return _unit("complete-milestone", ctx, ctx.mid, rule="completing-milestone")


async def complete(ctx: DispatchContext) -> Decision | None:
    """``complete → stop``: dispatch complete-milestone while the milestone row is not closed; else stop."""
    if ctx.position.phase != "complete":
        return None
    m = ctx.rows.milestones.get(ctx.mid) if ctx.mid else None
    if m is not None and not m.closed:
        return _unit("complete-milestone", ctx, ctx.mid, rule="complete")
    if m is not None:
        reason = closeout_proof(ctx.rows, ctx.mid)
        if reason:
            return Stop(reason, rule="complete", final=True)
    return Stop("All milestones complete.", level="info", rule="complete", final=True)


async def blocked(ctx: DispatchContext) -> Decision | None:
    """A ``blocked`` position stops the loop with its blockers (upstream's derived-state pause)."""
    if ctx.position.phase != "blocked":
        return None
    reason = ctx.position.next_action + (
        "\n" + "\n".join(f"- {b}" for b in ctx.position.blockers) if ctx.position.blockers else ""
    )
    return Stop(reason, question="pi.blocked", rule="blocked")


RULES: tuple[tuple[str, Rule], ...] = (
    ("escalating-task → pause-for-escalation", escalating_task),
    ("rewrite-docs (override gate)", rewrite_docs),
    ("stored retry → execute-task (commit repair)", commit_repair),
    ("summarizing → complete-slice", summarizing),
    ("run-uat (post-completion)", run_uat),
    ("reassess-roadmap (post-completion)", reassess_roadmap),
    ("needs-discussion → discuss-milestone", needs_discussion),
    ("deep: pre-planning (no workflow prefs) → workflow-preferences", deep_workflow_preferences),
    ("deep: pre-planning (no PROJECT) → discuss-project", deep_project),
    ("deep: pre-planning (no REQUIREMENTS) → discuss-requirements", deep_requirements),
    ("deep: pre-planning (research approved, files missing) → research-project", deep_research),
    ("pre-planning (no context) → discuss-milestone", pre_planning_discuss),
    ("pre-planning (no research) → research-milestone", pre_planning_research),
    ("pre-planning (has research) → plan-milestone", pre_planning_plan),
    ("planning (require_slice_discussion) → pause for discussion", require_slice_discussion),
    ("planning (multiple slices need research) → parallel-research-slices", parallel_research),
    ("planning (no research) → research-slice", research_slice),
    ("refining → refine-slice", refining),
    ("planning → plan-slice", planning),
    ("stored retry → plan-slice / refine-slice", stored_planning_retry),
    ("evaluating-gates → gate-evaluate", evaluating_gates),
    ("replanning-slice → replan-slice", replanning_slice),
    ("executing → replan-task recovery", replan_task),
    ("executing → remediation-task (linked Remediation Task)", remediation_task),
    ("executing → reactive-execute (parallel dispatch)", reactive_execute),
    ("executing → execute-task (render missing plan projection)", projection_heal),
    ("executing → execute-task", executing),
    ("validating-milestone → validate-milestone", validating),
    ("completing-milestone → complete-milestone", completing),
    ("complete → stop", complete),
    ("blocked → stop", blocked),
)
"""Upstream's rule order (``auto-dispatch.ts:594-1582``); the last rule is the port's stop for a blocked position."""


async def dispatch(ctx: DispatchContext, *, rules: Sequence[tuple[str, Rule]] = RULES) -> Decision:
    """The first rule that matches; a position no rule matches stops the loop."""
    for name, rule in rules:
        decision = await rule(ctx)
        if decision is None:
            continue
        if isinstance(decision, Dispatch) and not decision.unit.rule:
            decision = Dispatch(decision.unit.model_copy(update={"rule": name}), decision.ops)
        return decision
    return Stop(
        f"No dispatch rule matched phase {ctx.position.phase}: {ctx.position.next_action}", rule="none"
    )


__all__ = [
    "MAX_REWRITE_ATTEMPTS",
    "MAX_UAT_ATTEMPTS",
    "RULES",
    "Decision",
    "Dispatch",
    "DispatchContext",
    "Heal",
    "Skip",
    "Stop",
    "acceptable_uat",
    "closeout_preflight",
    "closeout_proof",
    "dispatch",
    "uat_mode",
]
