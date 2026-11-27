"""The auto loop of the gsd-pi edition (``build_auto_graph``).

``init → derive → dispatch ⇒ {unit: unit_<type> → post_unit → commit_unit → derive, heal: heal →
dispatch, skip: derive, stop: ask → derive | END, complete: END}``

* ``init`` applies the input: rows of an existing project, captures and overrides a caller adds,
  and, when the project has no milestone yet, the entry discussion (``discuss-headless`` from a
  specification, or the interactive ``discuss``), wrapped in the workflow-protocol excerpt as
  upstream's guided dispatch wraps it.
* ``derive`` computes the position from the rows (:func:`~gsd_langgraph.pi.derive.derive_position`),
  routes pending captures to ``triage-captures``, writes ``STATE.md``, and bounds the loop by
  ``limits.flow_iterations`` (upstream's liveness cap of 500).
* ``dispatch`` runs the rule table (:mod:`gsd_langgraph.pi.dispatch`).
* each ``unit_<type>`` node is the unit's compiled graph (:func:`~gsd_langgraph.pi.units.build_unit_graph`),
  mounted as a subgraph, so a question asked inside a unit resumes there.
* ``post_unit`` ports ``auto-post-unit.ts``: artifact verification (pending gates of owner units
  included) with re-dispatch at most 3 times; pre-execution checks after planning with at most 2
  retries through the stored-retry rule; after a task, the verification gate and the
  post-execution checks with ``verification_max_retries`` (default 2) retries; overrides resolved
  after ``rewrite-docs``; a same-unit repeat stop; the phase anchor of a verified research or planning
  unit (``unit-phase.ts:1003-1019``).  A blocking gate at ``unit:execute-task:post`` or
  ``unit:validate-milestone:post`` whose data holds ``retry`` enters upstream's repair routes in place of a pause:
  a failed verification of the task with the gate's message as its failure context, or a validation
  lowered to ``needs-remediation`` with the message in its remediation plan.
* ``commit_unit`` ports ``autoCommitUnit`` (``auto-post-unit.ts:1300``): after a unit that changed
  files outside ``.gsd/`` (every unit type but the lifecycle-only ones), the changes are committed
  through :meth:`GitWorkspace.commit`, with the message ``buildTaskCommitMessage`` builds from the task
  summary for ``execute-task`` and ``chore: auto-commit after <unit>`` for the others.  A commit a
  hook refuses re-dispatches the task with the hook's output as its failure context, at most
  ``MAX_GIT_COMMIT_REMEDIATION_RETRIES`` (2) times, then pauses with upstream's message; a refused
  commit of another unit is reported on the stream and the loop goes on, as upstream's soft failure
  does.  A caller that commits itself registers a ``Step(replaces="pi_commit")`` (at
  ``unit:<type>:post``, for example), and the step is skipped.
* ``ask`` turns upstream's pauses (an escalation, a required slice discussion, a blocked state, a
  unit that failed its retries) into one interrupt each, which a policy may answer.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Mapping
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command

from gsd_langgraph.context import GSDContext
from gsd_langgraph.core.nodes import replaceable
from gsd_langgraph.core.state import AnsweredQuestion
from gsd_langgraph.interaction import Option, Question, ask
from gsd_langgraph.pi import paths
from gsd_langgraph.pi.checks import (
    DEFAULT_VERIFICATION_RETRIES,
    MAX_ARTIFACT_RETRIES,
    MAX_PRE_EXECUTION_RETRIES,
    format_failure_context,
    post_execution_checks,
    post_execution_failure_summary,
    pre_execution_checks,
    pre_execution_retry_context,
    verification_gate,
    verify_unit_artifacts,
)
from gsd_langgraph.pi.derive import derive_position, validation_verdict
from gsd_langgraph.pi.dispatch import Dispatch, DispatchContext, Heal, Skip, Stop, dispatch
from gsd_langgraph.pi.gates import close_validation_gates
from gsd_langgraph.pi.literals import lit
from gsd_langgraph.pi.prompts import ANCHOR_PHASES, anchor_row
from gsd_langgraph.pi.render import render_plan_projection, render_state, write_projection
from gsd_langgraph.pi.state import (
    AutoInput,
    AutoOutput,
    Override,
    PiRows,
    PiState,
    Position,
    RowOp,
    UnitRequest,
    add,
    apply_ops,
    patch,
    put,
    set_meta,
)
from gsd_langgraph.pi.tools import new_capture
from gsd_langgraph.pi.units import UNIT_TYPES, build_unit_graph
from gsd_langgraph.prompts.registry import PromptRegistry

REPEAT_LIMIT = 6
"""The same unit id dispatched this many times in a row stops the loop (same-input repeat detection)."""


def _node(unit_type: str) -> str:
    return f"unit_{unit_type.replace('-', '_')}"


def _next_milestone_id(rows: PiRows) -> str:
    numbers = [
        int(m[1:])
        for m in [*rows.milestones, *(rows.meta.get("reserved_milestones") or [])]
        if m[1:].isdigit()
    ]
    return f"M{(max(numbers) if numbers else 0) + 1:03d}"


async def init(state: PiState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """Apply the input and choose between the entry discussion and the loop."""
    rows: PiRows = state.get("rows") or PiRows()
    ops: list[RowOp] = []
    raw: Mapping[str, Any] = state  # type: ignore[assignment]
    for i, text in enumerate(raw.get("captures") or []):
        cap = new_capture(text, len(rows.captures) + i)
        if cap.id not in rows.captures:
            ops.append(put("captures", cap.id, cap))
    for i, text in enumerate(raw.get("overrides") or []):
        oid = f"OVR-{len(rows.overrides) + i + 1:03d}"
        ops.append(put("overrides", oid, Override(id=oid, content=text)))
    rows = apply_ops(rows, ops)
    consumed = {"new_milestone": False, "validate_milestone": None, "spec": ""}
    if raw.get("new_milestone"):
        spec = state.get("spec") or ""
        if not spec:
            raise ValueError("new_milestone needs the specification of the new milestone in spec")
        ops.append(set_meta("reserved_milestones", None))
        mid = _next_milestone_id(apply_ops(rows, [set_meta("reserved_milestones", None)]))
        unit = UnitRequest(
            unit_type="discuss-headless",
            unit_id=mid,
            milestone=mid,
            params={"spec": spec},
            rule="new-milestone",
        )
        return Command(
            goto=_node(unit.unit_type),
            update={"rows": ops, "unit": unit, "iteration": 0, "last_units": [unit.unit_id], **consumed},
        )
    target = raw.get("validate_milestone")
    if target is not None:
        return _direct_validation(rows, ops, str(target), consumed)
    if not rows.milestones:
        config = await runtime.context.gsd_pi_config()
        spec = state.get("spec") or ""
        mid = _next_milestone_id(rows)
        if spec or config.headless:
            if not spec:
                return Command(
                    goto=END,
                    update={
                        "rows": ops,
                        "stopped_reason": "No milestones found. Run /gsd to create one.",
                        **consumed,
                    },
                )
            unit = UnitRequest(
                unit_type="discuss-headless", unit_id=mid, milestone=mid, params={"spec": spec}, rule="entry"
            )
        else:
            unit = UnitRequest(
                unit_type="discuss",
                unit_id=mid,
                milestone=mid,
                params={"vision": state.get("vision") or ""},
                rule="entry",
            )
        return Command(
            goto=_node(unit.unit_type),
            update={"rows": ops, "unit": unit, "iteration": 0, "last_units": [unit.unit_id], **consumed},
        )
    return Command(goto="derive", update={"rows": ops, "iteration": 0, "last_units": [], **consumed})


def _direct_validation(
    rows: PiRows, ops: list[RowOp], target: str, consumed: Mapping[str, Any]
) -> Command[Any]:
    """``/gsd validate-milestone`` (``auto-direct-dispatch.ts:229``): validate-milestone now, whatever the phase.

    The recorded validation stays, so the unit's prompt inlines it as the previous validation, as
    upstream's re-validation does; the stored retry and its budget are released, as a fresh claim
    of the unit starts with a full retry count.
    """
    mid = target or derive_position(rows).milestone
    if not mid:
        return Command(
            goto=END,
            update={"rows": ops, "stopped_reason": "Cannot dispatch: no active milestone.", **consumed},
        )
    if mid not in rows.milestones:
        raise ValueError(f"validate_milestone names an unknown milestone: {mid}")
    budget = f"verification_retries:{mid}"
    ops = [
        *ops,
        set_meta(stored_unit_retry_key("validate-milestone", mid), None),
        *([add(budget, -rows.counters[budget])] if rows.counters.get(budget) else []),
    ]
    unit = UnitRequest(unit_type="validate-milestone", unit_id=mid, milestone=mid, rule="validate-milestone")
    return Command(
        goto=_node(unit.unit_type),
        update={
            "rows": ops,
            "unit": unit,
            "iteration": 0,
            "last_units": [mid],
            "unit_outcome": {},
            **consumed,
        },
    )


async def derive(state: PiState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """Derive the position; bound the loop; send pending captures to triage."""
    ctx = runtime.context
    rows: PiRows = state.get("rows") or PiRows()
    config = await ctx.gsd_pi_config()
    position = derive_position(rows, config)
    iteration = int(state.get("iteration") or 0) + 1
    with contextlib.suppress(OSError):
        await ctx.workspace.write_text(paths.root_file("STATE"), render_state(rows, position, ctx.prompts))
    if iteration > ctx.limits.flow_iterations:
        return Command(
            goto=END,
            update={
                "position": position,
                "phase": position.phase,
                "iteration": iteration,
                "stopped_reason": f"Auto-mode stopped: iteration bound {ctx.limits.flow_iterations} reached.",
            },
        )
    if any(c.status == "pending" for c in rows.captures.values()) and not rows.meta.get("triage-in-progress"):
        unit = UnitRequest(
            unit_type="triage-captures",
            unit_id="CAPTURES",
            milestone=position.milestone,
            slice=position.slice,
            rule="captures",
        )
        return Command(
            goto=_node("triage-captures"), update={"position": position, "iteration": iteration, "unit": unit}
        )
    return Command(
        goto="dispatch", update={"position": position, "phase": position.phase, "iteration": iteration}
    )


async def dispatch_node(state: PiState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """Run the rule table on the derived position."""
    ctx = runtime.context
    rows: PiRows = state.get("rows") or PiRows()
    position: Position = state.get("position") or derive_position(rows)
    decision = await dispatch(DispatchContext(position, rows, await ctx.gsd_pi_config(), ctx.workspace))
    if isinstance(decision, Dispatch):
        unit = decision.unit
        last = [*(state.get("last_units") or []), unit.unit_id][-REPEAT_LIMIT:]
        if len(last) == REPEAT_LIMIT and len(set(last)) == 1:
            return _stop(
                f"Auto-mode stopped: unit {unit.unit_type} {unit.unit_id} was dispatched {REPEAT_LIMIT} times in a row.",
                "pi.blocked",
                position,
            )
        return Command(
            goto=_node(unit.unit_type),
            update={"unit": unit, "rows": list(decision.ops), "last_units": last, "unit_outcome": {}},
        )
    if isinstance(decision, Heal):
        return Command(goto="heal", update={"unit_outcome": {"heal": [decision.milestone, decision.slice]}})
    if isinstance(decision, Skip):
        return Command(goto="derive", update={"rows": list(decision.ops)})
    assert isinstance(decision, Stop)
    if decision.final:
        return Command(goto=END, update={"stopped_reason": decision.reason})
    return _stop(decision.reason, decision.question or "pi.blocked", position, decision.data)


def _stop(
    reason: str, question: str, position: Position | None, data: Mapping[str, Any] | None = None
) -> Command[Any]:
    return Command(
        goto="ask",
        update={
            "unit_outcome": {"stop": {"reason": reason, "question": question, "data": dict(data or {})}},
            "position": position,
        },
    )


async def heal(state: PiState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """The projection heal: re-render the slice PLAN from the rows, then match again (``auto-dispatch.ts:1443``)."""
    mid, sid = (state.get("unit_outcome") or {}).get("heal", [None, None])
    await render_plan_projection(runtime.context.workspace, state["rows"], mid, sid, runtime.context.prompts)
    return Command(goto="dispatch")


async def post_unit(state: PiState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """``auto-post-unit.ts``: artifact verification, checks after planning and execution, bookkeeping."""
    ctx = runtime.context
    unit: UnitRequest = state["unit"]
    rows: PiRows = state.get("rows") or PiRows()
    outcome: Mapping[str, Any] = state.get("unit_outcome") or {}
    config = await ctx.gsd_pi_config()
    ws = ctx.workspace
    ops: list[RowOp] = []
    mid, sid, tid = unit.milestone or "", unit.slice or "", unit.task or ""
    gate_failure = caller_verdict(unit, outcome)
    if outcome.get("blocked") and gate_failure is None:
        info = outcome["blocked"]
        return _stop(
            f"Unit {unit.unit_type} {unit.unit_id} was blocked by a hook: {info.get('message', info)}",
            "pi.blocked",
            state.get("position"),
        )
    if outcome.get("stopped"):
        return _stop(str(outcome.get("text") or "unit stopped"), "pi.blocked", state.get("position"))
    if outcome.get("status") == "stopped":
        return _stop(
            str(outcome.get("stop_reason") or "conversation stopped"), "pi.blocked", state.get("position")
        )
    zero_tool = _zero_tool_guard(runtime, unit, rows, outcome, state.get("position"))
    if zero_tool is not None:
        return zero_tool
    if unit.unit_type == "rewrite-docs":
        ops += [patch("overrides", o.id, resolved=True) for o in rows.overrides.values() if not o.resolved]
    if unit.unit_type == "research-project":
        files = (outcome.get("params") or {}).get("files") or {}
        unit = unit.model_copy(
            update={"params": {**unit.params, "files": {k.upper(): v for k, v in files.items()}}}
        )
    missing = verify_unit_artifacts(unit, rows)
    if (
        missing
        and unit.unit_type == "validate-milestone"
        and _reassessment_invalidated_validation(rows, mid, outcome)
    ):
        missing = []
    retry_key = f"artifact_retries:{unit.unit_id}"
    if missing and unit.unit_type != "research-project":
        attempts = rows.counters.get(retry_key, 0) + 1
        if attempts > MAX_ARTIFACT_RETRIES:
            return _stop(
                f"Unit {unit.unit_type} {unit.unit_id} did not produce {', '.join(missing)} after {MAX_ARTIFACT_RETRIES} "
                "re-dispatches. Auto-mode paused.",
                "pi.blocked",
                state.get("position"),
            )
        return Command(
            goto=_node(unit.unit_type), update={"rows": [*ops, add(retry_key)], "unit_outcome": {}}
        )
    if rows.counters.get(retry_key):
        ops.append(add(retry_key, -rows.counters[retry_key]))
    zero_key = f"zero_tool_retries:{unit.unit_id}"
    if rows.counters.get(zero_key):
        ops.append(add(zero_key, -rows.counters[zero_key]))
    if unit.unit_type == "validate-milestone" and mid:
        lowered = lowered_validation(ctx.prompts, rows, mid, gate_failure)
        if lowered:
            ops += lowered
            await write_projection(ws, rows, apply_ops(rows, ops), prompts=ctx.prompts)
        validated = _validate_milestone_post_check(
            runtime, unit, apply_ops(rows, lowered), outcome, ops, state.get("position")
        )
        if validated is not None:
            return validated
    if unit.unit_type in ("plan-slice", "refine-slice") and sid:
        report = await pre_execution_checks(rows, mid, sid, ws)
        key = f"pre_exec_retries:{mid}/{sid}"
        if not report.passed:
            attempts = rows.counters.get(key, 0) + 1
            if attempts > MAX_PRE_EXECUTION_RETRIES:
                return _stop(
                    f"Pre-execution checks refused the plan of {mid}/{sid} after {MAX_PRE_EXECUTION_RETRIES} "
                    f"retries:\n{report.render()}",
                    "pi.blocked",
                    state.get("position"),
                )
            ops += [
                add(key),
                set_meta(f"retry/plan/{mid}/{sid}", unit.unit_type),
                set_meta(
                    f"retry/plan-findings/{mid}/{sid}",
                    {
                        "failureContext": pre_execution_retry_context(
                            ctx.prompts, unit.unit_type, unit.unit_id, report
                        ),
                        "attempt": attempts,
                    },
                ),
            ]
        else:
            ops += [
                set_meta(f"retry/plan/{mid}/{sid}", None),
                set_meta(f"retry/plan-findings/{mid}/{sid}", None),
            ]
    if unit.unit_type == "execute-task" and tid:
        task = rows.tasks.get(f"{mid}/{sid}/{tid}")
        if task is not None and task.done and task.blocker_discovered:
            ops += [
                set_meta(f"retry/execute-task/{mid}/{sid}", None),
                set_meta(f"retry/verification/{mid}/{sid}/{tid}", None),
            ]
        if task is not None and task.done and not task.blocker_discovered:
            outcomes = await verification_gate(
                rows, mid, sid, tid, ws, config, timeout=ctx.limits.command_timeout
            )
            post = await post_execution_checks(rows, mid, sid, tid, ws)
            failed = [o for o in outcomes if o.failed]
            if failed or not post.passed or gate_failure is not None:
                key = f"verification_retries:{mid}/{sid}/{tid}"
                attempts = rows.counters.get(key, 0) + 1
                limit = verification_limit(config)
                context = (
                    post_execution_failure_summary(ctx.prompts, post)
                    or gate_failure
                    or format_failure_context(ctx.prompts, failed)
                )
                if config.verification_auto_fix is not False and attempts <= limit:
                    ops += [
                        add(key),
                        patch(
                            "tasks", f"{mid}/{sid}/{tid}", status="pending", summary=None, full_summary_md=""
                        ),
                        set_meta(f"retry/execute-task/{mid}/{sid}", tid),
                        set_meta(
                            f"retry/verification/{mid}/{sid}/{tid}",
                            {"failureContext": context, "attempt": attempts},
                        ),
                    ]
                    after = apply_ops(rows, ops)
                    await write_projection(ws, rows, after, prompts=ctx.prompts)
                    return Command(goto="derive", update={"rows": ops})
                return _stop(
                    f"Verification failed for {mid}/{sid}/{tid} after {limit} retries.\n{context}",
                    "pi.blocked",
                    state.get("position"),
                )
            ops += [
                set_meta(f"retry/execute-task/{mid}/{sid}", None),
                set_meta(f"retry/verification/{mid}/{sid}/{tid}", None),
            ]
    if unit.unit_type == "triage-captures":
        ops.append(set_meta("triage-in-progress", None))
        stop = apply_ops(rows, ops).meta.get("stop_requested")
        if stop:
            return Command(
                goto=END,
                update={
                    "rows": [*ops, set_meta("stop_requested", None)],
                    "stopped_reason": f"Stopped by a capture: {stop}",
                },
            )
    if unit.unit_type in ANCHOR_PHASES and mid:
        ops.append(set_meta(f"anchor/{mid}/{unit.unit_type}", anchor_row(ctx.prompts, unit)))
    if ops:
        await write_projection(ws, rows, apply_ops(rows, ops), prompts=ctx.prompts)
    return Command(goto="commit_unit", update={"rows": ops})


# auto-post-unit.ts:849 and :180
CALLER_RETRY_UNITS = frozenset({"execute-task", "validate-milestone"})
"""The units whose ``unit:<type>:post`` gate may block with ``{"retry": True}`` to enter upstream's repair route."""


def caller_verdict(unit: UnitRequest, outcome: Mapping[str, Any]) -> str | None:
    """The message of a blocking gate at ``unit:<type>:post`` that asked for upstream's retry, else ``None``."""
    info = outcome.get("blocked")
    if not isinstance(info, Mapping) or unit.unit_type not in CALLER_RETRY_UNITS:
        return None
    if info.get("point") != f"unit:{unit.unit_type}:post" or not (info.get("data") or {}).get("retry"):
        return None
    return str(info.get("message") or "")


def verification_limit(config: Any) -> int:
    """``verification_max_retries`` (``auto-verification.ts:849``), upstream's default when unset."""
    return int(
        config.verification_max_retries
        if config.verification_max_retries is not None
        else DEFAULT_VERIFICATION_RETRIES
    )


def lowered_validation(prompts: Any, rows: PiRows, mid: str, finding: str | None) -> list[RowOp]:
    """A caller's blocking verdict on a recorded milestone validation: ``needs-remediation`` with the finding.

    The finding joins the validation's ``remediationPlan``, the section ``renderValidationMarkdown``
    renders for a ``needs-remediation`` verdict and the re-validation reads as the previous
    validation; the MV gates are closed again with the lowered verdict.  A validation the unit
    already sent to remediation (cleared by ``gsd_reassess_roadmap``) is left to that route.
    """
    milestone = rows.milestones.get(mid)
    if finding is None or milestone is None or not milestone.validation:
        return []
    validation = dict(milestone.validation)
    plan = str(validation.get("remediationPlan") or "").strip()
    findings = [part for part in (plan, finding.strip()) if part]
    validation["verdict"] = "needs-remediation"
    validation["remediationPlan"] = "\n\n".join(findings)
    return [
        patch("milestones", mid, validation=validation),
        *close_validation_gates(prompts, mid, "", "needs-remediation"),
    ]


LIFECYCLE_ONLY_UNITS: frozenset[str] = frozenset(
    {
        "research-milestone",
        "discuss-milestone",
        "discuss-slice",
        "plan-milestone",
        "validate-milestone",
        "research-slice",
        "plan-slice",
        "refine-slice",
        "replan-slice",
        "complete-slice",
        "run-uat",
        "reassess-roadmap",
        "rewrite-docs",
    }
)
"""The units whose work the loop does not commit (``autoCommitUnit`` skips them)."""
MAX_GIT_COMMIT_REMEDIATION_RETRIES = 2


def _strip_id(title: str | None, ident: str) -> str | None:
    """``stripKnownIdPrefix`` (``auto-post-unit.ts:391``): ``T01: Title`` → ``Title``."""
    raw = (title or "").strip()
    if not raw:
        return None
    if raw.lower().startswith(f"{ident.lower()}:"):
        return raw[len(ident) + 1 :].strip() or None
    return raw


def task_commit_message(prompts: Any, rows: PiRows, mid: str, sid: str, tid: str) -> str | None:
    """``buildTaskCommitContextForUnit`` + ``buildTaskCommitMessage`` (``git-service.ts:181``) over the rows."""
    import re

    from gsd_langgraph.pi.prompts import parse_summary

    task = rows.tasks.get(f"{mid}/{sid}/{tid}")
    summary = parse_summary(task.full_summary_md) if task is not None and task.full_summary_md else None
    if summary is None and task is None:
        return None
    milestone = rows.milestones.get(mid)
    slice_row = rows.slices.get(f"{mid}/{sid}")
    title = (
        _strip_id(summary.title if summary else None, tid)
        or _strip_id(task.title if task else None, tid)
        or tid
    )
    one_liner = (summary.one_liner if summary else "") or ""
    key_files = [
        f
        for f in (summary.list("key_files") if summary else [])
        if f.strip()
        and "{{" not in f
        and not re.fullmatch(r"(?:\(none\)|none\.?|n/a)", f.strip(), re.IGNORECASE)
    ] or (list(task.files) if task is not None else [])
    description = re.sub(r"\s+", " ", re.sub(r"[\x00-\x1F\x7F]+", " ", one_liner or title)).strip()
    description = description or lit(prompts, "commit.default_description")
    kind = infer_commit_type(title, one_liner)
    prefix = f"{kind}: "
    limit = 72 - len(prefix.encode())
    if len(description.encode()) > limit:
        cut, size = "", 0
        for ch in description:
            n = len(ch.encode())
            if size + n > limit - 3:
                break
            cut, size = cut + ch, size + n
        description = cut.rstrip() + "..."
    body: list[str] = []
    if key_files:
        body.append("\n".join(lit(prompts, "commit.files_item", f) for f in key_files[:8]))

    def named(ident: str | None, name: str | None) -> str | None:
        ident, name = (ident or "").strip(), (name or "").strip()
        if not ident and not name:
            return None
        if not ident:
            return name
        if not name or name == ident:
            return ident
        return lit(prompts, "commit.named", ident, name)

    context = [
        lit(prompts, key, value)
        for key, value in (
            ("commit.milestone", named(mid, _strip_id(milestone.title if milestone else None, mid))),
            ("commit.slice", named(sid, _strip_id(slice_row.title if slice_row else None, sid))),
            ("commit.task", named(tid, title)),
        )
        if value
    ]
    if context:
        body.append(lit(prompts, "commit.context", "\n".join(context)))
    body.append(lit(prompts, "commit.task_trailer", f"{sid}/{tid}"))
    return f"{prefix}{description}\n\n" + "\n\n".join(body)


# git-service.ts:837-844 COMMIT_TYPE_RULES (inferCommitType, :1661): the first rule with a matching keyword wins.
_COMMIT_TYPE_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("fix", "fixed", "fixes", "bug", "patch", "hotfix", "repair", "correct"), "fix"),
    (("refactor", "restructure", "reorganize"), "refactor"),
    (("doc", "docs", "documentation", "readme", "changelog"), "docs"),
    (("test", "tests", "testing", "spec", "coverage"), "test"),
    (("perf", "performance", "optimize", "speed", "cache"), "perf"),
    (
        (
            "chore",
            "cleanup",
            "clean up",
            "dependencies",
            "deps",
            "bump",
            "config",
            "ci",
            "archive",
            "remove",
            "delete",
        ),
        "chore",
    ),
)


def infer_commit_type(title: str, one_liner: str = "") -> str:
    """``inferCommitType``: a conventional-commit type from the task's title and one-liner (``feat`` by default)."""
    import re

    lower = f"{title} {one_liner}".lower()
    for keywords, kind in _COMMIT_TYPE_RULES:
        for keyword in keywords:
            if (" " in keyword and keyword in lower) or re.search(rf"\b{re.escape(keyword)}\b", lower):
                return kind
    return "feat"


def unit_commit_message(rows: PiRows, unit: UnitRequest, prompts: PromptRegistry | None = None) -> str:
    """The message the loop commits a unit's work with (``autoCommitUnit``).

    ``buildTaskCommitMessage`` over the task's summary for ``execute-task``, else
    ``chore: auto-commit after <unit-type>``.
    """
    registry = prompts or PromptRegistry.default()
    mid, sid, tid = unit.milestone or "", unit.slice or "", unit.task or ""
    message = None
    if unit.unit_type == "execute-task" and tid:
        message = task_commit_message(registry, rows, mid, sid, tid)
    return message or lit(registry, "commit.unit", unit.unit_type, unit.unit_id)


async def commit_unit_work(
    unit: UnitRequest, rows: PiRows, workspace: Any, prompts: PromptRegistry | None = None
) -> str | None:
    """Commit a unit's work as the loop's commit step does, and return the commit id.

    The changes outside ``.gsd/`` are committed through :meth:`GitWorkspace.commit` with
    :func:`unit_commit_message`.  ``None`` when the unit is one the loop never commits
    (:data:`LIFECYCLE_ONLY_UNITS`), the workspace has no git, or nothing changed.  A commit that a
    hook refuses raises :class:`~gsd_langgraph.workspace.protocol.WorkspaceError`.  Work committed
    here leaves nothing for the loop's own commit after the unit.
    """
    from gsd_langgraph.workspace.protocol import GitWorkspace

    if unit.unit_type in LIFECYCLE_ONLY_UNITS or not isinstance(workspace, GitWorkspace):
        return None
    changed = await _changed_paths(workspace)
    if not changed:
        return None
    return await workspace.commit(unit_commit_message(rows, unit, prompts), changed)


async def _changed_paths(ws: Any) -> list[str]:
    """Paths with changes outside ``.gsd/`` (upstream stages none of the planning projection)."""
    result = await ws.run("git status --porcelain --untracked-files=all")
    if result.exit_code != 0:
        return []
    out = []
    for line in result.stdout.splitlines():
        path = line[3:].strip()
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        path = path.strip('"')
        if path and not path.startswith(f"{paths.GSD}/") and path != paths.GSD:
            out.append(path)
    return out


def _incomplete_slices(rows: PiRows, mid: str) -> int:
    """``countIncompleteSlices`` (``auto-verification.ts:697``): no slice rows count as one, so nothing pauses."""
    slices = rows.milestone_slices(mid)
    return len([s for s in slices if not s.done]) if slices else 1


def _reassessment_invalidated_validation(rows: PiRows, mid: str, outcome: Mapping[str, Any]) -> bool:
    """The unit reassessed the roadmap and left open slices: validation no longer applies (``auto-post-unit.ts:2203``)."""
    return bool(outcome.get("roadmap_assessed")) and _incomplete_slices(rows, mid) > 0


def stored_unit_retry_key(unit_type: str, unit_id: str) -> str:
    """The meta key of a unit's stored retry (upstream keeps it on the unit's dispatch row)."""
    return f"retry/unit/{unit_type}/{unit_id}"


def _validate_milestone_post_check(
    runtime: Runtime[GSDContext],
    unit: UnitRequest,
    rows: PiRows,
    outcome: Mapping[str, Any],
    ops: list[RowOp],
    position: Any,
) -> Command[Any] | None:
    """``runValidateMilestonePostCheck`` (``auto-verification.ts:515``), with ``applyVerificationRetryPolicy``.

    ``None`` continues the post-unit step; a retry stores the failure context and its attempt for the
    unit's next dispatch and goes back to ``derive``; a pause stops the loop.
    """
    from gsd_langgraph.core.nodes import emit

    prompts = runtime.context.prompts
    mid = unit.milestone or ""
    budget = f"verification_retries:{unit.unit_id}"
    retry_key = stored_unit_retry_key(unit.unit_type, unit.unit_id)
    used = rows.counters.get(budget, 0)

    def clear() -> list[RowOp]:
        return [*([add(budget, -used)] if used else []), set_meta(retry_key, None)]

    def retry(message: str) -> Command[Any]:
        previous = rows.meta.get(retry_key)
        if (
            isinstance(previous, Mapping)
            and str(previous.get("failureContext", "")).strip() == message.strip()
        ):
            reason = lit(prompts, "retry.duplicate", unit.unit_type, unit.unit_id)
            stop = _stop(reason, "pi.blocked", position)
            return Command(
                goto=stop.goto, update={**dict(stop.update or {}), "rows": [*ops, set_meta(retry_key, None)]}
            )
        retry_ops = [add(budget), set_meta(retry_key, {"failureContext": message, "attempt": used + 1})]
        return Command(goto="derive", update={"rows": [*ops, *retry_ops]})

    m = rows.milestones.get(mid)
    verdict = validation_verdict(m) if m is not None else None
    if verdict is None:
        if _reassessment_invalidated_validation(rows, mid, outcome):
            ops.extend(clear())
            return None
        return retry(lit(prompts, "validation.must_validate"))
    if verdict == "needs-attention":
        if used < 1:
            return retry(lit(prompts, "validation.fresh_evidence", mid))
        emit(
            runtime, "validation_paused", stage="pi", message=lit(prompts, "validation.attention_notify", mid)
        )
        lines = [
            lit(prompts, "validation.attention_pausing", mid),
            lit(prompts, "validation.attention_review"),
            lit(prompts, "validation.attention_after"),
            lit(prompts, "validation.attention_override"),
            lit(prompts, "validation.attention_defer", mid),
            "",
        ]
        emit(runtime, "validation_paused", stage="pi", message="\n".join(lines))
        stop = _stop(lit(prompts, "validation.attention_pause", mid), "pi.blocked", position)
        return Command(goto=stop.goto, update={**dict(stop.update or {}), "rows": [*ops, *clear()]})
    if verdict != "needs-remediation":
        return None
    if _incomplete_slices(rows, mid) > 0:
        return None
    return retry(lit(prompts, "validation.needs_remediation", mid))


MAX_ZERO_TOOL_RETRIES = 1
"""``MAX_ZERO_TOOL_RETRIES`` (``auto/unit-phase.ts:168``): a unit that ends with no tool call is sent again once."""
ZERO_TOOL_PSEUDO_TOOL_CALL_RE = re.compile(
    r"<arg_key>[\s\S]*?</arg_key>\s*<arg_value>[\s\S]*?</arg_value>[\s\S]*?</tool_call>", re.IGNORECASE
)
ZERO_TOOL_PSEUDO_TOOL_CALL_SNIPPET_CHARS = 200


def _zero_tool_guard(
    runtime: Runtime[GSDContext],
    unit: UnitRequest,
    rows: PiRows,
    outcome: Mapping[str, Any],
    position: Any,
) -> Command[Any] | None:
    """The zero tool-call guard of ``runUnitPhase`` (``auto/unit-phase.ts:869-968``) for a unit that ran an agent.

    A pseudo tool call left in the last text stops the loop (provider serialization drift); otherwise the
    unit is sent again in a fresh context once, then the loop stops.
    """
    from gsd_langgraph.core.nodes import emit

    if outcome.get("tool_calls") != 0:
        return None
    prompts = runtime.context.prompts
    text = str(outcome.get("text") or "")
    if ZERO_TOOL_PSEUDO_TOOL_CALL_RE.search(text):
        compact = re.sub(r"\s+", " ", text.strip())
        snippet = (
            compact
            if len(compact) <= ZERO_TOOL_PSEUDO_TOOL_CALL_SNIPPET_CHARS
            else lit(prompts, "zero_tool.snippet", compact[: ZERO_TOOL_PSEUDO_TOOL_CALL_SNIPPET_CHARS - 3])
        )
        reason = lit(prompts, "zero_tool.serialization_drift", unit.unit_type, unit.unit_id, snippet)
        return _stop(reason, "pi.blocked", position)
    key = f"zero_tool_retries:{unit.unit_id}"
    attempt = rows.counters.get(key, 0) + 1
    if attempt > MAX_ZERO_TOOL_RETRIES:
        reason = lit(prompts, "zero_tool.exhausted", unit.unit_type, unit.unit_id, MAX_ZERO_TOOL_RETRIES)
        stop = _stop(reason, "pi.blocked", position)
        return Command(
            goto=stop.goto, update={**dict(stop.update or {}), "rows": [add(key, -rows.counters[key])]}
        )
    message = lit(prompts, "zero_tool.retry", unit.unit_type, unit.unit_id, attempt, MAX_ZERO_TOOL_RETRIES)
    emit(runtime, "zero_tool_retry", stage="pi", message=message, unit=unit.unit_id)
    return Command(goto=_node(unit.unit_type), update={"rows": [add(key)], "unit_outcome": {}})


async def commit_unit(state: PiState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """``autoCommitUnit`` with the bounded commit-hook remediation (module docstring)."""
    from gsd_langgraph.core.nodes import emit
    from gsd_langgraph.workspace.protocol import WorkspaceError

    ctx = runtime.context
    unit: UnitRequest = state["unit"]
    rows: PiRows = state.get("rows") or PiRows()
    ws = ctx.workspace
    key = f"git_commit_retries:{unit.unit_id}"
    try:
        sha = await commit_unit_work(unit, rows, ws, ctx.prompts)
    except WorkspaceError as error:
        detail = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
        emit(runtime, "commit_failed", stage="pi", message=detail, unit=unit.unit_id)
        refused = commit_refusal(ctx.prompts, rows, unit, error)
        if refused is None:
            return {}
        if "stop" in refused:
            return {"rows": refused["rows"], "unit_outcome": {"stop": refused["stop"]}}
        await write_projection(ws, rows, apply_ops(rows, refused["rows"]), prompts=ctx.prompts)
        return {"rows": refused["rows"]}
    if sha is None:
        return {}
    message = unit_commit_message(rows, unit, ctx.prompts)
    emit(runtime, "commit", stage="pi", message=message.split("\n", 1)[0], sha=sha, unit=unit.unit_id)
    return {"rows": [add(key, -rows.counters[key])] if rows.counters.get(key) else []}


def commit_refusal(prompts: Any, rows: PiRows, unit: UnitRequest, error: Exception) -> dict[str, Any] | None:
    """The bounded commit-hook remediation of a task whose commit a hook refused.

    ``None`` for a unit other than ``execute-task`` (upstream's soft failure); ``{"rows": ops}`` that
    send the task back with the hook's output as its failure context; ``{"rows": ops, "stop": ...}``
    once ``MAX_GIT_COMMIT_REMEDIATION_RETRIES`` are spent.
    """
    mid, sid, tid = unit.milestone or "", unit.slice or "", unit.task or ""
    if unit.unit_type != "execute-task" or not tid:
        return None
    key = f"git_commit_retries:{unit.unit_id}"
    attempts = rows.counters.get(key, 0) + 1
    if attempts > MAX_GIT_COMMIT_REMEDIATION_RETRIES:
        detail = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
        reason = lit(prompts, "commit.exhausted", "commit", MAX_GIT_COMMIT_REMEDIATION_RETRIES, detail)
        return {
            "rows": [add(key, -rows.counters.get(key, 0))],
            "stop": {"reason": reason, "question": "pi.blocked", "data": {}},
        }
    return {
        "rows": [
            add(key),
            patch("tasks", f"{mid}/{sid}/{tid}", status="pending", summary=None, full_summary_md=""),
            set_meta(f"retry/execute-task/{mid}/{sid}", tid),
            set_meta(
                f"retry/verification/{mid}/{sid}/{tid}",
                {
                    "failureContext": lit(prompts, "commit.remediation.1")
                    + lit(prompts, "commit.remediation.2")
                    + str(error),
                    "attempt": attempts,
                },
            ),
        ]
    }


def _after_commit(state: PiState) -> str:
    return "ask" if (state.get("unit_outcome") or {}).get("stop") else "derive"


def _escalation_question(rows: PiRows, position: Position | None, reason: str) -> tuple[Question, str | None]:
    task = None
    if position and position.milestone and position.slice:
        task = next(
            (
                t
                for t in rows.slice_tasks(position.milestone, position.slice)
                if t.escalation and not t.escalation.get("resolved")
            ),
            None,
        )
    if task is None or not task.escalation:
        return Question(id="pi.escalation", text=reason, stage="pi", source="auto-dispatch.ts:594"), None
    esc = task.escalation
    recommended = str(esc.get("recommendation", ""))
    options = tuple(
        Option(
            label=str(o.get("label", o.get("id", ""))),
            description=str(o.get("tradeoffs", "")),
            recommended=recommended in (o.get("id"), o.get("label")),
        )
        for o in esc.get("options", [])
    )
    question = Question(
        id="pi.escalation",
        text=str(esc.get("question", reason)),
        header="Escalation",
        options=options,
        stage="pi",
        source="auto-dispatch.ts:594",
        data={"task": task.id, "rationale": esc.get("recommendationRationale", "")},
    )
    return question, f"{task.milestone_id}/{task.slice_id}/{task.id}"


async def ask_node(state: PiState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """One interrupt for a pause of the loop; the answer resumes or stops it."""
    ctx = runtime.context
    rows: PiRows = state.get("rows") or PiRows()
    stop = (state.get("unit_outcome") or {}).get("stop") or {}
    reason = str(stop.get("reason", ""))
    qid = str(stop.get("question") or "pi.blocked")
    position = state.get("position")
    task_key = None
    if qid == "pi.escalation":
        question, task_key = _escalation_question(rows, position, reason)
    else:
        question = ctx.prompts.question(qid).to_question(
            {"reason": reason}, data=dict(stop.get("data") or {}), stage="pi"
        )
    answer = await ask(question, runtime, state)
    record = [AnsweredQuestion.of(question, answer)]
    value = answer.value
    if qid == "pi.escalation" and task_key:
        task = rows.tasks[task_key]
        esc = {**(task.escalation or {}), "resolved": True, "choice": value, "pending": False}
        return Command(
            goto="derive", update={"rows": [patch("tasks", task_key, escalation=esc)], "answers": record}
        )
    if qid == "pi.slice_discussion":
        if value == "Stop":
            return Command(goto=END, update={"answers": record, "stopped_reason": reason})
        sid = str((stop.get("data") or {}).get("slice") or (position.slice if position else ""))
        mid = position.milestone if position else None
        unit = UnitRequest(
            unit_type="discuss-slice",
            unit_id=f"{mid}/{sid}",
            milestone=mid,
            slice=sid,
            rule="slice-discussion",
        )
        return Command(
            goto=_node("discuss-slice"), update={"answers": record, "unit": unit, "unit_outcome": {}}
        )
    if value == "Retry":
        return Command(goto="derive", update={"answers": record})
    return Command(goto=END, update={"answers": record, "stopped_reason": reason})


def build_auto_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    name: str = "gsd_pi_auto",
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """The gsd-pi auto loop as a compiled graph (input :class:`AutoInput`, output :class:`AutoOutput`).

    Usable alone with a checkpointer (questions interrupt; resume with ``Command(resume=...)``) or
    mounted as a subgraph of a larger graph (``checkpointer=None`` inherits the parent's).  The
    package keeps no persistence of its own: ``checkpointer`` and ``store`` are the caller's.
    """
    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        PiState, context_schema=GSDContext, input_schema=AutoInput, output_schema=_AutoOut
    )
    unit_nodes = [_node(t) for t in UNIT_TYPES]
    builder.add_node("init", init, destinations=("derive", END, *unit_nodes))
    builder.add_node("derive", derive, destinations=("dispatch", END, _node("triage-captures")))
    builder.add_node("dispatch", dispatch_node, destinations=("heal", "derive", "ask", END, *unit_nodes))
    builder.add_node("heal", heal, destinations=("dispatch",))
    builder.add_node("post_unit", post_unit, destinations=("derive", "commit_unit", "ask", END, *unit_nodes))
    commit_node: Any = replaceable("pi_commit", commit_unit)
    builder.add_node("commit_unit", commit_node, retry_policy=None)
    builder.add_conditional_edges("commit_unit", _after_commit, ["derive", "ask"])
    builder.add_node("ask", ask_node, destinations=("derive", END, _node("discuss-slice")))
    for unit_type in UNIT_TYPES:
        builder.add_node(_node(unit_type), build_unit_graph(unit_type), retry_policy=None)
        builder.add_edge(_node(unit_type), "post_unit")
    builder.add_edge(START, "init")
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


class _AutoOut(AutoOutput, total=False):
    pass


__all__ = [
    "CALLER_RETRY_UNITS",
    "LIFECYCLE_ONLY_UNITS",
    "AutoInput",
    "AutoOutput",
    "build_auto_graph",
    "commit_unit_work",
    "unit_commit_message",
]
