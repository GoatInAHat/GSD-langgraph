"""The milestone lifecycle of the gsd-core edition: transition, audit, learnings, completion and cleanup.

Graphs 15 and 16 of the design (section 3.11), except new-milestone, which belongs to the project stage.

* :func:`build_transition_graph` (``transition.md``) marks a phase complete and moves on: it verifies that the
  phase is finished, asks the person to confirm (the ``gates.confirm_transition`` gate), completes the phase
  in ROADMAP.md, STATE.md and REQUIREMENTS.md through :mod:`gsd_langgraph.planning.phase`, lets the model evolve
  PROJECT.md and the accumulated context (a *session-model role* whose system prompt is the carried
  ``transition.md``), and runs the graduation scan (``graduation.md``, a role of its own that asks the person
  Promote / Defer / Dismiss for each cluster through the ``AskUserQuestion`` tool).
* :func:`build_audit_milestone_graph` (``audit-milestone.md``) aggregates the phase verifications, runs the
  ``gsd-integration-checker`` agent, and lets the model cross-reference the three sources of every requirement
  and write ``vX.Y-MILESTONE-AUDIT.md``.
* :func:`build_complete_milestone_graph` (``complete-milestone.md``) audits the open artifacts (asking
  Resolve / Acknowledge all / Cancel), checks readiness, extracts learnings, lets the model review PROJECT.md,
  archives through :func:`gsd_langgraph.planning.milestone.complete_milestone`, lets the model reorganise
  ROADMAP.md and write the retrospective, handles git branches, tags the release and, last, cleans up finished
  phase directories after the person approves the dry run.
* :func:`build_extract_learnings_graph` (``extract-learnings.md``) is the learnings step alone.

Hook points (``PortPoint``): ``transition:pre`` and ``transition:post``; ``milestone:audit:pre``;
``milestone:complete:pre`` and ``milestone:complete:post``.  A hook's contributions into the role
``orchestrator`` are appended to the system prompt of the session-model roles of the stage.

Extension points: ``overrides`` replaces a node by a compiled graph or an async callable (``integration`` of the
audit graph: the integration check, ``graduation`` and ``evolve`` of the transition graph, ``evolve``,
``learnings`` and ``reorganize`` of the completion graph); a ``Step(replaces=<node>)`` registered by a caller
does the same through the hook registry.
"""

from __future__ import annotations

import json
import operator
import re
import shlex
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypedDict, cast

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Send
from pydantic import BaseModel

from gsd_langgraph.agents import AgentLimitReached, AgentSpec
from gsd_langgraph.context import GSDContext
from gsd_langgraph.core.nodes import (
    add_code_node,
    add_hook_point,
    agent_node,
    ask_node,
    emit,
    lazy_graph,
    replaceable,
)
from gsd_langgraph.core.state import PhaseRef, StageState
from gsd_langgraph.hooks import BlockedInfo
from gsd_langgraph.interaction import Answer, Question
from gsd_langgraph.planning import PlanningTree, analyze_roadmap
from gsd_langgraph.planning.frontmatter import extract_frontmatter
from gsd_langgraph.planning.milestone import MilestoneError, MilestoneResult, complete_milestone
from gsd_langgraph.planning.milestone import milestone_phase_dirs as _planning_milestone_phase_dirs
from gsd_langgraph.planning.phase import PhaseCompleteRefused, complete_phase, find_phase
from gsd_langgraph.planning.phase_id import match_phase_dirs
from gsd_langgraph.planning.plans import scan_phase_plans
from gsd_langgraph.planning.roadmap import PHASE_HEADING_RE, list_milestone_headings
from gsd_langgraph.planning.summary import parse_summary
from gsd_langgraph.planning.verification import VerificationStatusError, read_verification_status
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.workspace.protocol import GitWorkspace, Workspace

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

ORCHESTRATOR = "orchestrator"
"""The role that the lifecycle stages declare; hook contributions into it reach the session-model roles."""

_WS = ("Read", "Write", "Edit", "Glob", "Grep", "Bash")
_ASKING = (*_WS, "AskUserQuestion")
_GLUE = "glue/lifecycle"
_Q = "core.lifecycle"

_EVOLVE_ROLE = "core/workflows/complete-milestone/steps/project-md-evolution-review"
_RELEASE_MAP_ROLE = "core/workflows/complete-milestone/steps/release-map"

Overrides = Mapping[str, Any]
"""``overrides``: node name -> a compiled graph or an async callable ``(state, runtime) -> update`` that replaces it."""


# -- shared helpers (also used by core.ship and core.quick) -------------------------------------------------------
def _tree(ctx: GSDContext) -> PlanningTree:
    return PlanningTree(ctx.workspace)


def glued_model(
    prompts: PromptRegistry, name: str, doc_key: str, outcomes: Sequence[str], *, body: bool = False
) -> type[BaseModel]:
    """A role's result model whose tool description is glue text (design 3.8, code ``G``).

    The model is the static class ``name`` of :mod:`gsd_langgraph.results` (the name of its result
    tool), with one ``outcome`` field and ``body`` (the markdown the role returns) when ``body`` is true;
    its texts are the ``glue/lifecycle`` entries ``doc_key``, ``outcome_description`` and
    ``body_description``, applied from the run's registry when the agent is built.  ``prompts`` is
    checked for the entries, so a registry that lacks one fails here and not inside a run.
    """
    from typing import get_args

    from gsd_langgraph.results import OUTCOME_MODELS, glue_texts

    model = OUTCOME_MODELS[name]
    declared = get_args(model.model_fields["outcome"].annotation)
    if not set(outcomes) <= set(declared) or ("body" in model.model_fields) != body:
        raise ValueError(f"result model {name} does not declare outcomes {tuple(outcomes)} (body={body})")
    glue_texts(model, prompts)
    return model


def render_inputs(prompts: PromptRegistry, blocks: Mapping[str, Any]) -> str:
    """Glue: the line that introduces the assembled inputs, then each labelled block (JSON values fenced)."""
    out = [prompts.data(_GLUE)["inputs_intro"]["text"], ""]
    for label, value in blocks.items():
        if isinstance(value, Mapping | list):
            out.append(f"{label}:\n```json\n{json.dumps(value, ensure_ascii=False, indent=2)}\n```")
        elif value is None or value == "":
            out.append(f"{label}: (empty)")
        else:
            out.append(f"{label}: {value}")
    return "\n".join(out) + "\n"


def question(
    ctx: GSDContext,
    qid: str,
    values: Mapping[str, object] | None = None,
    *,
    data: Mapping[str, Any] | None = None,
    phase: str | None = None,
    stage: str | None = None,
    options: Sequence[tuple[str, str]] | None = None,
) -> Question:
    """The carried question ``qid`` rendered for this run."""
    return ctx.prompts.question(qid).to_question(
        values or {}, data=data, phase=phase, stage=stage, options=options
    )


def _phase_text(state: Mapping[str, Any]) -> str:
    phase = state.get("phase")
    if isinstance(phase, PhaseRef):
        return phase.number
    if isinstance(phase, Mapping):
        return str(phase.get("number"))
    return str(phase)


async def _auto(ctx: GSDContext, state: Mapping[str, Any]) -> bool:
    """Auto mode: the state's ``mode`` is ``auto`` or the project's ``mode`` is ``yolo``."""
    if state.get("mode") == "auto":
        return True
    return str((await ctx.gsd_config()).mode) == "yolo"


def _auto_rule(rule_for: set[str]) -> Callable[[Question, Mapping[str, Any]], Answer | None]:
    """Upstream's ``<if mode="yolo">`` branches: in auto mode the listed questions take their recommended option."""

    def rule(q: Question, state: Mapping[str, Any]) -> Answer | None:
        if q.id in rule_for and state.get("auto") and q.recommended:
            return Answer(choice=q.recommended, by="rule")
        return None

    return rule


def _version_label(version: str) -> str:
    return version if version.startswith("v") else f"v{version}"


async def milestone_info(tree: PlanningTree, version: str | None = None) -> tuple[str | None, str | None]:
    """The version label and name of the milestone, from the argument, STATE.md or the open ROADMAP milestone."""
    name: str | None = None
    state = await tree.read_planning("STATE.md")
    fm = extract_frontmatter(state) if state else {}
    if version is None:
        raw = fm.get("milestone")
        version = str(raw) if raw else None
        name = str(fm["milestone_name"]) if fm.get("milestone_name") else None
    elif str(fm.get("milestone") or "") == version and fm.get("milestone_name"):
        name = str(fm["milestone_name"])
    roadmap = await tree.read_planning("ROADMAP.md") or ""
    headings = list_milestone_headings(roadmap)
    if version is None:
        open_ones = [h for h in headings if h["version"] and h["closed"] == "false"]
        if open_ones:
            version = open_ones[0]["version"]
    if version is None:
        return None, None
    version = _version_label(str(version))
    if name is None:
        for h in headings:
            if h["version"].lower() == version.lower():
                name = (
                    re.sub(r"^[^\w]*v\d+(?:\.\d+)*\s*[-:—]*\s*", "", h["heading"], flags=re.I).strip() or None
                )
                break
    return version, name or version


async def milestone_phase_dirs(tree: PlanningTree, version: str) -> list[str]:
    """The phase directories of the milestone's window of the ROADMAP (see ``planning.milestone``)."""
    return await _planning_milestone_phase_dirs(tree, version)


def _sanitize(value: object) -> str:
    """Upstream's ``sanitizeForDisplay()``: printable ASCII only, no table or path separators."""
    text = "".join(ch for ch in str(value) if 0x20 <= ord(ch) < 0x7F)
    return text.replace("|", "/").replace("\\", "/").strip()


async def run_command(ws: Workspace, command: str, *, timeout: float | None = None) -> tuple[int, str]:
    """Run ``command`` as the shell tools do: its ``gsd-tools`` calls in process, the rest in the workspace."""
    from gsd_langgraph.tools.shell import run_command as run_shell

    result = await run_shell(ws, command, timeout=timeout)
    return result.exit_code, (result.stdout + result.stderr).strip()


def quote_args(*args: str) -> str:
    return " ".join(shlex.quote(a) for a in args)


def add_any(builder: StateGraph[Any, Any, Any, Any], name: str, node: Any, **kwargs: Any) -> None:
    """``builder.add_node`` for nodes whose state type is a ``Mapping`` (the stubs infer ``Never`` for those)."""
    builder.add_node(name, cast(Any, node), **kwargs)


def _replace_node(overrides: Overrides, name: str, default: Callable[..., Any]) -> Any:
    """A node of the graph, or the caller's override of it (a compiled graph or an async callable)."""
    return overrides.get(name, default)


def _blocked(message: str, **data: Any) -> dict[str, Any]:
    return {"blocked": BlockedInfo(message=message, data=data)}


def _result_note(result: Any) -> str:
    return result.limit if isinstance(result, AgentLimitReached) else ""


# =============================================================================================================
# transition
# =============================================================================================================
class TransitionInput(TypedDict, total=False):
    """Input of :func:`build_transition_graph`."""

    phase: str | int | PhaseRef
    post_completion: bool
    """True when ``phase.complete`` already ran (upstream's post-completion delegation, #1526)."""
    mode: Literal["interactive", "auto"]


class TransitionOutput(TypedDict, total=False):
    """Output of :func:`build_transition_graph`."""

    status: Literal["transitioned", "continue", "review", "declined", "blocked"]
    completed_phase: str | None
    next_phase: str | None
    next_phase_name: str | None
    is_last_phase: bool
    next_step: Literal["discuss", "plan", "complete_milestone", "none"]
    """Route A (the next phase: ``plan`` when it has a CONTEXT.md, else ``discuss``) or route B (``complete_milestone``)."""
    blocked: BlockedInfo | None


class TransitionState(StageState, total=False):
    """State of :func:`build_transition_graph`."""

    post_completion: bool
    auto: bool
    facts: dict[str, Any]
    decision: str
    status: str
    completed_phase: str | None
    next_phase: str | None
    next_phase_name: str | None
    is_last_phase: bool
    next_step: str
    evolve_result: Any
    graduation_result: Any
    _confirm_gate: bool
    _text_mode: bool


async def _load_transition(state: TransitionState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    ctx = runtime.context
    tree = _tree(ctx)
    number = _phase_text(state)
    info = await find_phase(tree, number)
    if not info.found or info.directory is None:
        return {"status": "blocked", **_blocked(f"Phase {number} not found", phase=number)}
    scan = await scan_phase_plans(tree, info.directory)
    auto = await _auto(ctx, state)
    facts = {
        "phase_number": number,
        "phase_name": info.phase_name or "",
        "phase_dir": info.directory,
        "plans": list(scan.plan_files),
        "summaries": list(scan.summary_files),
        "incomplete_plans": list(info.incomplete_plans),
    }
    return {"facts": facts, "auto": auto}


async def verify_completion(state: TransitionState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step ``verify_completion``: the verification status through its one owner, then the plan summaries."""
    if state.get("post_completion"):
        return {}
    ctx = runtime.context
    tree = _tree(ctx)
    facts = state["facts"]
    try:
        read = await read_verification_status(tree, facts["phase_dir"], phase_number=facts["phase_number"])
    except VerificationStatusError as error:
        return {"status": "blocked", **_blocked(f"verification.status refused this phase's report: {error}")}
    if read.status != "passed":
        message = (
            f"Verification incomplete: {read.status}\n\nResolve before transition. Review: `/gsd:audit-uat`"
        )
        return {"status": "blocked", **_blocked(message, next_action=read.next_action, status=read.status)}
    return {}


async def _transition_question(
    state: Mapping[str, Any], runtime: Runtime[GSDContext]
) -> Question | list[Question]:
    ctx = runtime.context
    facts = state["facts"]
    values: dict[str, object] = {
        "phase": facts["phase_number"],
        "plan_count": len(facts["plans"]),
        "next_phase": "the next phase",
        "listing": "",
    }
    if facts["incomplete_plans"]:
        values["listing"] = "\n".join(
            f"- {p.replace('-PLAN.md', '')}-SUMMARY.md {'✗ Missing' if p in facts['incomplete_plans'] else '✓ Complete'}"
            for p in facts["plans"]
        )
        return question(
            ctx,
            f"{_Q}.transition.incomplete",
            values,
            phase=facts["phase_number"],
            stage="transition",
            data={"incomplete_plans": facts["incomplete_plans"]},
        )
    if state.get("auto") or not state.get("_confirm_gate", True):
        return []
    phases = [p.number for p in (await analyze_roadmap(_tree(ctx))).phases]
    if facts["phase_number"] in phases and phases.index(facts["phase_number"]) + 1 < len(phases):
        values["next_phase"] = f"Phase {phases[phases.index(facts['phase_number']) + 1]}"
    return question(ctx, f"{_Q}.transition.confirm", values, phase=facts["phase_number"], stage="transition")


async def _confirm_gate(state: TransitionState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    config = await runtime.context.gsd_config()
    return {"_confirm_gate": bool(config.gates.confirm_transition)}


def _after_confirm(state: Mapping[str, Any], qs: list[Question], answers: list[Answer]) -> dict[str, Any]:
    if not qs:
        return {"decision": "proceed"}
    q, a = qs[0], answers[0]
    if q.id.endswith("incomplete"):
        labels = [o.label for o in q.options]
        for label, decision in zip(labels, ("continue", "force", "review"), strict=False):
            if a.chose(label):
                return {"decision": decision}
        return {"decision": "review"}
    return {"decision": "proceed" if a.chose(q.options[0].label) else "declined"}


async def cleanup_handoff(state: TransitionState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step ``cleanup_handoff``: stale ``.continue-here*.md`` handoffs of the completed phase are deleted."""
    ws = runtime.context.workspace
    removed = []
    for path in await ws.glob(f"{state['facts']['phase_dir']}/.continue-here*.md"):
        await ws.remove(path)
        removed.append(path)
    if removed:
        emit(runtime, "handoffs_removed", stage="transition", message=", ".join(removed))
    return {}


async def update_roadmap_and_state(state: TransitionState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step ``update_roadmap_and_state``: ``phase.complete``, or (post-completion mode) the position it left."""
    tree = _tree(runtime.context)
    facts = state["facts"]
    number = facts["phase_number"]
    if state.get("post_completion"):
        analysis = await analyze_roadmap(tree)
        nxt = next((p for p in analysis.phases if p.number == analysis.next_phase), None)
        return {
            "completed_phase": number,
            "next_phase": analysis.next_phase,
            "next_phase_name": nxt.name if nxt else None,
            "is_last_phase": analysis.next_phase is None,
        }
    try:
        result = await complete_phase(tree, number)
    except PhaseCompleteRefused as refused:
        return {
            "status": "blocked",
            **_blocked(str(refused), reason=refused.reason, next_command=refused.next_command),
        }
    return {
        "completed_phase": result.completed_phase,
        "next_phase": result.next_phase,
        "next_phase_name": result.next_phase_name,
        "is_last_phase": result.is_last_phase,
    }


def _transition_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    facts = state["facts"]
    return render_inputs(
        runtime.context.prompts,
        {
            "Completed phase": f"{facts['phase_number']} ({facts['phase_name']})",
            "Phase directory": facts["phase_dir"],
            "Next phase": f"{state.get('next_phase')} ({state.get('next_phase_name')})"
            if state.get("next_phase")
            else "none",
            "Is last phase": bool(state.get("is_last_phase")),
            "Mode": "yolo" if state.get("auto") else "interactive",
            "Today": datetime.now(UTC).date().isoformat(),
        },
    )


def _transition_spec(state: Mapping[str, Any], ctx: GSDContext) -> AgentSpec:
    result = glued_model(ctx.prompts, "TransitionDone", "result_transition", ("done",))
    return AgentSpec(
        role="core/workflows/transition", result=result, tools=_WS, into=ORCHESTRATOR, phase_type="completion"
    )


async def _graduation_enabled(state: TransitionState, runtime: Runtime[GSDContext]) -> bool:
    config = await runtime.context.gsd_config()
    if config.get("features.graduation", True) is False:
        return False
    threshold = int(config.get("features.graduation_threshold", 3) or 3)
    window = int(config.get("features.graduation_window", 5) or 5)
    files = await runtime.context.workspace.glob(".planning/phases/**/*-LEARNINGS.md")
    current = state["facts"]["phase_dir"]
    prior = [f for f in sorted(files) if not f.startswith(current + "/")][-window:]
    return len(prior) >= threshold


def _graduation_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    facts = state["facts"]
    nxt = state.get("next_phase")
    return render_inputs(
        runtime.context.prompts,
        {
            "Phase currently completing": f"{facts['phase_number']} ({facts['phase_name']})",
            "NEXT_PHASE_NUMBER": nxt or "none",
            "ISO_DATE": datetime.now(UTC).date().isoformat(),
            "TEXT_MODE": bool(state.get("_text_mode")),
        },
    )


def _graduation_spec(state: Mapping[str, Any], ctx: GSDContext) -> AgentSpec:
    result = glued_model(ctx.prompts, "GraduationDone", "result_graduation", ("done", "skipped"))
    return AgentSpec(role="core/workflows/graduation", result=result, tools=_ASKING, into=ORCHESTRATOR)


async def _finish_transition(state: TransitionState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    tree = _tree(runtime.context)
    nxt = state.get("next_phase")
    step = "complete_milestone"
    if not state.get("is_last_phase") and nxt:
        info = await find_phase(tree, nxt)
        step = "plan" if info.found and info.has_context else "discuss"
    emit(runtime, "transition", stage="transition", phase=state.get("completed_phase"), next_step=step)
    return {"status": "transitioned", "next_step": step}


def build_transition_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    overrides: Overrides | None = None,
    name: str = "gsd_transition",
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """The transition stage (``transition.md``): a phase is complete, advance to the next.

    Input ``{phase, post_completion?, mode?}``; output ``{status, completed_phase, next_phase,
    next_phase_name, is_last_phase, next_step}``.  Flow: ``load`` → ``transition:pre`` → ``verify_completion`` →
    ``confirm`` (an unfinished phase always asks: Continue / Mark complete anyway / Review; a finished phase
    asks to confirm unless the mode is auto or ``gates.confirm_transition`` is false) → ``cleanup_handoff`` →
    ``update`` → ``evolve`` (role) → ``graduation`` (role, only with enough LEARNINGS files) → ``finish`` →
    ``transition:post``.  ``post_completion`` skips verification and the update, as upstream does when
    ``execute-phase`` already completed the phase.  ``next_step`` names what comes next: the next phase's
    ``discuss`` or ``plan`` (when it has a CONTEXT.md), or ``complete_milestone`` after the last phase.
    """
    ov = dict(overrides or {})
    confirm_rule = _auto_rule({f"{_Q}.transition.confirm"})

    async def blocked(state: TransitionState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        info = state.get("blocked")
        emit(runtime, "blocked", stage="transition", message=info.message if info else "")
        return {"status": "blocked"}

    async def declined(state: TransitionState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        mapping = {"continue": "continue", "review": "review", "declined": "declined"}
        return {"status": mapping.get(state.get("decision", ""), "declined")}

    async def load(state: TransitionState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        return await _load_transition(state, runtime)

    def route_after(next_node: str) -> Callable[[Mapping[str, Any]], str]:
        return lambda s: "blocked" if s.get("status") == "blocked" else next_node

    def route_decision(state: Mapping[str, Any]) -> str:
        return "cleanup_handoff" if state.get("decision") in ("proceed", "force") else "declined"

    evolve = _replace_node(
        ov,
        "evolve",
        agent_node(
            _transition_spec,
            _transition_task,
            output_key="evolve_result",
            stage="transition",
            update=lambda s, r: {"evolve_result": r},
        ),
    )
    graduation = _replace_node(
        ov,
        "graduation",
        agent_node(
            _graduation_spec,
            _graduation_task,
            output_key="graduation_result",
            stage="transition",
            update=lambda s, r: {"graduation_result": r},
        ),
    )

    async def graduation_guard(state: TransitionState, runtime: Runtime[GSDContext]) -> str:
        return "graduation" if await _graduation_enabled(state, runtime) else "finish"

    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        TransitionState,
        context_schema=GSDContext,
        input_schema=TransitionInput,
        output_schema=TransitionOutput,
    )
    add_code_node(builder, "load", load)
    add_code_node(builder, "gate", _confirm_gate)
    add_code_node(builder, "verify_completion", verify_completion)
    add_any(builder, "confirm", ask_node(_transition_question, rules=[confirm_rule], then=_after_confirm))
    add_code_node(builder, "cleanup_handoff", cleanup_handoff)
    add_code_node(builder, "update", update_roadmap_and_state)
    add_any(builder, "evolve", replaceable("evolve", evolve), retry_policy=None)
    add_any(builder, "graduation", replaceable("graduation", graduation), retry_policy=None)
    add_code_node(builder, "finish", _finish_transition)
    add_any(builder, "declined", declined)
    add_any(builder, "blocked", blocked)
    builder.add_edge(START, "load")
    builder.add_conditional_edges("load", route_after("gate"), ["gate", "blocked"])
    builder.add_edge("gate", "pre_point")
    add_any(builder, "pre_point", lambda state: {})
    add_hook_point(
        builder, "transition:pre", stage="transition", source="pre_point", next_node="verify_completion"
    )
    builder.add_conditional_edges("verify_completion", route_after("confirm"), ["confirm", "blocked"])
    builder.add_conditional_edges("confirm", route_decision, ["cleanup_handoff", "declined"])
    builder.add_edge("cleanup_handoff", "update")
    builder.add_conditional_edges("update", route_after("evolve"), ["evolve", "blocked"])
    builder.add_conditional_edges("evolve", graduation_guard, ["graduation", "finish"])
    builder.add_edge("graduation", "finish")
    add_hook_point(
        builder, "transition:post", stage="transition", source="finish", next_node=END, blocked_node=None
    )
    builder.add_edge("declined", END)
    builder.add_edge("blocked", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


# =============================================================================================================
# audit
# =============================================================================================================
class AuditInput(TypedDict, total=False):
    """Input of :func:`build_audit_milestone_graph`."""

    version: str


class AuditOutput(TypedDict, total=False):
    """Output of :func:`build_audit_milestone_graph`."""

    status: Literal["passed", "gaps_found", "tech_debt", "missing", "blocked"]
    audit_path: str | None
    version: str | None
    blocked: BlockedInfo | None


class AuditState(StageState, total=False):
    """State of :func:`build_audit_milestone_graph`."""

    version: str
    milestone_name: str
    facts: dict[str, Any]
    integration_report: str
    integration_result: Any
    audit_result: Any
    status: str
    audit_path: str | None


_REQ_ROW = re.compile(r"^\|\s*([A-Z][A-Z0-9]*-\d+)\s*\|\s*(?:Phase\s+)?([\w.]+)\s*\|", re.M)
_REQ_LINE = re.compile(r"^\s*[-*]\s*\[[ xX]\]\s*\*\*([A-Z][A-Z0-9]*-\d+)\*\*:?\s*(.*)$", re.M)
_ROUTE_HINT = re.compile(r"(?:^|/)(?:api|routes?)/")


def audit_path(version: str) -> str:
    """``.planning/vX.Y-MILESTONE-AUDIT.md``"""
    return f".planning/{_version_label(version)}-MILESTONE-AUDIT.md"


async def _milestone_requirements(tree: PlanningTree, dirs: Sequence[str]) -> list[dict[str, str]]:
    """Every REQ-ID of the traceability table assigned to a phase of the milestone, with its description."""
    text = await tree.read_planning("REQUIREMENTS.md") or ""
    wanted = {re.sub(r"^0+(?=\d)", "", d.split("-", 1)[0]) for d in dirs}
    described = {m.group(1): m.group(2).strip() for m in _REQ_LINE.finditer(text)}
    out: list[dict[str, str]] = []
    for m in _REQ_ROW.finditer(text):
        phase = re.sub(r"^0+(?=\d)", "", m.group(2))
        if not wanted or phase in wanted:
            out.append({"id": m.group(1), "phase": m.group(2), "description": described.get(m.group(1), "")})
    return out


async def _aggregate(state: AuditState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Steps 0 to 2: the milestone, its phases and every phase's verification (a phase without one is flagged)."""
    ctx = runtime.context
    tree = _tree(ctx)
    version, name = await milestone_info(tree, state.get("version"))
    if version is None:
        return {
            "status": "blocked",
            **_blocked("No milestone found: pass a version or set `milestone` in STATE.md"),
        }
    dirs = await milestone_phase_dirs(tree, version)
    phases: list[dict[str, Any]] = []
    exports: list[str] = []
    routes: list[str] = []
    for d in dirs:
        directory = f"{tree.phases}/{d}"
        status: str | None
        try:
            read = await read_verification_status(tree, directory)
            status, verification = read.status, read.file
        except VerificationStatusError as error:
            status, verification = f"refused: {error}", None
        phases.append({"dir": d, "verification": verification, "status": status or "missing"})
        for s in await tree.files(directory):
            if not s.endswith("-SUMMARY.md"):
                continue
            doc = parse_summary(await tree.read(f"{directory}/{s}") or "")
            exports.extend(f"{d}: {item}" for item in doc.provides)
            routes.extend(
                p for p in [*doc.key_files_created, *doc.key_files_modified] if _ROUTE_HINT.search(p)
            )
    requirements = await _milestone_requirements(tree, dirs)
    facts = {
        "phase_dirs": dirs,
        "phases": phases,
        "unverified": [p["dir"] for p in phases if p["verification"] is None],
        "exports": exports,
        "routes": sorted(set(routes)),
        "requirements": requirements,
    }
    return {"version": version, "milestone_name": name or version, "facts": facts}


def _integration_values(state: Mapping[str, Any]) -> dict[str, str]:
    facts = state["facts"]
    reqs = "\n".join(
        f"- {r['id']}: {r['description']} (Phase {r['phase']})".rstrip() for r in facts["requirements"]
    )
    return {
        "phase_dirs": ", ".join(facts["phase_dirs"]) or "(none)",
        "phase_exports": "\n".join(f"- {e}" for e in facts["exports"]) or "(none recorded)",
        "api_routes": "\n".join(f"- {r}" for r in facts["routes"]) or "(none recorded)",
        "milestone_req_ids": reqs or "(none)",
        "agent_skills_checker": "",
    }


def _integration_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    return runtime.context.prompts.render(
        "core/workflows/audit-milestone/integration-checker", _integration_values(state)
    )


def _integration_spec(_state: Mapping[str, Any], _ctx: GSDContext) -> AgentSpec:
    return AgentSpec(
        role="core/agents/gsd-integration-checker",
        result=None,
        into="integration-checker",
        phase_type="verification",
    )


def _audit_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    facts = state["facts"]
    return render_inputs(
        runtime.context.prompts,
        {
            "Milestone": f"{state['version']} {state.get('milestone_name', '')}".strip(),
            "Audit file to write": audit_path(state["version"]),
            "Phases in scope": facts["phases"],
            "Phases without a VERIFICATION.md": facts["unverified"],
            "Milestone requirements": facts["requirements"],
            "Integration checker's report": state.get("integration_report")
            or "(the integration check returned no report)",
            "Today": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    )


def _audit_spec(_state: Mapping[str, Any], ctx: GSDContext) -> AgentSpec:
    result = glued_model(ctx.prompts, "AuditDone", "result_audit", ("written", "exited"))
    return AgentSpec(
        role="core/workflows/audit-milestone",
        result=result,
        tools=_WS,
        into=ORCHESTRATOR,
        phase_type="verification",
    )


async def _read_audit(state: AuditState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The audit's status, read from the frontmatter of the file the role wrote."""
    path = audit_path(state["version"])
    text = await _tree(runtime.context).read(path)
    if text is None:
        return {"status": "missing", "audit_path": None}
    status = str(extract_frontmatter(text).get("status") or "").strip()
    if status not in ("passed", "gaps_found", "tech_debt"):
        return {"status": "missing", "audit_path": path}
    emit(runtime, "audit", stage="audit", message=status, path=path)
    return {"status": status, "audit_path": path}


def build_audit_milestone_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    overrides: Overrides | None = None,
    name: str = "gsd_audit_milestone",
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """The milestone audit (``audit-milestone.md``): did the milestone achieve its definition of done?

    Input ``{version?}`` (default: the current milestone); output ``{status, audit_path, version}`` with
    ``status`` ``passed``, ``gaps_found`` or ``tech_debt`` (read from ``vX.Y-MILESTONE-AUDIT.md``),
    ``missing`` (the role wrote no readable audit) or ``blocked``.  Flow: ``aggregate`` →
    ``milestone:audit:pre`` → ``integration`` (the ``gsd-integration-checker`` agent) → ``audit`` (the role
    that cross-references the three sources of each requirement and writes the file) → ``status``.
    ``overrides={"integration": ...}`` replaces the integration check.
    """
    ov = dict(overrides or {})
    integration = _replace_node(
        ov,
        "integration",
        agent_node(
            _integration_spec,
            _integration_task,
            stage="audit",
            update=lambda s, r: {
                "integration_result": r,
                "integration_report": getattr(r, "text", "")
                or f"(the integration check ended: {_result_note(r)})",
            },
        ),
    )
    audit = _replace_node(
        ov, "audit", agent_node(_audit_spec, _audit_task, output_key="audit_result", stage="audit")
    )

    async def blocked(state: AuditState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        return {"status": "blocked", "audit_path": None}

    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        AuditState, context_schema=GSDContext, input_schema=AuditInput, output_schema=AuditOutput
    )
    add_code_node(builder, "aggregate", _aggregate)
    add_any(builder, "integration", replaceable("integration", integration), retry_policy=None)
    add_any(builder, "audit", replaceable("audit", audit), retry_policy=None)
    add_code_node(builder, "status", _read_audit)
    add_any(builder, "blocked", blocked)
    builder.add_edge(START, "aggregate")
    builder.add_conditional_edges(
        "aggregate", lambda s: "blocked" if s.get("status") == "blocked" else "pre", ["pre", "blocked"]
    )
    add_any(builder, "pre", lambda state: {})
    add_hook_point(builder, "milestone:audit:pre", stage="audit", source="pre", next_node="integration")
    builder.add_edge("integration", "audit")
    builder.add_edge("audit", "status")
    builder.add_edge("status", END)
    builder.add_edge("blocked", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


# =============================================================================================================
# learnings
# =============================================================================================================
class LearningsInput(TypedDict, total=False):
    """Input of :func:`build_extract_learnings_graph`."""

    phase: str | int | PhaseRef


class LearningsOutput(TypedDict, total=False):
    """Output of :func:`build_extract_learnings_graph`."""

    status: Literal["written", "blocked"]
    learnings_path: str | None


class LearningsState(StageState, total=False):
    """State of :func:`build_extract_learnings_graph`."""

    facts: dict[str, Any]
    result: Any
    status: str
    learnings_path: str | None


async def _learnings_facts(tree: PlanningTree, number: str) -> dict[str, Any] | str:
    """Upstream's ``init.phase-op`` fields for one phase, or the error text of the ``initialize`` step."""
    info = await find_phase(tree, number)
    if not info.found or info.directory is None:
        return f"Phase {number} not found."
    if not info.plans or not info.summaries:
        return "Required artifacts missing. PLAN.md and SUMMARY.md are required for learning extraction."
    padded = (info.phase_name or "").split("-", 1)[0] or number
    return {
        "PHASE_ARG": number,
        "PHASE_DIR": info.directory,
        "PHASE_NUMBER": info.phase_number or number,
        "PHASE_NAME": (info.phase_slug or "").replace("-", " ").title() or (info.phase_name or ""),
        "PADDED_PHASE": padded,
        "output": f"{info.directory}/{padded}-LEARNINGS.md",
    }


def _learnings_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    facts = state["facts"]
    return render_inputs(
        runtime.context.prompts,
        {
            **{k: v for k, v in facts.items() if k != "output"},
            "PROJECT_NAME": facts.get("PROJECT_NAME", ""),
            "ISO_DATE": datetime.now(UTC).date().isoformat(),
        },
    )


def _learnings_spec(_state: Mapping[str, Any], ctx: GSDContext) -> AgentSpec:
    result = glued_model(ctx.prompts, "LearningsDone", "result_learnings", ("written", "exited"))
    return AgentSpec(role="core/workflows/extract-learnings", result=result, tools=_WS, into=ORCHESTRATOR)


async def _project_name(tree: PlanningTree) -> str:
    text = await tree.read_planning("PROJECT.md") or ""
    m = re.search(r"^#\s+(.+)$", text, re.M)
    return m.group(1).strip() if m else ""


def build_extract_learnings_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    overrides: Overrides | None = None,
    name: str = "gsd_extract_learnings",
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Learnings extraction (``extract-learnings.md``): ``NN-LEARNINGS.md`` from a completed phase's artifacts.

    Input ``{phase}``; output ``{status, learnings_path}``.  PLAN and SUMMARY files are required (the stage is
    ``blocked`` without them, with upstream's error text); the role does the extraction.
    """
    ov = dict(overrides or {})

    async def load(state: LearningsState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        tree = _tree(runtime.context)
        facts = await _learnings_facts(tree, _phase_text(state))
        if isinstance(facts, str):
            return {"status": "blocked", **_blocked(facts)}
        facts["PROJECT_NAME"] = await _project_name(tree)
        return {"facts": facts}

    async def finish(state: LearningsState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        path = state["facts"]["output"]
        ok = await runtime.context.workspace.exists(path)
        return {"status": "written" if ok else "blocked", "learnings_path": path if ok else None}

    role = _replace_node(
        ov, "extract", agent_node(_learnings_spec, _learnings_task, output_key="result", stage="learnings")
    )
    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        LearningsState, context_schema=GSDContext, input_schema=LearningsInput, output_schema=LearningsOutput
    )
    add_code_node(builder, "load", load)
    add_any(builder, "extract", replaceable("extract", role), retry_policy=None)
    add_code_node(builder, "finish", finish)
    builder.add_edge(START, "load")
    builder.add_conditional_edges(
        "load", lambda s: END if s.get("status") == "blocked" else "extract", [END, "extract"]
    )
    builder.add_edge("extract", "finish")
    builder.add_edge("finish", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


# =============================================================================================================
# complete milestone
# =============================================================================================================
class CompleteInput(TypedDict, total=False):
    """Input of :func:`build_complete_milestone_graph`."""

    version: str
    name: str
    mode: Literal["interactive", "auto"]
    cleanup: bool
    """Run the cleanup of finished phase directories at the end (default true)."""
    learnings: bool
    """Extract the learnings of the milestone's phases (default: the ``features.global_learnings`` key)."""


class CompleteOutput(TypedDict, total=False):
    """Output of :func:`build_complete_milestone_graph`."""

    status: Literal["completed", "cancelled", "blocked"]
    version: str | None
    closeout_type: str | None
    archive: dict[str, Any] | None
    tag: str | None
    blocked: BlockedInfo | None


class CompleteState(StageState, total=False):
    """State of :func:`build_complete_milestone_graph`."""

    version: str
    milestone_name: str
    auto: bool
    cleanup: bool
    learnings: bool
    facts: dict[str, Any]
    audit: dict[str, Any] | None
    decision: str
    closeout_type: str
    known_gaps: list[str]
    archive_quick: bool
    archive: dict[str, Any] | None
    overrides_note: list[str]
    learnings_done: Annotated[list[str], operator.add]
    evolve_result: Any
    close_result: Any
    release_result: Any
    tag: str | None
    status: str
    name: str
    branches_choice: str
    _scope_gate: bool
    _quick_dirs: list[str]
    _push_tag: bool
    _cleanup: dict[str, Any] | None
    _cleanup_ok: bool
    _cleanup_quick: bool


class LearningsSend(TypedDict):
    """The argument of one ``Send`` to ``learnings_one``."""

    phase: str


async def audit_open(ws: Workspace) -> dict[str, Any] | None:
    """The open-artifact audit (``gsd-tools query audit-open --json``), or ``None`` when it cannot be read."""
    code, out = await run_command(ws, "gsd-tools query audit-open --json")
    if code != 0:
        return None
    if out.startswith("@file:"):
        try:
            out = await ws.read_text(out[len("@file:") :].strip())
        except (FileNotFoundError, OSError):
            return None
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _open_count(audit: Mapping[str, Any] | None) -> int:
    if not audit:
        return 0
    counts = audit.get("counts") or {}
    total = counts.get("total") if isinstance(counts, Mapping) else None
    if isinstance(total, int):
        return total
    items = audit.get("items") or {}
    return sum(len(v) for v in items.values() if isinstance(v, list)) if isinstance(items, Mapping) else 0


def acknowledge_commands(audit: Mapping[str, Any], version: str) -> list[tuple[str, str]]:
    """``(label, command)`` for every open item: the ``audit-open acknowledge`` calls of the elaboration's § 1."""
    items = audit.get("items") or {}
    base = ["gsd-tools", "query", "audit-open", "acknowledge", "--milestone", version]
    out: list[tuple[str, str]] = []

    def add(label: str, *args: str) -> None:
        out.append((label, quote_args(*base, *args)))

    for cat in ("debug_sessions", "threads"):
        for item in items.get(cat, []):
            if not item.get("scan_error"):
                add(f"{cat} slug={item.get('slug')}", "--category", cat, "--slug", str(item.get("slug")))
    for item in items.get("seeds", []):
        if not item.get("scan_error"):
            add(
                f"seeds seed_id={item.get('seed_id')}",
                "--category",
                "seeds",
                "--seed-id",
                str(item.get("seed_id")),
            )
    for item in items.get("todos", []):
        if not (item.get("scan_error") or item.get("_remainder_count")):
            add(
                f"todos filename={item.get('filename')}",
                "--category",
                "todos",
                "--filename",
                str(item.get("filename")),
            )
    for item in items.get("quick_tasks", []):
        if not item.get("scan_error"):
            slug = str(item.get("slug"))
            dir_ = f"{item['date']}-{slug}" if item.get("date") else slug
            add(f"quick_tasks dir={dir_}", "--category", "quick_tasks", "--dir", dir_)
    for cat in ("uat_gaps", "verification_gaps", "context_questions"):
        for item in items.get(cat, []):
            if item.get("scan_error"):
                continue
            args = ["--category", cat, "--phase", str(item.get("phase")), "--file", str(item.get("file"))]
            if item.get("archived_milestone"):
                args += ["--archived-milestone", str(item["archived_milestone"])]
            add(f"{cat} phase={item.get('phase')} file={item.get('file')}", *args)
    for item in items.get("deferred_items", []):
        if item.get("scan_error"):
            continue
        args = [
            "--category",
            "deferred_items",
            "--phase",
            str(item.get("phase")),
            "--file",
            str(item.get("file")),
        ]
        args += ["--text", str(item.get("text"))]
        if item.get("archived_milestone"):
            args += ["--archived-milestone", str(item["archived_milestone"])]
        add(f"deferred_items phase={item.get('phase')} file={item.get('file')}", *args)
    return out


def _deferred_rows(audit: Mapping[str, Any], version: str, today: str) -> list[str]:
    items = audit.get("items") or {}
    rows: list[str] = []
    for cat, key in (
        ("debug_sessions", "slug"),
        ("quick_tasks", "slug"),
        ("threads", "slug"),
        ("seeds", "seed_id"),
        ("todos", "filename"),
    ):
        for it in items.get(cat, []):
            if it.get("scan_error") or it.get("_remainder_count"):
                continue
            status = "(presence-only)" if cat == "todos" else _sanitize(it.get("status", ""))
            rows.append(f"| {cat} | {_sanitize(it.get(key))} | {status} | {today} | {version} |")
    for cat in ("uat_gaps", "verification_gaps", "context_questions"):
        for it in items.get(cat, []):
            if it.get("scan_error"):
                continue
            status = (
                f"{_sanitize(it.get('question_count', ''))} questions"
                if cat == "context_questions"
                else _sanitize(it.get("status", ""))
            )
            rows.append(
                f"| {cat} | {_sanitize(it.get('phase'))}/{_sanitize(it.get('file'))} | {status} | {today} | {version} |"
            )
    for it in items.get("deferred_items", []):
        if not it.get("scan_error"):
            item = f"{_sanitize(it.get('phase'))}/{_sanitize(it.get('file'))}: {_sanitize(it.get('text'))}"
            rows.append(f"| deferred_items | {item} | acknowledged | {today} | {version} |")
    return rows


_DEFERRED_HEADER = (
    "## Deferred Items\n\nItems acknowledged and deferred at milestone close, most recent first:\n\n"
    "| Category | Item | Status | Deferred At | Milestone |\n|----------|------|--------|-------------|-----------|\n"
)


def append_deferred_items(state_text: str, rows: Sequence[str]) -> str:
    """Append ``rows`` to STATE.md's ``## Deferred Items`` table, creating the section when it is absent."""
    if not rows:
        return state_text
    match = re.search(r"^## Deferred Items[^\n]*\n", state_text, re.M)
    if match is None:
        return state_text.rstrip("\n") + "\n\n" + _DEFERRED_HEADER + "\n".join(rows) + "\n"
    after = state_text[match.end() :]
    end = re.search(r"^## ", after, re.M)
    section = after[: end.start()] if end else after
    rest = after[end.start() :] if end else ""
    section = section.rstrip("\n") + "\n" + "\n".join(rows) + "\n"
    return state_text[: match.end()] + section + ("\n" + rest if rest else "")


async def _open_artifacts(state: CompleteState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    ctx = runtime.context
    tree = _tree(ctx)
    version, name = await milestone_info(tree, state.get("version"))
    if version is None:
        return {
            "status": "blocked",
            **_blocked("No milestone found: pass a version or set `milestone` in STATE.md"),
        }
    if state.get("name"):
        name = str(state["name"])
    audit = await audit_open(ctx.workspace)
    if audit is None:
        emit(
            runtime,
            "audit_open_unavailable",
            stage="complete",
            message="gsd-tools query audit-open could not be read",
        )
    update: dict[str, Any] = {
        "version": version,
        "milestone_name": name or version,
        "audit": audit,
        "auto": await _auto(ctx, state),
        "closeout_type": "verified_closeout"
        if audit is not None and _open_count(audit) == 0
        else "override_closeout",
        "known_gaps": [],
        "overrides_note": [],
    }
    if audit is not None and _open_count(audit) == 0:
        carried = (
            (audit.get("acknowledged") or {}).get("total", 0)
            if isinstance(audit.get("acknowledged"), Mapping)
            else 0
        )
        update["overrides_note"] = (
            [
                f"Known verification overrides: 0 newly acknowledged, {carried} carried forward from a prior close (see STATE.md Deferred Items)"
            ]
            if carried
            else []
        )
    return update


def _open_artifacts_question(
    state: Mapping[str, Any], runtime: Runtime[GSDContext]
) -> Question | list[Question]:
    audit = state.get("audit")
    if not audit or _open_count(audit) == 0:
        return []
    return question(
        runtime.context,
        f"{_Q}.complete.open_artifacts",
        {"version": state["version"]},
        data={"audit": audit},
        stage="complete",
    )


def _after_open_artifacts(
    state: Mapping[str, Any], qs: list[Question], answers: list[Answer]
) -> dict[str, Any]:
    if not qs:
        return {"decision": "proceed"}
    q, a = qs[0], answers[0]
    for label, decision in zip(
        [o.label for o in q.options], ("resolve", "acknowledge", "cancel"), strict=False
    ):
        if a.chose(label):
            return {"decision": decision}
    return {"decision": "cancel"}


async def _acknowledge(state: CompleteState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The [A] branch: acknowledge every open item through the CLI writer; any failure halts the close."""
    ctx = runtime.context
    audit = state["audit"] or {}
    version = state["version"]
    failures: list[str] = []
    for label, command in acknowledge_commands(audit, version):
        code, _out = await run_command(ctx.workspace, command)
        if code != 0:
            failures.append(label)
    if failures:
        message = (
            f"ERROR: {len(failures)} acknowledge call(s) failed: HALTING before milestone close. Resolve each listed "
            "item manually (e.g. edit the file directly for unsupported_heading_shape/ambiguous, or re-run the audit "
            "if a --text/--file target has since changed) and re-run /gsd:complete-milestone:\n"
            + "\n".join(f"- {f}" for f in failures)
        )
        return {"status": "blocked", **_blocked(message, failures=failures)}
    tree = _tree(ctx)
    again = await audit_open(ctx.workspace) or audit
    rows = _deferred_rows(audit, version, datetime.now(UTC).date().isoformat())
    state_text = await tree.read_planning("STATE.md")
    if state_text is not None:
        await tree.write(tree.path("STATE.md"), append_deferred_items(state_text, rows))
    newly = _open_count(audit)
    carried = (
        (again.get("acknowledged") or {}).get("total", 0)
        if isinstance(again.get("acknowledged"), Mapping)
        else 0
    )
    return {
        "closeout_type": "override_closeout",
        "overrides_note": [
            f"Known verification overrides: {newly} newly acknowledged, {carried} carried forward from a prior close (see STATE.md Deferred Items)"
        ],
    }


async def _readiness(state: CompleteState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step ``verify_readiness``: every milestone phase complete and verified; the requirements checked off."""
    ctx = runtime.context
    tree = _tree(ctx)
    version = state["version"]
    dirs = [d for d in await milestone_phase_dirs(tree, version) if not re.match(r"^999(\.|-|$)", d)]
    unverified: list[dict[str, str]] = []
    plans = 0
    phases: list[dict[str, Any]] = []
    for d in dirs:
        directory = f"{tree.phases}/{d}"
        scan = await scan_phase_plans(tree, directory)
        plans += scan.plan_count
        status: str
        try:
            read = await read_verification_status(tree, directory)
            status = read.status or "missing"
        except VerificationStatusError:
            status = "refused"
        complete = scan.plan_count > 0 and scan.summary_count >= scan.plan_count
        phases.append(
            {"dir": d, "plans": scan.plan_count, "summaries": scan.summary_count, "complete": complete}
        )
        if not complete or status != "passed":
            unverified.append(
                {"phase": d, "verification_status": status, "phase_complete": str(complete).lower()}
            )
    reqs = await tree.read_planning("REQUIREMENTS.md") or ""
    checked = len(re.findall(r"^\s*[-*]\s*\[[xX]\]\s*\*\*[A-Z][A-Z0-9]*-\d+", reqs, re.M))
    open_reqs = [
        f"- [ ] {m.group(1)}: {m.group(2).strip()}"
        for m in re.finditer(r"^\s*[-*]\s*\[ \]\s*\*\*([A-Z][A-Z0-9]*-\d+)\*\*:?\s*(.*)$", reqs, re.M)
    ]
    facts = {
        "phases": phases,
        "unverified": unverified,
        "plan_count": plans,
        "requirements_checked": checked,
        "requirements_total": checked + len(open_reqs),
        "requirements_open": open_reqs,
    }
    out: dict[str, Any] = {"facts": facts}
    if unverified:
        out["closeout_type"] = "override_closeout"
    return out


def _unverified_question(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Question | list[Question]:
    facts = state["facts"]
    if not facts["unverified"]:
        return []
    listing = "\n".join(
        f"- Phase {u['phase']}: phase_complete={u['phase_complete']}, verification_status={u['verification_status']}"
        for u in facts["unverified"]
    )
    return question(
        runtime.context,
        f"{_Q}.complete.phases_unverified",
        {"listing": listing},
        data={"phases": facts["unverified"]},
        stage="complete",
    )


def _requirements_question(
    state: Mapping[str, Any], runtime: Runtime[GSDContext]
) -> Question | list[Question]:
    facts = state["facts"]
    if not facts["requirements_open"]:
        return []
    return question(
        runtime.context,
        f"{_Q}.complete.requirements_incomplete",
        {
            "checked": facts["requirements_checked"],
            "total": facts["requirements_total"],
            "listing": "\n".join(facts["requirements_open"]),
        },
        data={"unchecked": facts["requirements_open"]},
        stage="complete",
    )


def _after_options(
    mapping: Sequence[str], *, known_gaps: bool = False
) -> Callable[[Mapping[str, Any], list[Question], list[Answer]], dict[str, Any]]:
    """Route a three-option readiness question: the first option proceeds, the others stop the close."""

    def then(state: Mapping[str, Any], qs: list[Question], answers: list[Answer]) -> dict[str, Any]:
        if not qs:
            return {}
        q, a = qs[0], answers[0]
        for option, decision in zip(q.options, mapping, strict=False):
            if a.chose(option.label):
                out: dict[str, Any] = {"decision": decision}
                if decision == "proceed":
                    out["closeout_type"] = "override_closeout"
                    if known_gaps:
                        out["known_gaps"] = list(state["facts"]["requirements_open"])
                return out
        return {"decision": "abort"}

    return then


def _scope_question(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Question | list[Question]:
    if state.get("auto") or not state.get("_scope_gate", True):
        return []
    facts = state["facts"]
    summary = (
        f"Milestone: {state['version']} {state.get('milestone_name', '')}\n\nIncludes:\n"
        + "\n".join(
            f"- Phase {p['dir']} ({p['summaries']}/{p['plans']} plans complete)" for p in facts["phases"]
        )
        + f"\n\nTotal: {len(facts['phases'])} phases, {facts['plan_count']} plans\n"
        + f"Verification: {'override needed' if facts['unverified'] else 'all phases verified'}\n"
        + f"Closeout type: {state.get('closeout_type')}\n"
        + f"Requirements: {facts['requirements_checked']}/{facts['requirements_total']} v1 requirements checked off"
    )
    return question(
        runtime.context, f"{_Q}.complete.confirm_scope", data={"summary": summary}, stage="complete"
    )


def _after_scope(state: Mapping[str, Any], qs: list[Question], answers: list[Answer]) -> dict[str, Any]:
    if not qs:
        return {"decision": "proceed"}
    a = answers[0]
    if a.chose(qs[0].options[0].label):
        return {"decision": "proceed"}
    return {"decision": "adjust" if a.chose(qs[0].options[2].label) else "wait"}


async def _scope_gate(state: CompleteState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    config = await runtime.context.gsd_config()
    return {"_scope_gate": bool(config.gates.confirm_milestone_scope)}


async def _quick_dirs(tree: PlanningTree) -> list[str]:
    return await tree.subdirs(tree.path("quick"))


def _quick_question(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Question | list[Question]:
    if not state.get("_quick_dirs"):
        return []
    return question(
        runtime.context, f"{_Q}.complete.archive_quick", {"version": state["version"]}, stage="complete"
    )


async def _prepare_quick(state: CompleteState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    return {"_quick_dirs": await _quick_dirs(_tree(runtime.context))}


def _after_quick(state: Mapping[str, Any], qs: list[Question], answers: list[Answer]) -> dict[str, Any]:
    return {"archive_quick": bool(qs) and answers[0].chose(qs[0].options[0].label)}


async def _per_repo(ctx: GSDContext) -> bool:
    config = await ctx.gsd_config()
    return str(config.git.repo_tagging) == "per_repo" and bool(config.planning.sub_repos)


def _evolve_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    return render_inputs(
        runtime.context.prompts,
        {
            "Milestone": f"{state['version']} {state.get('milestone_name', '')}".strip(),
            "Closeout type": state.get("closeout_type"),
            "Today": datetime.now(UTC).date().isoformat(),
        },
    )


def _evolve_spec(_state: Mapping[str, Any], ctx: GSDContext) -> AgentSpec:
    result = glued_model(ctx.prompts, "EvolveDone", "result_evolve", ("done",))
    return AgentSpec(role=_EVOLVE_ROLE, result=result, tools=_WS, into=ORCHESTRATOR)


def _release_task(part: str) -> Callable[[Mapping[str, Any], Runtime[GSDContext]], str]:
    def task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
        return render_inputs(
            runtime.context.prompts,
            {
                "Milestone": f"{state['version']} {state.get('milestone_name', '')}".strip(),
                "Run": f"Part {part} only",
                "repo_tagging": "per_repo",
                "RELEASE_MAP_DIR": f".planning/.release-map-{state['version']}",
            },
        )

    return task


def _release_spec(_state: Mapping[str, Any], ctx: GSDContext) -> AgentSpec:
    result = glued_model(ctx.prompts, "ReleaseMapDone", "result_release_map", ("done", "cancelled"))
    return AgentSpec(role=_RELEASE_MAP_ROLE, result=result, tools=_ASKING, into=ORCHESTRATOR)


async def _learnings_router(state: CompleteState, runtime: Runtime[GSDContext]) -> list[Send] | str:
    """Fan out one extraction per milestone phase that has summaries and no LEARNINGS file (a ``Send`` each)."""
    ctx = runtime.context
    config = await ctx.gsd_config()
    wanted = state.get("learnings")
    if wanted is None:
        wanted = bool(config.features.global_learnings)
    if not wanted:
        return "evolve"
    tree = _tree(ctx)
    sends: list[Send] = []
    for d in await milestone_phase_dirs(tree, state["version"]):
        directory = f"{tree.phases}/{d}"
        files = await tree.files(directory)
        if any(f.endswith("-SUMMARY.md") for f in files) and not any(
            f.endswith("-LEARNINGS.md") for f in files
        ):
            number = d.split("-", 1)[0]
            sends.append(Send("learnings_one", {"phase": number}))
    return sends or "evolve"


def _milestone_entry_lines(state: Mapping[str, Any]) -> list[str]:
    lines = list(state.get("overrides_note") or [])
    if state.get("known_gaps"):
        lines = [*lines, "### Known Gaps", *state["known_gaps"]]
    return lines


def annotate_milestone_entry(milestones_md: str, version: str, lines: Sequence[str]) -> str:
    """Add ``lines`` to the MILESTONES.md entry of ``version`` (before the entry's closing rule)."""
    if not lines:
        return milestones_md
    heading = re.search(rf"^## {re.escape(version)}\b.*$", milestones_md, re.M)
    if heading is None:
        return milestones_md
    rule = re.search(r"^---\s*$", milestones_md[heading.end() :], re.M)
    at = heading.end() + rule.start() if rule else len(milestones_md)
    return milestones_md[:at].rstrip("\n") + "\n\n" + "\n".join(lines) + "\n\n" + milestones_md[at:]


def _quick_index(version: str, dirs: Sequence[str]) -> str:
    rows = "\n".join(f"- [{d}](./{d}/)" for d in dirs)
    return f"# Quick tasks archived into {version}\n\n{rows}\n"


async def _move_tree(ws: Workspace, src: str, dst: str) -> int:
    moved = 0
    for path in await ws.glob(f"{src}/**/*"):
        text = await ws.read_text(path)
        await ws.write_text(f"{dst}/{path[len(src) + 1 :]}", text)
        await ws.remove(path)
        moved += 1
    return moved


async def _archive_quick_tasks(tree: PlanningTree, version: str) -> list[str]:
    """``milestone.archive-quick``: move every quick-task directory into ``milestones/vX.Y-quick/`` with an index."""
    dirs = await _quick_dirs(tree)
    for d in dirs:
        await _move_tree(
            tree.workspace, tree.path("quick", d), tree.path("milestones", f"{version}-quick", d)
        )
    if dirs:
        await tree.write(
            tree.path("milestones", f"{version}-quick", "README.md"), _quick_index(version, dirs)
        )
        state = await tree.read_planning("STATE.md")
        if state:
            await tree.write(tree.path("STATE.md"), _clear_quick_rows(state))
    return dirs


def _clear_quick_rows(state_md: str) -> str:
    """Clear the data rows of STATE.md's ``### Quick Tasks Completed`` table, keeping its header rows."""
    match = re.search(r"^### Quick Tasks Completed[^\n]*\n", state_md, re.M)
    if match is None:
        return state_md
    lines = state_md[match.end() :].splitlines(keepends=True)
    out: list[str] = []
    header_rows = 0
    in_table = False
    for line in lines:
        if line.lstrip().startswith("|"):
            if not in_table:
                in_table = True
                header_rows = 0
            header_rows += 1
            if header_rows <= 2:
                out.append(line)
            continue
        if in_table and not line.strip():
            in_table = False
        if line.startswith("#"):
            in_table = False
        out.append(line)
    return state_md[: match.end()] + "".join(out)


async def _archive(state: CompleteState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step ``archive_milestone``: ``milestone complete`` (ROADMAP and REQUIREMENTS archived, phases moved)."""
    ctx = runtime.context
    tree = _tree(ctx)
    version = state["version"]
    try:
        result: MilestoneResult = await complete_milestone(
            tree, version, name=state.get("milestone_name"), confirm=True
        )
    except MilestoneError as error:
        return {"status": "blocked", **_blocked(str(error))}
    quick: list[str] = []
    if state.get("archive_quick"):
        quick = await _archive_quick_tasks(tree, version)
    ms = await tree.read_planning("MILESTONES.md")
    lines = _milestone_entry_lines(state)
    if ms is not None and lines:
        await tree.write(tree.path("MILESTONES.md"), annotate_milestone_entry(ms, version, lines))
    if await _per_repo(ctx):
        map_path = f".planning/.release-map-{version}/release-map.json"
        if await ctx.workspace.exists(map_path):
            await tree.write(
                tree.path("milestones", f"{version}-release-map.json"),
                await ctx.workspace.read_text(map_path),
            )
    emit(runtime, "archived", stage="complete", message=version, stats=result.stats.model_dump(), quick=quick)
    return {"archive": {**result.model_dump(), "quick_archived": quick}}


def _close_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    archive = state.get("archive") or {}
    return render_inputs(
        runtime.context.prompts,
        {
            "Milestone": f"{state['version']} {state.get('milestone_name', '')}".strip(),
            "Closeout type": state.get("closeout_type"),
            "milestone complete result": {
                k: archive.get(k) for k in ("version", "date", "stats", "accomplishments", "archived")
            },
            "VERSION": state["version"],
            "Today": datetime.now(UTC).date().isoformat(),
        },
    )


def _close_spec(_state: Mapping[str, Any], ctx: GSDContext) -> AgentSpec:
    result = glued_model(ctx.prompts, "CloseDone", "result_close", ("done",))
    return AgentSpec(role="core/workflows/complete-milestone", result=result, tools=_WS, into=ORCHESTRATOR)


async def _branches_prepare(state: CompleteState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step ``handle_branches`` (the detection half): the strategy's branches, by the configured prefix."""
    ctx = runtime.context
    config = await ctx.gsd_config()
    strategy = str(config.git.branching_strategy)
    if strategy not in ("phase", "milestone") or not isinstance(ctx.workspace, GitWorkspace):
        return {"facts": {**state["facts"], "branches": [], "strategy": strategy}}
    template = (
        config.git.phase_branch_template if strategy == "phase" else config.git.milestone_branch_template
    )
    prefix = template.split("{", 1)[0]
    code, out = await run_command(ctx.workspace, quote_args("git", "branch", "--list", f"{prefix}*"))
    names = [ln.strip().lstrip("*").strip() for ln in out.splitlines() if ln.strip()] if code == 0 else []
    if strategy == "milestone":
        names = names[:1]
    code, base = await run_command(ctx.workspace, "gsd-tools query git.base-branch")
    base_branch = base.strip() if code == 0 and base.strip() else (config.git.base_branch or "main")
    return {"facts": {**state["facts"], "branches": names, "strategy": strategy, "base_branch": base_branch}}


def _branches_question(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Question | list[Question]:
    facts = state["facts"]
    if not facts.get("branches"):
        return []
    return question(
        runtime.context,
        f"{_Q}.complete.branches",
        {"strategy": facts["strategy"], "branches": ", ".join(facts["branches"])},
        data={"branches": facts["branches"]},
        stage="complete",
    )


def _after_branches(state: Mapping[str, Any], qs: list[Question], answers: list[Answer]) -> dict[str, Any]:
    if not qs:
        return {"branches_choice": "none"}
    for option, choice in zip(qs[0].options, ("squash", "merge", "delete", "keep"), strict=False):
        if answers[0].chose(option.label):
            return {"branches_choice": choice}
    return {"branches_choice": "keep"}


async def _branches_apply(state: CompleteState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The four options of the elaboration's § 2: squash merge, merge with history, delete, keep."""
    ctx = runtime.context
    ws = ctx.workspace
    choice = state.get("branches_choice", "none")
    facts = state["facts"]
    branches: list[str] = facts.get("branches") or []
    if choice in ("none", "keep") or not branches:
        if choice == "keep":
            emit(runtime, "branches_kept", stage="complete", message="Branches preserved for manual handling")
        return {}
    version = state["version"]
    commit_docs = (await ctx.gsd_config()).effective_commit_docs
    if choice == "delete":
        for b in branches:
            code, _ = await run_command(ws, quote_args("git", "branch", "-d", b))
            if code != 0:
                await run_command(ws, quote_args("git", "branch", "-D", b))
        return {}
    code, current = await run_command(ws, "git branch --show-current")
    current = current.strip()
    base = facts.get("base_branch", "main")
    failures: list[str] = []
    code, out = await run_command(ws, quote_args("git", "checkout", base))
    if code != 0:
        return {"status": "blocked", **_blocked(f"git checkout {base} failed: {out}")}
    for b in branches:
        if choice == "squash":
            code, out = await run_command(ws, quote_args("git", "merge", "--squash", b))
            message = f"feat: {b} for {version}"
        else:
            code, out = await run_command(ws, quote_args("git", "merge", "--no-ff", "--no-commit", b))
            message = f"Merge branch '{b}' for {version}"
        if code != 0:
            failures.append(f"{b}: {out}")
            await run_command(ws, "git merge --abort")
            continue
        if not commit_docs:
            await run_command(ws, "git reset HEAD .planning/")
        await run_command(ws, quote_args("git", "commit", "-m", message))
    if current:
        await run_command(ws, quote_args("git", "checkout", current))
    if failures:
        return {"status": "blocked", **_blocked("merge failed: " + "; ".join(failures), failures=failures)}
    return {}


def tag_message(version: str, name: str, accomplishments: Sequence[str]) -> str:
    """The annotated tag message of ``git-tag.md``: the release, one delivered sentence and its accomplishments."""
    items = list(accomplishments)[:3] or [name]
    bullets = "\n".join(f"- {a}" for a in items)
    return (
        f"{version} {name}\n\nDelivered: {items[0]}\n\nKey accomplishments:\n{bullets}\n\n"
        "See .planning/MILESTONES.md for full details."
    )


async def _tag(state: CompleteState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The ``git_tag`` step: an annotated tag, skipped when it exists, when tagging is off or per repository."""
    ctx = runtime.context
    config = await ctx.gsd_config()
    ws = ctx.workspace
    version = state["version"]
    if not config.git.create_tag or await _per_repo(ctx) or not isinstance(ws, GitWorkspace):
        return {"tag": None}
    code, _ = await run_command(
        ws, quote_args("git", "rev-parse", "--verify", "--quiet", f"refs/tags/{version}")
    )
    if code == 0:
        emit(runtime, "tag_exists", stage="complete", message=f"Tag {version} already exists, skipping")
        return {"tag": version}
    archive = state.get("archive") or {}
    message = tag_message(
        version, state.get("milestone_name") or version, archive.get("accomplishments") or []
    )
    code, out = await run_command(ws, quote_args("git", "tag", "-a", version, "-m", message))
    if code != 0:
        return {"status": "blocked", **_blocked(f"git tag {version} failed: {out}")}
    emit(runtime, "tagged", stage="complete", message=f"Tagged: {version}")
    return {"tag": version}


def _push_tag_question(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Question | list[Question]:
    if not state.get("tag"):
        return []
    return question(runtime.context, f"{_Q}.complete.push_tag", {"version": state["tag"]}, stage="complete")


async def _push_tag(state: Mapping[str, Any], qs: list[Question], answers: list[Answer]) -> dict[str, Any]:
    return {"_push_tag": bool(qs) and answers[0].chose(qs[0].options[0].label)}


async def _push_tag_apply(state: CompleteState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    if state.get("_push_tag") and state.get("tag"):
        code, out = await run_command(
            runtime.context.workspace, quote_args("git", "push", "origin", str(state["tag"]))
        )
        emit(runtime, "tag_pushed" if code == 0 else "tag_push_failed", stage="complete", message=out)
    return {}


async def _commit_milestone(state: CompleteState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step ``git_commit_milestone``: the REQUIREMENTS.md deletion, committed as upstream commits it (what is staged).

    The archive and ROADMAP.md were committed by the role's safety commit; a REQUIREMENTS.md the role removed
    without ``git rm`` is staged as removed here.  The release-map working directory is removed.
    """
    ctx = runtime.context
    ws = ctx.workspace
    version = state["version"]
    for path in await ws.glob(f".planning/.release-map-{version}/**/*"):
        await ws.remove(path)
    if not isinstance(ws, GitWorkspace):
        return {}
    if not await ws.exists(".planning/REQUIREMENTS.md"):
        await run_command(ws, "git rm --cached --quiet --ignore-unmatch -- .planning/REQUIREMENTS.md")
    staged, _ = await run_command(ws, "git diff --cached --quiet")
    if staged == 0:
        return {}
    message = f"chore: remove REQUIREMENTS.md for {version} milestone"
    code, out = await run_command(ws, quote_args("git", "commit", "-m", message))
    if code != 0:
        emit(runtime, "commit_failed", stage="complete", message=out)
        return {}
    emit(runtime, "commit", stage="complete", message=f"Committed: {message}", sha=await ws.head())
    return {}


# -- cleanup ----------------------------------------------------------------------------------------------------
PROTECTED_BRANCHES = frozenset({"main", "next", "trunk", "develop"})
"""Branches that cleanup never prunes, even when their upstream is gone (the ``awk`` filter of ``cleanup.md``)."""


async def cleanup_plan(ctx: GSDContext) -> dict[str, Any]:
    """The dry run of ``cleanup.md``: phase directories to archive per milestone, a quick-task target, stale branches."""
    tree = _tree(ctx)
    ms = await tree.read_planning("MILESTONES.md") or ""
    versions = list(dict.fromkeys(re.findall(r"^## (v\d+(?:\.\d+)*)\b", ms, re.M)))
    names = {
        m.group(1): m.group(2).strip() for m in re.finditer(r"^## (v\d+(?:\.\d+)*)\s*([^\n(]*)", ms, re.M)
    }
    archived = set(await tree.subdirs(tree.path("milestones")))
    phase_dirs = await tree.subdirs(tree.phases)
    milestones: list[dict[str, Any]] = []
    for v in versions:
        if f"{v}-phases" in archived:
            continue
        snapshot = await tree.read_planning("milestones", f"{v}-ROADMAP.md") or ""
        members: list[str] = []
        for m in PHASE_HEADING_RE.finditer(snapshot):
            for d in match_phase_dirs(phase_dirs, m.group(1)).matches:
                if d not in members:
                    members.append(d)
        milestones.append({"version": v, "name": names.get(v, ""), "phase_dirs": members})
    quick = await _quick_dirs(tree)
    target = next((v for v in versions if f"{v}-quick" not in archived), None) if quick else None
    stale: list[str] = []
    if isinstance(ctx.workspace, GitWorkspace):
        await run_command(ctx.workspace, "git fetch --prune")
        code, out = await run_command(ctx.workspace, "git branch -vv")
        if code == 0:
            for line in out.splitlines():
                if ": gone]" in line:
                    token = line.strip().split()[0] if line.strip() else ""
                    if token and token != "*" and token not in PROTECTED_BRANCHES:
                        stale.append(token)
    return {
        "milestones": milestones,
        "quick": quick,
        "quick_target": target,
        "quick_target_name": names.get(target or "", ""),
        "stale_branches": stale,
    }


def render_dry_run(plan: Mapping[str, Any]) -> str:
    """The cleanup summary of the ``show_dry_run`` step."""
    out = ["## Cleanup Summary", ""]
    for m in plan["milestones"]:
        if not m["phase_dirs"]:
            continue
        out += [f"### {m['version']} — {m['name']}".rstrip(" —"), "These phase directories will be archived:"]
        out += [f"- {d}/" for d in m["phase_dirs"]]
        out += ["", f"Destination: .planning/milestones/{m['version']}-phases/", ""]
    if plan["quick_target"]:
        t = plan["quick_target"]
        out += [
            f"### Quick tasks — bucket-all into {t}",
            f"{len(plan['quick'])} directories under .planning/quick/ will ALL be archived into this ONE milestone",
            f"({t} — {plan['quick_target_name']}), regardless of when each was actually completed.",
            "Quick tasks carry no on-disk record of which milestone they belong to, so this is",
            "a bucket-all, not a per-milestone split — unlike the phase archival above, which",
            "is derived per-milestone from each archived ROADMAP snapshot.",
            "",
            f"Destination: .planning/milestones/{t}-quick/",
            "",
        ]
    out += ["**Stale local branches (upstream gone):**", ""]
    out += [f"- {b}" for b in plan["stale_branches"]] or ["No stale local branches detected."]
    return "\n".join(out) + "\n"


def _nothing_to_clean(plan: Mapping[str, Any]) -> bool:
    return (
        not any(m["phase_dirs"] for m in plan["milestones"])
        and not plan["stale_branches"]
        and not plan["quick_target"]
    )


async def _cleanup_prepare(state: CompleteState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    if not state.get("cleanup", True):
        return {"_cleanup": None}
    plan = await cleanup_plan(runtime.context)
    if _nothing_to_clean(plan):
        emit(
            runtime,
            "cleanup",
            stage="cleanup",
            message="No phase directories found to archive. No stale local branches. No quick tasks to archive.",
        )
        return {"_cleanup": None}
    emit(runtime, "cleanup_dry_run", stage="cleanup", message=render_dry_run(plan))
    return {"_cleanup": plan}


def _cleanup_question(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Question | list[Question]:
    plan = state.get("_cleanup")
    if not plan:
        return []
    qs = [
        question(
            runtime.context,
            f"{_Q}.cleanup.proceed",
            data={"dry_run": render_dry_run(plan), "plan": plan},
            stage="cleanup",
        )
    ]
    return qs


def _after_cleanup_ask(state: Mapping[str, Any], qs: list[Question], answers: list[Answer]) -> dict[str, Any]:
    return {"_cleanup_ok": bool(qs) and answers[0].chose(qs[0].options[0].label)}


def _cleanup_quick_question(
    state: Mapping[str, Any], runtime: Runtime[GSDContext]
) -> Question | list[Question]:
    plan = state.get("_cleanup")
    if not plan or not state.get("_cleanup_ok") or not plan["quick_target"]:
        return []
    return question(
        runtime.context,
        f"{_Q}.cleanup.quick",
        {"count": len(plan["quick"]), "version": plan["quick_target"], "name": plan["quick_target_name"]},
        stage="cleanup",
    )


def _after_cleanup_quick(
    state: Mapping[str, Any], qs: list[Question], answers: list[Answer]
) -> dict[str, Any]:
    return {"_cleanup_quick": bool(qs) and answers[0].chose(qs[0].options[0].label)}


async def _cleanup_apply(state: CompleteState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The ``archive_phases``, ``archive_quick_tasks``, ``prune_local_branches`` and ``commit`` steps."""
    plan = state.get("_cleanup")
    if not plan or not state.get("_cleanup_ok"):
        return {}
    ctx = runtime.context
    tree = _tree(ctx)
    archived: list[str] = []
    for m in plan["milestones"]:
        for d in m["phase_dirs"]:
            await _move_tree(
                ctx.workspace, f"{tree.phases}/{d}", tree.path("milestones", f"{m['version']}-phases", d)
            )
            archived.append(f"{m['version']}: {d}")
    quick: list[str] = []
    if state.get("_cleanup_quick") and plan["quick_target"]:
        quick = await _archive_quick_tasks(tree, plan["quick_target"])
    pruned = 0
    for branch in plan["stale_branches"]:
        code, _ = await run_command(ctx.workspace, quote_args("git", "branch", "-D", branch))
        pruned += code == 0
    if isinstance(ctx.workspace, GitWorkspace) and (archived or quick):
        await run_command(ctx.workspace, "git add -u -- .planning/phases .planning/quick")
        await ctx.workspace.commit(
            "chore: archive phase directories from completed milestones",
            [".planning/milestones", ".planning/STATE.md"],
        )
    emit(
        runtime,
        "cleanup_done",
        stage="cleanup",
        message=f"Archived {len(archived)} phase directories, pruned {pruned} branches",
        quick=quick,
    )
    return {}


# -- the graph --------------------------------------------------------------------------------------------------
def build_complete_milestone_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    overrides: Overrides | None = None,
    name: str = "gsd_complete_milestone",
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Milestone completion (``complete-milestone.md``), with the cleanup of ``cleanup.md`` at its end.

    Input ``{version?, name?, mode?, cleanup?, learnings?}``; output ``{status, version, closeout_type,
    archive, tag}``.  Flow, in upstream's order: ``open_artifacts`` (the open-artifact audit; the person
    chooses Resolve / Acknowledge all / Cancel) → ``milestone:complete:pre`` → ``readiness`` (unverified
    phases, unchecked requirements and the scope confirmation each ask when they apply) → the quick-task
    archive question → ``release_map_before`` (``git.repo_tagging: per_repo`` only) → ``learnings`` (one
    ``Send`` per phase, when ``features.global_learnings`` or the input says so) → ``evolve`` (the PROJECT.md
    review, a role) → ``archive`` → ``reorganize`` (a role: ROADMAP.md, the safety commit, the REQUIREMENTS.md
    removal, the retrospective, STATE.md) → ``branches`` → ``tag`` → ``release_map_after`` →
    ``commit`` → ``milestone:complete:post`` → ``cleanup`` (dry run, then the person's approval).  Nothing is
    archived until every question before ``archive`` has been answered.  ``status`` ``cancelled`` means the
    person chose Resolve, Cancel or Abort; the files are untouched.
    """
    ov = dict(overrides or {})
    open_rule = _auto_rule(set())
    auto_ok = _auto_rule({f"{_Q}.complete.archive_quick", f"{_Q}.complete.branches"})

    async def init(state: CompleteState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        return await _open_artifacts(state, runtime)

    def route(next_node: str) -> Callable[[Mapping[str, Any]], str]:
        def go(state: Mapping[str, Any]) -> str:
            if state.get("status") == "blocked":
                return "blocked"
            if state.get("decision") in ("resolve", "cancel", "abort", "wait", "adjust", "verify", "audit"):
                return "cancelled"
            return next_node

        return go

    async def clear(state: CompleteState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        return {"decision": "proceed"}

    async def cancelled(state: CompleteState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        emit(runtime, "cancelled", stage="complete", message=str(state.get("decision")))
        return {"status": "cancelled"}

    async def blocked(state: CompleteState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        info = state.get("blocked")
        emit(runtime, "blocked", stage="complete", message=info.message if info else "")
        return {"status": "blocked"}

    async def finish(state: CompleteState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        return {"status": "completed"}

    learnings_graph = lazy_graph(ov.get("learnings"), lambda: build_extract_learnings_graph(store=store))

    async def learnings_one(item: LearningsSend, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        sub = ov.get("learnings")
        graph = learnings_graph()
        if callable(sub) and not hasattr(sub, "ainvoke"):
            await sub(item, runtime)
            return {"learnings_done": [str(item["phase"])]}
        await graph.ainvoke({"phase": item["phase"]}, context=runtime.context)
        return {"learnings_done": [str(item["phase"])]}

    evolve = _replace_node(
        ov, "evolve", agent_node(_evolve_spec, _evolve_task, output_key="evolve_result", stage="complete")
    )
    reorganize = _replace_node(
        ov, "reorganize", agent_node(_close_spec, _close_task, output_key="close_result", stage="complete")
    )
    release_before = agent_node(
        _release_spec, _release_task("1"), output_key="release_result", stage="complete"
    )
    release_after = agent_node(
        _release_spec, _release_task("2"), output_key="release_result", stage="complete"
    )

    async def release_gate(state: CompleteState, runtime: Runtime[GSDContext]) -> str:
        return "release_map_before" if await _per_repo(runtime.context) else "learnings_gate"

    async def release_gate_after(state: CompleteState, runtime: Runtime[GSDContext]) -> str:
        return "release_map_after" if await _per_repo(runtime.context) else "commit"

    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        CompleteState, context_schema=GSDContext, input_schema=CompleteInput, output_schema=CompleteOutput
    )
    add_code_node(builder, "init", init)
    add_any(
        builder,
        "open_artifacts",
        ask_node(_open_artifacts_question, rules=[open_rule], then=_after_open_artifacts),
    )
    add_code_node(builder, "acknowledge", _acknowledge)
    add_code_node(builder, "readiness", _readiness)
    add_any(
        builder,
        "ask_unverified",
        ask_node(_unverified_question, then=_after_options(("proceed", "verify", "abort"))),
    )
    add_any(
        builder,
        "ask_requirements",
        ask_node(_requirements_question, then=_after_options(("proceed", "audit", "abort"), known_gaps=True)),
    )
    add_code_node(builder, "scope_gate", _scope_gate)
    add_any(builder, "confirm_scope", ask_node(_scope_question, rules=[_auto_rule(set())], then=_after_scope))
    add_code_node(builder, "prepare_quick", _prepare_quick)
    add_any(builder, "ask_quick", ask_node(_quick_question, rules=[auto_ok], then=_after_quick))
    add_any(
        builder, "release_map_before", replaceable("release_map_before", release_before), retry_policy=None
    )
    add_any(builder, "learnings_gate", lambda state: {})
    add_any(builder, "learnings_one", learnings_one, retry_policy=None)
    add_any(builder, "evolve", replaceable("evolve", evolve), retry_policy=None)
    add_code_node(builder, "archive", _archive)
    add_any(builder, "reorganize", replaceable("reorganize", reorganize), retry_policy=None)
    add_code_node(builder, "branches_prepare", _branches_prepare)
    add_any(builder, "ask_branches", ask_node(_branches_question, rules=[auto_ok], then=_after_branches))
    add_code_node(builder, "branches_apply", _branches_apply)
    add_code_node(builder, "tag", _tag)
    add_any(builder, "ask_push_tag", ask_node(_push_tag_question, then=_push_tag))
    add_code_node(builder, "push_tag", _push_tag_apply)
    add_any(builder, "release_map_after", replaceable("release_map_after", release_after), retry_policy=None)
    add_code_node(builder, "commit", _commit_milestone)
    add_code_node(builder, "cleanup_prepare", _cleanup_prepare)
    add_any(builder, "ask_cleanup", ask_node(_cleanup_question, then=_after_cleanup_ask))
    add_any(builder, "ask_cleanup_quick", ask_node(_cleanup_quick_question, then=_after_cleanup_quick))
    add_code_node(builder, "cleanup_apply", _cleanup_apply)
    add_any(builder, "clear", clear)
    add_any(builder, "finish", finish)
    add_any(builder, "cancelled", cancelled)
    add_any(builder, "blocked", blocked)

    builder.add_edge(START, "init")
    builder.add_conditional_edges("init", route("open_artifacts"), ["open_artifacts", "blocked", "cancelled"])
    builder.add_conditional_edges(
        "open_artifacts",
        lambda s: {"acknowledge": "acknowledge", "proceed": "pre"}.get(s.get("decision", ""), "cancelled"),
        ["acknowledge", "pre", "cancelled"],
    )
    builder.add_conditional_edges("acknowledge", route("pre"), ["pre", "blocked"])
    add_any(builder, "pre", clear)
    add_hook_point(builder, "milestone:complete:pre", stage="complete", source="pre", next_node="readiness")
    builder.add_edge("readiness", "ask_unverified")
    builder.add_conditional_edges(
        "ask_unverified", route("ask_requirements"), ["ask_requirements", "cancelled"]
    )
    builder.add_conditional_edges("ask_requirements", route("scope_gate"), ["scope_gate", "cancelled"])
    builder.add_edge("scope_gate", "confirm_scope")
    builder.add_conditional_edges("confirm_scope", route("prepare_quick"), ["prepare_quick", "cancelled"])
    builder.add_edge("prepare_quick", "ask_quick")
    builder.add_conditional_edges("ask_quick", release_gate, ["release_map_before", "learnings_gate"])
    builder.add_edge("release_map_before", "learnings_gate")
    builder.add_conditional_edges("learnings_gate", _learnings_router, ["learnings_one", "evolve"])
    builder.add_edge("learnings_one", "evolve")
    builder.add_edge("evolve", "archive")
    builder.add_conditional_edges("archive", route("reorganize"), ["reorganize", "blocked"])
    builder.add_edge("reorganize", "branches_prepare")
    builder.add_edge("branches_prepare", "ask_branches")
    builder.add_edge("ask_branches", "branches_apply")
    builder.add_conditional_edges("branches_apply", route("tag"), ["tag", "blocked"])
    builder.add_conditional_edges("tag", route("ask_push_tag"), ["ask_push_tag", "blocked"])
    builder.add_edge("ask_push_tag", "push_tag")
    builder.add_conditional_edges("push_tag", release_gate_after, ["release_map_after", "commit"])
    builder.add_edge("release_map_after", "commit")
    add_hook_point(
        builder,
        "milestone:complete:post",
        stage="complete",
        source="commit",
        next_node="cleanup_prepare",
        blocked_node=None,
    )
    builder.add_edge("cleanup_prepare", "ask_cleanup")
    builder.add_edge("ask_cleanup", "ask_cleanup_quick")
    builder.add_edge("ask_cleanup_quick", "cleanup_apply")
    builder.add_edge("cleanup_apply", "finish")
    builder.add_edge("finish", END)
    builder.add_edge("cancelled", END)
    builder.add_edge("blocked", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


__all__ = [
    "ORCHESTRATOR",
    "add_any",
    "Overrides",
    "PROTECTED_BRANCHES",
    "AuditInput",
    "AuditOutput",
    "AuditState",
    "CompleteInput",
    "CompleteOutput",
    "CompleteState",
    "LearningsInput",
    "LearningsOutput",
    "TransitionInput",
    "TransitionOutput",
    "TransitionState",
    "acknowledge_commands",
    "annotate_milestone_entry",
    "append_deferred_items",
    "audit_open",
    "audit_path",
    "build_audit_milestone_graph",
    "build_complete_milestone_graph",
    "build_extract_learnings_graph",
    "build_transition_graph",
    "cleanup_plan",
    "glued_model",
    "milestone_info",
    "milestone_phase_dirs",
    "question",
    "quote_args",
    "render_dry_run",
    "render_inputs",
    "run_command",
    "tag_message",
]
