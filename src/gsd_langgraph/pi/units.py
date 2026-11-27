"""The units of the gsd-pi auto loop as graphs (one compiled graph per unit type).

Every carried unit prompt is one unit: its graph renders the prompt with the values upstream
computes (:mod:`gsd_langgraph.pi.prompts`), runs one agent with ``system.md`` and the unit's tools,
and returns the row operations of its ``gsd_*`` tool calls under ``rows``.  The hook points
``unit:<type>:pre`` and ``unit:<type>:post`` surround the unit.

Kinds of unit:

* **agent units** run one agent (research, planning, execution, closeout, UAT, reassessment,
  replans, triage, override rewrites, headless discussion);
* **conversational units** (``discuss``, ``discuss-milestone``, ``discuss-project``,
  ``discuss-requirements``, ``discuss-slice``, ``guided-research-slice``) run as the core's
  :func:`~gsd_langgraph.agents.conversation_graph`: each plain-text turn is relayed to the person,
  the unit ends when its artefacts exist, and the two recoveries of ``guided-unit-completion.ts``
  (ready phrase without files, announced intent without a tool call; caps of 2) nudge the model;
* **fan-out units** send one child per item with ``Send``: ``gate-evaluate`` (a ``tester`` per
  pending gate), ``parallel-research-slices`` (the research-slice unit per ready slice, one retry,
  then a BLOCKER research), ``reactive-execute`` (execute-task per selected task, each in the
  workspace its key isolates), ``research-project`` (a ``scout`` per research dimension, one retry,
  then a BLOCKER file) and ``validate-milestone`` (three reviewers, then the synthesis unit that
  owns MV01-MV04).  A ``Send`` carries keys, never a workspace object.

:func:`build_unit_graph` returns any unit as a graph for callers that drive dispatch themselves.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal, TypedDict, get_args

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Send

from gsd_langgraph.agents import AgentSpec, Recovery, conversation_graph, invoke_agent, last_ai_text
from gsd_langgraph.context import GSDContext
from gsd_langgraph.core.nodes import add_hook_point, hook_point
from gsd_langgraph.core.state import AnsweredQuestion
from gsd_langgraph.pi import paths
from gsd_langgraph.pi.agent import FILE_TOOLS, unit_catalog, unit_system_prompt
from gsd_langgraph.pi.checks import verify_unit_artifacts
from gsd_langgraph.pi.literals import lit
from gsd_langgraph.pi.prompts import (
    PromptInputs,
    apply_language_directive,
    build_discuss,
    build_discuss_headless,
    build_prompt,
    build_validate_milestone,
    reviewer_prompt,
    scout_dimension_prompt,
    workflow_dispatch,
)
from gsd_langgraph.pi.prompts import gate_child as gate_child_prompt
from gsd_langgraph.pi.render import write_projection
from gsd_langgraph.pi.state import (
    PiRows,
    PiState,
    RowOp,
    UnitRequest,
    add,
    apply_ops,
    artifact_key,
    ops_from_messages,
    patch,
    put,
    set_meta,
)
from gsd_langgraph.pi.tools import ToolScope, call_tool, gsd_tools
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.workspace.protocol import Workspace

PiUnit = Literal[
    "discuss",
    "discuss-headless",
    "discuss-milestone",
    "discuss-project",
    "discuss-requirements",
    "discuss-slice",
    "guided-research-slice",
    "research-project",
    "research-milestone",
    "plan-milestone",
    "research-slice",
    "parallel-research-slices",
    "plan-slice",
    "refine-slice",
    "gate-evaluate",
    "execute-task",
    "reactive-execute",
    "replan-slice",
    "replan-task",
    "complete-slice",
    "run-uat",
    "reassess-roadmap",
    "validate-milestone",
    "complete-milestone",
    "rewrite-docs",
    "triage-captures",
]
"""Every unit type of the auto loop (upstream's unit types; ``discuss`` and ``discuss-headless`` start a project)."""

UNIT_TYPES: tuple[str, ...] = get_args(PiUnit)
CONVERSATIONAL: frozenset[str] = frozenset(
    {
        "discuss",
        "discuss-milestone",
        "discuss-project",
        "discuss-requirements",
        "discuss-slice",
        "guided-research-slice",
    }
)
FAN_OUT: frozenset[str] = frozenset(
    {
        "gate-evaluate",
        "parallel-research-slices",
        "reactive-execute",
        "research-project",
        "validate-milestone",
    }
)

_STATUS = ("gsd_milestone_status",)
_MEMORY = ("memory_query", "capture_thought", "gsd_capture_thought")
_DISCUSS = (
    "gsd_summary_save",
    "gsd_requirement_save",
    "gsd_requirement_update",
    "gsd_decision_save",
    "gsd_plan_milestone",
    "gsd_milestone_generate_id",
    "gsd_milestone_set_dependencies",
    "gsd_checkpoint_save",
    "gsd_research_decision_save",
    "gsd_project_snapshot",
    *_STATUS,
)
UNIT_TOOLS: dict[str, tuple[str, ...]] = {
    "discuss": _DISCUSS,
    "discuss-headless": _DISCUSS,
    "discuss-milestone": (
        "gsd_summary_save",
        "gsd_decision_save",
        "gsd_requirement_save",
        "gsd_requirement_update",
        *_STATUS,
    ),
    "discuss-project": ("gsd_summary_save", "gsd_research_decision_save", "gsd_project_snapshot"),
    "discuss-requirements": (
        "gsd_requirement_save",
        "gsd_requirement_update",
        "gsd_summary_save",
        "gsd_research_decision_save",
    ),
    "discuss-slice": ("gsd_summary_save", *_STATUS),
    "guided-research-slice": ("gsd_summary_save", *_MEMORY),
    "research-milestone": ("gsd_summary_save", *_MEMORY, *_STATUS),
    "plan-milestone": (
        "gsd_plan_milestone",
        "gsd_plan_slice",
        "gsd_plan_task",
        "gsd_decision_save",
        *_MEMORY,
        *_STATUS,
    ),
    "research-slice": ("gsd_summary_save", *_MEMORY, *_STATUS),
    "plan-slice": (
        "gsd_plan_slice",
        "gsd_plan_task",
        "gsd_reassess_roadmap",
        "gsd_decision_save",
        *_MEMORY,
        *_STATUS,
    ),
    "refine-slice": ("gsd_plan_slice", "gsd_plan_task", "gsd_decision_save", *_MEMORY, *_STATUS),
    "execute-task": (
        "gsd_task_complete",
        "gsd_exec",
        "gsd_exec_search",
        "gsd_resume",
        "gsd_decision_save",
        *_MEMORY,
    ),
    "replan-slice": ("gsd_replan_slice", *_STATUS),
    "replan-task": ("gsd_replan_task",),
    "complete-slice": (
        "gsd_slice_complete",
        "gsd_task_reopen",
        "gsd_replan_slice",
        "gsd_requirement_update",
        "gsd_summary_save",
        "gsd_exec",
        *_MEMORY,
        *_STATUS,
    ),
    "run-uat": ("gsd_uat_exec", "gsd_uat_result_save", "gsd_exec"),
    "reassess-roadmap": ("gsd_reassess_roadmap", *_STATUS),
    "validate-milestone": ("gsd_validate_milestone", "gsd_reassess_roadmap", *_STATUS),
    "complete-milestone": (
        "gsd_complete_milestone",
        "gsd_requirement_update",
        "gsd_summary_save",
        *_MEMORY,
        *_STATUS,
    ),
    "rewrite-docs": (
        "gsd_plan_task",
        "gsd_plan_slice",
        "gsd_decision_save",
        "gsd_requirement_update",
        "gsd_summary_save",
    ),
    "triage-captures": ("gsd_capture_resolve",),
    "tester": ("gsd_save_gate_result",),
}
"""The ``gsd_*`` surface of each unit: the tools its prompt names (upstream scopes workflow tools per unit)."""

# Upstream's model keys: the unit type, or the subagent name for children.
_SUBAGENT_TOOLS = {
    "scout": ("read", "grep", "find", "ls", "bash"),
    "reviewer": ("read", "grep", "find", "ls", "bash"),
    "tester": FILE_TOOLS,
}
# guided-unit-completion.ts:21-39
MAX_READY_REJECTS = 2
MAX_EMPTY_TURN_RETRIES = 2
READY_PHRASE_RE = re.compile(r"\bMilestone\s+M\d{3}[A-Z0-9-]*\s+ready\.?", re.IGNORECASE)
COMMIT_INTENT_RE = re.compile(
    r"\b(?:I['’]ll|I will|Next,? I['’]ll|Now I['’]ll|Let me|I['’]m going to|I am going to)\s+(?:now\s+)?"
    r"(?:write|create|call|invoke|update|add|run|execute|generate|produce|emit|compose|implement|save|apply|commit)\b",
    re.IGNORECASE,
)
_DIMENSIONS = ("stack", "features", "architecture", "pitfalls")
_REVIEWERS = (
    ("a", "A", "Requirements Coverage"),
    ("b", "B", "Cross-Slice Integration"),
    ("c", "C", "Assessment & Acceptance Criteria"),
)


class UnitInput(TypedDict, total=False):
    """Input of a unit graph: the rows and the unit the dispatch table selected."""

    rows: PiRows
    unit: UnitRequest
    spec: str
    vision: str


class UnitOutput(TypedDict, total=False):
    """Output of a unit graph: the rows after the unit, its outcome and the questions it asked."""

    rows: PiRows
    unit_outcome: dict[str, Any]
    answers: list[AnsweredQuestion]


# ---------------------------------------------------------------------------------- helpers
def _glue(ctx: GSDContext, key: str, **values: str) -> str:
    text = str(ctx.prompts.data("glue/pi.toml")[key]["text"])
    for name, value in values.items():
        text = text.replace("{{" + name + "}}", value)
    return text


def assembled(ctx: GSDContext, blocks: Sequence[tuple[str, str]]) -> str:
    """The glue line that introduces assembled inputs, then each labelled block."""
    body = "\n\n".join(f"### {label}\n\n{text.strip()}" for label, text in blocks if text and text.strip())
    return f"{_glue(ctx, 'inputs_intro')}\n\n{body}" if body else ""


def working_directory(workspace: Workspace) -> str:
    """The display path of a workspace root (``{{workingDirectory}}``)."""
    root = getattr(workspace, "root", None)
    return str(root).replace("\\", "/") if root is not None else "."


async def _inputs(
    state: Mapping[str, Any],
    runtime: Runtime[GSDContext],
    workspace: Workspace,
    unit: UnitRequest | None = None,
    *,
    structured: bool = False,
) -> PromptInputs:
    ctx = runtime.context
    config = await ctx.gsd_pi_config()
    request = unit or state["unit"]
    return PromptInputs(
        rows=state.get("rows") or PiRows(),
        unit=request,
        prompts=ctx.prompts,
        config=config,
        workspace=workspace,
        catalog=await unit_catalog(ctx, workspace),
        context_window=config.context_window_override or ctx.limits.context_window,
        structured_questions=structured,
        working_directory=working_directory(workspace),
        gsd_tools=UNIT_TOOLS.get(request.unit_type, ()),
    )


async def _language(runtime: Runtime[GSDContext]) -> str | None:
    config = await runtime.context.gsd_pi_config()
    return config.language or runtime.context.language


MAX_RECOVERY_CHARS = 50_000
"""``MAX_RECOVERY_CHARS`` (``auto/types.ts:24``): the cap of a retry's failure context."""


def retry_prompt(prompts: PromptRegistry, unit: UnitRequest, prompt: str) -> str:
    """The prompt of a unit sent back with a stored failure context (``auto/unit-phase.ts:288-301``).

    ``unit.params["retry"]`` holds ``failureContext`` and ``attempt``, as upstream's
    ``pendingVerificationRetry`` does; without it the prompt is unchanged.
    """
    retry = unit.params.get("retry")
    if not isinstance(retry, Mapping) or not retry.get("failureContext"):
        return prompt
    context = str(retry["failureContext"])
    capped = (
        context[:MAX_RECOVERY_CHARS] + lit(prompts, "retry.truncated")
        if len(context) > MAX_RECOVERY_CHARS
        else context
    )
    guidance = (
        "".join(lit(prompts, f"retry.defective_verify.{n}") for n in range(1, 5))
        if unit.unit_type == "execute-task"
        else ""
    )
    return lit(prompts, "retry.verification_failed", retry.get("attempt", 1), guidance, capped, prompt)


async def _agent(
    state: Mapping[str, Any],
    runtime: Runtime[GSDContext],
    *,
    unit_type: str,
    prompt: str,
    workspace: Workspace,
    surface: str | None = None,
    role: str = "pi/prompts/system",
    model_role: str | None = None,
    file_tools: Sequence[str] = (*FILE_TOOLS, "subagent"),
    unit: UnitRequest | None = None,
) -> tuple[list[RowOp], str, Any, int]:
    """Run one agent for a unit or a child; returns its row operations, its last text, a limit and its tool-call count."""
    ctx = runtime.context
    rows: PiRows = state.get("rows") or PiRows()
    unit = unit or state.get("unit")
    config = await ctx.gsd_pi_config()
    scope = ToolScope(
        workspace=workspace,
        prompts=ctx.prompts,
        config=config,
        base_rows=rows,
        unit_type=unit_type,
        milestone=unit.milestone if unit else None,
        slice=unit.slice if unit else None,
        task=unit.task if unit else None,
        command_timeout=ctx.limits.command_timeout,
    )
    tools = gsd_tools(UNIT_TOOLS.get(surface or unit_type, ()), scope)
    catalog = await unit_catalog(ctx, workspace)
    contributions = (state.get("contributions") or {}).get(f"pi:{unit_type}", ())
    if role == "pi/prompts/system":
        system = await unit_system_prompt(
            ctx.prompts,
            catalog,
            unit_type,
            [t.name for t in tools],
            contributions=contributions,
            workspace=workspace,
            config=config,
            instruction_file=(await ctx.gsd_config()).instruction_file,
            working_directory=working_directory(workspace),
        )
    else:
        system = ctx.prompts.role(role).body.strip() + "\n"
    name = model_role or f"pi:{unit_type}"
    run = await invoke_agent(
        AgentSpec(role=role, tools=tuple(file_tools), model_role=name),
        prompt,
        runtime,
        workspace=workspace,
        extra_tools=tools,
        stage=f"pi:{unit_type}",
        phase=unit.unit_id if unit else None,
        system_prompt=system,
        catalog=catalog,
        name=name,
    )
    tool_calls = sum(len(m.tool_calls) for m in run.messages if isinstance(m, AIMessage))
    return ops_from_messages(run.messages), last_ai_text(run.messages), run.limit, tool_calls


def _outcome(unit: UnitRequest, text: str, limit: Any = None, **extra: Any) -> dict[str, Any]:
    out = {"unit_type": unit.unit_type, "unit_id": unit.unit_id, "text": text}
    if limit is not None:
        out["limit"] = limit.limit
    out.update(extra)
    return out


def _with_hooks(builder: StateGraph[Any, Any, Any, Any], unit_type: str, first: str, last: str) -> None:
    """``START → unit:<type>:pre → first … last → unit:<type>:post → END``."""
    builder.add_node("start", _noop)
    builder.add_node("finish", _noop)
    builder.add_node("blocked", _blocked)
    builder.add_edge(START, "start")
    add_hook_point(builder, f"unit:{unit_type}:pre", stage=f"pi:{unit_type}", source="start", next_node=first)
    add_hook_point(
        builder, f"unit:{unit_type}:post", stage=f"pi:{unit_type}", source=last, next_node="finish"
    )
    builder.add_edge("finish", END)
    builder.add_edge("blocked", END)


async def _noop(state: PiState) -> dict[str, Any]:
    return {}


async def _blocked(state: PiState) -> dict[str, Any]:
    info = state.get("blocked")
    unit = state.get("unit")
    return {
        "unit_outcome": {
            **(state.get("unit_outcome") or {}),
            "unit_type": unit.unit_type if unit else "",
            "unit_id": unit.unit_id if unit else "",
            "blocked": info.model_dump() if info is not None else {},
        }
    }


def _builder() -> StateGraph[Any, Any, Any, Any]:
    return StateGraph(PiState, context_schema=GSDContext, input_schema=UnitInput, output_schema=UnitOutput)


# ---------------------------------------------------------------------------------- agent units
def _agent_unit(unit_type: str) -> Any:
    async def run(state: PiState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        unit: UnitRequest = state["unit"]
        ws = runtime.context.workspace
        inp = await _inputs(state, runtime, ws)
        if unit_type == "discuss-headless":
            prompt = await build_discuss_headless(inp, unit.params.get("spec") or state.get("spec", ""))
            prompt = apply_language_directive(
                workflow_dispatch(runtime.context.prompts, prompt),
                await _language(runtime),
                runtime.context.prompts,
            )
        else:
            prompt = await build_prompt(inp, await _language(runtime))
        prompt = retry_prompt(runtime.context.prompts, unit, prompt)
        ops, text, limit, calls = await _agent(
            state, runtime, unit_type=unit_type, prompt=prompt, workspace=ws
        )
        return {"rows": ops, "unit_outcome": _outcome(unit, text, limit, tool_calls=calls)}

    run.__name__ = f"run_{unit_type.replace('-', '_')}"
    return run


def _single_graph(
    unit_type: str, checkpointer: Any, name: str | None
) -> CompiledStateGraph[Any, Any, Any, Any]:
    builder = _builder()
    builder.add_node("run", _agent_unit(unit_type), retry_policy=None)
    _with_hooks(builder, unit_type, "run", "run")
    return builder.compile(checkpointer=checkpointer, name=name or f"pi:{unit_type}")


# ---------------------------------------------------------------------------- conversational units
def _recovery_text(ctx: GSDContext, key: str) -> str:
    return str(ctx.prompts.data("pi/recoveries.toml")[key]["text"])


def _ready_recovery(base_rows: PiRows, mid: str) -> Recovery:
    """``maybeHandleReadyPhraseWithoutFiles``: the ready phrase before CONTEXT and ROADMAP exist."""

    async def check(state: Mapping[str, Any], runtime: Runtime[GSDContext], attempt: int) -> str | None:
        text = str(state.get("last_text") or "")
        if not READY_PHRASE_RE.search(text):
            return None
        rows = apply_ops(base_rows, ops_from_messages(list(state.get("messages") or [])))
        if rows.has_artifact(mid, None, "CONTEXT") or rows.milestone_slices(mid):
            return None
        ctx = runtime.context

        def r(key: str) -> str:
            return _recovery_text(ctx, key)

        return (
            f"{r('ready_reject.nudge.1')}{mid}{r('ready_reject.nudge.2')}{paths.milestone_file(mid, 'CONTEXT')}"
            f"{r('ready_reject.nudge.3')}{paths.milestone_file(mid, 'ROADMAP')}{r('ready_reject.nudge.4')}"
            f"{attempt}/{MAX_READY_REJECTS}{r('ready_reject.nudge.5')}{r('ready_reject.nudge.6')}"
        )

    return Recovery(
        name="ready-phrase",
        check=check,
        cap=MAX_READY_REJECTS,
        on_exhausted="stop",
        stop_message=f'Milestone {mid}: LLM signaled "ready" {MAX_READY_REJECTS + 1} times without writing files.',
    )


def _empty_turn_recovery() -> Recovery:
    """``maybeHandleEmptyIntentTurn``: a turn that announces an action without calling a tool (system-started units only)."""

    async def check(state: Mapping[str, Any], runtime: Runtime[GSDContext], attempt: int) -> str | None:
        if not state.get("system_started"):
            return None
        if state.get("last_had_tools"):
            return None
        text = str(state.get("last_text") or "").strip()
        if not text or READY_PHRASE_RE.search(text) or re.search(r"\?(?:\s|$)", text):
            return None
        if not COMMIT_INTENT_RE.search(text):
            return None
        return f"{_recovery_text(runtime.context, 'empty_turn.nudge.1')}{attempt}/{MAX_EMPTY_TURN_RETRIES}."

    return Recovery(
        name="empty-turn",
        check=check,
        cap=MAX_EMPTY_TURN_RETRIES,
        on_exhausted="relay",
        reset_on_tool_use=True,
    )


def _conversation_unit(unit_type: str) -> Any:
    async def converse(state: PiState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        ctx = runtime.context
        unit: UnitRequest = state["unit"]
        rows: PiRows = state.get("rows") or PiRows()
        config = await ctx.gsd_pi_config()
        chat_mode = str(dict(config.discussion).get("question_mode", "")) == "chat"
        structured = not chat_mode
        inp = await _inputs(state, runtime, ctx.workspace, structured=structured)
        vision = ""
        if unit_type == "discuss":
            prompt = await build_discuss(inp)
            prompt = workflow_dispatch(ctx.prompts, prompt)
            prompt = apply_language_directive(prompt, await _language(runtime), ctx.prompts)
            vision = str(state.get("vision", "") or unit.params.get("vision", ""))
        else:
            prompt = await build_prompt(inp, await _language(runtime))
        scope = ToolScope(
            workspace=ctx.workspace,
            prompts=ctx.prompts,
            config=config,
            base_rows=rows,
            unit_type=unit_type,
            milestone=unit.milestone,
            slice=unit.slice,
            command_timeout=ctx.limits.command_timeout,
        )
        tools = gsd_tools(UNIT_TOOLS.get(unit_type, ()), scope)
        catalog = await unit_catalog(ctx, ctx.workspace)
        system = await unit_system_prompt(
            ctx.prompts,
            catalog,
            unit_type,
            [t.name for t in tools],
            contributions=(state.get("contributions") or {}).get(f"pi:{unit_type}", ()),
            workspace=ctx.workspace,
            config=config,
            instruction_file=(await ctx.gsd_config()).instruction_file,
            working_directory=working_directory(ctx.workspace),
        )
        file_tools = (*FILE_TOOLS, "subagent", *(("ask_user_questions",) if structured else ()))
        spec = AgentSpec(role=f"pi/units/{unit_type}", tools=file_tools, model_role=f"pi:{unit_type}")

        async def done(conv: Mapping[str, Any], _ctx: GSDContext) -> bool:
            after = apply_ops(rows, ops_from_messages(list(conv.get("messages") or [])))
            return not verify_unit_artifacts(unit, after)

        recoveries: list[Recovery] = [_empty_turn_recovery()]
        if unit_type == "discuss" and unit.milestone:
            recoveries.insert(0, _ready_recovery(rows, unit.milestone))
        graph = conversation_graph(
            spec,
            done=done,
            recoveries=recoveries,
            extra_tools=lambda _s, _r: tools,
            name=f"pi:{unit_type}:conversation",
            system_prompt=system,
            catalog=catalog,
        )
        # Invoked inside this node, the conversation is a namespaced subgraph of the run: it inherits the
        # checkpointer, so a person's answer resumes it at the relay that asked.
        # A vision the caller supplies is the person's first message: the answer to the prompt's opening question.
        start: dict[str, Any] = (
            {"messages": [HumanMessage(content=prompt), HumanMessage(content=vision)], "system_started": True}
            if vision
            else {"task": prompt, "system_started": True}
        )
        out = await graph.ainvoke(start, context=ctx)
        messages: list[BaseMessage] = list(out.get("messages") or [])
        text = last_ai_text(messages)
        return {
            "rows": ops_from_messages(messages),
            "answers": list(out.get("answers") or []),
            "unit_outcome": _outcome(
                unit, text, status=out.get("status"), stop_reason=out.get("stop_reason", "")
            ),
        }

    converse.__name__ = f"converse_{unit_type.replace('-', '_')}"
    return converse


def _conversation_graph(
    unit_type: str, checkpointer: Any, name: str | None
) -> CompiledStateGraph[Any, Any, Any, Any]:
    builder = _builder()
    builder.add_node("converse", _conversation_unit(unit_type), retry_policy=None)
    _with_hooks(builder, unit_type, "converse", "converse")
    return builder.compile(checkpointer=checkpointer, name=name or f"pi:{unit_type}")


# ------------------------------------------------------------------------------------ fan-outs
async def gate_fanout(state: PiState) -> dict[str, Any]:
    """Nothing to compute: the edge after this node sends one ``tester`` per pending gate."""
    return {}


def _gate_sends(state: PiState) -> list[Send]:
    unit: UnitRequest = state["unit"]
    return [
        Send("gate_child", {"rows": state.get("rows"), "unit": unit, "child": {"gate": g}})
        for g in unit.params.get("gates", [])
    ]


async def gate_child_node(state: PiState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """One gate's ``tester`` with ``gsd_save_gate_result`` (the per-gate prompt of ``buildGateEvaluatePrompt``)."""
    ctx = runtime.context
    unit: UnitRequest = state["unit"]
    gid = state["child"]["gate"]
    inp = await _inputs(state, runtime, ctx.workspace)
    prompt = apply_language_directive(
        gate_child_prompt(inp, gid), await _language(runtime), runtime.context.prompts
    )
    ops, _text, _limit, _calls = await _agent(
        state,
        runtime,
        unit_type="gate-evaluate",
        prompt=prompt,
        workspace=ctx.workspace,
        surface="tester",
        role="pi/agents/tester",
        model_role="pi:tester",
        file_tools=_SUBAGENT_TOOLS["tester"],
        unit=unit,
    )
    return {"rows": ops}


gate_child = gate_child_node  # the name the manifest notes cite


async def research_child(state: PiState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """One slice of ``parallel-research-slices``: the research-slice unit for that slice."""
    ctx = runtime.context
    parent: UnitRequest = state["unit"]
    sid = state["child"]["slice"]
    unit = UnitRequest(
        unit_type="research-slice", unit_id=f"{parent.milestone}/{sid}", milestone=parent.milestone, slice=sid
    )
    inp = await _inputs(state, runtime, ctx.workspace, unit)
    prompt = await build_prompt(inp, await _language(runtime))
    ops, _text, _limit, _calls = await _agent(
        state,
        runtime,
        unit_type="research-slice",
        prompt=prompt,
        workspace=ctx.workspace,
        model_role="pi:research-slice",
        unit=unit,
    )
    return {"rows": ops}


def _research_sends(state: PiState) -> list[Send]:
    unit: UnitRequest = state["unit"]
    rows: PiRows = state.get("rows") or PiRows()
    todo = [s for s in unit.params.get("slices", []) if not rows.has_artifact(unit.milestone, s, "RESEARCH")]
    return [Send("research_child", {"rows": rows, "unit": unit, "child": {"slice": s}}) for s in todo]


async def research_retry(state: PiState) -> dict[str, Any]:
    """After the first round: the slices still without research are sent once more."""
    return {"round": 1}


async def research_join(state: PiState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """A slice that failed twice gets a RESEARCH with a ``## BLOCKER`` section (parallel-research-slices.md:24-28)."""
    unit: UnitRequest = state["unit"]
    rows: PiRows = state.get("rows") or PiRows()
    ops: list[RowOp] = []
    blocked = []
    for sid in unit.params.get("slices", []):
        if rows.has_artifact(unit.milestone, sid, "RESEARCH"):
            continue
        blocked.append(sid)
        mid = unit.milestone or ""
        content = f"# {sid} Research\n\n## BLOCKER\n\nThe research subagent for {mid}/{sid} failed to save its RESEARCH twice.\n"
        ops.append(
            put(
                "artifacts",
                artifact_key(mid, sid, None, "RESEARCH"),
                {
                    "milestone_id": mid,
                    "slice_id": sid,
                    "artifact_type": "RESEARCH",
                    "path": paths.slice_file(mid, sid, "RESEARCH"),
                    "content": content,
                },
            )
        )
    if ops:
        await write_projection(
            runtime.context.workspace, rows, apply_ops(rows, ops), prompts=runtime.context.prompts
        )
    return {"rows": ops, "unit_outcome": _outcome(unit, "", blockers=blocked)}


async def reactive_child(state: PiState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """One task of ``reactive-execute``: execute-task in the workspace its key isolates (idempotent per key).

    The task has execute-task's points in its own workspace: the contributions and steps of
    ``unit:execute-task:pre``, then the agent, then the hooks of ``unit:execute-task:post``, whose
    retry gate sends the task back as it does after an execute-task unit.  Then its work is
    committed in that workspace with the loop's message, unless a step replaces ``pi_commit``, so
    that the integration carries it.  What the task ended with is kept in ``reviews`` under its id.
    """
    ctx = runtime.context
    parent: UnitRequest = state["unit"]
    tid = state["child"]["task"]
    key = state["child"]["workspace_key"]
    ws = await ctx.workspaces.isolate(ctx.workspace, key)
    unit = UnitRequest(
        unit_type="execute-task",
        unit_id=f"{parent.milestone}/{parent.slice}/{tid}",
        milestone=parent.milestone,
        slice=parent.slice,
        task=tid,
    )
    hooks_runtime = runtime.override(context=ctx.with_workspace(ws))
    rows: PiRows = state.get("rows") or PiRows()
    report: dict[str, Any] = {"workspace_key": key}
    stage = "pi:execute-task"
    pre = await hook_point("unit:execute-task:pre", stage=stage)({**state, "unit": unit}, hooks_runtime)
    reports = list(pre["hook_reports"])
    if pre["blocked"] is not None:
        report["blocked"] = pre["blocked"].model_dump()
        return {"reviews": {tid: report}, "hook_reports": reports}
    inp = await _inputs(state, runtime, ws, unit)
    prompt = await build_prompt(inp, await _language(runtime))
    ops, _text, _limit, _calls = await _agent(
        {**state, "contributions": pre["contributions"]},
        runtime,
        unit_type="execute-task",
        prompt=prompt,
        workspace=ws,
        model_role="pi:execute-task",
        unit=unit,
    )
    after = apply_ops(rows, ops)
    post = await hook_point("unit:execute-task:post", stage=stage)(
        {**state, "unit": unit, "rows": after}, hooks_runtime
    )
    reports += post["hook_reports"]
    if post["blocked"] is not None:
        handed_back = await _caller_retry(runtime, unit, after, post["blocked"])
        if handed_back is None:
            report["blocked"] = post["blocked"].model_dump()
        elif "stop" in handed_back:
            report["stop"] = handed_back["stop"]
        else:
            ops += handed_back["rows"]
            report["retry"] = True
    committed = await _commit_isolated(runtime, unit, after, ws)
    if committed is not None:
        ops += committed["rows"]
        report.update({k: v for k, v in committed.items() if k != "rows"})
    return {"rows": ops, "reviews": {tid: report}, "hook_reports": reports}


async def _caller_retry(
    runtime: Runtime[GSDContext], unit: UnitRequest, rows: PiRows, blocked: Any
) -> dict[str, Any] | None:
    """A retry gate's block on a reactive task: the hand-back of the post-unit step, or ``None`` (a pause).

    ``{"rows": ops}`` sends the task back with the gate's message as its failure context, counted
    against the verification retries; ``{"stop": reason}`` once they are spent or auto-fix is off;
    ``{}`` when the task did not complete or reported a blocker, where no verification runs.
    """
    from gsd_langgraph.pi.auto import caller_verdict, verification_limit

    finding = caller_verdict(unit, {"blocked": blocked.model_dump()})
    if finding is None:
        return None
    mid, sid, tid = unit.milestone or "", unit.slice or "", unit.task or ""
    task = rows.tasks.get(f"{mid}/{sid}/{tid}")
    if task is None or not task.done or task.blocker_discovered:
        return {}
    config = await runtime.context.gsd_pi_config()
    key = f"verification_retries:{mid}/{sid}/{tid}"
    attempts = rows.counters.get(key, 0) + 1
    limit = verification_limit(config)
    if config.verification_auto_fix is False or attempts > limit:
        return {"stop": f"Verification failed for {mid}/{sid}/{tid} after {limit} retries.\n{finding}"}
    return {
        "rows": [
            add(key),
            patch("tasks", f"{mid}/{sid}/{tid}", status="pending", summary=None, full_summary_md=""),
            set_meta(f"retry/execute-task/{mid}/{sid}", tid),
            set_meta(
                f"retry/verification/{mid}/{sid}/{tid}", {"failureContext": finding, "attempt": attempts}
            ),
        ]
    }


async def _commit_isolated(
    runtime: Runtime[GSDContext], unit: UnitRequest, rows: PiRows, ws: Workspace
) -> dict[str, Any] | None:
    """Commit a reactive task's work in its isolated workspace (``autoCommitUnit``, per task).

    Nothing when the task ran in the base workspace (the loop commits after the unit) or a step
    replaces ``pi_commit``.  A refused commit takes the commit-hook remediation of an execute-task
    unit: the isolation is discarded and the task goes back with the hook's output; once the
    remediation retries are spent the isolation is kept, out of the integration, and the loop pauses.
    """
    from gsd_langgraph.core.nodes import emit
    from gsd_langgraph.pi.auto import commit_refusal, commit_unit_work, unit_commit_message
    from gsd_langgraph.workspace.protocol import WorkspaceError

    ctx = runtime.context
    if ws.id == ctx.workspace.id or ctx.hooks.replacing("pi_commit", await ctx.gsd_config()):
        return None
    try:
        sha = await commit_unit_work(unit, rows, ws, ctx.prompts)
    except WorkspaceError as error:
        detail = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
        emit(runtime, "commit_failed", stage="pi", message=detail, unit=unit.unit_id)
        refused = commit_refusal(ctx.prompts, rows, unit, error) or {"rows": []}
        if "stop" in refused:
            return {"rows": refused["rows"], "keep": True, "stop": refused["stop"]["reason"]}
        return {"rows": refused["rows"], "discard": True, "retry": True}
    if sha is not None:
        subject = unit_commit_message(rows, unit, ctx.prompts).split("\n", 1)[0]
        emit(runtime, "commit", stage="pi", message=subject, sha=sha, unit=unit.unit_id)
    return None


def _reactive_sends(state: PiState) -> list[Send]:
    unit: UnitRequest = state["unit"]
    return [
        Send(
            "reactive_child",
            {
                "rows": state.get("rows"),
                "unit": unit,
                "child": {"task": t, "workspace_key": f"{unit.milestone}-{unit.slice}-{t}"},
            },
        )
        for t in unit.params.get("tasks", [])
    ]


async def reactive_join(state: PiState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Integrate the tasks' workspaces in task order; a failed task without a summary gets a failure summary.

    A task sent back by a retry gate or a refused commit is not a failure: it is dispatched again
    with its failure context.  A task whose commit was refused has its isolation discarded.  A
    block or a stop of a task becomes the unit's outcome, so the loop pauses after the integration.
    """
    ctx = runtime.context
    unit: UnitRequest = state["unit"]
    rows: PiRows = state.get("rows") or PiRows()
    tasks = list(unit.params.get("tasks", []))
    ended: dict[str, Any] = {t: (state.get("reviews") or {}).get(t) or {} for t in tasks}
    keys = []
    for t in tasks:
        key = f"{unit.milestone}-{unit.slice}-{t}"
        if ended[t].get("discard"):
            await ctx.workspaces.discard(ctx.workspace, key)
        elif not ended[t].get("keep"):
            keys.append(key)
    report = await ctx.workspaces.integrate(ctx.workspace, keys)
    ops: list[RowOp] = []
    failed = []
    mid, sid = unit.milestone or "", unit.slice or ""
    for tid in tasks:
        task = rows.tasks.get(f"{mid}/{sid}/{tid}")
        if (task is not None and task.done) or ended[tid].get("retry"):
            continue
        failed.append(tid)
        if rows.artifact(mid, sid, tid, "SUMMARY") is None:
            result = await call_tool(
                "gsd_summary_save",
                {
                    "milestone_id": mid,
                    "slice_id": sid,
                    "task_id": tid,
                    "artifact_type": "SUMMARY",
                    "content": f"---\nblocker_discovered: true\n---\n\n# {tid}: failed in reactive batch\n\n"
                    "The task's subagent ended without completing the task or leaving a summary.\n",
                },
                rows,
                ToolScope(
                    workspace=ctx.workspace,
                    prompts=ctx.prompts,
                    config=await ctx.gsd_pi_config(),
                    base_rows=rows,
                ),
            )
            ops.extend(result[1])
    after = apply_ops(rows, ops)
    await write_projection(ctx.workspace, None, after, prompts=ctx.prompts)
    extra: dict[str, Any] = {}
    stops = [str(ended[t]["stop"]) for t in tasks if ended[t].get("stop")]
    blocks = [ended[t]["blocked"] for t in tasks if ended[t].get("blocked")]
    if stops:
        extra = {"stopped": True}
    elif blocks:
        extra = {"blocked": blocks[0]}
    return {
        "rows": ops,
        "unit_outcome": _outcome(
            unit, "\n\n".join(stops), failed=failed, integration=_report(report), **extra
        ),
    }


def _report(report: Any) -> dict[str, Any]:
    if report is None:
        return {}
    dump = getattr(report, "model_dump", None)
    if callable(dump):
        return dict(dump())
    return {k: getattr(report, k) for k in ("merged", "conflicts", "pending") if hasattr(report, k)}


async def scout_child(state: PiState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """One project-research dimension: a ``scout`` with the dimension's prompt and the project files."""
    ctx = runtime.context
    rows: PiRows = state.get("rows") or PiRows()
    dim = state["child"]["dimension"]
    inputs = [
        (
            _glue(ctx, "project_file_label", name=paths.root_file(k)),
            (rows.artifact(None, None, None, k) or _Empty()).content,
        )
        for k in ("PROJECT", "REQUIREMENTS")
    ]
    prompt = f"{assembled(ctx, inputs)}\n\n{scout_dimension_prompt(ctx.prompts, dim)}"
    prompt = apply_language_directive(prompt, await _language(runtime), runtime.context.prompts)
    unit: UnitRequest = state["unit"]
    await _agent(
        state,
        runtime,
        unit_type="research-project",
        prompt=prompt,
        workspace=ctx.workspace,
        role="pi/agents/scout",
        model_role="pi:scout",
        file_tools=_SUBAGENT_TOOLS["scout"],
        unit=unit,
        surface="none",
    )
    return {}


class _Empty:
    content = ""


def _scout_sends(state: PiState, done: Mapping[str, bool] | None = None) -> list[Send]:
    unit: UnitRequest = state["unit"]
    missing = [d for d in _DIMENSIONS if not (done or {}).get(d)]
    return [
        Send("scout_child", {"rows": state.get("rows"), "unit": unit, "child": {"dimension": d}})
        for d in missing
    ]


async def scout_preflight(state: PiState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """``guided-research-project.md`` pre-flight: PROJECT.md and REQUIREMENTS.md must exist."""
    rows: PiRows = state.get("rows") or PiRows()
    ok = rows.has_artifact(None, None, "PROJECT") and rows.has_artifact(None, None, "REQUIREMENTS")
    if not ok:
        unit: UnitRequest = state["unit"]
        return {
            "unit_outcome": _outcome(
                unit, "PROJECT.md or REQUIREMENTS.md missing — research-project cannot run.", stopped=True
            )
        }
    return {}


async def _dimension_files(ws: Workspace) -> dict[str, bool]:
    return {d: await ws.exists(paths.research_file(d.upper())) for d in _DIMENSIONS}


async def scout_check(state: PiState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """After the first round: which dimension files exist (a missing one is retried once)."""
    return {"round": 1, "reviews": await _dimension_files(runtime.context.workspace)}


async def scout_join(state: PiState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """A dimension that failed twice gets ``{DIMENSION}-BLOCKER.md``; the unit ends with "Project research complete."."""
    ws = runtime.context.workspace
    unit: UnitRequest = state["unit"]
    files = await _dimension_files(ws)
    for dim, present in files.items():
        if not present:
            await ws.write_text(
                paths.research_file(f"{dim.upper()}-BLOCKER"),
                f"# {dim.upper()} research blocked\n\nThe {dim} research task failed twice.\n",
            )
    ops: list[RowOp] = [set_meta("setup/research", True)]
    if not any(files.values()):
        ops.append(set_meta("setup/research-blocked", True))
    return {
        "rows": ops,
        "unit_outcome": _outcome(unit, "Project research complete.", params={"files": files}),
    }


async def reviewer_child(state: PiState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """One of the three milestone reviewers, with the preloaded evidence embedded in its prompt (validate-milestone.md:27)."""
    ctx = runtime.context
    letter = state["child"]["reviewer"]
    inp = await _inputs(state, runtime, ctx.workspace)
    from gsd_langgraph.pi.prompts import inlined_context

    evidence = await inlined_context(inp, "validate-milestone")
    prompt = apply_language_directive(
        f"{reviewer_prompt(inp, letter)}\n\n{evidence}", await _language(runtime), ctx.prompts
    )
    _ops, text, _limit, _calls = await _agent(
        state,
        runtime,
        unit_type="validate-milestone",
        prompt=prompt,
        workspace=ctx.workspace,
        role="pi/agents/reviewer",
        model_role="pi:reviewer",
        file_tools=_SUBAGENT_TOOLS["reviewer"],
        surface="none",
    )
    return {"reviews": {letter: text}}


def _reviewer_sends(state: PiState) -> list[Send]:
    return [
        Send(
            "reviewer_child",
            {"rows": state.get("rows"), "unit": state["unit"], "child": {"reviewer": letter}},
        )
        for letter, _, _ in _REVIEWERS
    ]


async def validation_synthesis(state: PiState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The synthesis unit of validate-milestone, with the three reports, owning MV01-MV04."""
    ctx = runtime.context
    unit: UnitRequest = state["unit"]
    reviews = state.get("reviews") or {}
    reports = assembled(
        ctx,
        [
            (_glue(ctx, "reviewer_report_label", letter=upper, title=title), str(reviews.get(letter, "")))
            for letter, upper, title in _REVIEWERS
        ],
    )
    inp = await _inputs(state, runtime, ctx.workspace)
    prompt = apply_language_directive(
        await build_validate_milestone(inp, reports), await _language(runtime), runtime.context.prompts
    )
    prompt = retry_prompt(ctx.prompts, unit, prompt)
    ops, text, limit, calls = await _agent(
        state, runtime, unit_type="validate-milestone", prompt=prompt, workspace=ctx.workspace
    )
    assessed = any(
        op["op"] == "add" and str(op["key"]).startswith(f"reassessed:{unit.milestone}/") for op in ops
    )
    return {
        "rows": ops,
        "unit_outcome": _outcome(unit, text, limit, tool_calls=calls, roadmap_assessed=assessed),
    }


def _fanout_graph(
    unit_type: str, checkpointer: Any, name: str | None
) -> CompiledStateGraph[Any, Any, Any, Any]:
    builder = _builder()
    if unit_type == "gate-evaluate":
        builder.add_node("fan", gate_fanout)
        builder.add_node("gate_child", gate_child_node, retry_policy=None)
        builder.add_node("join", _gate_join)
        builder.add_conditional_edges("fan", _gate_sends, ["gate_child"])
        builder.add_edge("gate_child", "join")
        first, last = "fan", "join"
    elif unit_type == "parallel-research-slices":
        builder.add_node("fan", _noop)
        builder.add_node("research_child", research_child, retry_policy=None)
        builder.add_node("retry", research_retry)
        builder.add_node("join", research_join)
        builder.add_conditional_edges("fan", _research_sends, ["research_child"])
        builder.add_conditional_edges(
            "research_child", lambda s: "join" if s.get("round") else "retry", ["retry", "join"]
        )
        builder.add_conditional_edges(
            "retry", lambda s: _research_sends(s) or "join", ["research_child", "join"]
        )
        first, last = "fan", "join"
    elif unit_type == "reactive-execute":
        builder.add_node("fan", _noop)
        builder.add_node("reactive_child", reactive_child, retry_policy=None)
        builder.add_node("join", reactive_join)
        builder.add_conditional_edges("fan", _reactive_sends, ["reactive_child"])
        builder.add_edge("reactive_child", "join")
        first, last = "fan", "join"
    elif unit_type == "research-project":
        builder.add_node("preflight", scout_preflight)
        builder.add_node("scout_child", scout_child, retry_policy=None)
        builder.add_node("check", scout_check)
        builder.add_node("join", scout_join)
        builder.add_node("done", _noop)
        builder.add_conditional_edges(
            "preflight",
            lambda s: "done" if (s.get("unit_outcome") or {}).get("stopped") else _scout_sends(s),
            ["scout_child", "done"],
        )
        builder.add_conditional_edges(
            "scout_child", lambda s: "join" if s.get("round") else "check", ["check", "join"]
        )
        builder.add_conditional_edges(
            "check", lambda s: _scout_sends(s, s.get("reviews")) or "join", ["scout_child", "join"]
        )
        builder.add_edge("join", "done")
        first, last = "preflight", "done"
    elif unit_type == "validate-milestone":
        builder.add_node("fan", _noop)
        builder.add_node("reviewer_child", reviewer_child, retry_policy=None)
        builder.add_node("synthesis", validation_synthesis, retry_policy=None)
        builder.add_conditional_edges("fan", _reviewer_sends, ["reviewer_child"])
        builder.add_edge("reviewer_child", "synthesis")
        first, last = "fan", "synthesis"
    else:
        raise ValueError(f"{unit_type} is not a fan-out unit")
    _with_hooks(builder, unit_type, first, last)
    return builder.compile(checkpointer=checkpointer, name=name or f"pi:{unit_type}")


async def _gate_join(state: PiState) -> dict[str, Any]:
    unit: UnitRequest = state["unit"]
    return {"unit_outcome": _outcome(unit, "")}


# ------------------------------------------------------------------------------------ public
def build_unit_graph(
    unit: PiUnit | str,
    *,
    checkpointer: Any = None,
    name: str | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Any single unit of the gsd-pi edition as a compiled graph (input :class:`UnitInput`, output :class:`UnitOutput`).

    The graph renders the unit's prompt from the rows and the :class:`~gsd_langgraph.pi.state.UnitRequest`,
    runs it, and returns the rows after it.  ``checkpointer`` follows LangGraph's semantics (``None``
    inherits the parent's when the graph is mounted as a subgraph).
    """
    if unit not in UNIT_TYPES:
        raise ValueError(f"unknown gsd-pi unit {unit!r}; known: {', '.join(UNIT_TYPES)}")
    if unit in CONVERSATIONAL:
        return _conversation_graph(unit, checkpointer, name)
    if unit in FAN_OUT:
        return _fanout_graph(unit, checkpointer, name)
    return _single_graph(unit, checkpointer, name)


__all__ = [
    "CONVERSATIONAL",
    "COMMIT_INTENT_RE",
    "FAN_OUT",
    "MAX_EMPTY_TURN_RETRIES",
    "MAX_READY_REJECTS",
    "READY_PHRASE_RE",
    "UNIT_TOOLS",
    "UNIT_TYPES",
    "PiUnit",
    "UnitInput",
    "UnitOutput",
    "build_unit_graph",
    "gate_child",
    "research_child",
    "reactive_child",
    "reviewer_child",
    "scout_child",
]
