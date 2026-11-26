"""Threat mitigation verification: ``build_secure_graph`` (``secure-phase.md``, the ``security`` capability).

Registered by :mod:`gsd_langgraph.capabilities` as the step of the ``security`` capability at
``verify:post`` (``workflow.security_enforcement``, ``onError: halt``).  The flow follows the
workflow's steps:

``secure_init`` (0) -> ``detect_state`` (1: A audit existing, B from artifacts, C not executed) ->
``discovery`` (2 and 3, a session-model role that builds and classifies the threat register) ->
``route_threats`` (the short-circuit rules) -> ``present_threat_plan`` (4, asks) ->
``spawn_auditor`` (5, agent ``gsd-security-auditor``) -> ``after_auditor`` (a return of
``## OPEN_THREATS`` asks accept or block) -> ``record`` (6, a session-model role that writes
SECURITY.md) -> ``enforcing_gate`` (``threats_open > 0`` blocks advancement) -> ``commit_security``
(7) -> ``present_results`` (8).

The enforcing gate ends the stage with ``status="blocked"`` and a
:class:`~gsd_langgraph.hooks.BlockedInfo` before the commit, as the text says ("Stop here"): a
caller that wants the report committed anyway does so itself.
"""

from __future__ import annotations

import json
import operator
import re
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import RetryPolicy
from pydantic import BaseModel, Field, TypeAdapter

from gsd_langgraph.agents import AgentResult, AgentSpec, add_agent_node
from gsd_langgraph.context import GSDContext
from gsd_langgraph.core.capabilities.common import (
    ask_carried,
    chose,
    command_tools,
    describe_failure,
    described,
    first,
    inputs_message,
    phase_facts,
    phase_files,
    read_optional,
    render,
    run_role,
    run_session_role,
    table_of,
)
from gsd_langgraph.core.nodes import DEFAULT_CODE_RETRY, commit_node, emit
from gsd_langgraph.core.review import frontmatter_text
from gsd_langgraph.core.state import StageState
from gsd_langgraph.hooks import BlockedInfo
from gsd_langgraph.interaction import AnsweredQuestion

STAGE = "secure-phase"
SEVERITY_ORDER = {"low": 1, "medium": 2, "high": 3, "critical": 4}
"""Threat severities, weakest to strongest; ``security_block_on`` is the weakest one that blocks."""
RETROACTIVE_PLAN_CONSTRAINT = "Verify mitigations exist — do not scan for new threats."
"""The constraint of the auditor's prompt (``secure-phase.md:127``) that retroactive-STRIDE mode replaces."""


class Threat(BaseModel):
    """One threat of the register: ``{ threat_id, category, component, severity, disposition, status, evidence }``."""

    threat_id: str
    category: str = ""
    component: str = ""
    severity: str = "medium"
    disposition: str = "mitigate"
    mitigation_pattern: str = ""
    files_to_check: list[str] = Field(default_factory=list)
    status: Literal["CLOSED", "OPEN"] = "OPEN"
    evidence: str = ""


@described("discovery_secure")
class ThreatRegister(BaseModel):
    """placeholder, replaced by the glue entry"""

    threats: list[Threat] = Field(default_factory=list)
    register_authored_at_plan_time: bool = False
    threat_flags: list[str] = Field(default_factory=list)


@described("secured")
class Secured(AgentResult):
    """placeholder, replaced by the glue entry"""

    marker: Literal["## SECURED"] = "## SECURED"
    threats_open: int = 0


@described("open_threats")
class OpenThreats(AgentResult):
    """placeholder, replaced by the glue entry"""

    marker: Literal["## OPEN_THREATS"] = "## OPEN_THREATS"
    threats_open: int = 0


@described("escalate_security")
class SecurityEscalate(AgentResult):
    """placeholder, replaced by the glue entry"""

    marker: Literal["## ESCALATE"] = "## ESCALATE"


SecurityVerdict = Secured | OpenThreats | SecurityEscalate
"""The three returns of ``gsd-security-auditor``."""
_VERDICTS: TypeAdapter[Any] = TypeAdapter(Annotated[SecurityVerdict, Field(discriminator="marker")])


@described("record")
class RecordDone(BaseModel):
    """placeholder, replaced by the glue entry"""

    path: str = ""
    audit_trail_appended: bool = True


class SecurityBlocked(RuntimeError):
    """Raised, when the stage runs as the step of a loop point, for a phase whose open threats block advancement.

    The ``security`` capability registers the step with ``onError: halt``, so the exception ends the
    point with a :class:`~gsd_langgraph.hooks.BlockedInfo`: the loop does not go on until
    ``threats_open`` is 0 (upstream's enforcing gate, "Stop here").  A caller that mounts the graph
    itself gets ``status="blocked"`` and the same :class:`BlockedInfo` instead.
    """

    def __init__(self, info: BlockedInfo) -> None:
        super().__init__(info.message)
        self.blocked = info


class SecureInput(TypedDict, total=False):
    """Input of the secure graph: the phase (a number, a ``PhaseRef``, or none for the last executed one) and ``auto``."""

    phase: Any
    auto: bool
    hook_point: str
    paths: dict[str, str]


class SecureOutput(TypedDict, total=False):
    """Output of the secure graph.

    ``status``: ``skipped`` (enforcement off), ``not_executed`` (state C), ``invalid``, ``cancelled``,
    ``failed``, ``secured`` (``threats_open`` is 0) or ``blocked`` (it is not).
    """

    status: str
    threats_open: int | None
    security_path: str | None
    blocked: BlockedInfo | None
    messages: list[str]
    answers: list[AnsweredQuestion]


class SecureState(StageState, total=False):
    """State of the secure graph."""

    auto: bool
    hook_point: str
    paths: dict[str, str]
    phase_number: str
    phase_name: str
    padded_phase: str
    phase_dir: str
    asvs: int
    block_on: str
    input_state: Literal["A", "B"]
    security_file: str | None
    plan_files: list[str]
    summary_files: list[str]
    register: dict[str, Any] | None
    decision: str
    verdict: dict[str, Any] | None
    threats_open: int | None
    security_path: str | None
    status: str
    stop: str | None
    messages: Annotated[list[str], operator.add]


def _say(runtime: Runtime[GSDContext], state: Mapping[str, Any], text: str) -> list[str]:
    emit(runtime, "secure", stage=STAGE, phase=state.get("phase_number"), message=text)
    return [text]


def blocking_open(register: ThreatRegister, block_on: str) -> list[Threat]:
    """The open threats whose severity reaches ``block_on`` (``none`` blocks nothing)."""
    floor = SEVERITY_ORDER.get(block_on.lower())
    if floor is None:
        return []
    return [
        t
        for t in register.threats
        if t.status == "OPEN" and SEVERITY_ORDER.get(t.severity.lower(), 0) >= floor
    ]


async def secure_init(state: SecureState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 0: the phase (the last executed one when none is given), the enforcement switch, ASVS level and block threshold."""
    config = await runtime.context.gsd_config()
    facts = await phase_facts(runtime, state.get("phase"), default="last_completed")
    if not facts.found or not facts.directory:
        text = "Error: no phase to verify; give a phase number."
        return {"stop": "invalid", "messages": _say(runtime, state, text)}
    base: dict[str, Any] = {
        "phase_number": facts.number or "",
        "phase_name": facts.name or "",
        "padded_phase": facts.padded or "",
        "phase_dir": facts.directory,
        "asvs": int(config.workflow.security_asvs_level),
        "block_on": str(config.workflow.security_block_on),
    }
    if not config.workflow.security_enforcement:
        return {
            **base,
            "stop": "skipped",
            "messages": _say(runtime, state, "Security enforcement disabled. Enable via /gsd:settings."),
        }
    return {
        **base,
        "messages": _say(
            runtime, {**state, **base}, f"GSD > SECURE PHASE {base['phase_number']}: {base['phase_name']}"
        ),
    }


async def detect_state(state: SecureState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 1: State A (a SECURITY.md exists), B (plans and summaries), C (nothing executed: stop)."""
    ws = runtime.context.workspace
    directory = state["phase_dir"]
    security = first(await phase_files(ws, directory, "-SECURITY.md"))
    plans = await phase_files(ws, directory, "-PLAN.md")
    summaries = await phase_files(ws, directory, "-SUMMARY.md")
    if not summaries:
        n = state["phase_number"]
        return {
            "stop": "not_executed",
            "messages": _say(runtime, state, f"Phase {n} not executed. Run /gsd:execute-phase {n} first."),
        }
    return {
        "security_file": security,
        "plan_files": plans,
        "summary_files": summaries,
        "input_state": "A" if security else "B",
    }


async def discovery(state: SecureState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Steps 2 and 3: a session-model role reads the plans' threat models and the summaries' flags and classifies each threat."""
    ctx = runtime.context
    blocks = {
        "phase": f"{state['phase_number']} — {state['phase_name']}\nphase_dir: {state['phase_dir']}",
        "plan_files": "\n".join(state.get("plan_files") or []) or "(none)",
        "summary_files": "\n".join(state.get("summary_files") or []),
        "security_file": state.get("security_file") or "(none: state B)",
        "asvs_level": str(state["asvs"]),
    }
    register, _, status = await run_session_role(
        role="core/workflows/secure-phase/discovery",
        result=ThreatRegister,
        task=inputs_message(ctx.prompts, blocks),
        runtime=runtime,
        tools=command_tools(ctx.prompts, "core/commands/secure-phase"),
        model_role="secure-phase:discovery",
    )
    if not isinstance(register, ThreatRegister):
        return {
            "stop": "failed",
            "messages": _say(runtime, state, f"Threat discovery did not complete ({status or 'no result'})."),
        }
    return {"register": register.model_dump()}


def _register(state: Mapping[str, Any]) -> ThreatRegister:
    return ThreatRegister.model_validate(state["register"])


def _verdict(state: Mapping[str, Any]) -> Any:
    raw = state.get("verdict")
    if not raw or "fault" in raw:
        return None
    return _VERDICTS.validate_python(raw)


def route_threats(state: SecureState) -> str:
    """The short-circuit rules of step 3 (an edge: it returns the next node).

    ``threats_open`` here counts the open threats at or above ``security_block_on``.  Zero, a register
    authored at plan time and ASVS level 1: straight to the write (L1 grep depth is enough).  Zero with
    level 2 or 3, or a register authored after the fact: the auditor (retroactive-STRIDE mode for the
    latter), never a rubber stamp.  Above zero: the threat plan goes to the person.
    """
    if state.get("stop"):
        return "finish"
    register = _register(state)
    open_count = len(blocking_open(register, state["block_on"]))
    if open_count > 0:
        return "present_threat_plan"
    if register.register_authored_at_plan_time and state["asvs"] == 1:
        return "record"
    return "spawn_auditor"


def _threat_rows(threats: Sequence[Threat]) -> list[dict[str, Any]]:
    return [t.model_dump() for t in threats]


async def present_threat_plan(state: SecureState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 4: the threat table and three options; accepting all closes them as accepted risks, cancelling ends the stage."""
    register = _register(state)
    open_threats = blocking_open(register, state["block_on"])
    columns = ["threat_id", "category", "component", "severity", "disposition", "status", "evidence"]
    answer, recorded = await ask_carried(
        "core.secure.threat_plan",
        runtime,
        state,
        {
            "phase": state["phase_number"],
            "name": state["phase_name"],
            "open": len(open_threats),
            "threat_table": table_of(_threat_rows(register.threats), columns),
        },
        phase=state["phase_number"],
        stage=STAGE,
        data={"threats": _threat_rows(register.threats)},
    )
    if chose(answer, "Accept"):
        return {"decision": "accepted_all", "answers": [recorded]}
    if chose(answer, "Cancel"):
        return {
            "stop": "cancelled",
            "answers": [recorded],
            "messages": _say(runtime, state, "Cancelled: no threat was verified."),
        }
    return {"decision": "verify", "answers": [recorded]}


def _after_plan(state: Mapping[str, Any]) -> str:
    if state.get("stop"):
        return "finish"
    return "record" if state.get("decision") == "accepted_all" else "spawn_auditor"


AUDITOR = AgentSpec(role="core/agents/gsd-security-auditor", result=SecurityVerdict)


async def spawn_auditor(state: SecureState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 5: one run of ``gsd-security-auditor``, with the constraint that fits where the register came from."""
    ctx = runtime.context
    register = _register(state)
    reading = [*(state.get("plan_files") or []), *(state.get("summary_files") or [])]
    reading = [f"{state['phase_dir']}/{name}" if "/" not in name else name for name in reading]
    for threat in register.threats:
        reading.extend(f for f in threat.files_to_check if f not in reading)
    if state.get("security_file"):
        reading.append(f"{state['phase_dir']}/{state['security_file']}")
    task = render(
        ctx.prompts,
        "core/workflows/secure-phase/auditor",
        {
            "required_reading": "\n".join(dict.fromkeys(reading)),
            "threat_register": json.dumps(_threat_rows(register.threats), indent=2),
            "security_asvs": state["asvs"],
            "security_block_on": state["block_on"],
        },
    )
    if not register.register_authored_at_plan_time:
        retro = ctx.prompts.text("core/workflows/secure-phase/retroactive").strip()
        task = task.replace(RETROACTIVE_PLAN_CONSTRAINT, retro)
    emit(runtime, "agent", stage=STAGE, phase=state.get("phase_number"), message="Spawning security auditor")
    result = await run_role(AUDITOR, task, runtime, stage=STAGE, phase=state.get("phase_number"), state=state)
    if isinstance(result, Secured | OpenThreats | SecurityEscalate):
        return {"verdict": result.model_dump()}
    return {"verdict": {"fault": describe_failure(result) or "the auditor returned no verdict marker"}}


async def after_auditor(state: SecureState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Handle the return: SECURED closes, OPEN_THREATS asks accept or block, ESCALATE is presented; anything else stops."""
    verdict = _verdict(state)
    if verdict is None:
        fault = (state.get("verdict") or {}).get("fault", "no verdict")
        return {
            "stop": "failed",
            "messages": _say(runtime, state, f"The security auditor returned no verdict ({fault})."),
        }
    if isinstance(verdict, Secured):
        return {"decision": "closed"}
    if isinstance(verdict, SecurityEscalate):
        return {"decision": "escalated", "messages": _say(runtime, state, verdict.body or "ESCALATE")}
    answer, recorded = await ask_carried(
        "core.secure.open_threats",
        runtime,
        state,
        {
            "phase": state["phase_number"],
            "name": state["phase_name"],
            "open": verdict.threats_open,
            "open_table": verdict.body,
        },
        phase=state["phase_number"],
        stage=STAGE,
        data={"verdict": verdict.model_dump()},
    )
    return {"decision": "accepted" if chose(answer, "Accept") else "blocked_open", "answers": [recorded]}


RECORD_TEXT = {
    "short_circuit": "No open threat reaches the block threshold and the register was authored at plan time at ASVS level 1: no auditor was run. Record the register as classified.",
    "closed": "The auditor returned SECURED. Record the closures.",
    "escalated": "The auditor returned ESCALATE. Record every threat as open and the reasons in the report.",
    "accepted": "The auditor returned OPEN_THREATS and the person chose to accept the open threats. Document them in the accepted risks log and set them CLOSED.",
    "accepted_all": "The person chose to accept all open threats without a verification. Add them to the accepted risks in SECURITY.md and set all CLOSED.",
    "blocked_open": "The auditor returned OPEN_THREATS and the person chose to block. Record the closed threats and the open ones; the open ones stay open.",
}


async def record(state: SecureState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 6: a session-model role creates SECURITY.md from the template (state B) or updates it and appends the audit (state A)."""
    ctx = runtime.context
    register = _register(state)
    decision = state.get("decision") or "short_circuit"
    verdict = _verdict(state)
    path = f"{state['phase_dir']}/{state['padded_phase']}-SECURITY.md"
    blocks = {
        "state": "A: update the existing SECURITY.md"
        if state.get("input_state") == "A"
        else "B: create SECURITY.md",
        "security_file": path,
        "what_happened": RECORD_TEXT.get(decision, RECORD_TEXT["short_circuit"]),
        "threat_register": json.dumps(_threat_rows(register.threats), indent=2),
        "verdict": getattr(verdict, "body", "") or "(none)",
        "asvs_level": str(state["asvs"]),
        "block_on": state["block_on"],
    }
    done, _, status = await run_session_role(
        role="core/workflows/secure-phase/record",
        result=RecordDone,
        task=inputs_message(ctx.prompts, blocks),
        runtime=runtime,
        tools=command_tools(ctx.prompts, "core/commands/secure-phase"),
        model_role="secure-phase:record",
        values={"phase_dir": state["phase_dir"], "padded_phase": state["padded_phase"]},
    )
    if done is None:
        return {
            "stop": "failed",
            "messages": _say(runtime, state, f"SECURITY.md was not written ({status or 'no result'})."),
        }
    return {"security_path": path}


async def enforcing_gate(state: SecureState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The enforcing gate: ``threats_open > 0`` after every option is spent blocks phase advancement.

    The count is read from SECURITY.md's frontmatter.  A file that cannot be read, or that has no
    ``threats_open``, is never read as a pass.
    """
    path = state["security_path"]
    assert path
    text = await read_optional(runtime.context.workspace, path)
    block = frontmatter_text(text) if text is not None else None
    found = re.search(r"^threats_open:[ \t]*([0-9]+)[ \t]*$", block or "", re.M)
    if not found:
        return {
            "stop": "failed",
            "threats_open": None,
            "messages": _say(
                runtime,
                state,
                f"{path} has no readable threats_open in its frontmatter; the gate cannot pass.",
            ),
        }
    open_count = int(found.group(1))
    if open_count > 0:
        n = state["phase_number"]
        text = (
            f"GSD > PHASE {n} SECURITY BLOCKED\n"
            f"{open_count} blocking threats open — phase advancement blocked until threats_open: 0\n"
            f"▶ Fix mitigations then re-run: /gsd:secure-phase {n}\n"
            "▶ Or document accepted risks in SECURITY.md and re-run."
        )
        return {"stop": "blocked", "threats_open": open_count, "messages": _say(runtime, state, text)}
    return {"threats_open": 0}


async def commit_security(state: SecureState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 7: the SECURITY.md commit (``commit_docs`` and a git workspace permitting)."""
    return await commit_node(
        f"docs(phase-{state['phase_number']}): add/update security threat verification",
        [state["security_path"] or ""],
    )(state, runtime)


async def present_results(state: SecureState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 8: the routing after a secured phase, as a progress event."""
    n = state["phase_number"]
    text = (
        f"GSD > PHASE {n} THREAT-SECURE\nthreats_open: 0 — no blocking threats remain (threats_open: 0).\n"
        f"▶ /gsd:validate-phase {n}    validate test coverage\n"
        f"▶ /gsd:verify-work {n}       run UAT; once UAT and verification pass it marks the phase complete (ROADMAP + STATE); "
        f"if it refuses on stale verification, re-run /gsd:execute-phase {n} then verify again"
    )
    return {"messages": _say(runtime, state, text)}


async def finish(state: SecureState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The output: the status, ``threats_open``, the report's path and, for a block, why."""
    stop = state.get("stop")
    status = stop or "secured"
    blocked = None
    if status == "blocked":
        blocked = BlockedInfo(
            point="verify:post",
            hook="secure-phase",
            message=f"{state.get('threats_open')} blocking threats open",
            data={"threats_open": state.get("threats_open"), "path": state.get("security_path")},
        )
    if blocked is not None and state.get("hook_point"):
        raise SecurityBlocked(blocked)
    return {"status": status, "blocked": blocked}


def _stop_or(next_node: str) -> Any:
    def route(state: Mapping[str, Any]) -> str:
        return "finish" if state.get("stop") else next_node

    return route


def build_secure_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    retry_policy: RetryPolicy | None = DEFAULT_CODE_RETRY,
    name: str = "secure-phase",
) -> Any:
    """The security stage as a compiled graph (module docstring); usable alone or as the ``secure-phase`` step."""
    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        SecureState, context_schema=GSDContext, input_schema=SecureInput, output_schema=SecureOutput
    )
    for node_name, fn in {
        "secure_init": secure_init,
        "detect_state": detect_state,
        "discovery": discovery,
        "present_threat_plan": present_threat_plan,
        "after_auditor": after_auditor,
        "record": record,
        "enforcing_gate": enforcing_gate,
        "commit_security": commit_security,
        "present_results": present_results,
        "finish": finish,
    }.items():
        builder.add_node(
            node_name, fn, retry_policy=None if node_name in ("discovery", "record") else retry_policy
        )
    add_agent_node(builder, "spawn_auditor", spawn_auditor, output_key="verdict")
    builder.add_edge(START, "secure_init")
    builder.add_conditional_edges("secure_init", _stop_or("detect_state"), ["detect_state", "finish"])
    builder.add_conditional_edges("detect_state", _stop_or("discovery"), ["discovery", "finish"])
    builder.add_conditional_edges(
        "discovery", route_threats, ["present_threat_plan", "record", "spawn_auditor", "finish"]
    )
    builder.add_conditional_edges("present_threat_plan", _after_plan, ["record", "spawn_auditor", "finish"])
    builder.add_edge("spawn_auditor", "after_auditor")
    builder.add_conditional_edges("after_auditor", _stop_or("record"), ["record", "finish"])
    builder.add_conditional_edges("record", _stop_or("enforcing_gate"), ["enforcing_gate", "finish"])
    builder.add_conditional_edges(
        "enforcing_gate", _stop_or("commit_security"), ["commit_security", "finish"]
    )
    builder.add_edge("commit_security", "present_results")
    builder.add_edge("present_results", "finish")
    builder.add_edge("finish", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


__all__ = [
    "OpenThreats",
    "RecordDone",
    "Secured",
    "SecureInput",
    "SecureOutput",
    "SecurityBlocked",
    "SecurityEscalate",
    "SecurityVerdict",
    "Threat",
    "ThreatRegister",
    "blocking_open",
    "build_secure_graph",
]
