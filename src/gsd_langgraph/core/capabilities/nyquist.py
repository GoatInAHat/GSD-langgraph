"""Nyquist validation: ``build_validate_graph`` (``validate-phase.md``) and ``build_add_tests_graph`` (``add-tests.md``).

``build_validate_graph`` is registered as the step of the ``nyquist`` capability at ``verify:post``
(``workflow.nyquist_validation``, ``onError: halt``).  Its flow follows the workflow's steps:

``validate_init`` (0) -> ``detect_state`` (1: A audit existing, B reconstruct from artifacts, C not
executed) -> ``discovery`` (2 and 3: a session-model role maps requirements to tasks and tests and
classifies each COVERED, PARTIAL or MISSING) -> ``route_gaps`` (no gap: straight to the write, with
``nyquist_compliant: true``) -> ``present_gap_plan`` (4, asks) -> ``spawn_auditor`` (5, agent
``gsd-nyquist-auditor``; its three debug iterations are its own constraint, upstream's ``Max 3 debug
iterations``) -> ``after_auditor`` -> ``record`` (6, a session-model role that writes VALIDATION.md,
escalations going to Manual-Only) -> ``commit_validation`` (7: the tests, then the document) ->
``present_results`` (8).

``build_add_tests_graph`` runs the ``add-tests`` workflow as one session-model role, which asks the
person at the classification, the test structure and the test plan, as the workflow says.
"""

from __future__ import annotations

import operator
import re
from collections.abc import Mapping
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
    phase_arg,
    phase_facts,
    phase_files,
    read_optional,
    render,
    run_role,
    run_session_role,
    table_of,
)
from gsd_langgraph.core.capabilities.security import RecordDone
from gsd_langgraph.core.nodes import DEFAULT_CODE_RETRY, commit_node, emit
from gsd_langgraph.core.state import StageState
from gsd_langgraph.interaction import AnsweredQuestion
from gsd_langgraph.workspace.protocol import GitWorkspace

STAGE = "validate-phase"
ADD_TESTS_STAGE = "add-tests"


class RequirementStatus(BaseModel):
    """A requirement's coverage: ``COVERED`` (a test exists, targets the behaviour and runs green), ``PARTIAL`` or ``MISSING``."""

    requirement: str
    task_id: str = ""
    status: Literal["COVERED", "PARTIAL", "MISSING"]
    test_file: str = ""


class Gap(BaseModel):
    """``{ task_id, requirement, gap_type, suggested_test_path, suggested_command }``."""

    task_id: str = ""
    requirement: str
    gap_type: Literal["PARTIAL", "MISSING"] = "MISSING"
    suggested_test_path: str = ""
    suggested_command: str = ""


class TestInfrastructure(BaseModel):
    """The framework, its configuration and the commands that run the tests (the auditor's ``<test_infrastructure>``)."""

    __test__ = False

    framework: str = ""
    config: str = ""
    commands: list[str] = Field(default_factory=list)


@described("discovery_validate")
class GapMap(BaseModel):
    """placeholder, replaced by the glue entry"""

    requirements: list[RequirementStatus] = Field(default_factory=list)
    gaps: list[Gap] = Field(default_factory=list)
    test_infrastructure: TestInfrastructure = Field(default_factory=TestInfrastructure)


@described("gaps_filled")
class GapsFilled(AgentResult):
    """placeholder, replaced by the glue entry"""

    marker: Literal["## GAPS FILLED"] = "## GAPS FILLED"
    resolved: int = 0
    files_for_commit: list[str] = Field(default_factory=list)


@described("partial")
class Partial(AgentResult):
    """placeholder, replaced by the glue entry"""

    marker: Literal["## PARTIAL"] = "## PARTIAL"
    resolved: int = 0
    escalated: list[str] = Field(default_factory=list)
    files_for_commit: list[str] = Field(default_factory=list)


@described("escalate_validation")
class NyquistEscalate(AgentResult):
    """placeholder, replaced by the glue entry"""

    marker: Literal["## ESCALATE"] = "## ESCALATE"


NyquistVerdict = GapsFilled | Partial | NyquistEscalate
"""The three returns of ``gsd-nyquist-auditor``."""
_VERDICTS: TypeAdapter[Any] = TypeAdapter(Annotated[NyquistVerdict, Field(discriminator="marker")])


class ValidateInput(TypedDict, total=False):
    """Input of the validate graph: the phase (a number, a ``PhaseRef``, or none for the last executed one)."""

    phase: Any
    auto: bool
    hook_point: str
    paths: dict[str, str]


class ValidateOutput(TypedDict, total=False):
    """Output of the validate graph.

    ``status``: ``skipped`` (validation off), ``not_executed``, ``invalid``, ``cancelled``, ``failed``,
    ``compliant`` (every requirement has automated verification) or ``partial`` (some are manual-only).
    """

    status: str
    gaps_found: int
    resolved: int
    manual_only: int
    validation_path: str | None
    test_files: list[str]
    messages: list[str]
    answers: list[AnsweredQuestion]


class ValidateState(StageState, total=False):
    """State of the validate graph."""

    auto: bool
    hook_point: str
    paths: dict[str, str]
    phase_number: str
    phase_name: str
    padded_phase: str
    phase_dir: str
    input_state: Literal["A", "B"]
    validation_file: str | None
    summary_files: list[str]
    plan_files: list[str]
    gap_map: dict[str, Any] | None
    decision: str
    verdict: dict[str, Any] | None
    validation_path: str | None
    test_files: list[str]
    resolved: int
    manual_only: int
    status: str
    stop: str | None
    messages: Annotated[list[str], operator.add]


def _say(runtime: Runtime[GSDContext], state: Mapping[str, Any], text: str) -> list[str]:
    emit(runtime, "validate", stage=STAGE, phase=state.get("phase_number"), message=text)
    return [text]


def _gap_map(state: Mapping[str, Any]) -> GapMap:
    return GapMap.model_validate(state["gap_map"])


async def validate_init(state: ValidateState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 0: the phase (the last executed one when none is given) and the Nyquist switch."""
    config = await runtime.context.gsd_config()
    facts = await phase_facts(runtime, state.get("phase"), default="last_completed")
    if not facts.found or not facts.directory:
        return {
            "stop": "invalid",
            "messages": _say(runtime, state, "Error: no phase to validate; give a phase number."),
        }
    base = {
        "phase_number": facts.number or "",
        "phase_name": facts.name or "",
        "padded_phase": facts.padded or "",
        "phase_dir": facts.directory,
    }
    if not config.workflow.nyquist_validation:
        text = "Nyquist validation is disabled. Enable via /gsd:settings."
        return {**base, "stop": "skipped", "messages": _say(runtime, state, text)}
    return {
        **base,
        "messages": _say(
            runtime, {**state, **base}, f"GSD > VALIDATE PHASE {base['phase_number']}: {base['phase_name']}"
        ),
    }


async def detect_state(state: ValidateState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 1: State A (a VALIDATION.md exists), B (summaries only), C (nothing executed: stop)."""
    ws = runtime.context.workspace
    directory = state["phase_dir"]
    validation = first(await phase_files(ws, directory, "-VALIDATION.md"))
    summaries = await phase_files(ws, directory, "-SUMMARY.md")
    if not summaries:
        n = state["phase_number"]
        return {
            "stop": "not_executed",
            "messages": _say(runtime, state, f"Phase {n} not executed. Run /gsd:execute-phase {n} first."),
        }
    return {
        "validation_file": validation,
        "summary_files": summaries,
        "plan_files": await phase_files(ws, directory, "-PLAN.md"),
        "input_state": "A" if validation else "B",
    }


async def discovery(state: ValidateState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Steps 2 and 3: a session-model role reads the plans, summaries and tests and classifies each requirement."""
    ctx = runtime.context
    blocks = {
        "phase": f"{state['phase_number']} — {state['phase_name']}\nphase_dir: {state['phase_dir']}",
        "plan_files": "\n".join(state.get("plan_files") or []) or "(none)",
        "summary_files": "\n".join(state.get("summary_files") or []),
        "validation_file": state.get("validation_file") or "(none: state B)",
        "state": "A: parse the test infrastructure from the existing VALIDATION.md"
        if state.get("input_state") == "A"
        else "B: scan the filesystem for the test infrastructure",
    }
    gap_map, _, status = await run_session_role(
        role="core/workflows/validate-phase/discovery",
        result=GapMap,
        task=inputs_message(ctx.prompts, blocks),
        runtime=runtime,
        tools=command_tools(ctx.prompts, "core/commands/validate-phase"),
        model_role="validate-phase:discovery",
    )
    if not isinstance(gap_map, GapMap):
        return {
            "stop": "failed",
            "messages": _say(runtime, state, f"Gap discovery did not complete ({status or 'no result'})."),
        }
    return {"gap_map": gap_map.model_dump()}


def route_gaps(state: ValidateState) -> str:
    """No gaps: skip to step 6 and set ``nyquist_compliant: true``; otherwise the gap plan goes to the person."""
    if state.get("stop"):
        return "finish"
    return "present_gap_plan" if _gap_map(state).gaps else "record"


async def present_gap_plan(state: ValidateState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 4: the gap table and three options (fix all, mark manual-only, cancel)."""
    gaps = _gap_map(state).gaps
    answer, recorded = await ask_carried(
        "core.validate.gap_plan",
        runtime,
        state,
        {
            "phase": state["phase_number"],
            "name": state["phase_name"],
            "gaps": len(gaps),
            "gap_table": table_of(
                [g.model_dump() for g in gaps],
                ["task_id", "requirement", "gap_type", "suggested_test_path", "suggested_command"],
            ),
        },
        phase=state["phase_number"],
        stage=STAGE,
        data={"gaps": [g.model_dump() for g in gaps]},
    )
    if chose(answer, "Cancel"):
        return {
            "stop": "cancelled",
            "answers": [recorded],
            "messages": _say(runtime, state, "Cancelled: no gap was filled."),
        }
    return {"decision": "manual_only" if chose(answer, "Skip") else "fix", "answers": [recorded]}


def _after_plan(state: Mapping[str, Any]) -> str:
    if state.get("stop"):
        return "finish"
    return "record" if state.get("decision") == "manual_only" else "spawn_auditor"


AUDITOR = AgentSpec(role="core/agents/gsd-nyquist-auditor", result=NyquistVerdict)


async def spawn_auditor(state: ValidateState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 5: one run of ``gsd-nyquist-auditor`` over the gaps; it never modifies implementation files and stops after three debug iterations."""
    ctx = runtime.context
    gap_map = _gap_map(state)
    directory = state["phase_dir"]
    reading = [
        f"{directory}/{n}" if "/" not in n else n
        for n in [*(state.get("plan_files") or []), *(state.get("summary_files") or [])]
    ]
    if state.get("validation_file"):
        reading.append(f"{directory}/{state['validation_file']}")
    infra = gap_map.test_infrastructure
    task = render(
        ctx.prompts,
        "core/workflows/validate-phase/auditor",
        {
            "required_reading": "\n".join(reading),
            "gaps": "\n".join(g.model_dump_json() for g in gap_map.gaps),
            "test_infrastructure": f"{infra.framework}; config: {infra.config}; commands: {', '.join(infra.commands)}",
        },
    )
    emit(runtime, "agent", stage=STAGE, phase=state.get("phase_number"), message="Spawning nyquist auditor")
    result = await run_role(AUDITOR, task, runtime, stage=STAGE, phase=state.get("phase_number"), state=state)
    if isinstance(result, GapsFilled | Partial | NyquistEscalate):
        return {"verdict": result.model_dump()}
    return {"verdict": {"fault": describe_failure(result) or "the auditor returned no verdict marker"}}


async def after_auditor(state: ValidateState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Handle the return: GAPS FILLED records tests and map updates, PARTIAL moves the escalated gaps to Manual-Only, ESCALATE moves all."""
    raw = state.get("verdict") or {}
    if "fault" in raw or not raw:
        fault = raw.get("fault", "no verdict")
        return {
            "stop": "failed",
            "messages": _say(runtime, state, f"The Nyquist auditor returned no verdict ({fault})."),
        }
    verdict = _VERDICTS.validate_python(raw)
    gaps = len(_gap_map(state).gaps)
    if isinstance(verdict, GapsFilled):
        return {
            "decision": "filled",
            "resolved": verdict.resolved or gaps,
            "manual_only": 0,
            "test_files": verdict.files_for_commit,
        }
    if isinstance(verdict, Partial):
        return {
            "decision": "partial",
            "resolved": verdict.resolved,
            "manual_only": len(verdict.escalated) or max(gaps - verdict.resolved, 0),
            "test_files": verdict.files_for_commit,
        }
    return {"decision": "escalated", "resolved": 0, "manual_only": gaps}


RECORD_TEXT = {
    "compliant": "No gaps were found. Skip to the write and set `nyquist_compliant: true`.",
    "filled": "The auditor returned GAPS FILLED. Record the tests and the map updates.",
    "partial": "The auditor returned PARTIAL. Record the resolved gaps and move the escalated ones to Manual-Only.",
    "escalated": "The auditor returned ESCALATE. Move all gaps to Manual-Only.",
    "manual_only": "The person chose to skip the gaps. Add them to Manual-Only.",
}


async def record(state: ValidateState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 6: a session-model role creates VALIDATION.md from the template (state B) or updates it and appends the audit (state A)."""
    ctx = runtime.context
    decision = state.get("decision") or "compliant"
    gap_map = _gap_map(state)
    path = f"{state['phase_dir']}/{state['padded_phase']}-VALIDATION.md"
    verdict = state.get("verdict") or {}
    blocks = {
        "state": "A: update the existing VALIDATION.md"
        if state.get("input_state") == "A"
        else "B: create VALIDATION.md",
        "validation_file": path,
        "what_happened": RECORD_TEXT[decision],
        "requirements": "\n".join(r.model_dump_json() for r in gap_map.requirements) or "(none)",
        "gaps": "\n".join(g.model_dump_json() for g in gap_map.gaps) or "(none)",
        "test_infrastructure": gap_map.test_infrastructure.model_dump_json(),
        "verdict": verdict.get("body") or "(none)",
    }
    done, _, status = await run_session_role(
        role="core/workflows/validate-phase/record",
        result=RecordDone,
        task=inputs_message(ctx.prompts, blocks),
        runtime=runtime,
        tools=command_tools(ctx.prompts, "core/commands/validate-phase"),
        model_role="validate-phase:record",
        values={"phase_dir": state["phase_dir"], "padded_phase": state["padded_phase"]},
    )
    if done is None:
        return {
            "stop": "failed",
            "messages": _say(runtime, state, f"VALIDATION.md was not written ({status or 'no result'})."),
        }
    gaps = len(gap_map.gaps)
    update: dict[str, Any] = {"validation_path": path}
    if decision == "compliant":
        update.update(resolved=len(gap_map.requirements), manual_only=0)
    elif decision == "manual_only":
        update.update(resolved=len(gap_map.requirements) - gaps, manual_only=gaps)
    return update


async def commit_validation(state: ValidateState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 7: the test files first (``test(phase-N): add Nyquist validation tests``), then the document."""
    ctx = runtime.context
    n = state["phase_number"]
    files = [f for f in state.get("test_files") or [] if f]
    messages: list[str] = []
    if files:
        if isinstance(ctx.workspace, GitWorkspace):
            sha = await ctx.workspace.commit(f"test(phase-{n}): add Nyquist validation tests", files)
            messages += _say(runtime, state, f"test files committed: {sha}")
        else:
            messages += _say(runtime, state, "the workspace has no git: the test files were not committed")
    update = await commit_node(
        f"docs(phase-{n}): add/update validation strategy", [state["validation_path"] or ""]
    )(state, runtime)
    return {"messages": messages, **update}


async def present_results(state: ValidateState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 8: compliant or partial, as a progress event."""
    n = state["phase_number"]
    manual = int(state.get("manual_only") or 0)
    if manual == 0:
        text = f"GSD > PHASE {n} IS NYQUIST-COMPLIANT\nAll requirements have automated verification.\n▶ Next: /gsd:audit-milestone"
        return {"status": "compliant", "messages": _say(runtime, state, text)}
    text = f"GSD > PHASE {n} VALIDATED (PARTIAL)\n{state.get('resolved', 0)} automated, {manual} manual-only.\n▶ Retry: /gsd:validate-phase {n}"
    return {"status": "partial", "messages": _say(runtime, state, text)}


async def finish(state: ValidateState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The output of the stage."""
    out: dict[str, Any] = {"status": state.get("stop") or state.get("status") or "partial"}
    if state.get("gap_map"):
        out["gaps_found"] = len(_gap_map(state).gaps)
    return out


def _stop_or(next_node: str) -> Any:
    def route(state: Mapping[str, Any]) -> str:
        return "finish" if state.get("stop") else next_node

    return route


def build_validate_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    retry_policy: RetryPolicy | None = DEFAULT_CODE_RETRY,
    name: str = "validate-phase",
) -> Any:
    """The Nyquist validation stage as a compiled graph (module docstring); usable alone or as the ``validate-phase`` step."""
    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        ValidateState, context_schema=GSDContext, input_schema=ValidateInput, output_schema=ValidateOutput
    )
    for node_name, fn in {
        "validate_init": validate_init,
        "detect_state": detect_state,
        "discovery": discovery,
        "present_gap_plan": present_gap_plan,
        "after_auditor": after_auditor,
        "record": record,
        "commit_validation": commit_validation,
        "present_results": present_results,
        "finish": finish,
    }.items():
        builder.add_node(
            node_name, fn, retry_policy=None if node_name in ("discovery", "record") else retry_policy
        )
    add_agent_node(builder, "spawn_auditor", spawn_auditor, output_key="verdict")
    builder.add_edge(START, "validate_init")
    builder.add_conditional_edges("validate_init", _stop_or("detect_state"), ["detect_state", "finish"])
    builder.add_conditional_edges("detect_state", _stop_or("discovery"), ["discovery", "finish"])
    builder.add_conditional_edges("discovery", route_gaps, ["present_gap_plan", "record", "finish"])
    builder.add_conditional_edges("present_gap_plan", _after_plan, ["record", "spawn_auditor", "finish"])
    builder.add_edge("spawn_auditor", "after_auditor")
    builder.add_conditional_edges("after_auditor", _stop_or("record"), ["record", "finish"])
    builder.add_conditional_edges("record", _stop_or("commit_validation"), ["commit_validation", "finish"])
    builder.add_edge("commit_validation", "present_results")
    builder.add_edge("present_results", "finish")
    builder.add_edge("finish", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


# =============================================================================================
# add-tests
# =============================================================================================
class TestCounts(BaseModel):
    """One row of the results table: generated, passing, failing, blocked."""

    __test__ = False

    generated: int = 0
    passing: int = 0
    failing: int = 0
    blocked: int = 0


@described("add_tests")
class AddTestsResult(BaseModel):
    """placeholder, replaced by the glue entry"""

    unit: TestCounts = Field(default_factory=TestCounts)
    e2e: TestCounts = Field(default_factory=TestCounts)
    files: list[str] = Field(default_factory=list)
    coverage_gaps: list[str] = Field(default_factory=list)
    bugs_discovered: list[str] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)
    cancelled: bool = False


class AddTestsInput(TypedDict, total=False):
    """Input of the add-tests graph: the phase (required) and the free-text instructions that follow it."""

    phase: Any
    instructions: str


class AddTestsOutput(TypedDict, total=False):
    """Output of the add-tests graph: ``status`` (``complete``, ``cancelled``, ``invalid``, ``failed``) and the role's result."""

    status: str
    result: dict[str, Any] | None
    messages: list[str]
    answers: list[AnsweredQuestion]


class AddTestsState(StageState, total=False):
    """State of the add-tests graph."""

    instructions: str
    phase_number: str
    phase_name: str
    phase_dir: str
    inputs: dict[str, str]
    result: dict[str, Any] | None
    status: str
    stop: str | None
    messages: Annotated[list[str], operator.add]


def _tsay(runtime: Runtime[GSDContext], state: Mapping[str, Any], text: str) -> list[str]:
    emit(runtime, "add_tests", stage=ADD_TESTS_STAGE, phase=state.get("phase_number"), message=text)
    return [text]


async def project_identity(runtime: Runtime[GSDContext]) -> tuple[str, str]:
    """The project's code and title for the 'Next Up' block: ``project_code`` of the config and the first heading of PROJECT.md."""
    config = await runtime.context.gsd_config()
    code = str(config.get("project_code", "") or "")
    text = await read_optional(runtime.context.workspace, ".planning/PROJECT.md") or ""
    heading = re.search(r"^#\s+(.+?)\s*$", text, re.M)
    return code, heading.group(1) if heading else ""


async def add_tests_init(state: AddTestsState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Steps ``parse_arguments`` and ``init_context``: the phase, its directory and the artifacts, in upstream's order of priority."""
    ws = runtime.context.workspace
    arg = phase_arg(state.get("phase"))
    if arg is None:
        text = (
            "ERROR: Phase number required\nUsage: /gsd:add-tests <phase> [additional instructions]\n"
            "Example: /gsd:add-tests 12\nExample: /gsd:add-tests 12 focus on edge cases in the pricing module"
        )
        return {"stop": "invalid", "messages": _tsay(runtime, state, text)}
    facts = await phase_facts(runtime, arg)
    if not facts.found or not facts.directory:
        text = (
            f"ERROR: Phase directory not found for phase {arg}\nEnsure the phase exists in .planning/phases/"
        )
        return {"stop": "invalid", "messages": _tsay(runtime, state, text)}
    summaries = await phase_files(ws, facts.directory, "-SUMMARY.md")
    if not summaries:
        text = f"ERROR: No SUMMARY.md found for phase {arg}\nThis command works on completed phases. Run /gsd:execute-phase first."
        return {"stop": "invalid", "messages": _tsay(runtime, state, text)}
    directory = facts.directory
    contexts = [
        p
        for p in [f"{directory}/CONTEXT.md", *await phase_files(ws, directory, "-CONTEXT.md")]
        if await ws.exists(p)
    ]
    verifications = await phase_files(ws, directory, "-VERIFICATION.md")
    code, title = await project_identity(runtime)
    base = {"phase_number": facts.number or arg, "phase_name": facts.name or "", "phase_dir": directory}
    inputs = {
        "phase": f"{base['phase_number']} — {base['phase_name']}\nphase_dir: {directory}",
        "summaries": "\n".join(f"{directory}/{n}" if "/" not in n else n for n in summaries),
        "context": "\n".join(contexts) or "(none)",
        "verification": "\n".join(f"{directory}/{n}" if "/" not in n else n for n in verifications)
        or "(none)",
        "extra_instructions": state.get("instructions") or "(none)",
    }
    banner = f"### GSD ► ADD TESTS — Phase {base['phase_number']}: {base['phase_name']}"
    return {
        **base,
        "inputs": {**inputs, "project_code": code, "project_title": title},
        "messages": _tsay(runtime, state, banner),
    }


async def add_tests(state: AddTestsState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The workflow's remaining steps as one session-model role (classification, test plan, TDD and E2E generation, summary)."""
    ctx = runtime.context
    inputs = dict(state["inputs"])
    code, title = inputs.pop("project_code", ""), inputs.pop("project_title", "")
    result, _, status = await run_session_role(
        role="core/workflows/add-tests",
        result=AddTestsResult,
        task=inputs_message(ctx.prompts, inputs),
        runtime=runtime,
        tools=command_tools(ctx.prompts, "core/commands/add-tests"),
        model_role="add-tests",
        values={
            "phase_number": state["phase_number"],
            "project_code": code,
            "project_title": title,
            "extra_instructions": state.get("instructions") or "",
        },
    )
    if not isinstance(result, AddTestsResult):
        return {
            "stop": "failed",
            "messages": _tsay(runtime, state, f"Test generation did not complete ({status or 'no result'})."),
        }
    return {"result": result.model_dump(), "stop": "cancelled" if result.cancelled else None}


async def add_tests_finish(state: AddTestsState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The output of the add-tests stage."""
    return {"status": state.get("stop") or "complete", "result": state.get("result")}


def build_add_tests_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    retry_policy: RetryPolicy | None = DEFAULT_CODE_RETRY,
    name: str = "add-tests",
) -> Any:
    """The add-tests stage as a compiled graph (module docstring)."""
    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        AddTestsState, context_schema=GSDContext, input_schema=AddTestsInput, output_schema=AddTestsOutput
    )
    builder.add_node("add_tests_init", add_tests_init, retry_policy=retry_policy)
    builder.add_node("add_tests", add_tests, retry_policy=None)
    builder.add_node("finish", add_tests_finish, retry_policy=retry_policy)
    builder.add_edge(START, "add_tests_init")
    builder.add_conditional_edges("add_tests_init", _stop_or("add_tests"), ["add_tests", "finish"])
    builder.add_edge("add_tests", "finish")
    builder.add_edge("finish", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


__all__ = [
    "AddTestsInput",
    "AddTestsOutput",
    "AddTestsResult",
    "Gap",
    "GapMap",
    "GapsFilled",
    "NyquistEscalate",
    "NyquistVerdict",
    "Partial",
    "RequirementStatus",
    "TestCounts",
    "TestInfrastructure",
    "ValidateInput",
    "ValidateOutput",
    "build_add_tests_graph",
    "build_validate_graph",
]
