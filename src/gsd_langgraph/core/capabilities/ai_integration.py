"""AI design contracts: ``build_ai_integration_graph`` (``ai-integration-phase.md``) and ``build_eval_review_graph`` (``eval-review.md``).

``build_ai_integration_graph`` is registered as the step of the ``ai-integration`` capability at
``plan:pre`` (``workflow.ai_integration_phase``, ``onError: skip``).  Its flow follows the workflow's
steps:

``ai_init`` (1, 2) -> ``check_prerequisites`` (3) -> ``existing_spec`` (4, asks: update, view, skip;
under ``auto`` the recommended Skip) -> ``spawn_selector`` (5, agent ``gsd-framework-selector``, which
interviews the person itself with ``AskUserQuestion``) -> ``init_ai_spec`` (6) -> ``spawn_researcher``
(7, agent ``gsd-ai-researcher``) -> ``spawn_domain`` (8, agent ``gsd-domain-researcher``) ->
``spawn_eval_planner`` (9, agent ``gsd-eval-planner``) -> ``validate_ai_spec`` (10: seven mechanical
checks; a failure asks re-run or continue) -> ``commit_ai_spec`` (11) -> ``present_completion`` (12).

Steps 7 and 8 run one after the other, not in parallel: both write disjoint sections of one AI-SPEC.md
with the ``Edit`` tool, and upstream says they MUST be sequential (a confirmed 40 % lost-update race
on parallel dispatch, #3096).

``build_eval_review_graph`` (``eval-review.md``, the ``eval-review`` command): ``eval_init`` ->
``eval_detect_state`` (A: AI-SPEC and SUMMARY; B: SUMMARY only, audited against general practice; C:
not executed) -> ``spawn_eval_auditor`` (agent ``gsd-eval-auditor``) -> ``parse_result`` ->
``present_eval_summary`` -> ``commit_eval_review``.
"""

from __future__ import annotations

import operator
import re
from collections.abc import Mapping
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import RetryPolicy
from pydantic import BaseModel, Field

from gsd_langgraph.agents import AgentSpec, add_agent_node
from gsd_langgraph.context import GSDContext
from gsd_langgraph.core.capabilities.common import (
    ask_carried,
    auto_rule,
    chose,
    describe_failure,
    described,
    first,
    phase_facts,
    phase_files,
    read_optional,
    render,
    run_role,
)
from gsd_langgraph.core.nodes import DEFAULT_CODE_RETRY, commit_node, emit
from gsd_langgraph.core.state import StageState
from gsd_langgraph.interaction import AnsweredQuestion

STAGE = "ai-integration-phase"
EVAL_STAGE = "eval-review"
MAX_RERUNS = 2
"""An added bound (design D8): the validation question may send a step back twice before the stage goes on."""
VERDICTS = ("PRODUCTION READY", "NEEDS WORK", "SIGNIFICANT GAPS", "NOT IMPLEMENTED")


@described("framework_recommendation")
class FrameworkRecommendation(BaseModel):
    """placeholder, replaced by the glue entry"""

    primary: str = ""
    rationale: str = ""
    alternative: str = ""
    alternative_reason: str = ""
    system_type: str = ""
    model_provider: str = ""
    eval_concerns: str = ""
    hard_constraints: list[str] = Field(default_factory=list)
    existing_ecosystem: list[str] = Field(default_factory=list)


# =============================================================================================
# the completeness check of AI-SPEC.md (step 10)
# =============================================================================================
def _strip_comments(text: str) -> str:
    return re.sub(r"<!--.*?-->", "", text, flags=re.S)


def _section(text: str, heading: str) -> str:
    """The body of the ``## <heading>`` section (up to the next ``## ``), comments removed."""
    found = re.search(rf"^##\s+{re.escape(heading)}[^\n]*\n(.*?)(?=^##\s|\Z)", text, re.M | re.S)
    return _strip_comments(found.group(1)) if found else ""


def _subsection(section: str, heading: str) -> str:
    found = re.search(rf"^###\s+{re.escape(heading)}[^\n]*\n(.*?)(?=^###\s|\Z)", section, re.M | re.S)
    return found.group(1) if found else ""


def _code_blocks(text: str) -> list[str]:
    return re.findall(r"```[^\n]*\n(.*?)```", text, re.S)


def _filled_block(body: str, template_body: str) -> bool:
    """A fenced block that holds something besides the template's placeholder lines."""
    template_lines = {line.strip() for line in template_body.splitlines() if line.strip()}
    for block in _code_blocks(body):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if any(line not in template_lines for line in lines):
            return True
    return False


def _table_rows(text: str) -> list[list[str]]:
    """The data rows of every markdown table of ``text`` (each table's header and separator are skipped)."""
    out: list[list[str]] = []
    block: list[str] = []
    for line in [*text.splitlines(), ""]:
        if line.strip().startswith("|"):
            block.append(line)
            continue
        for row in block[2:]:
            out.append([c.strip() for c in row.strip().strip("|").split("|")])
        block = []
    return out


def validate_ai_spec(spec: str, template: str) -> list[str]:
    """The checks of step 10, each a sentence naming what is missing; an empty list means the spec is complete.

    Section 2 has a framework name (not the placeholder); section 1b has at least one domain rubric
    ingredient (Good, Bad, Stakes); section 3 has a non-empty code block for the entry point pattern;
    section 4b has a Pydantic example; section 5 has a row in the dimensions table; section 6 has a
    guardrail or an explicit ``N/A``; the checklist at the end has three or more items checked.
    ``template`` is the carried AI-SPEC template, whose placeholder lines do not count as content.
    """
    missing: list[str] = []
    name = re.search(r"\*\*Selected Framework:\*\*(.*)", _section(spec, "2. Framework Decision"))
    if not (name and name.group(1).strip()):
        missing.append("Section 2: a framework name (the selected framework is still a placeholder)")
    rubric = _subsection(_section(spec, "1b. Domain Context"), "What Domain Experts Evaluate Against")
    if not (
        re.search(r"\bGood\b", rubric) and re.search(r"\bBad\b", rubric) and re.search(r"\bStakes\b", rubric)
    ):
        missing.append("Section 1b: at least one domain rubric ingredient (Good / Bad / Stakes)")
    s3, t3 = (
        _section(spec, "3. Framework Quick Reference"),
        _section(template, "3. Framework Quick Reference"),
    )
    if not _filled_block(_subsection(s3, "Entry Point Pattern"), _subsection(t3, "Entry Point Pattern")):
        missing.append("Section 3: a non-empty code block (the entry point pattern)")
    s4b, t4b = (
        _section(spec, "4b. AI Systems Best Practices"),
        _section(template, "4b. AI Systems Best Practices"),
    )
    if not (
        _filled_block(
            _subsection(s4b, "Structured Outputs with Pydantic"),
            _subsection(t4b, "Structured Outputs with Pydantic"),
        )
        and "pydantic" in s4b.lower()
    ):
        missing.append("Section 4b: a Pydantic example")
    s5 = _section(spec, "5. Evaluation Strategy")
    dimensions = _subsection(s5, "Dimensions")
    if not any(row and row[0] for row in _table_rows(dimensions)):
        missing.append("Section 5: at least one row in the dimensions table")
    s6 = _section(spec, "6. Guardrails")
    if not (
        re.search(r"N/A", s6)
        or any(row and row[0] and not re.fullmatch(r"-*", row[0]) for row in _table_rows(s6))
    ):
        missing.append('Section 6: at least one guardrail or an explicit "N/A for internal tool" note')
    tail = spec[spec.rfind("Checklist") :] if "Checklist" in spec else ""
    if len(re.findall(r"^\s*-\s*\[[xX]\]", tail, re.M)) < 3:
        missing.append("The checklist at the end: three or more items checked")
    return missing


_STEP_OF = {
    "Section 1b": "domain",
    "Section 2": "researcher",
    "Section 3": "researcher",
    "Section 4b": "researcher",
    "Section 5": "eval_planner",
    "Section 6": "eval_planner",
    "The checklist": "eval_planner",
}


def _step_for(missing: str) -> str:
    return next((node for prefix, node in _STEP_OF.items() if missing.startswith(prefix)), "eval_planner")


# =============================================================================================
# ai-integration-phase
# =============================================================================================
class AIInput(TypedDict, total=False):
    """Input of the ai-integration graph: the phase (a number, a ``PhaseRef``, or none for the next unplanned one) and ``auto``."""

    phase: Any
    auto: bool
    hook_point: str
    paths: dict[str, str]


class AIOutput(TypedDict, total=False):
    """Output of the ai-integration graph.

    ``status``: ``complete``, ``viewed``, ``skipped`` (the capability is off, or the existing spec kept),
    ``invalid``, or ``failed`` (the framework selection returned nothing).
    """

    status: str
    ai_spec_path: str | None
    framework: str | None
    missing: list[str]
    messages: list[str]
    answers: list[AnsweredQuestion]


class AIState(StageState, total=False):
    """State of the ai-integration graph."""

    auto: bool
    hook_point: str
    paths: dict[str, str]
    phase_number: str
    phase_name: str
    phase_slug: str
    phase_goal: str
    padded_phase: str
    phase_dir: str
    has_context: bool
    context_path: str | None
    requirements_path: str | None
    ai_spec_path: str
    existing: bool
    baseline: bool
    selection: dict[str, Any] | None
    missing: list[str]
    reruns: int
    decision: str
    status: str
    stop: str | None
    messages: Annotated[list[str], operator.add]


def _say(runtime: Runtime[GSDContext], state: Mapping[str, Any], text: str, stage: str = STAGE) -> list[str]:
    emit(runtime, "ai", stage=stage, phase=state.get("phase_number"), message=text)
    return [text]


def _stop_or(next_node: str) -> Any:
    def route(state: Mapping[str, Any]) -> str:
        return "finish" if state.get("stop") else next_node

    return route


async def phase_goal(runtime: Runtime[GSDContext], number: str) -> str:
    """The ROADMAP's goal of phase ``number`` (empty when there is none)."""
    from gsd_langgraph.planning import PlanningTree, analyze_roadmap
    from gsd_langgraph.planning.phase_id import phase_key

    analysis = await analyze_roadmap(PlanningTree(runtime.context.workspace))
    for phase in analysis.phases:
        if phase_key(phase.number) == phase_key(number):
            return phase.goal or ""
    return ""


async def ai_init(state: AIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Steps 1 and 2: config, the phase (the next unplanned one when none is given), its goal and paths."""
    ctx = runtime.context
    ws = ctx.workspace
    config = await ctx.gsd_config()
    if not config.workflow.ai_integration_phase:
        return {
            "stop": "skipped",
            "messages": _say(runtime, state, "AI phase is disabled in config. Enable via /gsd:settings."),
        }
    facts = await phase_facts(runtime, state.get("phase"), default="next_unplanned")
    if not facts.planning_exists:
        return {"stop": "invalid", "messages": _say(runtime, state, "Error — run /gsd:new-project first.")}
    if not facts.found or not facts.directory:
        return {
            "stop": "invalid",
            "messages": _say(
                runtime, state, "Error: phase not found. Run /gsd:progress to see available phases."
            ),
        }
    directory = facts.directory
    context = first(await phase_files(ws, directory, "CONTEXT.md")) or first(
        await phase_files(ws, directory, "-CONTEXT.md")
    )
    spec = first(await phase_files(ws, directory, "-AI-SPEC.md"))
    number = facts.number or ""
    base = {
        "phase_number": number,
        "phase_name": facts.name or "",
        "phase_slug": facts.slug or "",
        "phase_goal": await phase_goal(runtime, number),
        "padded_phase": facts.padded or "",
        "phase_dir": directory,
        "has_context": facts.has_context,
        "context_path": f"{directory}/{context}" if context and "/" not in context else context,
        "requirements_path": facts.requirements_path,
        "ai_spec_path": f"{directory}/{facts.padded}-AI-SPEC.md",
        "existing": spec is not None,
        "reruns": 0,
    }
    return base


async def check_prerequisites(state: AIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 3: a missing CONTEXT.md warns and goes on."""
    if state.get("has_context"):
        return {}
    n = state["phase_number"]
    text = (
        f"No CONTEXT.md found for Phase {n}.\nRecommended: run /gsd:discuss-phase {n} first to capture framework preferences.\n"
        "Continuing without user decisions — framework selector will ask all questions."
    )
    return {"messages": _say(runtime, state, text)}


async def existing_spec(state: AIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 4: an existing AI-SPEC.md asks update, view or skip; under ``auto`` the choice is Skip.

    Update re-runs the stage with the existing spec as its baseline, so step 6 does not copy the
    template over it.
    """
    if not state.get("existing"):
        return {}
    answer, recorded = await ask_carried(
        "core.ai.existing_spec",
        runtime,
        state,
        {"phase": state["phase_number"]},
        phase=state["phase_number"],
        stage=STAGE,
        rules=[auto_rule("core.ai.existing_spec")],
    )
    messages: list[str] = []
    if answer.by == "rule":
        messages = _say(runtime, state, "[auto] AI-SPEC exists — reusing as-is.")
    if chose(answer, "View"):
        text = await read_optional(runtime.context.workspace, state["ai_spec_path"]) or ""
        return {"stop": "viewed", "answers": [recorded], "messages": [*messages, *_say(runtime, state, text)]}
    if chose(answer, "Skip"):
        return {"stop": "skipped", "answers": [recorded], "messages": messages}
    return {"baseline": True, "answers": [recorded], "messages": messages}


SELECTOR = AgentSpec(role="core/agents/gsd-framework-selector", result=FrameworkRecommendation)
RESEARCHER = AgentSpec(role="core/agents/gsd-ai-researcher", result=None)
DOMAIN = AgentSpec(role="core/agents/gsd-domain-researcher", result=None)
EVAL_PLANNER = AgentSpec(role="core/agents/gsd-eval-planner", result=None)


def _values(state: Mapping[str, Any]) -> dict[str, object]:
    selection = state.get("selection") or {}
    return {
        "phase_number": state["phase_number"],
        "phase_name": state["phase_name"],
        "phase_goal": state.get("phase_goal", ""),
        "ai_spec_path": state["ai_spec_path"],
        "context_path": state.get("context_path") or "",
        "requirements_path": state.get("requirements_path") or "",
        "primary_framework": selection.get("primary", ""),
        "system_type": selection.get("system_type", ""),
        "model_provider": selection.get("model_provider", ""),
    }


async def spawn_selector(state: AIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 5: one run of ``gsd-framework-selector``; an empty return stops the stage with upstream's message."""
    ctx = runtime.context
    task = render(ctx.prompts, "core/workflows/ai-integration-phase/selector", _values(state))
    emit(
        runtime,
        "agent",
        stage=STAGE,
        phase=state.get("phase_number"),
        message="Step 1/4 — Framework Selection...",
    )
    result = await run_role(
        SELECTOR, task, runtime, stage=STAGE, phase=state.get("phase_number"), state=state
    )
    if isinstance(result, FrameworkRecommendation) and result.primary.strip():
        return {"selection": result.model_dump()}
    n = state["phase_number"]
    text = f"Framework selection failed. Re-run /gsd:ai-integration-phase {n} or answer the framework question in /gsd:discuss-phase {n} first."
    return {
        "selection": None,
        "stop": "failed",
        "messages": _say(runtime, state, f"{text} ({describe_failure(result) or 'no recommendation'})"),
    }


async def init_ai_spec(state: AIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 6: AI-SPEC.md from the template, its header filled from the phase and the selector's recommendation."""
    ctx = runtime.context
    path = state["ai_spec_path"]
    if state.get("baseline") and await ctx.workspace.exists(path):
        return {}
    selection = state["selection"] or {}
    text = ctx.prompts.text("core/templates/AI-SPEC")
    text = text.replace("{N}", state["phase_number"]).replace("{phase_name}", state["phase_name"])
    for label, value in (
        ("System Type", selection.get("system_type", "")),
        ("Selected Framework", selection.get("primary", "")),
    ):
        text = re.sub(
            rf"(\*\*{label}:\*\*)[ \t]*<!--.*?-->",
            lambda m: f"{m.group(1)} {value}",  # noqa: B023 - applied within this iteration
            text,
            count=1,
            flags=re.S,
        )
    text = text.replace(
        "| Framework | Ruled Out Because |\n|-----------|------------------|\n| | |",
        f"| Framework | Ruled Out Because |\n|-----------|------------------|\n| {selection.get('alternative', '')} | {selection.get('alternative_reason', '')} |",
    )
    await ctx.workspace.write_text(path, text)
    return {}


async def _spawn(
    state: AIState, runtime: Runtime[GSDContext], spec: AgentSpec, key: str, banner: str
) -> dict[str, Any]:
    ctx = runtime.context
    emit(runtime, "agent", stage=STAGE, phase=state.get("phase_number"), message=banner)
    result = await run_role(
        spec,
        render(ctx.prompts, f"core/workflows/ai-integration-phase/{key}", _values(state)),
        runtime,
        stage=STAGE,
        phase=state.get("phase_number"),
        state=state,
    )
    fault = describe_failure(result)
    if fault is None:
        return {}
    return {
        "messages": _say(
            runtime,
            state,
            f"Warning: {spec.name} did not complete ({fault}); the completeness check below will say what is missing.",
        )
    }


async def spawn_researcher(state: AIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 7: one run of ``gsd-ai-researcher`` (Sections 3, 4 and 4b); ``Edit`` only on the shared AI-SPEC.md."""
    selection = state.get("selection") or {}
    return await _spawn(
        state,
        runtime,
        RESEARCHER,
        "researcher",
        f"Step 2/4 — Researching {selection.get('primary', '')} docs + AI systems best practices...",
    )


async def spawn_domain(state: AIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 8, strictly after step 7: one run of ``gsd-domain-researcher`` (Section 1b)."""
    return await _spawn(
        state,
        runtime,
        DOMAIN,
        "domain",
        "Step 3/4 — Researching domain context and expert evaluation criteria...",
    )


async def spawn_eval_planner(state: AIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 9: one run of ``gsd-eval-planner`` (Sections 5, 6 and 7)."""
    return await _spawn(
        state,
        runtime,
        EVAL_PLANNER,
        "eval-planner",
        "Step 4/4 — Designing evaluation strategy from domain + technical context...",
    )


async def check_ai_spec(state: AIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 10: read the completed AI-SPEC.md and run :func:`validate_ai_spec`; what is missing goes to the person."""
    ctx = runtime.context
    spec = await read_optional(ctx.workspace, state["ai_spec_path"]) or ""
    missing = validate_ai_spec(spec, ctx.prompts.text("core/templates/AI-SPEC"))
    return {"missing": missing}


async def validation_question(state: AIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The question of step 10: re-run the step that owns the first missing section, or continue anyway."""
    missing = state.get("missing") or []
    if not missing:
        return {"decision": "commit"}
    if int(state.get("reruns", 0)) >= MAX_RERUNS:
        text = "AI-SPEC.md is still missing required content after two re-runs; continuing: " + "; ".join(
            missing
        )
        return {"decision": "commit", "messages": _say(runtime, state, text)}
    answer, recorded = await ask_carried(
        "core.ai.validation_failed",
        runtime,
        state,
        {"missing": "\n".join(f"- {m}" for m in missing)},
        phase=state["phase_number"],
        stage=STAGE,
        data={"missing": missing},
    )
    if chose(answer, "Re-run"):
        return {
            "decision": _step_for(missing[0]),
            "reruns": int(state.get("reruns", 0)) + 1,
            "answers": [recorded],
        }
    return {"decision": "commit", "answers": [recorded]}


def _after_validation(state: Mapping[str, Any]) -> str:
    return {
        "researcher": "spawn_researcher",
        "domain": "spawn_domain",
        "eval_planner": "spawn_eval_planner",
    }.get(str(state.get("decision")), "commit_ai_spec")


async def commit_ai_spec(state: AIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 11: the AI-SPEC.md commit (``commit_docs`` and a git workspace permitting)."""
    framework = (state.get("selection") or {}).get("primary", "")
    return await commit_node(
        f"docs({state['phase_slug']}): generate AI-SPEC.md — {framework} + domain context + eval strategy",
        [state["ai_spec_path"]],
    )(state, runtime)


async def present_completion(state: AIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 12: the completion block, as a progress event."""
    selection = state.get("selection") or {}
    spec = await read_optional(runtime.context.workspace, state["ai_spec_path"]) or ""
    vertical = re.search(r"\*\*Industry Vertical:\*\*[ \t]*(.*)", _strip_comments(spec))
    text = (
        f"### GSD ► AI-SPEC COMPLETE — PHASE {state['phase_number']}: {state['phase_name']}\n\n"
        f"◆ Framework: {selection.get('primary', '')}\n◆ System Type: {selection.get('system_type', '')}\n"
        f"◆ Domain: {vertical.group(1).strip() if vertical else ''}\n◆ Eval Dimensions: {selection.get('eval_concerns', '')}\n"
        f"◆ Tracing Default: Arize Phoenix (or detected existing tool)\n◆ Output: {state['ai_spec_path']}\n\n"
        f"Next step:\n  /gsd:plan-phase {state['phase_number']}   — planner will consume AI-SPEC.md"
    )
    return {"messages": _say(runtime, state, text)}


async def ai_finish(state: AIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The output of the ai-integration stage."""
    return {
        "status": state.get("stop") or "complete",
        "ai_spec_path": state.get("ai_spec_path"),
        "framework": (state.get("selection") or {}).get("primary"),
    }


def build_ai_integration_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    retry_policy: RetryPolicy | None = DEFAULT_CODE_RETRY,
    name: str = "ai-integration-phase",
) -> Any:
    """The ai-integration stage as a compiled graph (module docstring); usable alone or as the ``ai-integration-phase`` step at ``plan:pre``."""
    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        AIState, context_schema=GSDContext, input_schema=AIInput, output_schema=AIOutput
    )
    for node_name, fn in {
        "ai_init": ai_init,
        "check_prerequisites": check_prerequisites,
        "existing_spec": existing_spec,
        "init_ai_spec": init_ai_spec,
        "check_ai_spec": check_ai_spec,
        "validation_question": validation_question,
        "commit_ai_spec": commit_ai_spec,
        "present_completion": present_completion,
        "finish": ai_finish,
    }.items():
        builder.add_node(
            node_name,
            fn,
            retry_policy=None if node_name in ("existing_spec", "validation_question") else retry_policy,
        )
    add_agent_node(builder, "spawn_selector", spawn_selector, output_key="selection")
    add_agent_node(builder, "spawn_researcher", spawn_researcher)
    add_agent_node(builder, "spawn_domain", spawn_domain)
    add_agent_node(builder, "spawn_eval_planner", spawn_eval_planner)
    builder.add_edge(START, "ai_init")
    builder.add_conditional_edges(
        "ai_init", _stop_or("check_prerequisites"), ["check_prerequisites", "finish"]
    )
    builder.add_edge("check_prerequisites", "existing_spec")
    builder.add_conditional_edges("existing_spec", _stop_or("spawn_selector"), ["spawn_selector", "finish"])
    builder.add_conditional_edges("spawn_selector", _stop_or("init_ai_spec"), ["init_ai_spec", "finish"])
    builder.add_edge("init_ai_spec", "spawn_researcher")
    builder.add_edge("spawn_researcher", "spawn_domain")
    builder.add_edge("spawn_domain", "spawn_eval_planner")
    builder.add_edge("spawn_eval_planner", "check_ai_spec")
    builder.add_edge("check_ai_spec", "validation_question")
    builder.add_conditional_edges(
        "validation_question",
        _after_validation,
        ["spawn_researcher", "spawn_domain", "spawn_eval_planner", "commit_ai_spec"],
    )
    builder.add_edge("commit_ai_spec", "present_completion")
    builder.add_edge("present_completion", "finish")
    builder.add_edge("finish", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


# =============================================================================================
# eval-review
# =============================================================================================
class EvalInput(TypedDict, total=False):
    """Input of the eval-review graph: the phase (a number, a ``PhaseRef``, or none for the last executed one) and ``auto``."""

    phase: Any
    auto: bool
    hook_point: str
    paths: dict[str, str]


class EvalOutput(TypedDict, total=False):
    """Output of the eval-review graph: ``status`` (``reviewed``, ``viewed``, ``not_executed``, ``invalid``, ``failed``), the score, the verdict and the critical-gap count."""

    status: str
    review_path: str | None
    overall_score: int | None
    verdict: str | None
    critical_gap_count: int | None
    messages: list[str]
    answers: list[AnsweredQuestion]


class EvalState(StageState, total=False):
    """State of the eval-review graph."""

    auto: bool
    hook_point: str
    paths: dict[str, str]
    phase_number: str
    phase_name: str
    phase_slug: str
    padded_phase: str
    phase_dir: str
    input_state: str
    summary_files: list[str]
    plan_files: list[str]
    ai_spec_path: str | None
    review_path: str
    overall_score: int | None
    verdict: str | None
    critical_gap_count: int | None
    status: str
    stop: str | None
    messages: Annotated[list[str], operator.add]


def _esay(runtime: Runtime[GSDContext], state: Mapping[str, Any], text: str) -> list[str]:
    return _say(runtime, state, text, EVAL_STAGE)


async def eval_init(state: EvalState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Steps 0 and 1: the phase (the last executed one when none is given), the files, the state A, B or C, the existing review."""
    ws = runtime.context.workspace
    facts = await phase_facts(runtime, state.get("phase"), default="last_completed")
    if not facts.found or not facts.directory:
        return {
            "stop": "invalid",
            "messages": _esay(runtime, state, "Error: no phase to audit; give a phase number."),
        }
    directory = facts.directory
    summaries = await phase_files(ws, directory, "-SUMMARY.md")
    spec = first(await phase_files(ws, directory, "-AI-SPEC.md"))
    base = {
        "phase_number": facts.number or "",
        "phase_name": facts.name or "",
        "phase_slug": facts.slug or "",
        "padded_phase": facts.padded or "",
        "phase_dir": directory,
        "review_path": f"{directory}/{facts.padded}-EVAL-REVIEW.md",
    }
    banner = _esay(
        runtime, base, f"### GSD ► EVAL AUDIT — PHASE {base['phase_number']}: {base['phase_name']}"
    )
    if not summaries:
        n = base["phase_number"]
        return {
            **base,
            "stop": "not_executed",
            "messages": [
                *banner,
                *_esay(runtime, base, f"Phase {n} not executed. Run /gsd:execute-phase {n} first."),
            ],
        }
    return {
        **base,
        "input_state": "A" if spec else "B",
        "summary_files": [f"{directory}/{n}" if "/" not in n else n for n in summaries],
        "plan_files": [
            f"{directory}/{n}" if "/" not in n else n for n in await phase_files(ws, directory, "-PLAN.md")
        ],
        "ai_spec_path": f"{directory}/{spec}" if spec and "/" not in spec else spec,
        "messages": banner,
    }


async def eval_detect_state(state: EvalState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 1: an existing EVAL-REVIEW.md asks re-audit or view (under ``auto``: View); State B warns and goes on."""
    messages: list[str] = []
    update: dict[str, Any] = {}
    if await runtime.context.workspace.exists(state["review_path"]):
        answer, recorded = await ask_carried(
            "core.eval.existing",
            runtime,
            state,
            {"phase": state["phase_number"]},
            phase=state["phase_number"],
            stage=EVAL_STAGE,
            rules=[auto_rule("core.eval.existing")],
        )
        if answer.by == "rule":
            messages += _esay(runtime, state, "[auto] EVAL-REVIEW.md exists — reusing as-is.")
        update["answers"] = [recorded]
        if chose(answer, "View"):
            text = await read_optional(runtime.context.workspace, state["review_path"]) or ""
            return {**update, "stop": "viewed", "messages": [*messages, *_esay(runtime, state, text)]}
    if state.get("input_state") == "B":
        n = state["phase_number"]
        messages += _esay(
            runtime,
            state,
            f"No AI-SPEC.md found for Phase {n}.\nAudit will evaluate against general AI eval best practices rather than a phase-specific plan.\n"
            f"Consider running /gsd:ai-integration-phase {n} before implementation next time.",
        )
    return {**update, "messages": messages}


EVAL_AUDITOR = AgentSpec(role="core/agents/gsd-eval-auditor", result=None)


async def spawn_eval_auditor(state: EvalState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 3: one run of ``gsd-eval-auditor``, which writes EVAL-REVIEW.md itself."""
    ctx = runtime.context
    task = render(
        ctx.prompts,
        "core/workflows/eval-review/auditor",
        {
            "phase_number": state["phase_number"],
            "phase_name": state["phase_name"],
            "summary_paths": ", ".join(state.get("summary_files") or []),
            "plan_paths": ", ".join(state.get("plan_files") or []),
            "ai_spec_path": state.get("ai_spec_path") or "",
            "ai_spec_path_or_none": state.get("ai_spec_path") or "none",
            "phase_dir": state["phase_dir"],
            "padded_phase": state["padded_phase"],
            "state": state.get("input_state", "A"),
        },
    )
    emit(runtime, "agent", stage=EVAL_STAGE, phase=state.get("phase_number"), message="Spawning eval auditor")
    result = await run_role(
        EVAL_AUDITOR, task, runtime, stage=EVAL_STAGE, phase=state.get("phase_number"), state=state
    )
    fault = describe_failure(result)
    return {"messages": _esay(runtime, state, f"Error: the eval auditor failed: {fault}")} if fault else {}


def parse_eval_review(text: str) -> dict[str, Any]:
    """``overall_score``, ``verdict`` and ``critical_gap_count`` of an EVAL-REVIEW.md (step 4): ``None`` where the report does not say."""
    score = re.search(r"\*\*Overall Score:\*\*\s*(\d+)\s*/\s*100", text)
    verdict = re.search(r"\*\*Verdict:\*\*\s*(.+)", text)
    gaps = re.search(r"^##\s+Critical Gaps[^\n]*\n(.*?)(?=^##\s|\Z)", text, re.M | re.S)
    count = None
    if gaps:
        body = gaps.group(1)
        count = len(re.findall(r"^\s*(?:[-*]|\d+\.)\s+\S", body, re.M)) + len(
            [r for r in _table_rows(body) if r and r[0]]
        )
    name = verdict.group(1).strip().strip("*").strip() if verdict else None
    name = next((v for v in VERDICTS if name and v in name.upper()), name)
    return {
        "overall_score": int(score.group(1)) if score else None,
        "verdict": name,
        "critical_gap_count": count,
    }


async def parse_result(state: EvalState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 4: read the written EVAL-REVIEW.md; a report that is not there is a failed audit, never a score of nothing."""
    text = await read_optional(runtime.context.workspace, state["review_path"])
    if text is None:
        return {
            "stop": "failed",
            "messages": _esay(
                runtime, state, f"Warning: the auditor completed but {state['review_path']} was not written."
            ),
        }
    return parse_eval_review(text)


async def present_eval_summary(state: EvalState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 5: the summary and the next step the verdict calls for, as a progress event."""
    verdict = state.get("verdict") or ""
    if verdict == "PRODUCTION READY":
        advice = "  Next step: /gsd:plan-phase (next phase) or deploy"
    elif verdict == "NEEDS WORK":
        advice = (
            f"  Address critical gaps in EVAL-REVIEW.md, then re-run /gsd:eval-review {state['phase_number']}"
        )
    else:
        advice = "  Review AI-SPEC.md evaluation plan. Critical eval dimensions are not implemented.\n  Do not deploy until gaps are addressed."
    text = (
        f"### GSD ► EVAL AUDIT COMPLETE — PHASE {state['phase_number']}: {state['phase_name']}\n\n"
        f"◆ Score: {state.get('overall_score')}/100\n◆ Verdict: {verdict}\n◆ Critical Gaps: {state.get('critical_gap_count')}\n"
        f"◆ Output: {state['review_path']}\n\n{advice}"
    )
    return {"messages": _esay(runtime, state, text)}


async def commit_eval_review(state: EvalState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 6: the EVAL-REVIEW.md commit (``commit_docs`` and a git workspace permitting)."""
    return await commit_node(
        f"docs({state['phase_slug']}): add EVAL-REVIEW.md — score {state.get('overall_score')}/100 ({state.get('verdict')})",
        [state["review_path"]],
    )(state, runtime)


async def eval_finish(state: EvalState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The output of the eval-review stage."""
    return {
        "status": state.get("stop") or "reviewed",
        "review_path": state.get("review_path"),
        "overall_score": state.get("overall_score"),
        "verdict": state.get("verdict"),
        "critical_gap_count": state.get("critical_gap_count"),
    }


def build_eval_review_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    retry_policy: RetryPolicy | None = DEFAULT_CODE_RETRY,
    name: str = "eval-review",
) -> Any:
    """The eval-review stage as a compiled graph (module docstring)."""
    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        EvalState, context_schema=GSDContext, input_schema=EvalInput, output_schema=EvalOutput
    )
    for node_name, fn in {
        "eval_init": eval_init,
        "eval_detect_state": eval_detect_state,
        "parse_result": parse_result,
        "present_eval_summary": present_eval_summary,
        "commit_eval_review": commit_eval_review,
        "finish": eval_finish,
    }.items():
        builder.add_node(
            node_name, fn, retry_policy=None if node_name == "eval_detect_state" else retry_policy
        )
    add_agent_node(builder, "spawn_eval_auditor", spawn_eval_auditor)
    builder.add_edge(START, "eval_init")
    builder.add_conditional_edges("eval_init", _stop_or("eval_detect_state"), ["eval_detect_state", "finish"])
    builder.add_conditional_edges(
        "eval_detect_state", _stop_or("spawn_eval_auditor"), ["spawn_eval_auditor", "finish"]
    )
    builder.add_edge("spawn_eval_auditor", "parse_result")
    builder.add_conditional_edges(
        "parse_result", _stop_or("present_eval_summary"), ["present_eval_summary", "finish"]
    )
    builder.add_edge("present_eval_summary", "commit_eval_review")
    builder.add_edge("commit_eval_review", "finish")
    builder.add_edge("finish", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


__all__ = [
    "AIInput",
    "AIOutput",
    "EvalInput",
    "EvalOutput",
    "FrameworkRecommendation",
    "build_ai_integration_graph",
    "build_eval_review_graph",
    "parse_eval_review",
    "validate_ai_spec",
]
