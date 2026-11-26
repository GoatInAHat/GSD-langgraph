"""UI design contracts: ``build_ui_graph`` (``ui-phase.md``) and ``build_ui_review_graph`` (``ui-review.md``).

Both are steps of the ``ui`` capability: ``ui-phase`` at ``plan:pre`` (``workflow.ui_phase``) and
``ui-review`` at ``verify:post`` (``workflow.ui_review``), each ``onError: skip``.

``build_ui_graph``: ``ui_init`` (1, 2) -> ``check_prerequisites`` (3, non-blocking messages) ->
``existing_spec`` (4, asks: update, view, skip; under ``auto`` the recommended Skip) -> ``researcher``
(5, agent ``gsd-ui-researcher``) -> ``after_researcher`` (6) -> ``checker`` (7, agent
``gsd-ui-checker``) -> ``after_checker`` (8) -> the revision loop of step 9, at most two revisions: a
``## REVISION_CONFLICT`` return spends no iteration and goes to the person; the same required property
twice in a row, or a third conflict, goes to the cap escalation, which asks (force approve, edit
manually, abandon) -> ``probe`` (9.5, a session-model role with the ``ui_consideration_probe`` tool)
-> ``finalize`` (10 to 12: the status, the commit, the state).

``build_ui_review_graph``: ``ui_review_init`` (0) -> ``detect_state`` (1, asks when a UI-REVIEW.md
exists; under ``auto`` the recommended View) -> ``spawn_auditor`` (3, agent ``gsd-ui-auditor``) ->
``present_score`` (4) -> ``playwright_verify`` (a role, only when a ``mcp__playwright__*`` tool is
present) -> ``commit_review`` (5).

The probe engine (:func:`probe_ui_elements`) is a port of ``src/ui-consideration-probe.cts``: the UI
adapter of the probe-core model, over :mod:`gsd_langgraph.planning.edge_probe`'s generic engine.
"""

from __future__ import annotations

import fnmatch
import json
import operator
import re
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.tools import BaseTool, StructuredTool
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import RetryPolicy
from pydantic import BaseModel, Field, TypeAdapter

from gsd_langgraph.agents import AgentResult, AgentSpec, add_agent_node
from gsd_langgraph.context import GSDContext
from gsd_langgraph.core.capabilities.common import (
    ask_carried,
    auto_rule,
    chose,
    command_tools,
    describe_failure,
    described,
    first,
    glue,
    inputs_message,
    phase_facts,
    phase_files,
    read_optional,
    render,
    run_gsd,
    run_role,
    run_session_role,
)
from gsd_langgraph.core.nodes import DEFAULT_CODE_RETRY, commit_node, emit
from gsd_langgraph.core.state import StageState
from gsd_langgraph.interaction import AnsweredQuestion
from gsd_langgraph.planning.edge_probe import (
    UNCLASSIFIED_CATEGORY,
    CoverageReport,
    Item,
    ProbeError,
    Resolution,
    Validators,
    analyze_items,
)

STAGE = "ui-phase"
REVIEW_STAGE = "ui-review"
MAX_REVISIONS = 2
"""``ui-phase.md`` step 9: the revision loop's cap."""
MAX_CONFLICTS = 3
"""A third ``REVISION_CONFLICT`` of the loop goes to the cap escalation whatever property it names."""


# =============================================================================================
# the UI-consideration probe (port of src/ui-consideration-probe.cts)
# =============================================================================================
UI_CUES: dict[str, re.Pattern[str]] = {
    "form": re.compile(
        r"\b(forms?|inputs?|fields?|submit|validation|validate|password|email|checkbox|radio|textarea)\b",
        re.I,
    ),
    "list-collection": re.compile(
        r"\b(lists?|listing|tables?|grids?|collections?|rows?|items?|cards?|feed|results?)\b", re.I
    ),
    "nav": re.compile(r"\b(nav|navigation|menus?|tabs?|breadcrumbs?|pagination|sidebars?)\b", re.I),
    "media": re.compile(r"\b(images?|img|videos?|avatars?|thumbnails?|photos?|gallery|icons?)\b", re.I),
    "interactive-control": re.compile(
        r"\b(buttons?|toggles?|switch|switches|dropdowns?|sliders?|controls?|pickers?)\b", re.I
    ),
    "static-content": re.compile(
        r"\b(labels?|headings?|titles?|paragraphs?|copy|descriptions?|text)\b", re.I
    ),
}
"""Word-boundary cues mapping element prose to a UI element kind: heuristic and intentionally lossy; an authored ``elements`` list overrides it."""
VALID_ELEMENT_KINDS = frozenset(UI_CUES)


class UITaxonomyEntry(BaseModel):
    """A UI-state category: its id, name, the element kinds that make it applicable and its question."""

    id: str
    name: str
    elements: list[str]
    consideration: str


UI_TAXONOMY: list[UITaxonomyEntry] = [
    UITaxonomyEntry(
        id="empty",
        name="Empty / no data",
        elements=["form", "list-collection", "media"],
        consideration="What is shown when there is no data — zero items, an unfilled form, or absent media?",
    ),
    UITaxonomyEntry(
        id="loading",
        name="Loading / in-flight",
        elements=["form", "list-collection", "media", "nav", "interactive-control"],
        consideration="What is shown while data or content is still loading (skeleton, spinner, progressive reveal)?",
    ),
    UITaxonomyEntry(
        id="error",
        name="Error / failure",
        elements=["form", "list-collection", "media", "nav", "interactive-control"],
        consideration="What is shown when the load or submit fails (message, retry affordance, partial fallback)?",
    ),
    UITaxonomyEntry(
        id="populated",
        name="Populated / happy path",
        elements=["list-collection", "media"],
        consideration="What does the normal populated (happy-path) state look like at a typical volume of content?",
    ),
    UITaxonomyEntry(
        id="partial",
        name="Partial / incomplete",
        elements=["form", "list-collection"],
        consideration="What is shown for partial or incomplete data — some fields or rows present, others missing?",
    ),
    UITaxonomyEntry(
        id="overflow",
        name="Overflow / truncation",
        elements=["list-collection", "nav", "static-content"],
        consideration="What happens when content exceeds its container — scroll, clip, wrap, or truncate?",
    ),
    UITaxonomyEntry(
        id="zero-one-many",
        name="Zero / one / many",
        elements=["list-collection"],
        consideration="How does the layout read at zero, one, and many items (singular vs plural copy, spacing)?",
    ),
    UITaxonomyEntry(
        id="long-text",
        name="Long text",
        elements=["form", "static-content", "interactive-control", "nav"],
        consideration="What happens with unusually long text — truncation, wrapping, ellipsis, or reflow?",
    ),
]
"""The closed taxonomy of eight shape-rooted UI content and robustness states."""
UI_VALIDATORS = Validators(
    categories=[c.id for c in UI_TAXONOMY] + [UNCLASSIFIED_CATEGORY],
    verification=["explicit", "backstop"],
    required_fields_by_verification={"explicit": ["resolution"], "backstop": ["resolution"]},
)
_UNCLASSIFIED_PROBE = "unclassified — review manually"


class UIElement(BaseModel):
    """A UI element to probe: ``text`` (and optionally its English ``text_en``) or an authored ``elements`` override."""

    id: str
    text: str | None = None
    text_en: str | None = None
    elements: list[str] | None = None


class ElementProposal(BaseModel):
    """The propose-then-confirm view of one element: detected kinds, the categories they raise, whether it is unclassified."""

    id: str
    kinds: list[str]
    categories: list[str]
    unclassified: bool


def classify_element(text: object) -> list[str]:
    """The UI element kinds whose cues occur in ``text``."""
    subject = "" if text is None else str(text)
    return [kind for kind, cue in UI_CUES.items() if cue.search(subject)]


def applicable_categories(kinds: Sequence[str]) -> list[str]:
    """The taxonomy categories relevant to any of ``kinds``, in taxonomy order."""
    wanted = set(kinds)
    return [c.id for c in UI_TAXONOMY if any(k in wanted for k in c.elements)]


def validate_element(element: UIElement) -> None:
    """Raise :class:`ProbeError` unless the element has an id, and (without a kinds override) text; ``text_en`` must be non-empty when present."""
    if not element.id.strip():
        raise ProbeError(f"element id must be a non-empty string (got {element.id!r})")
    if element.elements is None and not (element.text and element.text.strip()):
        raise ProbeError(
            f"element {element.id} text must be a non-empty string when no elements override is provided"
        )
    if element.text_en is not None and not element.text_en.strip():
        raise ProbeError(f"element {element.id} text_en must be a non-empty string when present")


def _kinds_of(element: UIElement) -> list[str]:
    if element.elements is not None:
        for kind in element.elements:
            if kind not in VALID_ELEMENT_KINDS:
                raise ProbeError(
                    f'invalid element kind "{kind}" for element {element.id} — must be one of: {", ".join(sorted(VALID_ELEMENT_KINDS))}'
                )
        return list(element.elements)
    return classify_element(element.text_en if element.text_en is not None else element.text)


def propose_considerations(element: UIElement) -> list[Item]:
    """The unresolved considerations of one element (one ``unclassified`` soft signal when no cue matched; ``elements: []`` opts out silently)."""
    validate_element(element)
    kinds = _kinds_of(element)
    if element.elements is None and not kinds:
        return [Item(requirement_id=element.id, category=UNCLASSIFIED_CATEGORY, probe=_UNCLASSIFIED_PROBE)]
    out: list[Item] = []
    for category in applicable_categories(kinds):
        entry = next(c for c in UI_TAXONOMY if c.id == category)
        out.append(Item(requirement_id=element.id, category=category, probe=entry.consideration))
    return out


def propose_elements(elements: Sequence[UIElement]) -> list[ElementProposal]:
    """The propose-then-confirm view of every element (deterministic: re-running on an unchanged spec gives the same rows)."""
    out: list[ElementProposal] = []
    for element in elements:
        validate_element(element)
        kinds = _kinds_of(element)
        unclassified = element.elements is None and not kinds
        out.append(
            ElementProposal(
                id=element.id,
                kinds=kinds,
                categories=[] if unclassified else applicable_categories(kinds),
                unclassified=unclassified,
            )
        )
    return out


def analyze_ui_coverage(
    elements: Sequence[UIElement], resolutions: Sequence[Resolution] = ()
) -> CoverageReport:
    """The UI coverage of ``elements`` under ``resolutions``; duplicate element ids and invalid resolutions raise :class:`ProbeError`."""
    items: list[Item] = []
    seen: set[str] = set()
    for element in elements:
        validate_element(element)
        if element.id in seen:
            raise ProbeError(f"duplicate element id {element.id!r}")
        seen.add(element.id)
        items.extend(propose_considerations(element))
    return analyze_items(items, list(resolutions), UI_VALIDATORS)


def auto_resolve(items: Sequence[Item]) -> list[Resolution]:
    """The deterministic ``--auto`` floor: every applicable item resolves to ``backstop`` carrying its question; an unclassified item stays unresolved; nothing is ever dismissed."""
    out: list[Resolution] = []
    for item in items:
        if item.category == UNCLASSIFIED_CATEGORY:
            out.append(
                Resolution(requirement_id=item.requirement_id, category=item.category, status="unresolved")
            )
        else:
            out.append(
                Resolution(
                    requirement_id=item.requirement_id,
                    category=item.category,
                    status="resolved",
                    verification="backstop",
                    resolution=item.probe,
                )
            )
    return out


def probe_ui_elements(
    elements: Sequence[Mapping[str, Any]], resolutions: Sequence[Mapping[str, Any]] = ()
) -> dict[str, Any]:
    """The report of the probe as JSON-able data: ``{items, coverage, elements}``; raises :class:`ProbeError` on bad input.

    A text that still holds the ``<replace: …>`` placeholder of upstream's heredoc template, and an
    empty array, are refused as upstream's guards refuse them: never an empty coverage.
    """
    if not elements:
        raise ProbeError(
            "elements is empty: populate it from the UI-SPEC's described surfaces before this step runs"
        )
    parsed = [UIElement.model_validate(e) for e in elements]
    if any(e.text is not None and "<replace:" in e.text for e in parsed):
        raise ProbeError(
            "an element still holds the <replace: …> placeholder: write the element's description from the UI-SPEC"
        )
    report = analyze_ui_coverage(parsed, [Resolution.model_validate(r) for r in resolutions])
    out = report.as_upstream()
    out["elements"] = [p.model_dump() for p in propose_elements(parsed)]
    return out


class _ProbeArgs(BaseModel):
    elements: list[dict[str, Any]] = Field(
        description="One object per UI element or surface: { id, text, text_en?, elements? }."
    )
    resolutions: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Resolutions to merge: { requirement_id, category, status, verification?, resolution?, reason? }.",
    )


def ui_probe_tool(description: str) -> BaseTool:
    """The ``ui_consideration_probe`` tool of the probe role (``description`` is the glue entry ``tool.ui_consideration_probe``)."""

    async def run(elements: list[dict[str, Any]], resolutions: list[dict[str, Any]] | None = None) -> str:
        try:
            return json.dumps(probe_ui_elements(elements, resolutions or []), indent=2)
        except (ProbeError, ValueError) as error:
            return f"ERROR: {error}"

    return StructuredTool.from_function(
        coroutine=run, name="ui_consideration_probe", description=description, args_schema=_ProbeArgs
    )


# =============================================================================================
# results of the roles
# =============================================================================================
@described("ui_spec_complete")
class UISpecComplete(AgentResult):
    """placeholder, replaced by the glue entry"""

    marker: Literal["## UI-SPEC COMPLETE"] = "## UI-SPEC COMPLETE"


@described("ui_spec_blocked")
class UISpecBlocked(AgentResult):
    """placeholder, replaced by the glue entry"""

    marker: Literal["## UI-SPEC BLOCKED"] = "## UI-SPEC BLOCKED"


@described("revision_conflict")
class RevisionConflict(AgentResult):
    """placeholder, replaced by the glue entry"""

    marker: Literal["## REVISION_CONFLICT"] = "## REVISION_CONFLICT"
    required_properties: list[str] = Field(default_factory=list)


ResearcherResult = UISpecComplete | UISpecBlocked | RevisionConflict
_RESEARCHER: TypeAdapter[Any] = TypeAdapter(Annotated[ResearcherResult, Field(discriminator="marker")])


@described("ui_spec_verified")
class UISpecVerified(AgentResult):
    """placeholder, replaced by the glue entry"""

    marker: Literal["## UI-SPEC VERIFIED"] = "## UI-SPEC VERIFIED"


@described("ui_issues_found")
class UIIssuesFound(AgentResult):
    """placeholder, replaced by the glue entry"""

    marker: Literal["## ISSUES FOUND"] = "## ISSUES FOUND"
    blocking_issues: list[str] = Field(default_factory=list)


CheckerResult = UISpecVerified | UIIssuesFound
_CHECKER: TypeAdapter[Any] = TypeAdapter(Annotated[CheckerResult, Field(discriminator="marker")])


@described("probe")
class ProbeResult(BaseModel):
    """placeholder, replaced by the glue entry"""

    written: bool = True
    unresolved: int = 0
    stopped: bool = False


@described("ui_review_complete")
class UIReviewComplete(AgentResult):
    """placeholder, replaced by the glue entry"""

    marker: Literal["## UI REVIEW COMPLETE"] = "## UI REVIEW COMPLETE"
    overall_score: int = 0
    pillars: dict[str, int] = Field(default_factory=dict)
    top_fixes: list[str] = Field(default_factory=list)


@described("playwright")
class PlaywrightResult(BaseModel):
    """placeholder, replaced by the glue entry"""

    ran: bool = True


# =============================================================================================
# ui-phase
# =============================================================================================
class UIInput(TypedDict, total=False):
    """Input of the ui-phase graph: the phase (a number, a ``PhaseRef``, or none for the next unplanned one) and ``auto``."""

    phase: Any
    auto: bool
    hook_point: str
    paths: dict[str, str]


class UIOutput(TypedDict, total=False):
    """Output of the ui-phase graph.

    ``status``: ``approved`` (the checker verified the spec, or it was force-approved), ``viewed``,
    ``blocked`` (the researcher could not write the contract), ``edit_manually``, ``abandoned``,
    ``skipped`` (the capability is off), ``invalid`` or ``failed``.
    """

    status: str
    ui_spec_path: str | None
    revisions: int
    forced: bool
    messages: list[str]
    answers: list[AnsweredQuestion]


class UIState(StageState, total=False):
    """State of the ui-phase graph."""

    auto: bool
    hook_point: str
    paths: dict[str, str]
    phase_number: str
    phase_name: str
    padded_phase: str
    phase_dir: str
    commit_docs: bool
    has_context: bool
    state_path: str | None
    roadmap_path: str | None
    requirements_path: str | None
    context_path: str | None
    research_path: str | None
    sketch_findings_path: str | None
    ui_spec_path: str
    existing: bool
    revision_count: int
    conflicts: int
    last_conflict_property: str | None
    escalate: bool
    decision: str
    issues: str
    resolution: str
    forced: bool
    researcher: dict[str, Any] | None
    checker: dict[str, Any] | None
    status: str
    stop: str | None
    messages: Annotated[list[str], operator.add]


def _say(runtime: Runtime[GSDContext], state: Mapping[str, Any], text: str, stage: str = STAGE) -> list[str]:
    emit(runtime, "ui", stage=stage, phase=state.get("phase_number"), message=text)
    return [text]


def _stop_or(next_node: str) -> Any:
    def route(state: Mapping[str, Any]) -> str:
        return "finish" if state.get("stop") else next_node

    return route


async def ui_init(state: UIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Steps 1 and 2: config, the phase (the next unplanned one when none is given), the paths, the sketch findings."""
    ctx = runtime.context
    ws = ctx.workspace
    config = await ctx.gsd_config()
    if not config.workflow.ui_phase:
        text = "UI phase is disabled in config. Enable via /gsd:settings."
        return {"stop": "skipped", "messages": _say(runtime, state, text)}
    facts = await phase_facts(runtime, state.get("phase"), default="next_unplanned")
    if not facts.planning_exists:
        return {
            "stop": "invalid",
            "messages": _say(runtime, state, "Error: no planning directory — run /gsd:new-project first."),
        }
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
    research = first(await phase_files(ws, directory, "-RESEARCH.md"))
    sketch = first(sorted(await ws.glob(".claude/skills/sketch-findings-*/SKILL.md")))
    spec = first(await phase_files(ws, directory, "-UI-SPEC.md"))
    padded = facts.padded or ""
    return {
        "phase_number": facts.number or "",
        "phase_name": facts.name or "",
        "padded_phase": padded,
        "phase_dir": directory,
        "commit_docs": facts.commit_docs,
        "has_context": facts.has_context,
        "state_path": facts.state_path,
        "roadmap_path": facts.roadmap_path,
        "requirements_path": facts.requirements_path,
        "context_path": f"{directory}/{context}" if context and "/" not in context else context,
        "research_path": f"{directory}/{research}" if research and "/" not in research else research,
        "sketch_findings_path": sketch,
        "ui_spec_path": f"{directory}/{padded}-UI-SPEC.md",
        "existing": spec is not None,
        "revision_count": 0,
        "conflicts": 0,
        "last_conflict_property": None,
    }


async def check_prerequisites(state: UIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 3: missing CONTEXT.md or RESEARCH.md warn and go on; sketch findings are announced as locked."""
    n = state["phase_number"]
    messages: list[str] = []
    if not state.get("has_context"):
        messages += _say(
            runtime,
            state,
            f"No CONTEXT.md found for Phase {n}.\nRecommended: run /gsd:discuss-phase {n} first to capture design preferences.\n"
            "Continuing without user decisions — UI researcher will ask all questions.",
        )
    if not state.get("research_path"):
        messages += _say(
            runtime,
            state,
            f"No RESEARCH.md found for Phase {n}.\nNote: stack decisions (component library, styling approach) will be asked during UI research.",
        )
    if state.get("sketch_findings_path"):
        messages += _say(
            runtime,
            state,
            f"⚡ Sketch findings detected: {state['sketch_findings_path']}\n   Validated design decisions from /gsd:sketch will be loaded into the UI researcher.\n"
            "   Pre-validated decisions (layout, palette, typography, spacing) should be treated as locked — not re-asked.",
        )
    return {"messages": messages}


async def existing_spec(state: UIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 4: an existing UI-SPEC.md asks update, view or skip; under ``auto`` the choice is Skip (the only non-destructive one)."""
    if not state.get("existing"):
        return {"decision": "researcher"}
    answer, recorded = await ask_carried(
        "core.ui.existing_spec",
        runtime,
        state,
        {"phase": state["phase_number"]},
        phase=state["phase_number"],
        stage=STAGE,
        rules=[auto_rule("core.ui.existing_spec")],
    )
    messages: list[str] = []
    if answer.by == "rule":
        messages = _say(runtime, state, "[auto] UI-SPEC exists — reusing as-is, proceeding to verification.")
    if chose(answer, "View"):
        text = await read_optional(runtime.context.workspace, state["ui_spec_path"]) or ""
        return {"stop": "viewed", "answers": [recorded], "messages": [*messages, *_say(runtime, state, text)]}
    return {
        "decision": "checker" if chose(answer, "Skip") else "researcher",
        "answers": [recorded],
        "messages": messages,
    }


def _after_existing(state: Mapping[str, Any]) -> str:
    if state.get("stop"):
        return "finish"
    return str(state.get("decision") or "researcher")


RESEARCHER = AgentSpec(role="core/agents/gsd-ui-researcher", result=ResearcherResult)
CHECKER = AgentSpec(role="core/agents/gsd-ui-checker", result=CheckerResult)


def _prompt_values(state: Mapping[str, Any]) -> dict[str, object]:
    return {
        "phase_number": state["phase_number"],
        "phase_name": state["phase_name"],
        "phase_dir": state["phase_dir"],
        "padded_phase": state["padded_phase"],
        "state_path": state.get("state_path") or "",
        "roadmap_path": state.get("roadmap_path") or "",
        "requirements_path": state.get("requirements_path") or "",
        "context_path": state.get("context_path") or "",
        "research_path": state.get("research_path") or "",
        "sketch_findings_path": state.get("sketch_findings_path") or "",
    }


async def researcher(state: UIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 5, and the re-spawn of step 9: one run of ``gsd-ui-researcher``; a revision appends the revision block and the chosen resolution."""
    ctx = runtime.context
    config = await ctx.gsd_config()
    task = render(
        ctx.prompts,
        "core/workflows/ui-phase/researcher",
        {**_prompt_values(state), "commit_docs": str(config.commit_docs).lower()},
    )
    if state.get("issues"):
        task += "\n" + render(ctx.prompts, "core/workflows/ui-phase/revision", {"issues": state["issues"]})
        if state.get("resolution"):
            task += f"\nThe person's resolution of the conflict: {state['resolution']}\n"
    emit(runtime, "agent", stage=STAGE, phase=state.get("phase_number"), message="Spawning UI researcher")
    result = await run_role(
        RESEARCHER, task, runtime, stage=STAGE, phase=state.get("phase_number"), state=state
    )
    if isinstance(result, UISpecComplete | UISpecBlocked | RevisionConflict):
        return {"researcher": result.model_dump()}
    return {"researcher": {"fault": describe_failure(result) or "the researcher returned no marker"}}


async def after_researcher(state: UIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 6 (first run) and the return of a revision: COMPLETE goes to the checker, BLOCKED stops; a conflict spends no iteration."""
    raw = state.get("researcher") or {}
    revising = bool(state.get("issues"))
    if "fault" in raw:
        return {
            "stop": "failed",
            "messages": _say(runtime, state, f"The UI researcher returned no result ({raw['fault']})."),
        }
    result = _RESEARCHER.validate_python(raw)
    if isinstance(result, RevisionConflict) and revising:
        return {"decision": "conflict"}
    if revising:
        return {
            "decision": "checker",
            "revision_count": int(state.get("revision_count", 0)) + 1,
            "last_conflict_property": None,
        }
    if isinstance(result, UISpecBlocked):
        return {"stop": "blocked", "messages": _say(runtime, state, result.body or "UI-SPEC BLOCKED")}
    if isinstance(result, UISpecComplete):
        return {"decision": "checker", "messages": _say(runtime, state, result.body or "UI-SPEC COMPLETE")}
    return {
        "stop": "failed",
        "messages": _say(
            runtime, state, "The UI researcher returned a revision conflict outside a revision."
        ),
    }


def _after_researcher_router(state: Mapping[str, Any]) -> str:
    if state.get("stop"):
        return "finish"
    return str(state.get("decision") or "checker")


async def checker(state: UIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 7: one run of ``gsd-ui-checker`` over the seven dimensions."""
    ctx = runtime.context
    config = await ctx.gsd_config()
    task = render(
        ctx.prompts,
        "core/workflows/ui-phase/checker",
        {**_prompt_values(state), "ui_safety_gate": str(config.workflow.ui_safety_gate).lower()},
    )
    emit(runtime, "agent", stage=STAGE, phase=state.get("phase_number"), message="Spawning UI checker")
    result = await run_role(CHECKER, task, runtime, stage=STAGE, phase=state.get("phase_number"), state=state)
    if isinstance(result, UISpecVerified | UIIssuesFound):
        return {"checker": result.model_dump()}
    return {"checker": {"fault": describe_failure(result) or "the checker returned no marker"}}


async def after_checker(state: UIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 8: VERIFIED goes to the probe, ISSUES FOUND to the revision loop."""
    raw = state.get("checker") or {}
    if "fault" in raw:
        return {
            "stop": "failed",
            "messages": _say(runtime, state, f"The UI checker returned no result ({raw['fault']})."),
        }
    result = _CHECKER.validate_python(raw)
    if isinstance(result, UISpecVerified):
        return {
            "decision": "probe",
            "issues": "",
            "messages": _say(runtime, state, result.body or "UI-SPEC VERIFIED"),
        }
    issues = "\n".join(result.blocking_issues) or result.body
    return {
        "decision": "revise",
        "issues": issues,
        "messages": _say(runtime, state, result.body or "ISSUES FOUND"),
    }


def _after_checker_router(state: Mapping[str, Any]) -> str:
    if state.get("stop"):
        return "finish"
    return "probe" if state.get("decision") == "probe" else "revise_gate"


async def revise_gate(state: UIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 9: under the cap the researcher is re-spawned with the issues; at the cap (or after a stall) the person decides."""
    if int(state.get("revision_count", 0)) < MAX_REVISIONS and not state.get("escalate"):
        return {"decision": "researcher"}
    answer, recorded = await ask_carried(
        "core.ui.max_iterations",
        runtime,
        state,
        {"issues": state.get("issues", "")},
        phase=state["phase_number"],
        stage=STAGE,
    )
    if chose(answer, "Force"):
        return {"decision": "probe", "forced": True, "answers": [recorded]}
    status = "edit_manually" if chose(answer, "Edit") else "abandoned"
    return {"stop": status, "answers": [recorded]}


def _after_gate(state: Mapping[str, Any]) -> str:
    if state.get("stop"):
        return "finish"
    return str(state.get("decision") or "researcher")


async def conflict(state: UIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """A ``## REVISION_CONFLICT`` return: no iteration is spent and the checker is not re-run; the person picks a resolution.

    The same required property twice in a row (no successful revision between), or the third conflict
    of the loop, is a stall: it goes to the cap escalation, so declining to spend an iteration cannot
    make the loop unbounded.
    """
    raw = state.get("researcher") or {}
    result = RevisionConflict.model_validate(raw)
    properties = result.required_properties or [result.body[:80]]
    conflicts = int(state.get("conflicts", 0)) + 1
    repeated = state.get("last_conflict_property") in properties
    if repeated or conflicts >= MAX_CONFLICTS:
        return {
            "conflicts": conflicts,
            "escalate": True,
            "decision": "revise_gate",
            "last_conflict_property": properties[0],
        }
    answer, recorded = await ask_carried(
        "core.ui.revision_conflict",
        runtime,
        state,
        {"conflict": result.body},
        phase=state["phase_number"],
        stage=STAGE,
        data={"required_properties": properties},
    )
    resolution = answer.value
    return {
        "conflicts": conflicts,
        "last_conflict_property": properties[0],
        "resolution": resolution,
        "decision": "researcher",
        "answers": [recorded],
    }


def _after_conflict(state: Mapping[str, Any]) -> str:
    return "revise_gate" if state.get("escalate") else "researcher"


async def probe(state: UIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 9.5: the UI-consideration probe, after the checker approved (or the spec was force-approved), as a session-model role."""
    ctx = runtime.context
    tool = ui_probe_tool(glue(ctx.prompts, "tool.ui_consideration_probe"))
    blocks = {
        "phase": f"{state['phase_number']} — {state['phase_name']}",
        "ui_spec": state["ui_spec_path"],
        "mode": "--auto" if state.get("auto") else "interactive",
    }
    result, _, status = await run_session_role(
        role="core/workflows/ui-phase/probe",
        result=ProbeResult,
        task=inputs_message(ctx.prompts, blocks),
        runtime=runtime,
        tools=command_tools(ctx.prompts, "core/commands/ui-phase"),
        extra_tools=lambda _s, _r: [tool],
        model_role="ui-phase:probe",
    )
    if result is None:
        return {
            "messages": _say(
                runtime,
                state,
                f"The UI-consideration probe did not complete ({status or 'no result'}); the UI-SPEC stands without it.",
            )
        }
    return {}


async def present_status(state: UIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 10: the final status and the next step, as a progress event."""
    n = state["phase_number"]
    raw = state.get("checker") or {}
    flags = len(re.findall(r"\bFLAG\b", str(raw.get("body", ""))))
    lines = [
        "### GSD ► UI-SPEC READY ✓",
        f"**Phase {n}: {state['phase_name']}** — UI design contract approved",
        "Dimensions: 7/7 passed"
        if not state.get("forced")
        else "Dimensions: force-approved with blocking issues accepted",
    ]
    if flags:
        lines.append(f"Recommendations: {flags} (non-blocking)")
    if state.get("has_context"):
        lines.append(
            f"**Plan Phase {n}** — planner will use UI-SPEC.md as design context\n`/clear` then: `/gsd:plan-phase {n}`"
        )
    else:
        lines.append(
            f"**Discuss Phase {n}** — gather implementation context before planning\n`/clear` then: `/gsd:discuss-phase {n}`\n(or `/gsd:plan-phase {n}` to skip discussion)"
        )
    return {"messages": _say(runtime, state, "\n\n".join(lines))}


async def commit_ui_spec(state: UIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 11: the UI-SPEC commit (``commit_docs`` and a git workspace permitting)."""
    return await commit_node(f"docs({state['padded_phase']}): UI design contract", [state["ui_spec_path"]])(
        state, runtime
    )


async def record_state(state: UIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 12: ``state record-session`` (the stopping point and the resume file)."""
    await run_gsd(
        runtime.context.workspace,
        [
            "state",
            "record-session",
            "--stopped-at",
            f"Phase {state['phase_number']} UI-SPEC approved",
            "--resume-file",
            state["ui_spec_path"],
        ],
    )
    return {}


async def ui_finish(state: UIState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The output of the ui-phase stage."""
    return {
        "status": state.get("stop") or "approved",
        "ui_spec_path": state.get("ui_spec_path"),
        "revisions": int(state.get("revision_count", 0)),
        "forced": bool(state.get("forced")),
    }


spawn_researcher = researcher
"""Upstream's step 5 (``Spawn gsd-ui-researcher``) is :func:`researcher`."""
revise = researcher
"""Upstream's step 9 re-spawns the researcher with the revision block: :func:`researcher` appends it when ``issues`` is set."""
spawn_checker = checker
"""Upstream's step 7 (``Spawn gsd-ui-checker``) is :func:`checker`."""


def build_ui_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    retry_policy: RetryPolicy | None = DEFAULT_CODE_RETRY,
    name: str = "ui-phase",
) -> Any:
    """The ui-phase stage as a compiled graph (module docstring); usable alone or as the ``ui-phase`` step at ``plan:pre``."""
    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        UIState, context_schema=GSDContext, input_schema=UIInput, output_schema=UIOutput
    )
    for node_name, fn in {
        "ui_init": ui_init,
        "check_prerequisites": check_prerequisites,
        "existing_spec": existing_spec,
        "after_researcher": after_researcher,
        "after_checker": after_checker,
        "revise_gate": revise_gate,
        "conflict": conflict,
        "present_status": present_status,
        "commit_ui_spec": commit_ui_spec,
        "record_state": record_state,
        "finish": ui_finish,
    }.items():
        builder.add_node(
            node_name,
            fn,
            retry_policy=None if node_name in ("revise_gate", "conflict", "existing_spec") else retry_policy,
        )
    builder.add_node("probe", probe, retry_policy=None)
    add_agent_node(builder, "researcher", researcher, output_key="researcher")
    add_agent_node(builder, "checker", checker, output_key="checker")
    builder.add_edge(START, "ui_init")
    builder.add_conditional_edges(
        "ui_init", _stop_or("check_prerequisites"), ["check_prerequisites", "finish"]
    )
    builder.add_edge("check_prerequisites", "existing_spec")
    builder.add_conditional_edges("existing_spec", _after_existing, ["researcher", "checker", "finish"])
    builder.add_edge("researcher", "after_researcher")
    builder.add_conditional_edges(
        "after_researcher", _after_researcher_router, ["checker", "conflict", "finish"]
    )
    builder.add_edge("checker", "after_checker")
    builder.add_conditional_edges("after_checker", _after_checker_router, ["probe", "revise_gate", "finish"])
    builder.add_conditional_edges("revise_gate", _after_gate, ["researcher", "probe", "finish"])
    builder.add_conditional_edges("conflict", _after_conflict, ["researcher", "revise_gate"])
    builder.add_edge("probe", "present_status")
    builder.add_edge("present_status", "commit_ui_spec")
    builder.add_edge("commit_ui_spec", "record_state")
    builder.add_edge("record_state", "finish")
    builder.add_edge("finish", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


# =============================================================================================
# ui-review
# =============================================================================================
class UIReviewInput(TypedDict, total=False):
    """Input of the ui-review graph: the phase (a number, a ``PhaseRef``, or none for the last executed one) and ``auto``."""

    phase: Any
    auto: bool
    hook_point: str
    paths: dict[str, str]


class UIReviewOutput(TypedDict, total=False):
    """Output of the ui-review graph: ``status`` (``reviewed``, ``viewed``, ``not_executed``, ``invalid``, ``failed``), the review's path and score."""

    status: str
    review_path: str | None
    overall_score: int | None
    pillars: dict[str, int]
    messages: list[str]
    answers: list[AnsweredQuestion]


class UIReviewState(StageState, total=False):
    """State of the ui-review graph."""

    auto: bool
    hook_point: str
    paths: dict[str, str]
    phase_number: str
    phase_name: str
    padded_phase: str
    phase_dir: str
    interaction_capture: bool
    summary_files: list[str]
    plan_files: list[str]
    ui_spec_path: str | None
    context_path: str | None
    review_path: str
    auditor: dict[str, Any] | None
    overall_score: int | None
    pillars: dict[str, int]
    status: str
    stop: str | None
    messages: Annotated[list[str], operator.add]


def _rsay(runtime: Runtime[GSDContext], state: Mapping[str, Any], text: str) -> list[str]:
    return _say(runtime, state, text, REVIEW_STAGE)


async def ui_review_init(state: UIReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Steps 0 and 1: the phase (the last executed one when none is given), the summaries, the baseline files and the existing review."""
    ctx = runtime.context
    ws = ctx.workspace
    config = await ctx.gsd_config()
    facts = await phase_facts(runtime, state.get("phase"), default="last_completed")
    if not facts.found or not facts.directory:
        return {
            "stop": "invalid",
            "messages": _rsay(runtime, state, "Error: no phase to audit; give a phase number."),
        }
    directory = facts.directory
    summaries = await phase_files(ws, directory, "-SUMMARY.md")
    base = {
        "phase_number": facts.number or "",
        "phase_name": facts.name or "",
        "padded_phase": facts.padded or "",
        "phase_dir": directory,
        "interaction_capture": bool(config.workflow.ui_interaction_capture),
        "review_path": f"{directory}/{facts.padded}-UI-REVIEW.md",
    }
    banner = _rsay(runtime, base, f"### GSD ► UI AUDIT — PHASE {base['phase_number']}: {base['phase_name']}")
    if not summaries:
        n = base["phase_number"]
        return {
            **base,
            "stop": "not_executed",
            "messages": [
                *banner,
                *_rsay(runtime, base, f"Phase {n} not executed. Run /gsd:execute-phase {n} first."),
            ],
        }
    spec = first(await phase_files(ws, directory, "-UI-SPEC.md"))
    context = first(await phase_files(ws, directory, "CONTEXT.md")) or first(
        await phase_files(ws, directory, "-CONTEXT.md")
    )
    return {
        **base,
        "summary_files": [f"{directory}/{n}" if "/" not in n else n for n in summaries],
        "plan_files": [
            f"{directory}/{n}" if "/" not in n else n for n in await phase_files(ws, directory, "-PLAN.md")
        ],
        "ui_spec_path": f"{directory}/{spec}" if spec and "/" not in spec else spec,
        "context_path": f"{directory}/{context}" if context and "/" not in context else context,
        "messages": banner,
    }


async def detect_state(state: UIReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 1: an existing UI-REVIEW.md asks re-audit or view; under ``auto`` the choice is View."""
    if not await runtime.context.workspace.exists(state["review_path"]):
        return {}
    answer, recorded = await ask_carried(
        "core.ui_review.existing",
        runtime,
        state,
        {"phase": state["phase_number"]},
        phase=state["phase_number"],
        stage=REVIEW_STAGE,
        rules=[auto_rule("core.ui_review.existing")],
    )
    messages: list[str] = []
    if answer.by == "rule":
        messages = _rsay(runtime, state, "[auto] UI-REVIEW.md exists — reusing as-is.")
    if chose(answer, "View"):
        text = await read_optional(runtime.context.workspace, state["review_path"]) or ""
        return {
            "stop": "viewed",
            "answers": [recorded],
            "messages": [*messages, *_rsay(runtime, state, text)],
        }
    return {"answers": [recorded], "messages": messages}


AUDITOR = AgentSpec(role="core/agents/gsd-ui-auditor", result=UIReviewComplete)


async def spawn_auditor(state: UIReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 3: one run of ``gsd-ui-auditor`` against the UI-SPEC when there is one, else against the abstract pillars."""
    ctx = runtime.context
    task = render(
        ctx.prompts,
        "core/workflows/ui-review/auditor",
        {
            "phase_number": state["phase_number"],
            "phase_name": state["phase_name"],
            "summary_paths": ", ".join(state.get("summary_files") or []),
            "plan_paths": ", ".join(state.get("plan_files") or []),
            "ui_spec_path": state.get("ui_spec_path") or "",
            "context_path": state.get("context_path") or "",
            "phase_dir": state["phase_dir"],
            "padded_phase": state["padded_phase"],
            "interaction_capture": str(bool(state.get("interaction_capture"))).lower(),
        },
    )
    emit(runtime, "agent", stage=REVIEW_STAGE, phase=state.get("phase_number"), message="Spawning UI auditor")
    result = await run_role(
        AUDITOR, task, runtime, stage=REVIEW_STAGE, phase=state.get("phase_number"), state=state
    )
    if isinstance(result, UIReviewComplete):
        return {"auditor": result.model_dump()}
    return {"auditor": {"fault": describe_failure(result) or "the auditor returned no marker"}}


async def present_score(state: UIReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 4: the score summary, as a progress event."""
    raw = state.get("auditor") or {}
    if "fault" in raw:
        return {
            "stop": "failed",
            "messages": _rsay(runtime, state, f"The UI auditor returned no result ({raw['fault']})."),
        }
    result = UIReviewComplete.model_validate(raw)
    pillars = result.pillars
    rows = "\n".join(f"| {name} | {score}/4 |" for name, score in pillars.items())
    fixes = "\n".join(f"{i}. {fix}" for i, fix in enumerate(result.top_fixes[:3], 1))
    text = (
        f"### GSD ► UI AUDIT COMPLETE ✓\n\n**Phase {state['phase_number']}: {state['phase_name']}** — Overall: {result.overall_score}/24\n\n"
        f"| Pillar | Score |\n|--------|-------|\n{rows}\n\nTop fixes:\n{fixes}\n\nFull review: {state['review_path']}\n\n"
        f"## ▶ Next\n\n`/clear` then:\n\n- `/gsd:verify-work {state['phase_number']}` — UAT testing before phase completion"
    )
    return {
        "overall_score": result.overall_score,
        "pillars": pillars,
        "messages": _rsay(runtime, state, text),
    }


def _playwright_tools(ctx: GSDContext) -> list[str]:
    return [t.name for t in ctx.tools if fnmatch.fnmatch(t.name, "mcp__playwright__*")]


async def playwright_verify(state: UIReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The automated UI verification: runs only when ``mcp__playwright__*`` tools are present (the section's own condition)."""
    ctx = runtime.context
    if not _playwright_tools(ctx):
        return {}
    blocks = {
        "ui_spec": state.get("ui_spec_path") or "(none)",
        "ui_review": state["review_path"],
    }
    allowed = command_tools(ctx.prompts, "core/commands/ui-review") or []
    result, _, status = await run_session_role(
        role="core/workflows/ui-review/playwright-verify",
        result=PlaywrightResult,
        task=inputs_message(ctx.prompts, blocks),
        runtime=runtime,
        tools=[*allowed, "mcp__playwright__*"],
        model_role="ui-review:playwright",
    )
    if result is None:
        return {
            "messages": _rsay(
                runtime, state, f"The automated UI verification did not complete ({status or 'no result'})."
            )
        }
    return {}


async def commit_review(state: UIReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 5: the review's commit (``commit_docs`` and a git workspace permitting)."""
    return await commit_node(f"docs({state['padded_phase']}): UI audit review", [state["review_path"]])(
        state, runtime
    )


async def ui_review_finish(state: UIReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The output of the ui-review stage."""
    return {
        "status": state.get("stop") or "reviewed",
        "review_path": state.get("review_path"),
        "overall_score": state.get("overall_score"),
        "pillars": state.get("pillars") or {},
    }


def build_ui_review_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    retry_policy: RetryPolicy | None = DEFAULT_CODE_RETRY,
    name: str = "ui-review",
) -> Any:
    """The ui-review stage as a compiled graph (module docstring); usable alone or as the ``ui-review`` step at ``verify:post``."""
    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        UIReviewState, context_schema=GSDContext, input_schema=UIReviewInput, output_schema=UIReviewOutput
    )
    for node_name, fn in {
        "ui_review_init": ui_review_init,
        "detect_state": detect_state,
        "present_score": present_score,
        "commit_review": commit_review,
        "finish": ui_review_finish,
    }.items():
        builder.add_node(node_name, fn, retry_policy=None if node_name == "detect_state" else retry_policy)
    builder.add_node("playwright_verify", playwright_verify, retry_policy=None)
    add_agent_node(builder, "spawn_auditor", spawn_auditor, output_key="auditor")
    builder.add_edge(START, "ui_review_init")
    builder.add_conditional_edges("ui_review_init", _stop_or("detect_state"), ["detect_state", "finish"])
    builder.add_conditional_edges("detect_state", _stop_or("spawn_auditor"), ["spawn_auditor", "finish"])
    builder.add_edge("spawn_auditor", "present_score")
    builder.add_conditional_edges(
        "present_score", _stop_or("playwright_verify"), ["playwright_verify", "finish"]
    )
    builder.add_edge("playwright_verify", "commit_review")
    builder.add_edge("commit_review", "finish")
    builder.add_edge("finish", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


__all__ = [
    "UI_CUES",
    "UI_TAXONOMY",
    "UI_VALIDATORS",
    "CheckerResult",
    "ElementProposal",
    "ProbeResult",
    "ResearcherResult",
    "RevisionConflict",
    "UIElement",
    "UIInput",
    "UIIssuesFound",
    "UIOutput",
    "UIReviewComplete",
    "UIReviewInput",
    "UIReviewOutput",
    "UISpecBlocked",
    "UISpecComplete",
    "UISpecVerified",
    "analyze_ui_coverage",
    "applicable_categories",
    "auto_resolve",
    "build_ui_graph",
    "build_ui_review_graph",
    "classify_element",
    "probe_ui_elements",
    "propose_considerations",
    "propose_elements",
    "ui_probe_tool",
]
