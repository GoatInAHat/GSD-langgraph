"""The plan stage of the gsd-core edition: upstream's ``plan-phase`` workflow as a graph.

:func:`build_plan_graph` returns a compiled graph that takes a phase from its context to checked
PLAN.md files, in upstream's order (``gsd-core/workflows/plan-phase.md``):

``init`` (arguments, phase, paths; ``--reviews`` prerequisite) → ``closed_phase_gate`` →
``express`` (``--prd`` / ``--ingest``) → ``context_check`` → ``context_drift`` →
``research_decision`` → ``research`` → ``research_route`` (research-only exit) →
``validation_strategy`` → hooks ``plan:pre`` → ``codebase_drift`` → ``existing_plans`` →
``verify_nyquist`` → ``pattern_map`` → ``api_surface`` → ``specless_probe`` → ``planner`` (or
chunked: ``outline`` → ``dispatch_wave`` → ``plan_wave`` (one ``Send`` per outline row of the
wave) → ``wave_join``) → ``planner_route`` → ``probes`` → ``checker`` → ``revision_router`` →
``revise`` → ``revise_route`` ... → ``bounce`` → ``requirements_coverage`` →
``decision_coverage`` → ``bookkeeping`` → hooks ``plan:post`` → ``finish``.

The revision router is the algorithm of ``references/revision-loop.md`` with plan-phase §12's
bindings: at most 3 checker runs (2 revisions); a stall (the blocker + warning count does not
fall) asks "Proceed anyway" / "Adjust approach", and re-entry by "Adjust approach" is bounded at 2;
``## REVISION_CONFLICT`` spends no iteration, is recorded in REVIEWS.md's writer-owned slot when
plan-review convergence is on, and escalates on the third conflict return or on the same
``required_property`` twice in a row; at the cap the person chooses "Force proceed" / "Provide
guidance and retry" / "Abandon".  INFO issues never trigger a revision.

The result models of the planner, the checker, the phase researcher and the pattern mapper are
defined here and exported for the other stages (quick, verify-work gap planning):
:data:`PlannerResult`, :class:`CheckerResult`, :data:`ResearcherResult`,
:class:`PatternMappingComplete`.  :class:`CheckerResult` validates upstream's rule that "the
sentinel never decides alone": a ``## VERIFICATION PASSED`` return that lists a blocker or warning
is ``## ISSUES FOUND``, and an issue with a missing or unknown severity is a blocker.

Extension points: hooks at ``plan:pre`` (contributions into ``planner`` reach the planner prompt)
and ``plan:post``; :class:`PlanOverrides` replaces the checker (a compiled graph whose output has
``checker``) or the researcher; every question has a stable id (``core.plan.*``) that an
:class:`~gsd_langgraph.interaction.AnswerPolicy` may answer.  Nodes a ``Step(replaces=...)`` may
replace: none (use the overrides).
"""

from __future__ import annotations

import datetime as _dt
import json
import operator
import re
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Annotated, Any, Literal, TypedDict

import yaml
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, Send
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from gsd_langgraph.agents import AgentSpec, add_agent_node
from gsd_langgraph.context import GSDContext
from gsd_langgraph.core.nodes import (
    add_code_node,
    agent_node,
    blocked_router,
    commit_node,
    emit,
    hook_point,
)
from gsd_langgraph.core.state import (
    BlockedInfo,
    Issue,
    PhaseRef,
    PlanRef,
    StageState,
    last_value,
    merge_dicts,
)
from gsd_langgraph.hooks import Gate, Step, point_router
from gsd_langgraph.interaction import Answer, AnsweredQuestion, Question, ask, ask_many, record
from gsd_langgraph.prompts.registry import DATA_ROOT, PromptRegistry
from gsd_langgraph.workspace.protocol import Workspace

STAGE = "plan"
MAX_CHECKER_RUNS = 3
"""plan-phase §12: at most 3 checker runs (2 revisions)."""
MAX_STALL_REENTRIES = 2
"""plan-phase §12: "Adjust approach" re-enters planning at most twice."""
MAX_CONFLICT_RETURNS = 3
"""revision-loop.md: the third REVISION_CONFLICT return of a loop escalates."""
CROSS_PHASE_CONTEXT_WINDOW = 500_000
"""plan-phase §1: the planner prompt carries the cross-phase enrichment from this context window on."""
TP_KEYWORDS = ("architecture", "approach", "strategy", "pattern", "vs", "alternative")
"""plan-phase §11: the architectural tradeoff keywords that call the thinking partner."""
PLAN_PRE_DEDICATED = ("research", "pattern-mapper", "drift", "intel", "ai-integration", "ui")
"""Capabilities whose plan:pre hooks the graph runs with nodes of its own (plan-pre-dispatch.md's table)."""

# Glue of this stage (descriptions of the result schemas); the prompt-facing intro line is read
# from the context's registry at run time, so a caller's override applies.
_GLUE: Mapping[str, Any] = tomllib.loads((DATA_ROOT / "glue" / "plan.toml").read_text(encoding="utf-8"))


def _d(*path: str) -> str:
    node: Any = _GLUE["schema"]
    for part in path:
        node = node[part]
    return str(node)


# =============================================================================================
# Result models (agent contracts of references/agent-contracts.md and the agent files)
# =============================================================================================
class OutlineRow(BaseModel):
    """One row of the outline table (chunked mode)."""

    plan_id: str = Field(description=_d("outline_row", "plan_id"))
    objective: str = Field("", description=_d("outline_row", "objective"))
    wave: int = Field(1, description=_d("outline_row", "wave"))
    depends_on: list[str] = Field(default_factory=list, description=_d("outline_row", "depends_on"))
    requirements: list[str] = Field(default_factory=list, description=_d("outline_row", "requirements"))

    @field_validator("wave", mode="before")
    @classmethod
    def _blank_is_one(cls, value: Any) -> Any:
        if value is None or (isinstance(value, str) and not value.strip()):
            return 1
        return value

    @field_validator("depends_on", "requirements", mode="before")
    @classmethod
    def _split(cls, value: Any) -> Any:
        if isinstance(value, str):
            items = [v.strip() for v in re.split(r"[,\s]+", value) if v.strip()]
            return [] if items in (["none"], ["-"], ["—"]) else items
        return value


class SubPhase(BaseModel):
    """A sub-phase of a split proposal."""

    name: str = Field(description=_d("sub_phase", "name"))
    items: list[str] = Field(default_factory=list, description=_d("sub_phase", "items"))
    rationale: str = Field("", description=_d("sub_phase", "rationale"))


class UnplannedItem(BaseModel):
    """An item of the planner's multi-source coverage audit that no plan covers."""

    item: str = Field(description=_d("unplanned", "item"))
    source: str = Field("", description=_d("unplanned", "source"))
    details: str = Field("", description=_d("unplanned", "details"))


class ConflictEntry(BaseModel):
    """One row of a REVISION_CONFLICT return (planner-revision.md, Step 7b)."""

    dimension: str = Field("", description=_d("conflict", "dimension"))
    plan: str = Field("", description=_d("conflict", "plan"))
    required_property: str = Field(description=_d("conflict", "required_property"))
    conflicts_with: str = Field("", description=_d("conflict", "conflicts_with"))
    alternatives: str = Field("", description=_d("conflict", "alternatives"))


class PlanningComplete(BaseModel):
    """## PLANNING COMPLETE (final plans committed, ready for verification)"""

    marker: Literal["## PLANNING COMPLETE"] = Field("## PLANNING COMPLETE", description=_d("marker"))
    body: str = Field("", description=_d("body"))
    plan_count: int | None = Field(None, description=_d("planner", "plan_count"))


class OutlineComplete(BaseModel):
    """## OUTLINE COMPLETE (outline produced, awaiting confirmation — chunked planning mode)"""

    marker: Literal["## OUTLINE COMPLETE"] = Field("## OUTLINE COMPLETE", description=_d("marker"))
    rows: list[OutlineRow] = Field(default_factory=list, description=_d("planner", "rows"))
    body: str = Field("", description=_d("body"))


class PlanComplete(BaseModel):
    """## PLAN COMPLETE (single-plan mode of chunked planning: exactly one PLAN.md written)"""

    marker: Literal["## PLAN COMPLETE"] = Field("## PLAN COMPLETE", description=_d("marker"))
    plan_id: str = Field("", description=_d("planner", "plan_id"))
    body: str = Field("", description=_d("body"))


class PhaseSplitRecommended(BaseModel):
    """## PHASE SPLIT RECOMMENDED (phase too large to plan as one unit, include the proposed split)"""

    marker: Literal["## PHASE SPLIT RECOMMENDED"] = Field(
        "## PHASE SPLIT RECOMMENDED", description=_d("marker")
    )
    sub_phases: list[SubPhase] = Field(default_factory=list, description=_d("planner", "sub_phases"))
    body: str = Field("", description=_d("body"))


class SourceAuditGaps(BaseModel):
    """## ⚠ Source Audit (unplanned items found in the requirements, include the options)"""

    marker: Literal["## ⚠ Source Audit", "## ⚠ Source Audit: Unplanned Items Found"] = Field(
        "## ⚠ Source Audit", description=_d("marker")
    )
    items: list[UnplannedItem] = Field(default_factory=list, description=_d("planner", "items"))
    body: str = Field("", description=_d("body"))


class CheckpointReached(BaseModel):
    """## CHECKPOINT REACHED (paused at a user checkpoint, include resume instructions)"""

    marker: Literal["## CHECKPOINT REACHED"] = Field("## CHECKPOINT REACHED", description=_d("marker"))
    body: str = Field("", description=_d("body"))


class PlanningInconclusive(BaseModel):
    """## PLANNING INCONCLUSIVE (cannot produce a plan, include exactly what is missing)"""

    marker: Literal["## PLANNING INCONCLUSIVE"] = Field("## PLANNING INCONCLUSIVE", description=_d("marker"))
    body: str = Field("", description=_d("body"))


class RevisionComplete(BaseModel):
    """## REVISION COMPLETE (revision mode: the revision summary of planner-revision.md, Step 7)"""

    marker: Literal["## REVISION COMPLETE"] = Field("## REVISION COMPLETE", description=_d("marker"))
    issues_addressed: str = Field("", description=_d("planner", "issues_addressed"))
    body: str = Field("", description=_d("body"))


class RevisionConflict(BaseModel):
    """## REVISION_CONFLICT (revision mode only — a checker fix_hint contradicts a locked decision, capability guidance, or an existing plan constraint, OR the required_property is unreachable without breaking one of those)"""

    marker: Literal["## REVISION_CONFLICT"] = Field("## REVISION_CONFLICT", description=_d("marker"))
    conflicts: list[ConflictEntry] = Field(default_factory=list, description=_d("planner", "conflicts"))
    body: str = Field("", description=_d("body"))


PlannerResult = (
    PlanningComplete
    | OutlineComplete
    | PlanComplete
    | PhaseSplitRecommended
    | SourceAuditGaps
    | CheckpointReached
    | PlanningInconclusive
    | RevisionComplete
    | RevisionConflict
)
"""Every return of ``gsd-planner`` (agent-contracts.md, planner-chunked.md, planner-revision.md)."""


class CheckerResult(BaseModel):
    """The return of gsd-plan-checker: ## VERIFICATION PASSED or ## ISSUES FOUND with the structured issues."""

    model_config = ConfigDict(validate_assignment=False)

    marker: Literal["## VERIFICATION PASSED", "## ISSUES FOUND"] = Field(description=_d("marker"))
    issues: list[Issue] = Field(default_factory=list, description=_d("checker", "issues"))
    body: str = Field("", description=_d("body"))

    @model_validator(mode="after")
    def _sentinel_never_decides_alone(self) -> CheckerResult:
        # plan-phase §11 (#5578): a PASSED return that lists a BLOCKER or WARNING entry is ISSUES FOUND.
        if self.marker == "## VERIFICATION PASSED" and any(
            i.severity in ("blocker", "warning") for i in self.issues
        ):
            object.__setattr__(self, "marker", "## ISSUES FOUND")
        return self

    @property
    def blockers(self) -> list[Issue]:
        """The BLOCKER entries."""
        return [i for i in self.issues if i.severity == "blocker"]

    @property
    def warnings(self) -> list[Issue]:
        """The WARNING entries."""
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def infos(self) -> list[Issue]:
        """The INFO entries (advisories; never a revision)."""
        return [i for i in self.issues if i.severity == "info"]

    @property
    def issue_count(self) -> int:
        """BLOCKER + WARNING entries: the count the revision loop tracks."""
        return len(self.blockers) + len(self.warnings)

    @property
    def passed(self) -> bool:
        """No BLOCKER or WARNING entry (an INFO-only return is accepted without revision)."""
        return self.issue_count == 0


class ResearchComplete(BaseModel):
    """## RESEARCH COMPLETE (RESEARCH.md written; planner can now create PLAN.md files)"""

    marker: Literal["## RESEARCH COMPLETE"] = Field("## RESEARCH COMPLETE", description=_d("marker"))
    body: str = Field("", description=_d("body"))


class ResearchBlocked(BaseModel):
    """## RESEARCH BLOCKED (what is preventing progress, what was tried, the options, what is awaited)"""

    marker: Literal["## RESEARCH BLOCKED"] = Field("## RESEARCH BLOCKED", description=_d("marker"))
    blocked_by: str = Field("", description=_d("research", "blocked_by"))
    body: str = Field("", description=_d("body"))


ResearcherResult = ResearchComplete | ResearchBlocked
"""Every return of ``gsd-phase-researcher``."""


class PatternMappingComplete(BaseModel):
    """## PATTERN MAPPING COMPLETE (PATTERNS.md written)"""

    marker: Literal["## PATTERN MAPPING COMPLETE"] = Field(
        "## PATTERN MAPPING COMPLETE", description=_d("marker")
    )
    body: str = Field("", description=_d("body"))


# --- agent specs -------------------------------------------------------------------------------
PLANNER = AgentSpec(role="core/agents/gsd-planner", result=PlannerResult)
"""``gsd-planner``: standard, gap-closure, reviews, revision, outline-only and single-plan modes."""
CHECKER = AgentSpec(role="core/agents/gsd-plan-checker", result=CheckerResult)
"""``gsd-plan-checker`` in a fresh context."""
RESEARCHER = AgentSpec(role="core/agents/gsd-phase-researcher", result=ResearcherResult)
"""``gsd-phase-researcher``, with the research capability's plan:pre fragment as its task."""
PATTERN_MAPPER = AgentSpec(
    role="core/agents/gsd-pattern-mapper", result=PatternMappingComplete, model_role="gsd-phase-researcher"
)
"""``gsd-pattern-mapper`` (upstream spawns it on the researcher's model)."""
EXPRESS = AgentSpec(
    role="core/workflows/plan-phase",
    result=None,
    tools=("Read", "Write", "Edit", "Bash", "Glob", "Grep"),
    model_role="plan-phase",
)
"""The session-model span of the PRD and ADR express paths (writes CONTEXT.md)."""
THINKING_PARTNER = AgentSpec(
    role="core/workflows/plan-phase",
    result=None,
    tools=("Read", "Glob", "Grep"),
    model_role="plan-phase",
    exclude_tools=("AskUserQuestion",),
)
"""The session-model span of plan-phase §11's thinking partner (the Option A/B analysis)."""


# =============================================================================================
# State
# =============================================================================================
Mode = Literal["standard", "gaps", "reviews"]
ResearchFlag = Literal["auto", "force", "skip", "only"]
Status = Literal["planned", "research_only", "blocked", "abandoned", "split"]


class PlanInput(TypedDict, total=False):
    """Input of :func:`build_plan_graph`: upstream's arguments of ``/gsd:plan-phase`` as typed fields.

    ``phase`` (required) is the phase number (``3``, ``"2.1"``) or a :class:`PhaseRef`.  ``mode``:
    ``standard``, ``gaps`` (``--gaps``) or ``reviews`` (``--reviews``).  ``research``: ``auto`` (ask
    unless configured), ``force`` (``--research``), ``skip`` (``--skip-research``) or ``only``
    (``--research-phase``; with ``view`` the existing RESEARCH.md is returned).  The other fields
    are the flags of the same name (``tracer`` false is ``--no-tracer``; ``reversibility_gates``
    false is ``--no-reversibility-gates``; ``bounce`` ``None`` follows ``workflow.plan_bounce``,
    ``False`` is ``--skip-bounce``; ``chunked`` ``None`` follows ``workflow.plan_chunked``).
    """

    phase: str | int | PhaseRef | Mapping[str, Any]
    mode: Mode
    research: ResearchFlag
    view: bool
    chunked: bool | None
    prd: str | None
    ingest: str | None
    ingest_format: str
    tdd: bool
    mvp: bool
    granularity: str | None
    bounce: bool | None
    skip_verify: bool
    skip_ui: bool
    force: bool
    auto: bool
    tracer: bool
    reversibility_gates: bool


class PlanOutput(TypedDict, total=False):
    """Output of :func:`build_plan_graph`."""

    status: Status
    plans: list[PlanRef]
    waves: list[list[str]]
    issues: list[Issue]
    override: bool
    research_status: str
    blocked: BlockedInfo | None
    advance: bool
    answers: list[AnsweredQuestion]


class PhaseInfo(BaseModel):
    """What the plan stage knows of its phase (upstream's ``init plan-phase`` bundle)."""

    number: str
    padded: str
    name: str = ""
    slug: str = ""
    dir: str
    goal: str = ""
    req_ids: list[str] = Field(default_factory=list)
    status: str = "NOT_STARTED"
    project_title: str = ""


class PlanState(StageState, PlanInput, total=False):  # type: ignore[misc]  # phase and mode: see PlanInput
    """State of the plan graph (``StageState`` channels, the input, and the loop's counters)."""

    info: PhaseInfo
    paths: dict[str, str]
    status: Status
    research_status: str
    planner: Any
    research_result: Any
    pattern_result: Any
    checker: Any
    revision: Any
    iteration: int
    prev_issue_count: float
    stall_reentries: int
    conflicts: int
    last_conflict_property: str | None
    open_conflict: dict[str, str] | None
    tp_recommendation: str | None
    conflict_resolution: str | None
    guidance: Annotated[list[str], operator.add]
    checkpoint_body: str | None
    probe_paths: Any
    probe_directions: Any
    coverage: str
    specless_fallback_disabled: str
    api_surface_path: str
    plan_pre_products: str
    outline_rows: list[OutlineRow]
    wave_index: int
    chunk_results: Annotated[dict[str, str], merge_dicts]
    chunk: dict[str, Any]
    bounce_files: list[str]
    bounce_check: bool
    override: bool
    plans: list[PlanRef]
    waves: list[list[str]]
    issues: list[Issue]
    advance: bool
    view_count: Annotated[int, last_value]


@dataclass(frozen=True)
class PlanOverrides:
    """Replaceable parts of the plan graph.

    ``checker``: a compiled graph run in place of the ``gsd-plan-checker`` agent; it receives the
    plan state and must return ``{"checker": CheckerResult}`` (or a mapping of its fields).
    ``research``: a compiled graph run in place of the ``gsd-phase-researcher`` agent; it must
    return ``{"research_result": ResearcherResult}``.
    """

    checker: Any = None
    research: Any = None


# =============================================================================================
# Helpers
# =============================================================================================
def _tree(ws: Workspace) -> Any:
    from gsd_langgraph.planning.tree import PlanningTree

    return PlanningTree(ws)


def _mode(state: Mapping[str, Any]) -> str:
    """The plan mode of the input (``standard``, ``gaps`` or ``reviews``)."""
    return str(state.get("mode") or "standard")


def _info(state: Mapping[str, Any]) -> PhaseInfo:
    info = state.get("info")
    if isinstance(info, PhaseInfo):
        return info
    return PhaseInfo.model_validate(info)


def _phase_arg(value: Any) -> str:
    if isinstance(value, PhaseRef):
        return value.number
    if isinstance(value, Mapping):
        return str(value.get("number", ""))
    return str(value if value is not None else "").strip()


def _blocked(node: str, message: str, **data: Any) -> dict[str, Any]:
    return {
        "blocked": BlockedInfo(point=None, hook=node, message=message, data=dict(data)),
        "status": "blocked",
    }


def _q(
    runtime: Runtime[GSDContext], qid: str, values: Mapping[str, object] | None = None, **kw: Any
) -> Question:
    spec = runtime.context.prompts.question(qid)
    return spec.to_question(values or {}, stage=STAGE, **kw)


async def _ask_one(
    runtime: Runtime[GSDContext], state: Mapping[str, Any], question: Question, rules: Sequence[Any] = ()
) -> tuple[Answer, list[AnsweredQuestion]]:
    answer = await ask(question, runtime, state, rules=rules)
    return answer, record([question], [answer])


def _person_line(question: Question, answer: Answer) -> str:
    first = question.text.strip().splitlines()[0] if question.text.strip() else question.id
    chosen = answer.value
    desc = next((o.description for o in question.options if answer.choice and answer.chose(o.label)), "")
    extra = f" — {desc}" if desc else ""
    words = f"\n{answer.text}" if answer.choice is not None and answer.text else ""
    return f"{first}\n→ {chosen}{extra}{words}"


def _glue(prompts: PromptRegistry) -> Mapping[str, Any]:
    try:
        data = prompts.data("glue/plan.toml")
        return data if isinstance(data, Mapping) else _GLUE
    except KeyError:
        return _GLUE


def assembled_inputs(prompts: PromptRegistry, blocks: Sequence[tuple[str, str]]) -> str:
    """The glue block that introduces values the upstream orchestrator put into a prompt in its own words.

    ``blocks`` are ``(label key, text)`` pairs; empty texts are left out, and so is the whole block
    when nothing remains.
    """
    kept = [(k, t.strip()) for k, t in blocks if t and t.strip()]
    if not kept:
        return ""
    glue = _glue(prompts)
    labels = glue["inputs"]["labels"]
    parts = [str(glue["inputs"]["intro"])]
    for key, text in kept:
        parts.append(f"**{labels.get(key, key)}:**\n{text}")
    return "\n\n" + "\n\n".join(parts) + "\n"


async def _config(runtime: Runtime[GSDContext]) -> Any:
    return await runtime.context.gsd_config()


def _cfg_bool(config: Any, key: str, default: bool) -> bool:
    value = config.get(key, default)
    if isinstance(value, str):
        return value.strip().lower() not in ("false", "0", "no", "off", "")
    return bool(value)


def _active_capability_hooks(
    runtime: Runtime[GSDContext], config: Any, point: str, capability: str
) -> list[Any]:
    return [
        h for h in runtime.context.hooks.active(point, config) if getattr(h, "capability", None) == capability
    ]


def _capability_gate_active(
    runtime: Runtime[GSDContext], config: Any, point: str, capability: str, query: str
) -> bool:
    """Whether the gate of ``capability`` whose ``check.query`` is ``query`` is active at ``point``."""
    try:
        manifest = runtime.context.prompts.data(f"core/capabilities/{capability}/capability.json")
    except KeyError:
        manifest = {}
    names = {
        f"{capability}.gate.{i}"
        for i, g in enumerate(manifest.get("gates") or [])
        if g.get("point") == point and (g.get("check") or {}).get("query") == query
    }
    return any(
        isinstance(h, Gate) and h.name in names
        for h in _active_capability_hooks(runtime, config, point, capability)
    )


async def _agent_skills(runtime: Runtime[GSDContext], agent: str) -> str:
    """The block ``gsd-tools agent-skills <agent>`` prints (empty when none is configured or the verb fails)."""
    try:
        from gsd_langgraph.planning.cli import run_in_process

        result = await run_in_process(["agent-skills", agent], runtime.context.workspace)
    except Exception:
        return ""
    return result.stdout.strip() if result.exit_code == 0 else ""


async def _plan_files(ws: Workspace, phase_dir: str) -> list[str]:
    from gsd_langgraph.planning.plans import scan_phase_plans

    scan = await scan_phase_plans(_tree(ws), phase_dir)
    return [f"{phase_dir}/{f}" for f in scan.plan_files]


async def _first(ws: Workspace, pattern: str) -> str:
    found = sorted(await ws.glob(pattern))
    return found[0] if found else ""


async def _commit(
    runtime: Runtime[GSDContext], state: Mapping[str, Any], message: str, paths: Sequence[str]
) -> None:
    await commit_node(message, list(paths))(state, runtime)


def _issues_yaml(issues: Sequence[Issue]) -> str:
    rows = [i.model_dump(exclude_none=True) for i in issues]
    return yaml.safe_dump({"issues": rows}, sort_keys=False, allow_unicode=True).strip()


def _fill_fragment(text: str, values: Mapping[str, str]) -> str:
    """Substitute the orchestrator fields of a capability fragment (``{name}`` and ``${NAME}``)."""
    out = text
    for key, value in values.items():
        out = out.replace("{" + key + "}", value).replace("${" + key + "}", value)
    return out


# =============================================================================================
# init and the pre-flight gates
# =============================================================================================
async def resolve_phase(ws: Workspace, phase: Any) -> PhaseInfo | str:
    """The phase of ``phase`` (a number, a :class:`PhaseRef`, or empty for the next unplanned one), or the error text.

    Reads ROADMAP.md (goal, requirement ids, name), finds the phase directory (its expected path
    when it does not exist yet) and the phase status of the status ladder.
    """
    from gsd_langgraph.planning.phase import find_phase
    from gsd_langgraph.planning.phase_id import generate_slug, normalize_phase_name
    from gsd_langgraph.planning.roadmap import (
        analyze_roadmap,
        cited_req_ids,
        extract_phase_field_multiline,
        get_roadmap_phase_section,
        parse_phase_sections,
        phase_display_name,
    )
    from gsd_langgraph.planning.verification import phase_status

    tree = _tree(ws)
    roadmap = await tree.read_planning("ROADMAP.md")
    if roadmap is None and not await ws.exists(tree.path("STATE.md")):
        return "Error — run `/gsd:new-project` first."
    number = _phase_arg(phase)
    if not number:
        analysis = await analyze_roadmap(tree)
        number = str(analysis.next_phase) if analysis.next_phase else ""
        if not number:
            return "No phase to plan: give the phase number."
    section = get_roadmap_phase_section(roadmap or "", number)
    if section is None:
        available = ", ".join(p.number for p in parse_phase_sections(roadmap or ""))
        return f"Phase {number} not found in ROADMAP.md. Available phases: {available or 'none'}"
    name = phase_display_name(roadmap, number) or ""
    found = await find_phase(tree, number)
    padded = normalize_phase_name(number)
    slug = (found.phase_slug if found.found else None) or generate_slug(name) or ""
    directory = (
        found.directory if found.found and found.directory else f"{tree.phases}/{padded}-{slug}".rstrip("-")
    )
    status = "NOT_STARTED"
    if found.found and found.directory:
        status = (await phase_status(tree, found.directory)).status
    goal = extract_phase_field_multiline(section, "Goal") or ""
    project = await tree.read_planning("PROJECT.md") or ""
    title = next((ln[2:].strip() for ln in project.splitlines() if ln.startswith("# ")), "")
    return PhaseInfo(
        number=number,
        padded=padded,
        name=name,
        slug=slug,
        dir=directory,
        goal=goal.strip(),
        req_ids=cited_req_ids(extract_phase_field_multiline(section, "Requirements")),
        status=status,
        project_title=title,
    )


async def init_node(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """Resolve the phase and its paths (upstream §1-§3 and the ``--reviews`` prerequisite)."""
    ws = runtime.context.workspace
    mode = _mode(state)
    if state.get("prd") and state.get("ingest"):
        return Command(
            goto="blocked",
            update=_blocked("init", "Invalid arguments: cannot combine `--prd` with `--ingest`."),
        )
    info = await resolve_phase(ws, state.get("phase"))
    if isinstance(info, str):
        return Command(goto="blocked", update=_blocked("init", info))
    paths = await _paths(ws, _tree(ws), info.dir, info.padded)
    if mode == "reviews" and not paths.get("reviews_path"):
        return Command(
            goto="blocked",
            update=_blocked(
                "init",
                f"No REVIEWS.md found for Phase {info.number}. Run reviews first:\n\n/gsd:review --phase {info.number}\n\n"
                f"Then re-run /gsd:plan-phase {info.number} --reviews",
            ),
        )
    emit(
        runtime,
        "init",
        stage=STAGE,
        phase=info.number,
        message=f"Phase {info.number}: {info.name}",
        status=info.status,
    )
    return Command(
        goto="closed_phase_gate",
        update={
            "info": info,
            "paths": paths,
            "mode": mode,
            "phase": PhaseRef(
                number=info.number, padded=info.padded, name=info.name, slug=info.slug, dir=info.dir
            ),
            "iteration": 0,
            "prev_issue_count": float("inf"),
            "stall_reentries": 0,
            "conflicts": 0,
            "last_conflict_property": None,
            "override": False,
        },
    )


async def _paths(ws: Workspace, tree: Any, directory: str, padded: str) -> dict[str, str]:
    async def existing(rel: str) -> str:
        return rel if await ws.exists(rel) else ""

    async def in_dir(suffix: str) -> str:
        files = await tree.files(directory)
        hit = sorted(f for f in files if f.endswith(suffix))
        return f"{directory}/{hit[0]}" if hit else ""

    spec = ""
    for f in sorted(await tree.files(directory)):
        if f.endswith("-SPEC.md") and not f.endswith(("-AI-SPEC.md", "-UI-SPEC.md")):
            spec = f"{directory}/{f}"
            break
    return {
        "state_path": await existing(tree.path("STATE.md")),
        "roadmap_path": await existing(tree.path("ROADMAP.md")),
        "requirements_path": await existing(tree.path("REQUIREMENTS.md")),
        "project_path": await existing(tree.path("PROJECT.md")),
        "context_path": await in_dir("-CONTEXT.md"),
        "research_path": await in_dir("-RESEARCH.md"),
        "verification_path": await in_dir("-VERIFICATION.md"),
        "uat_path": await in_dir("-UAT.md"),
        "reviews_path": await in_dir("-REVIEWS.md"),
        "patterns_path": await in_dir("-PATTERNS.md"),
        "validation_path": await in_dir("-VALIDATION.md"),
        "ai_spec_path": await in_dir("-AI-SPEC.md"),
        "ui_spec_path": await in_dir("-UI-SPEC.md"),
        "spec_path": spec,
        "spike_findings_path": await _first(ws, ".claude/skills/spike-findings-*/SKILL.md"),
        "sketch_findings_path": await _first(ws, ".claude/skills/sketch-findings-*/SKILL.md"),
        "phase_dir": directory,
        "padded_phase": padded,
    }


async def _refresh_paths(state: PlanState, runtime: Runtime[GSDContext]) -> dict[str, str]:
    info = _info(state)
    ws = runtime.context.workspace
    return await _paths(ws, _tree(ws), info.dir, info.padded)


async def closed_phase_gate(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """Closed-phase gate (#3569): a ``Complete`` phase is not replanned without ``force``; never under reviews."""
    info = _info(state)
    nxt = "express" if (state.get("prd") or state.get("ingest")) else "context_check"
    if info.status != "COMPLETE":
        return Command(goto=nxt)
    verification = state.get("paths", {}).get("verification_path", "")
    if _mode(state) == "reviews":
        msg = (
            f"Phase {info.number} ({info.name}) is already CLOSED (VERIFICATION status: passed).\n"
            "/gsd:plan-phase --reviews cannot replan a closed phase. If the review surfaced\n"
            "real concerns, open a follow-up phase or file an issue against the closed\n"
            "phase's commits. There is no --force override for --reviews on a closed phase."
        )
        return Command(goto="blocked", update=_blocked("closed_phase_gate", msg))
    if not state.get("force"):
        msg = (
            f"Phase {info.number} ({info.name}) is already CLOSED (VERIFICATION status: passed).\n"
            "Replanning a closed phase will overwrite plan docs that no longer match the\n"
            "shipped code. If you intentionally want to replan over closed work, re-run\n"
            f"with: /gsd:plan-phase {info.number} --force\n\n"
            f"Otherwise, to view what shipped, see: {verification}"
        )
        return Command(goto="blocked", update=_blocked("closed_phase_gate", msg))
    emit(
        runtime,
        "warning",
        stage=STAGE,
        phase=info.number,
        message=f"WARNING: Replanning CLOSED phase {info.number} under --force. Verify the closeout was wrong before committing new plan docs.",
    )
    return Command(goto=nxt)


# --- express paths -----------------------------------------------------------------------------
async def _express_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    prompts = runtime.context.prompts
    if state.get("prd"):
        task = prompts.render(
            "core/workflows/plan-phase/steps/prd-express-path", {"prd_file": str(state["prd"])}
        )
    else:
        task = prompts.render(
            "core/workflows/plan-phase/steps/adr-ingest-express-path",
            {
                "ingest_path": str(state.get("ingest") or ""),
                "ingest_format": str(state.get("ingest_format") or "auto"),
            },
        )
    info = _info(state)
    blocks = [
        (
            "phase_goal",
            f"Phase {info.number}: {info.name}\nPhase directory: {info.dir}\nPadded phase: {info.padded}\n{info.goal}",
        )
    ]
    return task + assembled_inputs(prompts, blocks)


async def express_check(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """After the express role: CONTEXT.md must exist, else the express path ended (for example no locked decisions)."""
    paths = await _refresh_paths(state, runtime)
    if not paths.get("context_path"):
        reply = state.get("planner")
        text = getattr(reply, "text", "") if reply is not None else ""
        return Command(
            goto="blocked",
            update={**_blocked("express", text or "The express path wrote no CONTEXT.md."), "paths": paths},
        )
    return Command(goto="context_drift", update={"paths": paths, "planner": None})


express = agent_node(
    EXPRESS,
    _express_task,
    stage=STAGE,
    update=lambda s, r: {"planner": r},
)
"""The PRD (``--prd``) or ADR (``--ingest``) express path: a session-model role writes CONTEXT.md."""


# --- CONTEXT.md ----------------------------------------------------------------------------------
async def context_check(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§4: without CONTEXT.md, ask "Continue without context" or capture context first."""
    paths = state.get("paths", {})
    info = _info(state)
    if paths.get("context_path"):
        emit(
            runtime,
            "context",
            stage=STAGE,
            phase=info.number,
            message=f"Using phase context from: {paths['context_path']}",
        )
        return Command(goto="context_drift")
    config = await _config(runtime)
    discuss_mode = str(config.get("workflow.discuss_mode", "discuss") or "discuss")
    spec = runtime.context.prompts.question("core.plan.no_context")
    second = (
        "Gather context (assumptions mode)" if discuss_mode == "assumptions" else "Run discuss-phase first"
    )
    options = [o for o in spec.options if o[0] in ("Continue without context", second)]
    question = spec.to_question({"phase": info.number}, stage=STAGE, phase=info.number, options=options)
    answer, recorded = await _ask_one(runtime, state, question)
    if answer.chose("Continue without context"):
        return Command(goto="context_drift", update={"answers": recorded})
    ws_flag = ""
    msg = f"Run this command first, then re-run /gsd:plan-phase {info.number}{ws_flag}:\n\n/gsd:discuss-phase {info.number}{ws_flag}"
    return Command(
        goto="blocked", update={"answers": recorded, **_blocked("context_check", msg, run="discuss-phase")}
    )


async def context_drift(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§4.6: the drift capability's context-drift gate, before any research or pattern reuse."""
    from gsd_langgraph.planning.gates import check_context_drift

    config = await _config(runtime)
    nxt = "research_decision"
    if not _capability_gate_active(runtime, config, "plan:pre", "drift", "verify.context-drift"):
        return Command(goto=nxt)
    info = _info(state)
    verdict = await check_context_drift(_tree(runtime.context.workspace), info.number, config)
    data = dict(verdict.data)
    if verdict.outcome == "unavailable":
        emit(
            runtime,
            "warning",
            stage=STAGE,
            phase=info.number,
            message=f"Warning: context-drift check could not look ({verdict.message})",
        )
        return Command(goto=nxt)
    if data.get("stale_artifacts"):
        emit(runtime, "drift", stage=STAGE, phase=info.number, message=verdict.message)
        if data.get("block"):
            return Command(goto="blocked", update=_blocked("context_drift", verdict.message, **data))
    return Command(goto=nxt)


# --- research --------------------------------------------------------------------------------------
def _research_rules(state: Mapping[str, Any], research_enabled: bool) -> list[Any]:
    def auto_rule(question: Question, _s: Mapping[str, Any]) -> Answer | None:
        if question.id == "core.plan.research_decision" and state.get("auto"):
            return Answer(choice="Research first (Recommended)" if research_enabled else "Skip research")
        return None

    return [auto_rule]


async def research_decision(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§5 and §5.0/§5.1: research-only modifiers, existing research, and the research question."""
    info = _info(state)
    paths = state.get("paths", {})
    flag: ResearchFlag = state.get("research") or "auto"
    mode = _mode(state)
    has_research = bool(paths.get("research_path"))
    config = await _config(runtime)
    if flag == "only":
        if state.get("view"):
            if not has_research:
                return Command(
                    goto="blocked",
                    update=_blocked(
                        "research_decision",
                        "Error: --view requires an existing RESEARCH.md (Phase "
                        f"{info.number}). Drop --view to spawn the researcher.",
                    ),
                )
            text = await runtime.context.workspace.read_text(paths["research_path"])
            emit(runtime, "research", stage=STAGE, phase=info.number, message=text)
            return Command(goto="research_only_end", update={"research_status": "viewed"})
        if has_research:
            emit(
                runtime,
                "research",
                stage=STAGE,
                phase=info.number,
                message=f"RESEARCH.md already exists for Phase {info.number}, using it. To force-refresh, re-invoke with "
                f"--research; to print, re-invoke with --view. Path: {paths['research_path']}",
            )
            return Command(goto="research_only_end", update={"research_status": "existing"})
        return Command(goto="research")
    if mode in ("gaps", "reviews") or flag == "skip":
        return Command(goto="validation_strategy", update={"research_status": "skipped"})
    if has_research and flag != "force":
        return Command(goto="validation_strategy", update={"research_status": "existing"})
    if flag == "force":
        return Command(goto="research")
    research_enabled = _cfg_bool(config, "workflow.research", True)
    if state.get("auto") and not research_enabled:
        return Command(goto="validation_strategy", update={"research_status": "skipped"})
    question = _q(
        runtime,
        "core.plan.research_decision",
        {"phase": info.number, "phase_name": info.name},
        phase=info.number,
    )
    answer, recorded = await _ask_one(
        runtime, state, question, rules=_research_rules(state, research_enabled)
    )
    if answer.chose("Skip research"):
        return Command(goto="validation_strategy", update={"answers": recorded, "research_status": "skipped"})
    return Command(goto="research", update={"answers": recorded})


async def _research_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    info = _info(state)
    paths = state.get("paths", {})
    prompts = runtime.context.prompts
    fragment = prompts.text("core/capabilities/research/fragments/plan-pre")
    from gsd_langgraph.planning.roadmap import get_roadmap_phase_section

    roadmap = await _tree(runtime.context.workspace).read_planning("ROADMAP.md") or ""
    values = {
        "phase_number": info.number,
        "phase_name": info.name,
        "context_path": paths.get("context_path") or "(no CONTEXT.md)",
        "requirements_path": paths.get("requirements_path") or "(no REQUIREMENTS.md)",
        "state_path": paths.get("state_path") or "(no STATE.md)",
        "phase_description": (get_roadmap_phase_section(roadmap, info.number) or info.goal).strip(),
        "phase_req_ids": ", ".join(info.req_ids) or "TBD",
        "phase_dir": info.dir,
        "phase_num": info.padded,
        "AGENT_SKILLS_RESEARCHER": await _agent_skills(runtime, "gsd-phase-researcher"),
    }
    task = _fill_fragment(fragment, values)
    person = [g for g in state.get("guidance", []) if g]
    return task + assembled_inputs(prompts, [("person", "\n\n".join(person))])


research = agent_node(RESEARCHER, _research_task, stage=STAGE, update=lambda s, r: {"research_result": r})
"""``gsd-phase-researcher`` with the research capability's plan:pre fragment."""


async def research_route(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """Handle the researcher's return; research-only mode exits here."""
    info = _info(state)
    result = state.get("research_result")
    paths = await _refresh_paths(state, runtime)
    only = state.get("research") == "only"
    if isinstance(result, ResearchBlocked) or (
        not isinstance(result, ResearchComplete) and not paths.get("research_path")
    ):
        text = (
            result.body
            if isinstance(result, ResearchBlocked) and result.body
            else getattr(result, "text", "") or getattr(result, "partial", "")
        )
        question = _q(
            runtime,
            "core.plan.research_blocked",
            {"blocker": text or "## RESEARCH BLOCKED"},
            phase=info.number,
        )
        answer, recorded = await _ask_one(runtime, state, question)
        update: dict[str, Any] = {"answers": recorded, "paths": paths}
        if answer.chose("Skip research"):
            return Command(
                goto="research_only_end" if only else "validation_strategy",
                update={**update, "research_status": "skipped"},
            )
        if answer.chose("Abort"):
            return Command(
                goto="blocked", update={**update, **_blocked("research", "Research blocked; aborted.")}
            )
        return Command(goto="research", update={**update, "guidance": [_person_line(question, answer)]})
    emit(runtime, "research", stage=STAGE, phase=info.number, message="## RESEARCH COMPLETE")
    if only:
        emit(
            runtime,
            "research_only",
            stage=STAGE,
            phase=info.number,
            message=f"✓ Research-only mode complete (#3042)\n\n  Phase:       {info.number}\n  RESEARCH.md: {paths.get('research_path')}\n\n"
            f"Re-run /gsd:plan-phase {info.number} to plan the phase using this research,\n"
            f"or /gsd:plan-phase {info.number} --research to refresh research and plan.",
        )
        return Command(goto="research_only_end", update={"paths": paths, "research_status": "completed"})
    return Command(goto="validation_strategy", update={"paths": paths, "research_status": "completed"})


async def research_only_end(state: PlanState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """End of research-only mode (``--research-phase``)."""
    return {"status": "research_only"}


# --- validation strategy and Nyquist ---------------------------------------------------------------
async def validation_strategy(state: PlanState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """§5.5: VALIDATION.md from the template when Nyquist validation applies."""
    info = _info(state)
    config = await _config(runtime)
    paths = await _refresh_paths(state, runtime)
    nyquist = _cfg_bool(config, "workflow.nyquist_validation", True)
    research_on = _cfg_bool(config, "workflow.research", True)
    update: dict[str, Any] = {"paths": paths}
    if not nyquist or not research_on:
        if nyquist and not research_on:
            emit(
                runtime,
                "warning",
                stage=STAGE,
                phase=info.number,
                message="Nyquist validation enabled but research disabled — VALIDATION.md cannot be created without RESEARCH.md. "
                "Plans will lack validation requirements (Dimension 8).",
            )
        return update
    research_path = paths.get("research_path")
    if not research_path or paths.get("validation_path"):
        return update
    ws = runtime.context.workspace
    text = await ws.read_text(research_path)
    if "## Validation Architecture" not in text:
        emit(
            runtime,
            "warning",
            stage=STAGE,
            phase=info.number,
            message="No ## Validation Architecture in RESEARCH.md — plans may fail Dimension 8.",
        )
        return update
    template = runtime.context.prompts.text("core/templates/VALIDATION")
    filled = (
        template.replace("{N}", info.number)
        .replace("{phase-slug}", info.slug)
        .replace("{date}", _dt.date.today().isoformat())
    )
    target = f"{info.dir}/{info.padded}-VALIDATION.md"
    await ws.write_text(target, filled)
    if not await ws.exists(target):
        return {**update, **_blocked("validation_strategy", "VALIDATION_CREATED=false")}
    if (await _config(runtime)).effective_commit_docs:
        await _commit(runtime, state, f"docs(phase-{info.number}): add validation strategy", [target])
    return {"paths": await _refresh_paths(state, runtime)}


AI_KEYWORDS = (
    "agent",
    "llm",
    "rag",
    "chatbot",
    "embedding",
    "langchain",
    "llamaindex",
    "crewai",
    "langgraph",
    "openai",
    "anthropic",
    "vector",
    "llm eval",
)
"""The AI keywords of plan-phase §5.6 (the ``ai-integration`` capability's preflight)."""


async def ai_integration(state: PlanState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """§5.6, AI integration capability: only for a phase goal with AI keywords and no AI-SPEC.md.

    In auto mode the capability's ``plan:pre`` step runs (its skill with ``--auto``); in manual mode the
    non-blocking ``/gsd:ai-integration-phase {N}`` recommendation is shown and planning continues.
    """
    import dataclasses

    from langgraph.errors import GraphBubbleUp

    from gsd_langgraph.hooks import HookInput, Step, run_step

    config = await _config(runtime)
    steps = [
        h
        for h in _active_capability_hooks(runtime, config, "plan:pre", "ai-integration")
        if isinstance(h, Step)
    ]
    if not steps:
        return {}
    info = _info(state)
    if await runtime.context.workspace.glob(f"{info.dir}/*-AI-SPEC.md"):
        return {}
    goal = info.goal.lower()
    if not any(re.search(rf"\b{re.escape(k)}\b", goal) for k in AI_KEYWORDS):
        return {}
    if not state.get("auto"):
        emit(
            runtime,
            "recommendation",
            stage=STAGE,
            phase=info.number,
            message=f"/gsd:ai-integration-phase {info.number}",
        )
        return {}
    hook_input = HookInput(
        point="plan:pre",
        stage=STAGE,
        phase=info.number,
        paths={"phase_dir": info.dir, **dict(state.get("paths") or {})},
        state=dict(state),
        config=config,
    )
    for step in steps:
        try:
            await run_step(
                dataclasses.replace(step, inputs={**dict(step.inputs), "auto": True}), hook_input, runtime
            )
        except GraphBubbleUp:
            raise
        except Exception as exc:  # the step's onError is "skip": advisory, as upstream
            if step.on_error == "halt":
                raise
            emit(
                runtime,
                "warning",
                stage=STAGE,
                phase=info.number,
                message=f"ai-integration step failed: {exc}",
            )
    return {}


UI_SPEC_MISSING = """## ⚠ UI-SPEC.md missing for Phase {N}
▶ Recommended next step:
`/gsd:ui-phase {N} ${{GSD_WS}}` — generate UI design contract before planning

---
Also available:
- `/gsd:plan-phase {N} --skip-ui ${{GSD_WS}}` — plan without UI-SPEC (not recommended for frontend phases)"""
"""The block of plan-phase §5.6 Branch 6, verbatim."""


async def ui_gate(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§5.6, UI design contract: the deterministic ``ui.plan-gate`` and Branches 2 to 6.

    It runs when any ``plan:pre`` hook of the ``ui`` capability is active.  A gate that cannot read its
    evidence stops planning; no frontend, an existing UI-SPEC or ``skip_ui`` continue; in auto mode
    each active UI step runs with ``--auto``; in manual mode an active blocking UI gate whose verdict
    is ``block`` exits with upstream's block.
    """
    import dataclasses

    from gsd_langgraph.hooks import Gate, HookInput, Step, run_step
    from gsd_langgraph.planning.gates import check_ui_plan_gate

    config = await _config(runtime)
    hooks = _active_capability_hooks(runtime, config, "plan:pre", "ui")
    if not hooks:
        return Command(goto="ai_integration")
    info = _info(state)
    verdict = await check_ui_plan_gate(_tree(runtime.context.workspace), info.number, info.dir)
    if verdict.outcome == "unavailable":
        return Command(
            goto="blocked",
            update=_blocked("ui_gate", verdict.message or "the UI-SPEC gate could not read its evidence"),
        )
    data = dict(verdict.data)
    if not data.get("frontend") or state.get("skip_ui"):
        return Command(goto="ai_integration")
    if data.get("hasUiSpec"):
        found = await runtime.context.workspace.glob(f"{info.dir}/*-UI-SPEC.md")
        emit(
            runtime,
            "ui_spec",
            stage=STAGE,
            phase=info.number,
            message=f"Using UI design contract: {found[0] if found else ''}",
        )
        return Command(goto="ai_integration")
    if state.get("auto"):
        hook_input = HookInput(
            point="plan:pre",
            stage=STAGE,
            phase=info.number,
            paths={"phase_dir": info.dir, **dict(state.get("paths") or {})},
            state=dict(state),
            config=config,
        )
        for step in (h for h in hooks if isinstance(h, Step)):
            await run_step(
                dataclasses.replace(step, inputs={**dict(step.inputs), "auto": True}), hook_input, runtime
            )
        return Command(goto="ai_integration", update={"paths": await _refresh_paths(state, runtime)})
    if data.get("block") and any(isinstance(h, Gate) and h.blocking for h in hooks):
        return Command(
            goto="blocked", update=_blocked("ui_gate", UI_SPEC_MISSING.replace("{N}", info.number))
        )
    return Command(goto="ai_integration")


async def codebase_drift(state: PlanState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """§5.65: the drift capability's codebase-map freshness gate (advisory, never blocks)."""
    from gsd_langgraph.planning.gates import check_codebase_drift

    config = await _config(runtime)
    if not _capability_gate_active(runtime, config, "plan:pre", "drift", "verify.codebase-drift"):
        return {}
    verdict = await check_codebase_drift(_tree(runtime.context.workspace), config)
    data = dict(verdict.data)
    if verdict.outcome == "unavailable":
        emit(
            runtime,
            "warning",
            stage=STAGE,
            message=f"Warning: codebase-drift check could not look ({verdict.message})",
        )
    elif data.get("action_required"):
        emit(runtime, "drift", stage=STAGE, message=verdict.message)
    return {}


async def existing_plans(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§6: existing plans (standard mode): Add more plans / View existing / Replan from scratch."""
    info = _info(state)
    ws = runtime.context.workspace
    plans = await _plan_files(ws, info.dir)
    if not plans or _mode(state) in ("reviews", "gaps"):
        return Command(goto="verify_nyquist")
    contents: dict[str, str] = {}
    if state.get("view_count"):
        for p in plans:
            contents[p] = await ws.read_text(p)
    spec = runtime.context.prompts.question("core.plan.existing_plans")
    options = [o for o in spec.options if not (state.get("view_count") and o[0] == "View existing")]
    question = spec.to_question(
        {"plan_list": "\n".join(plans)},
        stage=STAGE,
        phase=info.number,
        options=options,
        data={"plans": contents},
    )
    answer, recorded = await _ask_one(runtime, state, question)
    if answer.chose("View existing"):
        return Command(
            goto="existing_plans",
            update={"answers": recorded, "view_count": (state.get("view_count") or 0) + 1},
        )
    return Command(
        goto="verify_nyquist", update={"answers": recorded, "guidance": [_person_line(question, answer)]}
    )


async def verify_nyquist(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§7.5: VALIDATION.md must exist when Nyquist applies; then route to the pattern mapper (§7.8)."""
    info = _info(state)
    config = await _config(runtime)
    paths = await _refresh_paths(state, runtime)
    nxt = await _pattern_route(state, runtime, config, paths)
    applicable = (
        _cfg_bool(config, "workflow.nyquist_validation", True)
        and _cfg_bool(config, "workflow.research", True)
        and bool(paths.get("research_path"))
    )
    if not applicable or paths.get("validation_path"):
        return Command(goto=nxt, update={"paths": paths})
    question = _q(
        runtime,
        "core.plan.nyquist_missing",
        {"phase": info.number, "validation_missing": f"{info.dir}/{info.padded}-VALIDATION.md is missing."},
        phase=info.number,
    )
    answer, recorded = await _ask_one(runtime, state, question)
    if answer.chose(question.options[0].label):
        msg = f"Re-run: /gsd:plan-phase {info.number} --research"
        return Command(goto="blocked", update={"answers": recorded, **_blocked("verify_nyquist", msg)})
    if answer.chose(question.options[1].label):
        from gsd_langgraph.planning.cli import run_in_process

        await run_in_process(
            ["config-set", "workflow.nyquist_validation", "false"], runtime.context.workspace
        )
    return Command(goto=nxt, update={"answers": recorded, "paths": paths})


async def _pattern_route(
    state: PlanState, runtime: Runtime[GSDContext], config: Any, paths: Mapping[str, str]
) -> str:
    active = any(
        isinstance(h, Step) for h in _active_capability_hooks(runtime, config, "plan:pre", "pattern-mapper")
    )
    if (
        not active
        or paths.get("patterns_path")
        or not (paths.get("context_path") or paths.get("research_path"))
    ):
        return "api_surface"
    return "pattern_map"


async def _pattern_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    info = _info(state)
    paths = state.get("paths", {})
    fragment = runtime.context.prompts.text("core/capabilities/pattern-mapper/fragments/plan-pre")
    return _fill_fragment(
        fragment,
        {
            "phase_number": info.number,
            "phase_name": info.name,
            "phase_dir": info.dir,
            "padded_phase": info.padded,
            "context_path": paths.get("context_path") or "(no CONTEXT.md)",
            "research_path": paths.get("research_path") or "(no RESEARCH.md)",
        },
    )


pattern_map = agent_node(
    PATTERN_MAPPER, _pattern_task, stage=STAGE, update=lambda s, r: {"pattern_result": r}
)
"""§7.8: ``gsd-pattern-mapper`` (non-blocking)."""


async def api_surface(state: PlanState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """§7.9: the intel capability's ``intel api-surface`` step; its file is a hint for the planner."""
    config = await _config(runtime)
    paths = await _refresh_paths(state, runtime)
    pattern = state.get("pattern_result")
    if pattern is not None and not isinstance(pattern, PatternMappingComplete):
        emit(
            runtime,
            "warning",
            stage=STAGE,
            message="Pattern mapper returned no PATTERN MAPPING COMPLETE; continuing without patterns.",
        )
    if not any(isinstance(h, Step) for h in _active_capability_hooks(runtime, config, "plan:pre", "intel")):
        return {"paths": paths, "api_surface_path": ""}
    from gsd_langgraph.planning.cli import run_in_process

    ws = runtime.context.workspace
    try:
        await run_in_process(["intel", "api-surface"], ws)
    except Exception as error:
        emit(runtime, "warning", stage=STAGE, message=f"intel api-surface failed: {error}")
    target = _tree(ws).path("intel", "API-SURFACE.md")
    found = target if await ws.exists(target) else ""
    if found:
        emit(runtime, "intel", stage=STAGE, message=f"✓ API surface regenerated: {found}")
    return {"paths": paths, "api_surface_path": found}


def _spec_section_supplied(spec: str, heading: str) -> bool:
    """A SPEC section is supplied when its heading is present and its table has at least one row."""
    from gsd_langgraph.planning.markdown import find_tables

    lines = spec.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.strip().lower().startswith(heading.lower())), None)
    if start is None:
        return False
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    body = "\n".join(lines[start + 1 : end])
    return any(table.rows for table in find_tables(body))


async def specless_probe(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§7.95: the spec-less probe fallback (references/specless-probe-fallback.md §0 and §A)."""
    from gsd_langgraph.planning.coverage import parse_requirements_md
    from gsd_langgraph.planning.edge_probe import analyze_coverage, specless_requirements

    info = _info(state)
    config = await _config(runtime)
    paths = state.get("paths", {})
    ws = runtime.context.workspace
    enabled = str(config.get("workflow.specless_probe_fallback", True)).lower() != "false"
    spec_text = await ws.read_text(paths["spec_path"]) if paths.get("spec_path") else ""
    edge_absent = not _spec_section_supplied(spec_text, "## Edge Coverage")
    disabled = ""
    coverage = ""
    if not enabled:
        disabled = (
            "probe fallback disabled (workflow.specless_probe_fallback=false): no probe-derived predicates generated for "
            "SPEC-absent sections this run."
        )
        emit(
            runtime,
            "warning",
            stage=STAGE,
            message="WARNING: probe fallback disabled (workflow.specless_probe_fallback=false); skip recorded, not silent.",
        )
    elif not info.req_ids:
        disabled = "spec-less probe fallback skipped: phase has no requirement IDs to probe (visible skip)."
        emit(
            runtime,
            "info",
            stage=STAGE,
            message="info: spec-less probe fallback: phase has no requirement IDs - nothing to probe; skipping (visible skip).",
        )
    elif edge_absent:
        req_md = await _tree(ws).read_planning("REQUIREMENTS.md")
        texts = {rid: text for rid, text in parse_requirements_md(req_md) if rid in info.req_ids}
        for rid in info.req_ids:
            texts.setdefault(rid, rid)
        report = analyze_coverage(specless_requirements(texts))
        coverage = report.model_dump_json(indent=2)
    update = {"coverage": coverage, "specless_fallback_disabled": disabled}
    if _chunked(state, config):
        outline_file = f"{info.dir}/{info.padded}-PLAN-OUTLINE.md"
        if await ws.exists(outline_file) and re.search(
            r"^## OUTLINE COMPLETE", await ws.read_text(outline_file), re.M
        ):
            return Command(goto="outline_route", update=update)
        return Command(goto="outline", update=update)
    return Command(goto="planner", update=update)


def _chunked(state: Mapping[str, Any], config: Any) -> bool:
    flag = state.get("chunked")
    if flag is not None:
        return bool(flag)
    return str(config.get("workflow.plan_chunked", False)).lower() == "true"


# =============================================================================================
# The planner prompt (§8) and the planner nodes
# =============================================================================================
async def _mvp_mode(state: Mapping[str, Any], runtime: Runtime[GSDContext], info: PhaseInfo) -> bool:
    from gsd_langgraph.planning.roadmap import phase_mode

    if state.get("mvp"):
        return True
    roadmap = await _tree(runtime.context.workspace).read_planning("ROADMAP.md") or ""
    if (phase_mode(roadmap, info.number) or "").lower() == "mvp":
        return True
    return _cfg_bool(await _config(runtime), "workflow.mvp_mode", False)


async def _walking_skeleton(runtime: Runtime[GSDContext], info: PhaseInfo, mvp: bool) -> bool:
    if not mvp or info.padded != "01":
        return False
    found = await runtime.context.workspace.glob(".planning/phases/*/*-SUMMARY.md")
    return not found


async def _contributions(state: Mapping[str, Any]) -> str:
    return "\n\n".join(f.strip() for f in (state.get("contributions") or {}).get("planner", []) if f.strip())


async def _threat_ids(runtime: Runtime[GSDContext], info: PhaseInfo) -> str:
    from gsd_langgraph.planning.coverage import find_duplicate_threat_ids

    ws = runtime.context.workspace
    strings = runtime.context.prompts.data("core/workflows/plan-phase/strings.toml")
    plans = await _plan_files(ws, info.dir)
    if not plans:
        return ""
    lines: list[str] = []
    dupes = await find_duplicate_threat_ids(_tree(ws), info.dir)
    if dupes:
        listing = ", ".join(sorted({d.id for d in dupes}))
        lines.append(
            str(strings["threat_ids_claimed"]["text"])
            .replace("{list}", listing)
            .replace("{phase}", info.padded)
        )
    lines.append(str(strings["threat_ids_rule"]["text"]).replace("{phase}", info.padded))
    return "\n".join(lines)


async def _ai_framework(runtime: Runtime[GSDContext], ai_spec: str) -> str:
    if not ai_spec:
        return ""
    text = await runtime.context.workspace.read_text(ai_spec)
    return next((ln.strip() for ln in text.splitlines() if "Selected Framework:" in ln), "")


async def _open_conflicts(runtime: Runtime[GSDContext], reviews_path: str) -> str:
    if not reviews_path:
        return ""
    text = await runtime.context.workspace.read_text(reviews_path)
    return "\n".join(_owned_slot_lines(text, open_only=True))


async def planner_prompt(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    """The §8 planner spawn prompt, filled from the phase, its files, the hooks and the probes."""
    from gsd_langgraph.planning.probes import harvest_prior_verify_commands

    ctx = runtime.context
    info = _info(state)
    paths = state.get("paths", {})
    config = await _config(runtime)
    mode = _mode(state)
    mvp = await _mvp_mode(state, runtime, info)
    harvested, _ = await harvest_prior_verify_commands(_tree(ctx.workspace), info.number)
    window = int(config.get("context_window", ctx.limits.context_window) or ctx.limits.context_window)
    granularity = (
        state.get("granularity")
        or config.get("granularity", None)
        or config.get("planning.granularity", "standard")
    )
    values: dict[str, object] = {
        "phase_number": info.number,
        "mode": {"gaps": "gap_closure"}.get(mode, mode),
        "state_path": paths.get("state_path", ""),
        "roadmap_path": paths.get("roadmap_path", ""),
        "requirements_path": paths.get("requirements_path", ""),
        "context_path": paths.get("context_path", ""),
        "research_path": paths.get("research_path", ""),
        "patterns_path": paths.get("patterns_path", ""),
        "verification_path": paths.get("verification_path", "") if mode == "gaps" else "",
        "uat_path": paths.get("uat_path", "") if mode == "gaps" else "",
        "reviews_path": paths.get("reviews_path", "") if mode == "reviews" else "",
        "ai_spec_path": paths.get("ai_spec_path", ""),
        "ui_spec_path": paths.get("ui_spec_path", ""),
        "spec_path": paths.get("spec_path", ""),
        "spike_findings_path": paths.get("spike_findings_path", ""),
        "sketch_findings_path": paths.get("sketch_findings_path", ""),
        "api_surface_path": state.get("api_surface_path", ""),
        "plan_pre_products": state.get("plan_pre_products", ""),
        "cross_phase_context": window >= CROSS_PHASE_CONTEXT_WINDOW,
        "prior_verify_commands": "\n".join(f"- Phase {h.phase} · {h.task}: `{h.command}`" for h in harvested),
        "agent_skills": await _agent_skills(runtime, "gsd-planner"),
        "phase_req_ids": ", ".join(info.req_ids) or "TBD",
        "planner_contributions": await _contributions(state),
        "tracer_mode": "false" if state.get("tracer") is False else "true",
        "reversibility_gates": "false" if state.get("reversibility_gates") is False else "true",
        "mvp_mode": "true" if mvp else "false",
        "walking_skeleton": "true" if await _walking_skeleton(runtime, info, mvp) else "false",
        "granularity": str(granularity or "standard"),
        "coverage": state.get("coverage", ""),
        "specless_fallback_disabled": state.get("specless_fallback_disabled", ""),
    }
    compact = await ctx.compact()
    text = ctx.prompts.render("core/workflows/plan-phase/planner", values, compact=compact)
    blocks: list[tuple[str, str]] = [
        ("threat_ids", await _threat_ids(runtime, info)),
        ("ai_framework", await _ai_framework(runtime, paths.get("ai_spec_path", ""))),
    ]
    if mode == "reviews":
        blocks.append(("open_conflicts", await _open_conflicts(runtime, paths.get("reviews_path", ""))))
    person = [g for g in state.get("guidance", []) if g]
    if state.get("checkpoint_body"):
        person.append(str(state["checkpoint_body"]))
    blocks.append(("person", "\n\n".join(person)))
    return text + assembled_inputs(ctx.prompts, blocks)


planner = agent_node(
    PLANNER, planner_prompt, stage=STAGE, update=lambda s, r: {"planner": r, "checkpoint_body": None}
)
"""§8: ``gsd-planner`` as a single agent (standard, gap-closure and reviews modes)."""


# --- chunked mode (step 8.5) -------------------------------------------------------------------
async def _outline_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    info = _info(state)
    context = await planner_prompt(state, runtime)
    return runtime.context.prompts.render(
        "core/workflows/plan-phase/steps/chunked-outline",
        {"planning_context": context, "phase_dir": info.dir, "padded_phase": info.padded},
    )


outline = agent_node(PLANNER, _outline_task, stage=STAGE, update=lambda s, r: {"planner": r})
"""§8.5.1: the planner in outline-only mode."""


def _outline_rows_from_file(text: str) -> list[OutlineRow]:
    from gsd_langgraph.planning.markdown import find_tables

    rows: list[OutlineRow] = []
    for table in find_tables(text, required=("Plan ID",)):
        for row in table.rows:
            if row.get("Plan ID", "").strip():
                rows.append(
                    OutlineRow(
                        plan_id=row["Plan ID"].strip(),
                        objective=row.get("Objective", ""),
                        wave=row.get("Wave", "") or 1,
                        depends_on=row.get("Depends On", ""),
                        requirements=row.get("Requirements", ""),
                    )
                )
        break
    return rows


async def outline_route(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§8.5.1: read the outline (the return's rows, else the PLAN-OUTLINE.md table) and start the waves."""
    info = _info(state)
    ws = runtime.context.workspace
    result = state.get("planner")
    rows: list[OutlineRow] = list(result.rows) if isinstance(result, OutlineComplete) else []
    outline_file = f"{info.dir}/{info.padded}-PLAN-OUTLINE.md"
    if not rows and await ws.exists(outline_file):
        text = await ws.read_text(outline_file)
        if re.search(r"^## OUTLINE COMPLETE", text, re.M):
            rows = _outline_rows_from_file(text)
    if not rows:
        reply = (
            getattr(result, "text", "")
            or getattr(result, "partial", "")
            or "The outline planner returned no outline."
        )
        question = _q(runtime, "core.plan.outline_failed", {"reply": reply}, phase=info.number)
        answer, recorded = await _ask_one(runtime, state, question)
        if answer.chose("Retry outline"):
            return Command(goto="outline", update={"answers": recorded})
        return Command(
            goto="blocked",
            update={"answers": recorded, **_blocked("outline", "Chunked outline failed; stopped.")},
        )
    seen: set[str] = set()
    unique = [r for r in rows if not (r.plan_id in seen or seen.add(r.plan_id))]  # type: ignore[func-returns-value]
    return Command(
        goto="dispatch_wave", update={"outline_rows": unique, "wave_index": 0, "chunk_results": {}}
    )


def _waves_of(rows: Sequence[OutlineRow]) -> list[int]:
    return sorted({r.wave for r in rows})


async def _pending_in_wave(
    state: Mapping[str, Any], runtime: Runtime[GSDContext]
) -> tuple[list[OutlineRow], int | None]:
    rows: list[OutlineRow] = [OutlineRow.model_validate(r) for r in state.get("outline_rows", [])]
    waves = _waves_of(rows)
    index = int(state.get("wave_index", 0))
    info = _info(state)
    ws = runtime.context.workspace
    results = state.get("chunk_results") or {}
    from gsd_langgraph.planning.frontmatter import locate_fence

    while index < len(waves):
        wave_rows = [r for r in rows if r.wave == waves[index]]
        pending: list[OutlineRow] = []
        for row in wave_rows:
            if results.get(row.plan_id) in ("complete", "committed"):
                continue
            plan_file = f"{info.dir}/{row.plan_id}-PLAN.md"
            if (
                _mode(state) != "reviews"
                and await ws.exists(plan_file)
                and locate_fence(await ws.read_text(plan_file))
            ):
                continue
            pending.append(row)
        if pending:
            return pending, index
        index += 1
    return [], None


async def dispatch_wave(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§8.5.2: one ``Send`` per runnable outline row of the current wave (serial unless ``planning.chunked_parallel``)."""
    pending, index = await _pending_in_wave(state, runtime)
    if index is None:
        return Command(goto="planner_route", update={"planner": PlanningComplete(body="chunked")})
    config = await _config(runtime)
    parallel = str(config.get("planning.chunked_parallel", False)).lower() == "true" and len(pending) > 1
    batch = pending if parallel else pending[:1]
    rows = [OutlineRow.model_validate(r) for r in state.get("outline_rows", [])]
    total = len(rows)
    base = {
        k: v
        for k, v in state.items()
        if k not in ("answers", "hook_reports", "chunk_results", "outline_rows")
    }
    sends = []
    for row in batch:
        k = next((i + 1 for i, r in enumerate(rows) if r.plan_id == row.plan_id), 0)
        emit(
            runtime, "chunk", stage=STAGE, message=f"◆ Chunked mode: planning {row.plan_id} ({k}/{total})..."
        )
        sends.append(Send("plan_wave", {**base, "chunk": row.model_dump()}))
    return Command(goto=sends, update={"wave_index": index})


async def _single_plan_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    info = _info(state)
    row = OutlineRow.model_validate(state["chunk"])
    context = await planner_prompt(state, runtime)
    return runtime.context.prompts.render(
        "core/workflows/plan-phase/steps/chunked-single-plan",
        {
            "planning_context": context,
            "phase_dir": info.dir,
            "plan_id": row.plan_id,
            "objective": row.objective,
            "wave": str(row.wave),
            "depends_on": ", ".join(row.depends_on) or "none",
            "plan_requirements": ", ".join(row.requirements) or "none",
        },
    )


async def _single_plan_update(state: Mapping[str, Any], result: Any) -> dict[str, Any]:
    row = OutlineRow.model_validate(state["chunk"])
    ok = isinstance(result, PlanComplete | PlanningComplete)
    return {"chunk_results": {row.plan_id: "complete" if ok else "returned"}}


plan_wave = agent_node(PLANNER, _single_plan_task, stage=STAGE, update=_single_plan_update)
"""§8.5.2: the planner in single-plan mode, one ``Send`` per outline row."""


async def wave_join(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§8.5.2 steps 6-8: verify each plan on disk, commit each in outline order, recover a failed one."""
    info = _info(state)
    ws = runtime.context.workspace
    rows = [OutlineRow.model_validate(r) for r in state.get("outline_rows", [])]
    waves = _waves_of(rows)
    index = int(state.get("wave_index", 0))
    wave = waves[index] if index < len(waves) else None
    results = dict(state.get("chunk_results") or {})
    failed: list[str] = []
    updates: dict[str, str] = {}
    for row in [r for r in rows if r.wave == wave]:
        status = results.get(row.plan_id)
        if status is None:
            continue
        plan_file = f"{info.dir}/{row.plan_id}-PLAN.md"
        if status not in ("complete", "returned"):
            continue
        if await ws.exists(plan_file):
            updates[row.plan_id] = "committed"
            await _commit(runtime, state, f"docs({info.padded}): plan {row.plan_id} (chunked)", [plan_file])
        else:
            failed.append(row.plan_id)
    if failed:
        question = _q(
            runtime,
            "core.plan.chunk_failed",
            {
                "reply": f"Plan {failed[0]} did not reach `## PLAN COMPLETE` (no {info.dir}/{failed[0]}-PLAN.md)."
            },
            phase=info.number,
        )
        answer, recorded = await _ask_one(runtime, state, question)
        if answer.chose("Retry"):
            updates.update({pid: "retry" for pid in failed})
            return Command(goto="dispatch_wave", update={"answers": recorded, "chunk_results": updates})
        return Command(
            goto="blocked",
            update={
                "answers": recorded,
                "chunk_results": updates,
                **_blocked("plan_wave", f"Chunked planning stopped at {failed[0]}."),
            },
        )
    return Command(goto="dispatch_wave", update={"chunk_results": updates})


# --- planner return (§9) ------------------------------------------------------------------------
def _accepted_planning() -> dict[str, Any]:
    return {"iteration": 1, "prev_issue_count": float("inf"), "planner": PlanningComplete()}


async def planner_route(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§9: route on the planner's return marker; no marker (or a limit) goes to the filesystem fallback."""
    info = _info(state)
    result = state.get("planner")
    config = await _config(runtime)
    if isinstance(result, PlanningComplete | PlanComplete):
        plans = await _plan_files(runtime.context.workspace, info.dir)
        emit(
            runtime,
            "planned",
            stage=STAGE,
            phase=info.number,
            message=f"## PLANNING COMPLETE — {len(plans)} plan(s)",
        )
        skip = state.get("skip_verify") or not _cfg_bool(config, "workflow.plan_check", True)
        return Command(
            goto="bounce" if skip else "probes", update={"iteration": 1, "prev_issue_count": float("inf")}
        )
    if isinstance(result, PhaseSplitRecommended):
        return Command(goto="phase_split")
    if isinstance(result, SourceAuditGaps):
        return Command(goto="source_audit")
    if isinstance(result, CheckpointReached):
        return Command(goto="planner_checkpoint")
    if isinstance(result, PlanningInconclusive):
        return Command(goto="inconclusive")
    plans = await _plan_files(runtime.context.workspace, info.dir)
    if plans:
        return Command(goto="planner_fallback")
    return Command(goto="inconclusive")


async def phase_split(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§9b: Split into sub-phases / Proceed anyway / Prioritize."""
    info = _info(state)
    result = state.get("planner")
    proposal = getattr(result, "body", "") or ""
    if isinstance(result, PhaseSplitRecommended) and result.sub_phases and not proposal:
        proposal = "\n".join(f"- {s.name} — {', '.join(s.items)}" for s in result.sub_phases)
    question = _q(
        runtime, "core.plan.phase_split", {"phase": info.number, "proposal": proposal}, phase=info.number
    )
    answer, recorded = await _ask_one(runtime, state, question)
    if answer.chose("Split into sub-phases"):
        inserted = await _insert_sub_phases(
            runtime, info, result.sub_phases if isinstance(result, PhaseSplitRecommended) else []
        )
        emit(
            runtime,
            "split",
            stage=STAGE,
            phase=info.number,
            message="Sub-phases inserted: " + ", ".join(inserted),
        )
        return Command(goto="split_end", update={"answers": recorded})
    if answer.chose("Prioritize"):
        return Command(goto="prioritize", update={"answers": recorded})
    return Command(goto="planner", update={"answers": recorded, "guidance": [_person_line(question, answer)]})


async def _insert_sub_phases(
    runtime: Runtime[GSDContext], info: PhaseInfo, subs: Sequence[SubPhase]
) -> list[str]:
    from gsd_langgraph.planning.phase import insert_phase_after

    tree = _tree(runtime.context.workspace)
    out: list[str] = []
    for sub in subs:
        added = await insert_phase_after(tree, info.number, sub.name)
        out.append(added.phase_number)
    return out


async def prioritize(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§9b Prioritize: the person picks the items to implement now; the rest become a follow-up phase."""
    info = _info(state)
    result = state.get("planner")
    items = [
        i for s in (result.sub_phases if isinstance(result, PhaseSplitRecommended) else []) for i in s.items
    ]
    spec = runtime.context.prompts.question("core.plan.prioritize")
    question = spec.to_question({}, stage=STAGE, phase=info.number, options=[(i, "") for i in items])
    answer, recorded = await _ask_one(runtime, state, question)
    chosen = (
        list(answer.choice)
        if isinstance(answer.choice, tuple)
        else ([answer.choice] if answer.choice else [])
    )
    later = [i for i in items if i not in chosen]
    if later:
        await _insert_sub_phases(runtime, info, [SubPhase(name=f"{info.name} (follow-up)", items=later)])
    return Command(goto="planner", update={"answers": recorded, "guidance": [_person_line(question, answer)]})


async def source_audit(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§9c: one question per unplanned item (Add plan / Split / Defer), asked together."""
    info = _info(state)
    result = state.get("planner")
    items = list(result.items) if isinstance(result, SourceAuditGaps) else []
    if not items:
        items = [UnplannedItem(item=getattr(result, "body", "") or "unplanned items", source="", details="")]
    spec = runtime.context.prompts.question("core.plan.source_audit")
    questions = [
        replace(
            spec.to_question(
                {"item": it.item, "item_source": it.source, "details": it.details},
                stage=STAGE,
                phase=info.number,
            ),
            id=f"core.plan.source_audit.{n + 1}",
        )
        for n, it in enumerate(items)
    ]
    answers = await ask_many(questions, runtime, state)
    recorded = record(questions, answers)
    add = [it for it, a in zip(items, answers, strict=True) if a.chose("Add plan")]
    split = [it for it, a in zip(items, answers, strict=True) if a.chose("Split")]
    defer = [it for it, a in zip(items, answers, strict=True) if a.chose("Defer")]
    if split:
        await _insert_sub_phases(runtime, info, [SubPhase(name=it.item, items=[it.item]) for it in split])
    if defer:
        await _defer_items(runtime, state, [it.item for it in defer])
    if add:
        lines = [_person_line(q, a) for q, a, it in zip(questions, answers, items, strict=True) if it in add]
        return Command(goto="planner", update={"answers": recorded, "guidance": lines})
    return Command(goto="probes", update={"answers": recorded, **_accepted_planning()})


async def _defer_items(runtime: Runtime[GSDContext], state: Mapping[str, Any], items: Sequence[str]) -> None:
    """Record deferred items in CONTEXT.md's ``## Deferred Ideas`` (§9c Defer)."""
    paths = state.get("paths", {})
    info = _info(state)
    ws = runtime.context.workspace
    target = paths.get("context_path") or f"{info.dir}/{info.padded}-CONTEXT.md"
    text = await ws.read_text(target) if await ws.exists(target) else ""
    bullets = "\n".join(f"- {i}" for i in items)
    match = re.search(r"^## Deferred Ideas[^\n]*\n", text, re.M)
    if match:
        text = text[: match.end()] + "\n" + bullets + "\n" + text[match.end() :]
    else:
        text = text.rstrip("\n") + ("\n\n" if text else "") + "## Deferred Ideas\n\n" + bullets + "\n"
    await ws.write_text(target, text)


async def planner_checkpoint(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§9 CHECKPOINT REACHED: the person answers; the planner continues with the answer."""
    info = _info(state)
    result = state.get("planner")
    body = getattr(result, "body", "") or "## CHECKPOINT REACHED"
    question = _q(runtime, "core.plan.planner_checkpoint", {"checkpoint": body}, phase=info.number)
    answer, recorded = await _ask_one(runtime, state, question)
    return Command(
        goto="planner",
        update={
            "answers": recorded,
            "checkpoint_body": f"{body}\n\n→ {answer.value}"
            + (f"\n{answer.text}" if answer.choice and answer.text else ""),
        },
    )


async def inconclusive(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§9 PLANNING INCONCLUSIVE (and an empty return with no plans on disk): Add context / Retry / Manual."""
    info = _info(state)
    result = state.get("planner")
    body = (
        getattr(result, "body", "")
        or getattr(result, "text", "")
        or getattr(result, "partial", "")
        or "## PLANNING INCONCLUSIVE"
    )
    question = _q(runtime, "core.plan.inconclusive", {"attempts": body}, phase=info.number)
    answer, recorded = await _ask_one(runtime, state, question)
    if answer.chose("Manual"):
        return Command(
            goto="blocked",
            update={
                "answers": recorded,
                **_blocked("planner", "Planning inconclusive; manual planning chosen."),
            },
        )
    if answer.chose("Retry"):
        return Command(goto="planner", update={"answers": recorded})
    return Command(goto="planner", update={"answers": recorded, "guidance": [_person_line(question, answer)]})


async def planner_fallback(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§9a: plans on disk but no marker: Accept plans / Retry planner / Stop."""
    info = _info(state)
    plans = await _plan_files(runtime.context.workspace, info.dir)
    question = _q(
        runtime,
        "core.plan.planner_fallback",
        {"disk_plans": str(len(plans)), "plan_list": "\n  ".join(plans)},
        phase=info.number,
    )
    answer, recorded = await _ask_one(runtime, state, question)
    if answer.chose("Accept plans"):
        return Command(
            goto="planner_route",
            update={"answers": recorded, "planner": PlanningComplete(body="accepted from disk")},
        )
    if answer.chose("Retry planner"):
        return Command(goto="planner", update={"answers": recorded})
    return Command(
        goto="blocked",
        update={"answers": recorded, **_blocked("planner", "Stopped after an empty planner return.")},
    )


async def split_end(state: PlanState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """End after a phase split: the sub-phases are in ROADMAP.md and are planned one by one."""
    return {"status": "split"}


# =============================================================================================
# Probes, checker, revision loop (§10-§12)
# =============================================================================================
async def probes(state: PlanState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """§10: the two deterministic probes; a probe that could not look is passed on with its ``unresolvable`` status."""
    from gsd_langgraph.planning.gates import check_verify_command_paths, check_verify_failure_directions

    info = _info(state)
    tree = _tree(runtime.context.workspace)
    paths_verdict = await check_verify_command_paths(tree, info.dir)
    dirs_verdict = await check_verify_failure_directions(tree, info.dir)
    return {"probe_paths": dict(paths_verdict.data), "probe_directions": dict(dirs_verdict.data)}


async def checker_prompt(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    """The §10 checker spawn prompt with both probe results."""
    info = _info(state)
    paths = state.get("paths", {})
    mode = _mode(state)
    values = {
        "phase_number": info.number,
        "phase_goal": info.goal,
        "mode": {"gaps": "gap_closure"}.get(mode, mode),
        "phase_dir": info.dir,
        "roadmap_path": paths.get("roadmap_path", ""),
        "requirements_path": paths.get("requirements_path", ""),
        "context_path": paths.get("context_path", ""),
        "research_path": paths.get("research_path", ""),
        "reviews_path": paths.get("reviews_path", "") if mode == "reviews" else "",
        "agent_skills": await _agent_skills(runtime, "gsd-plan-checker"),
        "verify_paths": json.dumps(state.get("probe_paths") or {}, indent=2, default=str),
        "failing_directions": json.dumps(state.get("probe_directions") or {}, indent=2, default=str),
        "phase_req_ids": ", ".join(info.req_ids) or "TBD",
    }
    return runtime.context.prompts.render("core/workflows/plan-phase/checker", values)


_checker_agent = agent_node(CHECKER, checker_prompt, stage=STAGE, update=lambda s, r: {"checker": r})


def _checker_node(overrides: PlanOverrides) -> Any:
    if overrides.checker is None:
        return _checker_agent

    async def node(state: PlanState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        out = await overrides.checker.ainvoke(dict(state), context=runtime.context)
        value = out.get("checker") if isinstance(out, Mapping) else None
        if isinstance(value, Mapping):
            value = CheckerResult.model_validate(value)
        return {"checker": value}

    return node


checker = _checker_agent
"""§10: ``gsd-plan-checker`` in a fresh context (replaceable through :class:`PlanOverrides`)."""


def _tp_applies(result: CheckerResult, enabled: bool) -> bool:
    if not enabled:
        return False
    words = " ".join(
        f"{i.description} {i.required_property or ''} {i.fix_hint or ''}" for i in result.issues
    ).lower()
    return any(re.search(rf"\b{k}\b", words) for k in TP_KEYWORDS)


async def revision_router(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§11-§12: the revision loop's decision after each checker run (references/revision-loop.md)."""
    info = _info(state)
    result = state.get("checker")
    if state.get("bounce_check"):
        return Command(goto="bounce_finish")
    if not isinstance(result, CheckerResult):
        return Command(goto="checker_fallback")
    for issue in result.infos:
        emit(
            runtime,
            "advisory",
            stage=STAGE,
            phase=info.number,
            message=f"ℹ advisory — {issue.dimension}: {issue.description}",
        )
    if result.passed:
        emit(runtime, "verified", stage=STAGE, phase=info.number, message="## VERIFICATION PASSED")
        return Command(goto="bounce", update={"issues": list(result.issues)})
    iteration = int(state.get("iteration") or 1)
    count = result.issue_count
    if iteration >= MAX_CHECKER_RUNS:
        return Command(goto="max_iterations", update={"issues": list(result.issues)})
    emit(
        runtime,
        "revision",
        stage=STAGE,
        phase=info.number,
        message=f"Revision iteration {iteration}/{MAX_CHECKER_RUNS} -- {len(result.blockers)} blockers, {len(result.warnings)} warnings",
    )
    prev = float(state.get("prev_issue_count", float("inf")))
    if count >= prev:
        emit(
            runtime,
            "stall",
            stage=STAGE,
            phase=info.number,
            message=f"Revision loop stalled — issue count not decreasing ({count} issues remain after {iteration} iterations)",
        )
        nxt = "stall" if int(state.get("stall_reentries") or 0) < MAX_STALL_REENTRIES else "stall_persists"
        return Command(goto=nxt, update={"issues": list(result.issues)})
    config = await _config(runtime)
    tp = _tp_applies(result, _cfg_bool(config, "features.thinking_partner", False))
    return Command(
        goto="thinking_partner" if tp else "revise",
        update={"prev_issue_count": float(count), "issues": list(result.issues)},
    )


def _issue_lines(issues: Sequence[Issue]) -> str:
    return "\n".join(
        f"- [{i.severity.upper()}] {i.dimension or ''} {('(' + i.plan + ')') if i.plan else ''}: {i.required_property or i.description}".strip()
        for i in issues
        if i.severity in ("blocker", "warning")
    )


async def checker_fallback(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§11a: an empty checker return: Accept verification / Retry checker / Stop (no plans on disk: stop)."""
    info = _info(state)
    plans = await _plan_files(runtime.context.workspace, info.dir)
    if not plans:
        return Command(
            goto="blocked",
            update=_blocked("checker", "No plans on disk after the checker returned without a marker."),
        )
    question = _q(runtime, "core.plan.checker_fallback", {"disk_plans": str(len(plans))}, phase=info.number)
    answer, recorded = await _ask_one(runtime, state, question)
    if answer.chose("Accept verification"):
        return Command(goto="requirements_coverage", update={"answers": recorded})
    if answer.chose("Retry checker"):
        return Command(goto="probes", update={"answers": recorded})
    return Command(
        goto="blocked",
        update={"answers": recorded, **_blocked("checker", "Stopped after an empty checker return.")},
    )


async def stall(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§12 stall: "Proceed anyway" / "Adjust approach" (re-entry of step 8 with the person's guidance)."""
    info = _info(state)
    question = _q(
        runtime,
        "core.plan.stall",
        {"n": str(state.get("iteration") or 1)},
        phase=info.number,
        data={"issues": _issue_lines(state.get("issues", []))},
    )
    answer, recorded = await _ask_one(runtime, state, question)
    if answer.chose("Proceed anyway"):
        return Command(goto="bounce", update={"answers": recorded})
    return Command(
        goto="planner",
        update={
            "answers": recorded,
            "stall_reentries": int(state.get("stall_reentries") or 0) + 1,
            "guidance": [_person_line(question, answer)],
            "iteration": 0,
            "prev_issue_count": float("inf"),
        },
    )


async def stall_persists(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§12 stall after 2 re-entries: "Proceed anyway" / "Abandon"."""
    info = _info(state)
    question = _q(
        runtime,
        "core.plan.stall_persists",
        {"issues": _issue_lines(state.get("issues", []))},
        phase=info.number,
    )
    answer, recorded = await _ask_one(runtime, state, question)
    if answer.chose("Proceed anyway"):
        return Command(goto="bounce", update={"answers": recorded})
    return Command(goto="abandoned", update={"answers": recorded})


async def max_iterations(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§12 at the cap: "Force proceed" / "Provide guidance and retry" / "Abandon"."""
    info = _info(state)
    issues = state.get("issues", [])
    lines = _issue_lines(issues)
    question = _q(
        runtime,
        "core.plan.max_iterations",
        {"count": str(len(lines.splitlines())), "issues": lines},
        phase=info.number,
    )
    answer, recorded = await _ask_one(runtime, state, question)
    if answer.chose("Force proceed"):
        return Command(goto="bounce", update={"answers": recorded, "override": True})
    if answer.chose("Abandon"):
        return Command(goto="abandoned", update={"answers": recorded})
    return Command(
        goto="planner",
        update={
            "answers": recorded,
            "guidance": [_person_line(question, answer)],
            "iteration": 0,
            "prev_issue_count": float("inf"),
            "conflicts": 0,
            "last_conflict_property": None,
        },
    )


async def abandoned(state: PlanState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """End: the person abandoned planning."""
    return {"status": "abandoned"}


async def _tp_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    info = _info(state)
    text = runtime.context.prompts.text("core/workflows/plan-phase/thinking-partner")
    issues = state.get("issues", [])
    return text + assembled_inputs(
        runtime.context.prompts,
        [("issues", _issues_yaml(issues)), ("phase_goal", info.goal)],
    )


thinking_partner = agent_node(
    THINKING_PARTNER, _tp_task, stage=STAGE, update=lambda s, r: {"tp_recommendation": getattr(r, "text", "")}
)
"""§11: the thinking partner's Option A/B analysis (``features.thinking_partner``)."""


async def thinking_partner_ask(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§11: "Apply this to the revision?" — Yes carries the recommendation into the revision prompt."""
    info = _info(state)
    analysis = state.get("tp_recommendation") or ""
    question = _q(runtime, "core.plan.thinking_partner", {"analysis": analysis}, phase=info.number)
    answer, recorded = await _ask_one(runtime, state, question)
    keep = analysis if answer.chose("Yes") else None
    return Command(goto="revise", update={"answers": recorded, "tp_recommendation": keep})


async def revision_prompt(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    """The §12 revision spawn prompt with the checker's issues as their YAML block."""
    info = _info(state)
    paths = state.get("paths", {})
    result = state.get("checker")
    issues = result.issues if isinstance(result, CheckerResult) else state.get("issues", [])
    values = {
        "phase_number": info.number,
        "phase_dir": info.dir,
        "context_path": paths.get("context_path", ""),
        "agent_skills": await _agent_skills(runtime, "gsd-planner"),
        "checker_issues": "\n" + _issues_yaml(issues),
    }
    text = runtime.context.prompts.render("core/workflows/plan-phase/revision", values)
    blocks = [
        ("thinking_partner", state.get("tp_recommendation") or ""),
        ("conflict_resolution", state.get("conflict_resolution") or ""),
    ]
    return text + assembled_inputs(runtime.context.prompts, blocks)


revise = agent_node(
    PLANNER, revision_prompt, stage=STAGE, update=lambda s, r: {"revision": r, "tp_recommendation": None}
)
"""§12: the planner in revision mode."""


async def revise_route(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """After a revision: a conflict spends no iteration; revised plans go back to the checker."""
    info = _info(state)
    result = state.get("revision")
    if isinstance(result, RevisionConflict):
        conflicts = int(state.get("conflicts") or 0) + 1
        entries = result.conflicts or [ConflictEntry(required_property=result.body or "unknown")]
        recorded = await record_conflict(state, runtime, entries)
        if isinstance(recorded, BlockedInfo):
            return Command(goto="blocked", update={"blocked": recorded, "status": "blocked"})
        prop = entries[0].required_property.strip()
        update: dict[str, Any] = {"conflicts": conflicts, "open_conflict": entries[0].model_dump()}
        if conflicts >= MAX_CONFLICT_RETURNS:
            return Command(goto="max_iterations", update=update)
        if prop and prop == (state.get("last_conflict_property") or None):
            nxt = (
                "stall" if int(state.get("stall_reentries") or 0) < MAX_STALL_REENTRIES else "stall_persists"
            )
            return Command(goto=nxt, update=update)
        return Command(goto="revision_conflict", update={**update, "last_conflict_property": prop})
    if isinstance(result, RevisionComplete | PlanningComplete):
        if state.get("open_conflict") and state.get("conflict_resolution"):
            await close_conflict(
                state,
                runtime,
                ConflictEntry.model_validate(state["open_conflict"]),
                str(state["conflict_resolution"]),
            )
        return Command(
            goto="probes",
            update={
                "iteration": int(state.get("iteration") or 1) + 1,
                "last_conflict_property": None,
                "open_conflict": None,
                "conflict_resolution": None,
            },
        )
    reply = (
        getattr(result, "text", "") or getattr(result, "partial", "") or "The revision returned no marker."
    )
    question = _q(runtime, "core.plan.revise_fallback", {"reply": reply}, phase=info.number)
    answer, recorded_q = await _ask_one(runtime, state, question)
    if answer.chose("Accept as revised"):
        return Command(goto="requirements_coverage", update={"answers": recorded_q})
    if answer.chose("Retry"):
        return Command(goto="revise", update={"answers": recorded_q})
    return Command(
        goto="blocked",
        update={"answers": recorded_q, **_blocked("revise", "Stopped after an empty revision return.")},
    )


async def revision_conflict(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """revision-loop.md step 3: present the conflict and its alternatives; the chosen resolution goes to a re-spawn."""
    info = _info(state)
    result = state.get("revision")
    body = getattr(result, "body", "") or ""
    if not body and isinstance(result, RevisionConflict):
        body = "\n".join(
            f"- {c.dimension}/{c.plan}: {c.required_property} | conflicts with: {c.conflicts_with} | alternatives: {c.alternatives}"
            for c in result.conflicts
        )
    question = _q(runtime, "core.plan.revision_conflict", {"conflict": body}, phase=info.number)
    answer, recorded = await _ask_one(runtime, state, question)
    resolution = answer.value + (f": {answer.text}" if answer.choice and answer.text else "")
    return Command(goto="revise", update={"answers": recorded, "conflict_resolution": resolution})


# --- REVIEWS.md conflict records (writer-owned slot) ------------------------------------------
CONFLICTS_BEGIN = "<!-- gsd:plan-revision-conflicts:begin -->"
CONFLICTS_END = "<!-- gsd:plan-revision-conflicts:end -->"
CONFLICTS_HEADING = "## Plan-Revision Conflicts"


def _sanitize(value: str) -> str:
    """revision-loop.md: collapse newlines and tabs, strip a leading run of ``#``, ``|``, backtick or ``-``."""
    flat = re.sub(r"[\r\n\t]", " ", value)
    return re.sub(r"^\s*[#|`-]+\s*", "", flat)


def conflict_line(entry: ConflictEntry) -> str:
    """The open checklist line of a conflict (revision-loop.md, Record)."""
    return (
        f"- [ ] REVISION_CONFLICT {_sanitize(entry.dimension)}/{_sanitize(entry.plan)} — required_property: "
        f"{_sanitize(entry.required_property)} | conflicts with: {_sanitize(entry.conflicts_with)} | alternatives: "
        f"{_sanitize(entry.alternatives)}"
    )


def _owned_slot_lines(text: str, *, open_only: bool) -> list[str]:
    inside = False
    out: list[str] = []
    for line in text.splitlines():
        if line.strip() == CONFLICTS_BEGIN:
            inside = True
            continue
        if line.strip() == CONFLICTS_END:
            break
        if inside and line.startswith("- [ ] REVISION_CONFLICT" if open_only else "- ["):
            out.append(line)
    return out


async def _reviews_target(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> tuple[bool, str]:
    config = await _config(runtime)
    enabled = _cfg_bool(config, "workflow.plan_review_convergence", False)
    reviews = state.get("paths", {}).get("reviews_path", "")
    return enabled, reviews


async def record_conflict(
    state: Mapping[str, Any], runtime: Runtime[GSDContext], entries: Sequence[ConflictEntry]
) -> BlockedInfo | None:
    """Append each conflict to REVIEWS.md's writer-owned slot (idempotent) when plan-review convergence is on."""
    enabled, reviews = await _reviews_target(state, runtime)
    if not enabled or not reviews:
        return None
    ws = runtime.context.workspace
    if not await ws.exists(reviews):
        return BlockedInfo(
            hook="record_conflict",
            message=f"BLOCKED: cannot persist plan-revision conflict -- REVIEWS_PATH not a regular file: {reviews}",
        )
    text = await ws.read_text(reviews)
    lines = text.split("\n")
    if not any(ln.rstrip("\r") == CONFLICTS_END for ln in lines):
        return BlockedInfo(hook="record_conflict", message=f"BLOCKED: no end delimiter in '{reviews}'.")
    for entry in entries:
        line = conflict_line(entry)
        if any(ln.rstrip("\r") == line for ln in lines):
            continue
        end = next(i for i, ln in enumerate(lines) if ln.rstrip("\r") == CONFLICTS_END)
        lines.insert(end, line)
    await ws.write_text(reviews, "\n".join(lines))
    return None


async def close_conflict(
    state: Mapping[str, Any], runtime: Runtime[GSDContext], entry: ConflictEntry, resolution: str
) -> None:
    """Flip the conflict's open line to ``- [x]`` with ``| resolved: ...`` (the writer closes what it wrote)."""
    enabled, reviews = await _reviews_target(state, runtime)
    ws = runtime.context.workspace
    if not enabled or not reviews or not await ws.exists(reviews):
        return
    prefix = f"- [ ] REVISION_CONFLICT {_sanitize(entry.dimension)}/{_sanitize(entry.plan)} — "
    lines = (await ws.read_text(reviews)).split("\n")
    for i, line in enumerate(lines):
        if line.rstrip("\r").startswith(prefix):
            lines[i] = (
                "- [x]" + line.rstrip("\r")[5:] + " | resolved: " + re.sub(r"[\r\n\t]", " ", resolution)
            )
            break
    await ws.write_text(reviews, "\n".join(lines))


# =============================================================================================
# Bounce (§12.5), coverage gates (§13, §13a), bookkeeping (§13b-§13d)
# =============================================================================================
async def bounce(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§12.5: each plan through the configured script; broken or failing plans restored; then re-checked."""
    from gsd_langgraph.planning.frontmatter import extract_frontmatter, locate_fence

    info = _info(state)
    config = await _config(runtime)
    flag = state.get("bounce")
    active = flag if flag is not None else _cfg_bool(config, "workflow.plan_bounce", False)
    if not active or _mode(state) == "gaps":
        return Command(goto="requirements_coverage")
    script = str(config.get("workflow.plan_bounce_script", "") or "")
    if not script:
        emit(
            runtime,
            "warning",
            stage=STAGE,
            message="⚠ Plan bounce activated but no script configured.\nSet workflow.plan_bounce_script to the path of your refinement script.\nSkipping bounce step.",
        )
        return Command(goto="requirements_coverage")
    passes = str(config.get("workflow.plan_bounce_passes", 2) or 2)
    ws = runtime.context.workspace
    emit(
        runtime,
        "bounce",
        stage=STAGE,
        message=f"### GSD ► BOUNCING PLANS (External Refinement)\n\nScript: {script}\nMax passes: {passes}",
    )
    survived: list[str] = []
    for plan in await _plan_files(ws, info.dir):
        backup = plan[: -len(".md")] + ".pre-bounce.md"
        original = await ws.read_text(plan)
        await ws.write_text(backup, original)
        result = await ws.run(
            f'"{script}" "{plan}" "{passes}"', timeout=runtime.context.limits.command_timeout
        )
        if result.exit_code != 0:
            emit(
                runtime,
                "warning",
                stage=STAGE,
                message=f"⚠ Bounce script failed for {plan} (exit code {result.exit_code}) — restoring original from pre-bounce backup.",
            )
            await ws.write_text(plan, original)
            continue
        bounced = await ws.read_text(plan)
        if locate_fence(bounced) is None or not extract_frontmatter(bounced):
            emit(
                runtime,
                "warning",
                stage=STAGE,
                message=f"⚠ Bounced plan {plan} has broken YAML frontmatter — restoring original from pre-bounce backup.",
            )
            await ws.write_text(plan, original)
            continue
        survived.append(plan)
    if not survived:
        await _cleanup_backups(ws, info.dir)
        return Command(goto="requirements_coverage")
    return Command(goto="probes", update={"bounce_files": survived, "bounce_check": True})


async def _cleanup_backups(ws: Workspace, phase_dir: str) -> None:
    for path in await ws.glob(f"{phase_dir}/*-PLAN.pre-bounce.md"):
        await ws.remove(path)


async def bounce_finish(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§12.5 steps 5-6: restore bounced plans the checker fails, commit the survivors, remove the backups."""
    info = _info(state)
    ws = runtime.context.workspace
    result = state.get("checker")
    survivors: list[str] = []
    for plan in state.get("bounce_files", []):
        plan_id = plan.rsplit("/", 1)[-1][: -len("-PLAN.md")]
        failed = not isinstance(result, CheckerResult) or any(
            i.severity in ("blocker", "warning")
            and (i.plan is None or i.plan in (plan_id, plan_id.split("-", 1)[-1]))
            for i in result.issues
        )
        if failed:
            backup = plan[: -len(".md")] + ".pre-bounce.md"
            emit(
                runtime,
                "warning",
                stage=STAGE,
                message=f"⚠ Bounced plan {plan} failed checker validation — restoring original from pre-bounce backup.",
            )
            await ws.write_text(plan, await ws.read_text(backup))
        else:
            survivors.append(plan)
    if survivors:
        await _commit(
            runtime, state, f"refactor({info.padded}): bounce plans through external refinement", survivors
        )
    emit(
        runtime,
        "bounce",
        stage=STAGE,
        message=f"Plan bounce complete: {len(survivors)}/{len(state.get('bounce_files', []))} plans refined",
    )
    await _cleanup_backups(ws, info.dir)
    return Command(goto="requirements_coverage", update={"bounce_check": False, "bounce_files": []})


async def requirements_coverage(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§13: every phase REQ-ID in a plan's ``requirements``; gaps ask Re-plan / Move / Proceed."""
    from gsd_langgraph.planning.coverage import parse_requirements_md
    from gsd_langgraph.planning.coverage import requirements_coverage as coverage

    info = _info(state)
    ids = [i for i in info.req_ids if i.upper() != "TBD"]
    if not ids:
        return Command(goto="decision_coverage")
    ws = runtime.context.workspace
    cov = await coverage(_tree(ws), info.dir, ids)
    if cov.complete:
        emit(
            runtime,
            "coverage",
            stage=STAGE,
            phase=info.number,
            message=f"✓ Requirements coverage: {len(ids)}/{len(ids)} REQ-IDs covered by plans",
        )
        return Command(goto="decision_coverage")
    req_md = await _tree(ws).read_planning("REQUIREMENTS.md")
    desc = dict(parse_requirements_md(req_md))
    table = "\n".join(f"| {r} | {desc.get(r, '')} | None |" for r in cov.uncovered)
    gap = (
        f"{len(cov.uncovered)} of {len(ids)} phase requirements are not assigned to any plan:\n\n"
        f"| REQ-ID | Description | Plans |\n|--------|-------------|-------|\n{table}"
    )
    question = _q(
        runtime,
        "core.plan.requirements_coverage",
        {"gap": gap},
        phase=info.number,
        data={"uncovered": cov.uncovered},
    )
    answer, recorded = await _ask_one(runtime, state, question)
    if answer.chose(question.options[0].label):
        return Command(
            goto="planner",
            update={"answers": recorded, "guidance": [_person_line(question, answer) + "\n" + gap]},
        )
    if answer.chose(question.options[1].label):
        await _move_requirements(runtime, info, cov.uncovered)
    return Command(goto="decision_coverage", update={"answers": recorded})


async def _move_requirements(runtime: Runtime[GSDContext], info: PhaseInfo, ids: Sequence[str]) -> None:
    """Move REQ-IDs from this phase's ``**Requirements:**`` line to the next phase's (§13 option 2)."""
    from gsd_langgraph.planning.roadmap import parse_phase_sections, phase_section_bounds

    tree = _tree(runtime.context.workspace)
    roadmap = await tree.read_planning("ROADMAP.md")
    if roadmap is None:
        return
    numbers = [p.number for p in parse_phase_sections(roadmap)]
    if info.number not in numbers or numbers.index(info.number) + 1 >= len(numbers):
        emit(runtime, "warning", stage=STAGE, message="No next phase to move the uncovered requirements to.")
        return
    nxt = numbers[numbers.index(info.number) + 1]
    req_line = re.compile(r"^(\*\*Requirements\*\*:|\*\*Requirements:\*\*)(.*)$", re.M)

    def edit(content: str, number: str, fn: Callable[[str], str]) -> str:
        bounds = phase_section_bounds(content, number)
        if bounds is None:
            return content
        a, b = bounds
        return content[:a] + fn(content[a:b]) + content[b:]

    def drop(section: str) -> str:
        def sub(m: re.Match[str]) -> str:
            kept = [t for t in re.split(r"\s*,\s*", m.group(2).strip()) if t and t not in ids]
            return f"{m.group(1)} {', '.join(kept)}"

        return req_line.sub(sub, section, count=1)

    def add(section: str) -> str:
        def sub(m: re.Match[str]) -> str:
            current = [t for t in re.split(r"\s*,\s*", m.group(2).strip()) if t and t.upper() != "TBD"]
            return f"{m.group(1)} {', '.join([*current, *[i for i in ids if i not in current]])}"

        return req_line.sub(sub, section, count=1)

    roadmap = edit(edit(roadmap, info.number, drop), nxt, add)
    await tree.write(tree.path("ROADMAP.md"), roadmap)


async def decision_coverage(state: PlanState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§13a: the blocking decision coverage gate; Re-plan / Edit CONTEXT.md / Proceed with the override recorded."""
    from gsd_langgraph.planning.gates import check_decision_coverage_plan

    info = _info(state)
    config = await _config(runtime)
    paths = await _refresh_paths(state, runtime)
    context = paths.get("context_path")
    if not context:
        return Command(goto="bookkeeping", update={"paths": paths})
    verdict = await check_decision_coverage_plan(_tree(runtime.context.workspace), info.dir, context, config)
    data = dict(verdict.data)
    if verdict.outcome == "unavailable":
        return Command(
            goto="blocked",
            update=_blocked("decision_coverage", f"Decision coverage gate could not run: {verdict.message}"),
        )
    if verdict.outcome in ("pass", "skip") or data.get("passed"):
        suffix = (
            "(skipped)"
            if data.get("skipped")
            else f"{data.get('covered')}/{data.get('total')} decisions covered"
        )
        emit(runtime, "coverage", stage=STAGE, phase=info.number, message=f"✓ Decision coverage: {suffix}")
        return Command(goto="bookkeeping", update={"paths": paths})
    question = _q(
        runtime,
        "core.plan.decision_coverage",
        {"message": verdict.message},
        phase=info.number,
        data={"uncovered": data.get("uncovered", [])},
    )
    answer, recorded = await _ask_one(runtime, state, question)
    if answer.chose(question.options[0].label):
        return Command(
            goto="planner",
            update={
                "answers": recorded,
                "guidance": [_person_line(question, answer) + "\n" + verdict.message],
            },
        )
    if answer.chose(question.options[1].label):
        return Command(goto="decision_coverage", update={"answers": recorded})
    return Command(goto="bookkeeping", update={"answers": recorded, "override": True, "paths": paths})


async def bookkeeping(state: PlanState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """§13b-§13d: STATE.md "Ready to execute", the ROADMAP wave annotation, the commit of the plans."""
    from gsd_langgraph.planning import roadmap as roadmap_mod
    from gsd_langgraph.planning.state import planned_phase

    info = _info(state)
    ws = runtime.context.workspace
    tree = _tree(ws)
    plans = await _plan_files(ws, info.dir)
    state_md = await tree.read_planning("STATE.md")
    if state_md is not None:
        moved = planned_phase(
            state_md,
            phase=info.number,
            name=info.name,
            plan_count=len(plans),
            today=_dt.date.today().isoformat(),
        )
        await tree.write(tree.path("STATE.md"), moved.content)
    annotate = getattr(roadmap_mod, "annotate_dependencies", None)
    if plans and annotate is not None:
        await annotate(tree, info.number)
    elif plans:
        emit(
            runtime,
            "skipped",
            stage=STAGE,
            message="roadmap.annotate-dependencies is not available in this build; ROADMAP left unannotated.",
        )
    if state.get("override"):
        emit(
            runtime,
            "override",
            stage=STAGE,
            phase=info.number,
            message="Decision coverage gate overridden by the person.",
        )
    await _commit(
        runtime,
        state,
        f"docs({info.padded}): create phase plan",
        [*plans, tree.path("STATE.md"), tree.path("ROADMAP.md")],
    )
    return {}


async def finish(state: PlanState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """§14-§15: the final status, the plans and their waves, and whether auto-advance applies."""
    from gsd_langgraph.planning.plans import index_phase

    info = _info(state)
    config = await _config(runtime)
    index = await index_phase(_tree(runtime.context.workspace), info.dir, info.number)
    plans = [
        PlanRef(
            id=p.id,
            path=f"{info.dir}/{p.file}",
            wave=p.wave,
            depends_on=list(p.depends_on),
            files_modified=list(p.files_modified),
            autonomous=p.autonomous,
            agent_hint=p.agent_hint,
            gap_closure=p.gap_closure,
        )
        for p in index.plans
    ]
    waves = [list(index.waves[str(w)]) for w in index.wave_numbers()]
    advance = (
        bool(state.get("auto"))
        or _cfg_bool(config, "workflow.auto_advance", False)
        or _cfg_bool(config, "workflow._auto_chain_active", False)
    )
    emit(
        runtime,
        "planned",
        stage=STAGE,
        phase=info.number,
        message=f"### GSD ► PHASE {info.number} PLANNED ✓\n\n**Phase {info.number}: {info.name}** — {len(plans)} plan(s) in {len(waves)} wave(s)",
        research=state.get("research_status", "skipped"),
        verification="Passed with override" if state.get("override") else "Passed",
    )
    return {"status": "planned", "plans": plans, "waves": waves, "advance": advance}


async def blocked(state: PlanState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """End: a gate blocked or the person stopped; ``blocked`` says where and why."""
    info = state.get("blocked")
    if info is not None:
        emit(runtime, "blocked", stage=STAGE, message=getattr(info, "message", str(info)))
    status = state.get("status")
    return {"status": status if status in ("abandoned", "research_only", "split") else "blocked"}


# =============================================================================================
# The graph
# =============================================================================================
def _wire_point(
    builder: StateGraph[Any, Any, Any, Any],
    point: str,
    source: str,
    next_node: str,
    *,
    exclude: Sequence[str] = (),
) -> None:
    """A loop point between ``source`` and ``next_node``; a blocked ``source`` or point goes to ``blocked``."""
    node_name = f"hooks_{point.replace(':', '_')}"
    hook_node: Any = hook_point(
        point, stage=STAGE, paths=lambda s: dict(s.get("paths") or {}), exclude_capabilities=exclude
    )
    builder.add_node(node_name, hook_node)
    hook_route = point_router(point, node_name, next_node, exclude_capabilities=exclude)

    async def route(state: Mapping[str, Any]) -> str:
        if state.get("blocked") is not None:
            return "blocked"
        return await hook_route(state)

    route.__name__ = f"route_{point.replace(':', '_')}"
    builder.add_conditional_edges(source, route, [node_name, next_node, "blocked"])
    builder.add_conditional_edges(node_name, blocked_router(next_node, "blocked"), [next_node, "blocked"])


def build_plan_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    overrides: PlanOverrides | None = None,
    name: str = "gsd_plan",
) -> CompiledStateGraph[PlanState, GSDContext, PlanInput, PlanOutput]:
    """Build the plan stage (upstream ``plan-phase``) as a compiled graph.

    ``checkpointer`` follows LangGraph's semantics (``None`` inherits the parent's when the graph is
    mounted as a subgraph); ``store`` is passed to ``compile`` for caller hooks; ``overrides``
    replaces the checker or the researcher.  Input: :class:`PlanInput`; output: :class:`PlanOutput`.
    Nodes are asynchronous: run it with ``ainvoke`` or ``astream``.
    """
    ov = overrides or PlanOverrides()
    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        PlanState, context_schema=GSDContext, input_schema=PlanInput, output_schema=PlanOutput
    )

    def code(name_: str, fn: Any, destinations: tuple[str, ...] = ()) -> None:
        if destinations:
            add_code_node(builder, name_, fn, destinations=destinations)
        else:
            add_code_node(builder, name_, fn)

    code("init_node", init_node, ("closed_phase_gate", "blocked"))
    code("closed_phase_gate", closed_phase_gate, ("express", "context_check", "blocked"))
    add_agent_node(builder, "express", express)
    code("express_check", express_check, ("context_drift", "blocked"))
    code("context_check", context_check, ("context_drift", "blocked"))
    code("context_drift", context_drift, ("research_decision", "blocked"))
    code(
        "research_decision",
        research_decision,
        ("research", "validation_strategy", "research_only_end", "blocked"),
    )
    if ov.research is not None:
        research_graph = ov.research

        async def research_override(state: PlanState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
            out = await research_graph.ainvoke(dict(state), context=runtime.context)
            return {"research_result": out.get("research_result") if isinstance(out, Mapping) else None}

        add_agent_node(builder, "research", research_override)
    else:
        add_agent_node(builder, "research", research)
    code(
        "research_route", research_route, ("research", "validation_strategy", "research_only_end", "blocked")
    )
    code("research_only_end", research_only_end)
    code("validation_strategy", validation_strategy)
    builder.add_node(
        "ui_gate", ui_gate, destinations=("ai_integration", "blocked")
    )  # runs capability subgraphs
    builder.add_node("ai_integration", ai_integration)  # runs a capability subgraph: no node retry
    code("codebase_drift", codebase_drift)
    code("existing_plans", existing_plans, ("existing_plans", "verify_nyquist"))
    code("verify_nyquist", verify_nyquist, ("pattern_map", "api_surface", "blocked"))
    add_agent_node(builder, "pattern_map", pattern_map)
    code("api_surface", api_surface)
    code("specless_probe", specless_probe, ("planner", "outline", "outline_route"))
    add_agent_node(builder, "planner", planner)
    add_agent_node(builder, "outline", outline)
    code("outline_route", outline_route, ("dispatch_wave", "outline", "blocked"))
    code("dispatch_wave", dispatch_wave, ("plan_wave", "planner_route"))
    add_agent_node(builder, "plan_wave", plan_wave)
    code("wave_join", wave_join, ("dispatch_wave", "blocked"))
    code(
        "planner_route",
        planner_route,
        (
            "probes",
            "bounce",
            "phase_split",
            "source_audit",
            "planner_checkpoint",
            "inconclusive",
            "planner_fallback",
        ),
    )
    code("phase_split", phase_split, ("split_end", "prioritize", "planner"))
    code("prioritize", prioritize, ("planner",))
    code("source_audit", source_audit, ("planner", "probes"))
    code("planner_checkpoint", planner_checkpoint, ("planner",))
    code("inconclusive", inconclusive, ("planner", "blocked"))
    code("planner_fallback", planner_fallback, ("planner_route", "planner", "blocked"))
    code("split_end", split_end)
    code("probes", probes)
    add_agent_node(builder, "checker", _checker_node(ov))
    code(
        "revision_router",
        revision_router,
        (
            "bounce",
            "bounce_finish",
            "checker_fallback",
            "max_iterations",
            "stall",
            "stall_persists",
            "thinking_partner",
            "revise",
        ),
    )
    code("checker_fallback", checker_fallback, ("requirements_coverage", "probes", "blocked"))
    code("stall", stall, ("bounce", "planner"))
    code("stall_persists", stall_persists, ("bounce", "abandoned"))
    code("max_iterations", max_iterations, ("bounce", "planner", "abandoned"))
    code("abandoned", abandoned)
    add_agent_node(builder, "thinking_partner", thinking_partner)
    code("thinking_partner_ask", thinking_partner_ask, ("revise",))
    add_agent_node(builder, "revise", revise)
    code(
        "revise_route",
        revise_route,
        (
            "probes",
            "revision_conflict",
            "max_iterations",
            "stall",
            "stall_persists",
            "requirements_coverage",
            "revise",
            "blocked",
        ),
    )
    code("revision_conflict", revision_conflict, ("revise",))
    code("bounce", bounce, ("requirements_coverage", "probes"))
    code("bounce_finish", bounce_finish, ("requirements_coverage",))
    code("requirements_coverage", requirements_coverage, ("planner", "decision_coverage"))
    code("decision_coverage", decision_coverage, ("planner", "decision_coverage", "bookkeeping", "blocked"))
    code("bookkeeping", bookkeeping)
    code("finish", finish)
    code("blocked", blocked)

    builder.add_edge(START, "init_node")
    builder.add_edge("express", "express_check")
    builder.add_edge("research", "research_route")
    builder.add_edge("research_only_end", END)
    _wire_point(builder, "plan:pre", "validation_strategy", "ui_gate", exclude=PLAN_PRE_DEDICATED)
    builder.add_edge("ai_integration", "codebase_drift")
    builder.add_edge("codebase_drift", "existing_plans")
    builder.add_edge("pattern_map", "api_surface")
    builder.add_edge("api_surface", "specless_probe")
    builder.add_edge("planner", "planner_route")
    builder.add_edge("outline", "outline_route")
    builder.add_edge("plan_wave", "wave_join")
    builder.add_edge("split_end", END)
    builder.add_edge("probes", "checker")
    builder.add_edge("checker", "revision_router")
    builder.add_edge("abandoned", END)
    builder.add_edge("thinking_partner", "thinking_partner_ask")
    builder.add_edge("revise", "revise_route")
    _wire_point(builder, "plan:post", "bookkeeping", "finish")
    builder.add_edge("finish", END)
    builder.add_edge("blocked", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


__all__ = [
    "CHECKER",
    "EXPRESS",
    "MAX_CHECKER_RUNS",
    "MAX_CONFLICT_RETURNS",
    "MAX_STALL_REENTRIES",
    "PATTERN_MAPPER",
    "PLANNER",
    "RESEARCHER",
    "THINKING_PARTNER",
    "CheckerResult",
    "CheckpointReached",
    "ConflictEntry",
    "OutlineComplete",
    "OutlineRow",
    "PatternMappingComplete",
    "PhaseInfo",
    "PhaseSplitRecommended",
    "PlanComplete",
    "PlanInput",
    "PlanOutput",
    "PlanOverrides",
    "PlanState",
    "PlannerResult",
    "PlanningComplete",
    "PlanningInconclusive",
    "ResearchBlocked",
    "ResearchComplete",
    "ResearcherResult",
    "RevisionComplete",
    "RevisionConflict",
    "SourceAuditGaps",
    "SubPhase",
    "UnplannedItem",
    "assembled_inputs",
    "resolve_phase",
    "build_plan_graph",
    "checker_prompt",
    "conflict_line",
    "planner_prompt",
    "revision_prompt",
]
