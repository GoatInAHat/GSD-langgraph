"""Plan review and its convergence loop: upstream's ``review`` and ``plan-review-convergence`` as a graph.

:func:`build_plan_review_graph` runs, for one phase, the loop of
``gsd-core/workflows/plan-review-convergence.md`` around the cross-AI review of
``gsd-core/workflows/review.md``:

``init`` (the ``workflow.plan_review_convergence`` gate, reviewer selection) → ``initial_plan``
(the plan graph, when the phase has no plans) → ``start_cycle`` → ``dispatch_lanes`` → ``lane``
(one ``Send`` per reviewer lane, each a fresh agent given the Cross-AI Plan Review Request) →
``lanes_join`` → ``write_reviews`` (REVIEWS.md, with the writer-owned plan-revision conflict slot
preserved) → ``consensus`` → ``write_consensus`` → ``summarize`` (the review agent's
CYCLE_SUMMARY contract, as a structured result) → ``source_grounding`` → ``fact_drift`` →
``evaluate`` ⇒ {converged: END ``CONVERGED``; under the cycle cap: ``replan`` (the plan graph in
reviews mode) → ``start_cycle``; at the cap: an open conflict ends ``BLOCKED``, otherwise
"Proceed anyway" (``PARTIAL``) / "Manual review" (``BLOCKED``)}.

**Reviewer lanes.** Upstream invokes external AI CLIs (codex, claude, opencode, ...). Here a lane
is a chat model named in the :class:`~gsd_langgraph.models.ModelRegistry` under
``reviewer:<name>``; a name with no model of its own runs on the registry's default model, in a
context of its own.  Lanes run one after another unless ``review.parallel_lanes`` is true, as
upstream.  A lane has read tools on the workspace, because the request tells it to verify the
plans against the source.  With no reviewer named, ``review.default_reviewers`` applies, else
``codex``, upstream's default.

Extension points: :class:`PlanReviewOverrides` replaces the plan graph used for initial planning
and replanning, or the lane (a compiled graph receiving ``{"lane", "prompt", "phase"}`` and
returning ``{"text": ...}``); the questions have stable ids (``core.plan_review.*``).
"""

from __future__ import annotations

import datetime as _dt
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, Send
from pydantic import BaseModel, Field

from gsd_langgraph.agents import AgentReply, AgentSpec, add_agent_node, run_agent
from gsd_langgraph.context import GSDContext
from gsd_langgraph.core.nodes import add_code_node, agent_node, commit_node, emit
from gsd_langgraph.core.plan import (
    _GLUE,
    CONFLICTS_BEGIN,
    CONFLICTS_END,
    CONFLICTS_HEADING,
    PhaseInfo,
    assembled_inputs,
    resolve_phase,
)
from gsd_langgraph.core.state import BlockedInfo, PhaseRef, StageState, merge_dicts
from gsd_langgraph.interaction import AnsweredQuestion, ask, record
from gsd_langgraph.workspace.protocol import Workspace

STAGE = "plan_review"
DEFAULT_MAX_CYCLES = 3
"""plan-review-convergence §1: ``--max-cycles`` defaults to 3."""
DEFAULT_REVIEWER = "codex"
"""plan-review-convergence §1.5 (#2315): with no flag and no ``review.default_reviewers``, ``--codex``."""
TITLE_PREFIX = "# Cross-AI Plan Review — Phase "


def _d(*path: str) -> str:
    node: Any = _GLUE["schema"]
    for part in path:
        node = node[part]
    return str(node)


class ReviewCycleSummary(BaseModel):
    """CYCLE_SUMMARY: current_high=<N> current_actionable=<M>, with the '## Current HIGH Concerns' and '## Current Actionable Non-HIGH Concerns' sections."""

    current_high: int = Field(ge=0, description=_d("review_summary", "current_high"))
    current_actionable: int = Field(ge=0, description=_d("review_summary", "current_actionable"))
    high_concerns: list[str] = Field(default_factory=list, description=_d("review_summary", "high_concerns"))
    actionable_concerns: list[str] = Field(
        default_factory=list, description=_d("review_summary", "actionable_concerns")
    )


class GroundingResult(BaseModel):
    """The outcome of the source-grounding pass: whether a symbol's severity has hardBlock: true."""

    hard_block: bool = Field(False, description=_d("grounding", "hard_block"))
    blocking_symbols: list[str] = Field(default_factory=list, description=_d("grounding", "blocking_symbols"))
    body: str = Field("", description=_d("body"))


class LaneResult(BaseModel):
    """What one reviewer lane returned."""

    lane: str
    text: str = ""
    ok: bool = False
    model: str = "unknown"
    model_source: str = "unknown"


SUMMARY = AgentSpec(
    role="core/workflows/review",
    result=ReviewCycleSummary,
    tools=("Read", "Glob", "Grep", "Bash"),
    model_role="plan-review-convergence:review",
)
"""The review agent of convergence §5a (upstream: an Agent that ran /gsd:review and returned CYCLE_SUMMARY)."""
CONSENSUS = AgentSpec(
    role="core/workflows/review", result=None, tools=("Read",), model_role="review:consensus"
)
"""The session-model span of review.md's write_reviews that synthesises the Consensus Summary."""
GROUNDING = AgentSpec(
    role="core/workflows/plan-review-convergence",
    result=GroundingResult,
    tools=("Read", "Edit", "Glob", "Grep", "Bash"),
    model_role="plan-review-convergence",
)
"""The source-grounding pass (performed by upstream's convergence orchestrator itself)."""
FACT_DRIFT = AgentSpec(
    role="core/workflows/plan-review-convergence",
    result=None,
    tools=("Read", "Edit", "Glob", "Grep", "Bash"),
    model_role="plan-review-convergence",
)
"""The cross-artifact fact-drift pass (same gate as source grounding)."""


def lane_spec(lane: str) -> AgentSpec:
    """The agent of reviewer lane ``lane``: model role ``reviewer:<lane>``, read tools, no result model."""
    return AgentSpec(
        role="core/workflows/review/review-request",
        result=None,
        tools=("Read", "Glob", "Grep", "Bash"),
        model_role=f"reviewer:{lane}",
        exclude_tools=("AskUserQuestion",),
    )


Status = Literal["CONVERGED", "PARTIAL", "BLOCKED"]


class PlanReviewInput(TypedDict, total=False):
    """Input of :func:`build_plan_review_graph`.

    ``phase`` (required); ``reviewers``: lane names (model roles ``reviewer:<name>``), default
    ``review.default_reviewers`` else ``codex``; ``max_cycles`` (default 3); ``override_gate``
    bypasses ``workflow.plan_review_convergence`` for this run (upstream ``--override-gate``, set by
    the autonomous ``--converge`` dispatch).
    """

    phase: str | int | PhaseRef | Mapping[str, Any]
    reviewers: list[str]
    max_cycles: int
    override_gate: bool


class PlanReviewOutput(TypedDict, total=False):
    """Output of :func:`build_plan_review_graph`."""

    status: Status
    cycles: int
    high_count: int
    actionable_count: int
    open_conflicts: int
    reviews_path: str
    blocked: BlockedInfo | None
    answers: list[AnsweredQuestion]


class PlanReviewState(StageState, PlanReviewInput, total=False):  # type: ignore[misc]  # phase: see PlanReviewInput
    """State of the plan review graph."""

    info: PhaseInfo
    status: Status
    cycle: int
    prev_unresolved: float
    lane_results: Annotated[dict[str, LaneResult], merge_dicts]
    lane: str
    summary: Any
    grounding: Any
    consensus_text: str
    high_count: int
    actionable_count: int
    open_conflicts: int
    reviews_path: str
    cycles: int


@dataclass(frozen=True)
class PlanReviewOverrides:
    """Replaceable parts: ``plan`` (the plan graph used for initial planning and replanning) and ``lane``."""

    plan: Any = None
    lane: Any = None


def _info(state: Mapping[str, Any]) -> PhaseInfo:
    info = state.get("info")
    return info if isinstance(info, PhaseInfo) else PhaseInfo.model_validate(info)


def _blocked(node: str, message: str) -> dict[str, Any]:
    return {"blocked": BlockedInfo(hook=node, message=message), "status": "BLOCKED"}


async def _plans(ws: Workspace, info: PhaseInfo) -> list[str]:
    from gsd_langgraph.planning.plans import scan_phase_plans
    from gsd_langgraph.planning.tree import PlanningTree

    scan = await scan_phase_plans(PlanningTree(ws), info.dir)
    return [f"{info.dir}/{f}" for f in scan.plan_files]


def _reviews_path(info: PhaseInfo) -> str:
    return f"{info.dir}/{info.padded}-REVIEWS.md"


def _plan_graph(overrides: PlanReviewOverrides) -> Any:
    if overrides.plan is not None:
        return overrides.plan
    from gsd_langgraph.core.plan import build_plan_graph

    return build_plan_graph()


# --- init and initial planning -----------------------------------------------------------------
async def init_node(state: PlanReviewState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§1-§3: the convergence gate, the reviewer selection and the phase."""
    config = await runtime.context.gsd_config()
    enabled = str(config.get("workflow.plan_review_convergence", False)).lower() == "true"
    info = await resolve_phase(runtime.context.workspace, state.get("phase"))
    number = info.number if isinstance(info, PhaseInfo) else str(state.get("phase", ""))
    if state.get("override_gate"):
        emit(
            runtime,
            "note",
            stage=STAGE,
            message="Convergence was requested explicitly (`--converge` on the autonomous command); the "
            "`workflow.plan_review_convergence` gate is bypassed for this run (#4600).",
        )
    elif not enabled:
        message = (
            "gsd-plan-review-convergence is disabled (workflow.plan_review_convergence=false).\n\n"
            "This feature automates the plan→review→replan loop using external AI reviewers.\n"
            "Enable it with:\n\n  gsd config-set workflow.plan_review_convergence true\n\n"
            f"Then re-run: /gsd:plan-review-convergence {number}"
        )
        return Command(goto="blocked", update=_blocked("init", message))
    if isinstance(info, str):
        return Command(goto="blocked", update=_blocked("init", info))
    reviewers = list(state.get("reviewers") or [])
    if not reviewers:
        configured = config.get("review.default_reviewers", None)
        reviewers = (
            [str(r) for r in configured]
            if isinstance(configured, list) and configured
            else [DEFAULT_REVIEWER]
        )
    reviewers = list(dict.fromkeys(reviewers))
    max_cycles = int(state.get("max_cycles") or DEFAULT_MAX_CYCLES)
    emit(
        runtime,
        "start",
        stage=STAGE,
        phase=info.number,
        message=f"### GSD ► PLAN CONVERGENCE — Phase {info.number}\n\n Reviewers: {', '.join(reviewers)}\n Max cycles: {max_cycles}",
    )
    plans = await _plans(runtime.context.workspace, info)
    update = {
        "info": info,
        "phase": PhaseRef(
            number=info.number, padded=info.padded, name=info.name, slug=info.slug, dir=info.dir
        ),
        "reviewers": reviewers,
        "max_cycles": max_cycles,
        "cycle": 0,
        "prev_unresolved": float("inf"),
        "reviews_path": _reviews_path(info),
    }
    if plans:
        emit(
            runtime,
            "plans",
            stage=STAGE,
            phase=info.number,
            message=f"Plans found: {len(plans)} PLAN.md files — skipping initial planning.",
        )
        return Command(goto="start_cycle", update=update)
    return Command(goto="initial_plan", update=update)


def _initial_plan(overrides: PlanReviewOverrides) -> Any:
    async def node(state: PlanReviewState, runtime: Runtime[GSDContext]) -> Command[Any]:
        """§4: initial planning through the plan graph; no plan on disk afterwards stops the loop."""
        info = _info(state)
        out = await _plan_graph(overrides).ainvoke({"phase": info.number}, context=runtime.context)
        answers = list(out.get("answers") or []) if isinstance(out, Mapping) else []
        plans = await _plans(runtime.context.workspace, info)
        if not plans:
            return Command(
                goto="blocked",
                update={"answers": answers, **_blocked("initial_plan", "Error — initial planning failed.")},
            )
        emit(
            runtime,
            "plans",
            stage=STAGE,
            phase=info.number,
            message=f"Initial planning complete: {len(plans)} PLAN.md files created.",
        )
        return Command(goto="start_cycle", update={"answers": answers})

    node.__name__ = "initial_plan"
    return node


# --- the review (review.md) --------------------------------------------------------------------
async def start_cycle(state: PlanReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """§5a: a new cycle."""
    cycle = int(state.get("cycle") or 0) + 1
    emit(runtime, "cycle", stage=STAGE, message=f"◆ Cycle {cycle}/{state.get('max_cycles')} — reviewing...")
    return {"cycle": cycle, "cycles": cycle}


async def review_request(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    """The Cross-AI Plan Review Request with the plan coverage manifest appended (review.md build_prompt)."""
    from gsd_langgraph.planning.roadmap import get_roadmap_phase_section

    info = _info(state)
    ws = runtime.context.workspace

    async def read(path: str) -> str:
        return await ws.read_text(path) if path and await ws.exists(path) else ""

    async def in_dir(suffix: str) -> str:
        found = sorted(await ws.glob(f"{info.dir}/*{suffix}"))
        return found[0] if found else ""

    project = "\n".join((await read(".planning/PROJECT.md")).splitlines()[:80])
    roadmap = await read(".planning/ROADMAP.md")
    plans = await _plans(ws, info)
    sections = []
    for plan in plans:
        sections.append(f"#### {plan}\n\n{await read(plan)}")
    request = runtime.context.prompts.render(
        "core/workflows/review/review-request",
        {
            "project_context": project,
            "phase_number": info.number,
            "phase_name": info.name,
            "roadmap_section": (get_roadmap_phase_section(roadmap, info.number) or "").strip(),
            "requirements": await read(".planning/REQUIREMENTS.md"),
            "context": await read(await in_dir("-CONTEXT.md")),
            "research": await read(await in_dir("-RESEARCH.md")),
            "plans": "\n\n".join(sections),
        },
    )
    ids = [p.rsplit("/", 1)[-1][: -len("-PLAN.md")] for p in plans]
    manifest = runtime.context.prompts.render(
        "core/workflows/review/plan-coverage-manifest",
        {"plan_count": str(len(ids)), "plan_id_bullets": "".join(f"- {i}\n" for i in ids)},
    )
    return request + "\n" + manifest


async def dispatch_lanes(state: PlanReviewState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """invoke_reviewers: one ``Send`` per lane of this cycle (all at once only with ``review.parallel_lanes``)."""
    cycle = int(state.get("cycle") or 1)
    done = {k.split("/", 1)[1] for k in (state.get("lane_results") or {}) if k.startswith(f"{cycle}/")}
    pending = [lane for lane in state.get("reviewers", []) if lane not in done]
    if not pending:
        return Command(goto="write_reviews")
    config = await runtime.context.gsd_config()
    parallel = str(config.get("review.parallel_lanes", False)).lower() == "true"
    batch = pending if parallel else pending[:1]
    base = {k: v for k, v in state.items() if k not in ("answers", "hook_reports", "lane_results")}
    return Command(goto=[Send("lane", {**base, "lane": lane}) for lane in batch])


def _model_name(runtime: Runtime[GSDContext], lane: str) -> tuple[str, str]:
    model = runtime.context.models.for_role(f"reviewer:{lane}")
    for attr in ("model_name", "model", "model_id"):
        value = getattr(model, attr, None)
        if isinstance(value, str) and value:
            return value, "registry"
    return "unknown", "unknown"


def _lane_node(overrides: PlanReviewOverrides) -> Any:
    async def node(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
        """One reviewer lane: a fresh agent given the review request (or the caller's lane graph)."""
        lane = str(state["lane"])
        cycle = int(state.get("cycle") or 1)
        prompt = await review_request(state, runtime)
        model, source = _model_name(runtime, lane)
        if overrides.lane is not None:
            out = await overrides.lane.ainvoke(
                {"lane": lane, "prompt": prompt, "phase": _info(state).number}, context=runtime.context
            )
            text = str(out.get("text", "")) if isinstance(out, Mapping) else ""
        else:
            # Upstream's lanes are external CLIs with system prompts of their own; a lane here gets
            # no GSD system prompt, and the request is its one human message.
            result = await run_agent(
                lane_spec(lane), prompt, runtime, state=state, stage=STAGE, system_prompt="\n"
            )
            text = result.text if isinstance(result, AgentReply) else getattr(result, "partial", "")
        ok = bool(text.strip())
        if not ok:
            text = f"{lane} review failed or returned empty output."
        emit(
            runtime, "lane", stage=STAGE, message=f"◆ Reviewing with {lane}... {'done ✓' if ok else 'failed'}"
        )
        return {
            "lane_results": {
                f"{cycle}/{lane}": LaneResult(lane=lane, text=text, ok=ok, model=model, model_source=source)
            }
        }

    node.__name__ = "lane"
    return node


def _preserved_conflicts(text: str) -> str:
    """The entry bytes of the writer-owned conflict slot right after the title (review.md write_reviews)."""
    lines = text.splitlines()
    try:
        title = next(i for i, ln in enumerate(lines) if ln.startswith(TITLE_PREFIX))
    except StopIteration:
        return ""
    i = title + 1
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i >= len(lines) or lines[i].strip() != CONFLICTS_BEGIN:
        return ""
    out: list[str] = []
    seen_heading = False
    for ln in lines[i + 1 :]:
        if ln.strip() == CONFLICTS_END:
            return "\n".join(out)
        if not seen_heading and ln.strip() == CONFLICTS_HEADING:
            seen_heading = True
            continue
        if seen_heading:
            out.append(ln)
    return ""


def _plan_coverage(ids: Sequence[str], review: str) -> list[str]:
    """review.md #3301: the plan ids a review does not mention (regex-escaped, ``-``/word boundaries)."""
    return [i for i in ids if not re.search(r"(?<![\w-])" + re.escape(i) + r"(?![\w-])", review)]


def _yaml_scalar(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


async def write_reviews(state: PlanReviewState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """review.md write_reviews: no REVIEWS.md from failed inputs; else frontmatter, the preserved slot, one section per lane."""
    info = _info(state)
    ws = runtime.context.workspace
    cycle = int(state.get("cycle") or 1)
    results = [
        LaneResult.model_validate(v)
        for k, v in sorted((state.get("lane_results") or {}).items())
        if k.startswith(f"{cycle}/")
    ]
    order = {lane: n for n, lane in enumerate(state.get("reviewers", []))}
    results.sort(key=lambda r: order.get(r.lane, len(order)))
    if not any(r.ok for r in results):
        lanes = ", ".join(r.lane for r in results)
        return Command(
            goto="blocked",
            update=_blocked(
                "write_reviews",
                f"### GSD ► REVIEW FAILED\n\nPhase {info.number}: every selected reviewer lane failed to produce a result — no REVIEWS.md was written. Lanes: {lanes}",
            ),
        )
    path = _reviews_path(info)
    existing = await ws.read_text(path) if await ws.exists(path) else ""
    preserved = _preserved_conflicts(existing)
    plans = await _plans(ws, info)
    ids = [p.rsplit("/", 1)[-1][: -len("-PLAN.md")] for p in plans]
    coverage = {r.lane: _plan_coverage(ids, r.text) for r in results if r.ok}
    incomplete = {k: v for k, v in coverage.items() if v}
    fm = [
        "---",
        f"phase: {info.number}",
        f"reviewers: [{', '.join(r.lane for r in results)}]",
        f"reviewed_at: {_dt.datetime.now(_dt.UTC).isoformat(timespec='seconds')}",
        f"plans_reviewed: [{', '.join(p.rsplit('/', 1)[-1] for p in plans)}]",
        "models:",
        *[f"  {r.lane}: {_yaml_scalar(r.model)}" for r in results],
        "model_sources:",
        *[f"  {r.lane}: {_yaml_scalar(r.model_source)}" for r in results],
    ]
    if incomplete:
        fm.append("plan_coverage:")
        for lane, missing in incomplete.items():
            fm += [
                f"  {lane}:",
                f"    total: {len(ids)}",
                f"    missing: [{', '.join(_yaml_scalar(m) for m in missing)}]",
            ]
    fm.append("---")
    body = [
        "",
        f"{TITLE_PREFIX}{info.number}",
        "",
        CONFLICTS_BEGIN,
        CONFLICTS_HEADING,
        *([preserved] if preserved else []),
        CONFLICTS_END,
        "",
    ]
    for r in results:
        body += [f"## {r.lane[:1].upper()}{r.lane[1:]} Review", "", r.text.strip(), "", "---", ""]
    await ws.write_text(path, "\n".join(fm + body))
    return Command(goto="consensus", update={"reviews_path": path})


async def _consensus_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    text = runtime.context.prompts.text("core/workflows/review/consensus")
    return text + assembled_inputs(
        runtime.context.prompts, [("reviews_file", str(state.get("reviews_path", "")))]
    )


consensus = agent_node(
    CONSENSUS, _consensus_task, stage=STAGE, update=lambda s, r: {"consensus_text": getattr(r, "text", "")}
)
"""The Consensus Summary of REVIEWS.md, synthesised from the lane sections."""


async def write_consensus(state: PlanReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Append the Consensus Summary and commit REVIEWS.md (``docs: cross-AI review for phase {N}``)."""
    info = _info(state)
    ws = runtime.context.workspace
    path = str(state.get("reviews_path"))
    summary = (state.get("consensus_text") or "").strip()
    if not summary.startswith("## Consensus Summary"):
        summary = "## Consensus Summary\n\n" + summary
    await ws.write_text(path, (await ws.read_text(path)).rstrip("\n") + "\n\n" + summary + "\n")
    await commit_node(f"docs: cross-AI review for phase {info.number}", [path])(state, runtime)
    return {}


# --- the convergence loop (plan-review-convergence.md §5) ---------------------------------------
async def _summary_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    info = _info(state)
    text = runtime.context.prompts.text("core/workflows/plan-review-convergence/review-agent")
    plans = await _plans(runtime.context.workspace, info)
    return text + assembled_inputs(
        runtime.context.prompts,
        [("reviews_file", str(state.get("reviews_path", ""))), ("plans", "\n".join(plans))],
    )


summarize = agent_node(SUMMARY, _summary_task, stage=STAGE, update=lambda s, r: {"summary": r})
"""§5a: the review agent's CYCLE_SUMMARY contract as a structured result."""


async def grounding_gate(state: PlanReviewState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """The source-grounding and fact-drift passes run unless ``plan_review.source_grounding`` is false."""
    config = await runtime.context.gsd_config()
    on = str(config.get("plan_review.source_grounding", True)).lower() != "false"
    return Command(goto="source_grounding" if on else "evaluate")


async def _grounding_task(state: Mapping[str, Any], runtime: Runtime[GSDContext], key: str) -> str:
    info = _info(state)
    text = runtime.context.prompts.text(f"core/workflows/plan-review-convergence/{key}")
    plans = await _plans(runtime.context.workspace, info)
    return text + assembled_inputs(
        runtime.context.prompts,
        [
            ("reviews_file", str(state.get("reviews_path", ""))),
            ("plans", "\n".join(plans)),
            ("phase_goal", f"Phase {info.number}: {info.name}"),
        ],
    )


source_grounding = agent_node(
    GROUNDING,
    lambda s, r: _grounding_task(s, r, "source-grounding"),
    stage=STAGE,
    update=lambda s, r: {"grounding": r},
)
"""The source-grounding pass (plan_review.source_grounding)."""


async def grounding_route(state: PlanReviewState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """A ``hardBlock`` symbol stops the review cycle immediately."""
    result = state.get("grounding")
    if isinstance(result, GroundingResult) and result.hard_block:
        symbols = "; ".join(result.blocking_symbols) or result.body
        return Command(
            goto="blocked", update=_blocked("source_grounding", f"Source grounding hard block: {symbols}")
        )
    return Command(goto="fact_drift")


fact_drift = agent_node(
    FACT_DRIFT, lambda s, r: _grounding_task(s, r, "fact-drift"), stage=STAGE, update=lambda s, r: {}
)
"""The cross-artifact fact-drift pass (advisory; never a blocker)."""


def open_conflict_count(text: str) -> int | None:
    """Open ``REVISION_CONFLICT`` lines in the first writer-owned slot after the title, or ``None`` when it cannot be parsed.

    Port of convergence §5b's reader: the slot must follow the title (blank lines aside), its
    heading must open it, and its end delimiter must close it; anything else is unreadable, never
    "no conflicts".
    """
    saw_title = in_owned = saw_heading = False
    count = 0
    for raw in text.split("\n"):
        line = raw.rstrip("\r")
        if not saw_title:
            if line.startswith(TITLE_PREFIX):
                saw_title = True
            continue
        if not in_owned:
            if line == "":
                continue
            if line == CONFLICTS_BEGIN:
                in_owned = True
                continue
            return None
        if line == CONFLICTS_BEGIN:
            return None
        if not saw_heading:
            if line == "":
                continue
            if line == CONFLICTS_HEADING:
                saw_heading = True
                continue
            return None
        if line == CONFLICTS_END:
            return count
        if re.match(r"^- \[ \] REVISION_CONFLICT .*required_property:", line):
            count += 1
    return None


async def evaluate(state: PlanReviewState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§5b-§5c: counts from the structured summary, open conflicts from REVIEWS.md, convergence, stall, cap."""
    from gsd_langgraph.planning.state import planned_phase
    from gsd_langgraph.planning.tree import PlanningTree

    info = _info(state)
    ws = runtime.context.workspace
    summary = state.get("summary")
    if not isinstance(summary, ReviewCycleSummary):
        return Command(
            goto="blocked",
            update=_blocked(
                "summarize",
                "Review agent did not honor the CYCLE_SUMMARY contract — cannot determine unresolved review counts. Retry or switch reviewer.",
            ),
        )
    path = str(state.get("reviews_path") or _reviews_path(info))
    if not await ws.exists(path):
        return Command(
            goto="blocked",
            update=_blocked("evaluate", f"ERROR: expected reviews file is not a readable file: '{path}'."),
        )
    conflicts = open_conflict_count(await ws.read_text(path))
    if conflicts is None:
        return Command(
            goto="blocked",
            update=_blocked(
                "evaluate",
                f"BLOCKED: could not parse the writer-owned plan-revision conflict block in '{path}'. Refusing to declare convergence on an unverifiable gate.",
            ),
        )
    high, actionable = summary.current_high, summary.current_actionable
    if high > 0 and not summary.high_concerns:
        emit(
            runtime,
            "warning",
            stage=STAGE,
            message=f"⚠ Review agent's CYCLE_SUMMARY reports {high} HIGHs but did not provide ## Current HIGH Concerns section — continuing with incomplete escalation details.",
        )
    if actionable > 0 and not summary.actionable_concerns:
        emit(
            runtime,
            "warning",
            stage=STAGE,
            message=f"⚠ Review agent's CYCLE_SUMMARY reports {actionable} actionable non-HIGH concerns but did not provide ## Current Actionable Non-HIGH Concerns section — continuing with incomplete escalation details.",
        )
    counts = {"high_count": high, "actionable_count": actionable, "open_conflicts": conflicts}
    cycle = int(state.get("cycle") or 1)
    if high == 0 and actionable == 0 and conflicts == 0:
        tree = PlanningTree(ws)
        state_md = await tree.read_planning("STATE.md")
        if state_md is not None:
            plans = await _plans(ws, info)
            moved = planned_phase(
                state_md,
                phase=info.number,
                name=info.name,
                plan_count=len(plans),
                today=_dt.date.today().isoformat(),
            )
            await tree.write(tree.path("STATE.md"), moved.content)
        emit(
            runtime,
            "converged",
            stage=STAGE,
            phase=info.number,
            message=f"### GSD ► CONVERGENCE COMPLETE ✓\n\n Phase {info.number} converged in {cycle} cycle(s).",
        )
        return Command(goto=END, update={**counts, "status": "CONVERGED"})
    unresolved = high + actionable
    emit(
        runtime,
        "cycle",
        stage=STAGE,
        message=f"◆ Cycle {cycle}/{state.get('max_cycles')} — {high} HIGH, {actionable} actionable non-HIGH review concerns, {conflicts} open plan-revision conflicts found",
    )
    prev = float(state.get("prev_unresolved", float("inf")))
    if unresolved >= prev:
        emit(
            runtime,
            "stall",
            stage=STAGE,
            message=f"⚠ Convergence stalled — unresolved review concern count not decreasing\n  ({unresolved} unresolved concerns, previous cycle had {int(prev)})",
        )
    if cycle >= int(state.get("max_cycles") or DEFAULT_MAX_CYCLES):
        if conflicts > 0:
            message = (
                f"Plan convergence did not complete after {state.get('max_cycles')} cycles.\n"
                f"{conflicts} open plan-revision conflict(s) remain — these are blockers and cannot be accepted:\n\n"
                + "\n".join(summary.high_concerns)
                + "\n\n"
                + "\n".join(summary.actionable_concerns)
                + f"\n\nReview the concerns in: {path}\n\nTo replan manually:  /gsd:plan-phase {info.number} --reviews"
            )
            return Command(goto="blocked", update={**counts, **_blocked("evaluate", message)})
        return Command(goto="max_cycles", update=counts)
    return Command(goto="replan", update={**counts, "prev_unresolved": float(unresolved)})


async def max_cycles(state: PlanReviewState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """§5c at the cap: "Proceed anyway" (PARTIAL) / "Manual review" (BLOCKED)."""
    info = _info(state)
    summary = state.get("summary")
    high_lines = "\n".join(f"- {c}" for c in getattr(summary, "high_concerns", [])) or "None."
    actionable_lines = "\n".join(f"- {c}" for c in getattr(summary, "actionable_concerns", [])) or "None."
    spec = runtime.context.prompts.question("core.plan_review.max_cycles")
    question = spec.to_question(
        {
            "max_cycles": str(state.get("max_cycles")),
            "high_count": str(state.get("high_count", 0)),
            "actionable_count": str(state.get("actionable_count", 0)),
            "high_lines": high_lines,
            "actionable_lines": actionable_lines,
        },
        stage=STAGE,
        phase=info.number,
    )
    answer = await ask(question, runtime, state)
    recorded = record([question], [answer])
    if answer.chose("Proceed anyway"):
        return Command(goto=END, update={"answers": recorded, "status": "PARTIAL"})
    message = f"Review the concerns in: {state.get('reviews_path')}\n\nTo replan manually:  /gsd:plan-phase {info.number} --reviews"
    return Command(goto="blocked", update={"answers": recorded, **_blocked("max_cycles", message)})


def _replan(overrides: PlanReviewOverrides) -> Any:
    async def node(state: PlanReviewState, runtime: Runtime[GSDContext]) -> Command[Any]:
        """§5d: replan through the plan graph in reviews mode, skipping research; then review again."""
        info = _info(state)
        emit(
            runtime,
            "replan",
            stage=STAGE,
            phase=info.number,
            message="◆ Replanning inline with review feedback...",
        )
        out = await _plan_graph(overrides).ainvoke(
            {"phase": info.number, "mode": "reviews", "research": "skip"}, context=runtime.context
        )
        answers = list(out.get("answers") or []) if isinstance(out, Mapping) else []
        status = out.get("status") if isinstance(out, Mapping) else None
        if status not in ("planned", None):
            blocked = out.get("blocked") if isinstance(out, Mapping) else None
            message = getattr(blocked, "message", "") or f"Replanning ended with status {status}."
            return Command(goto="blocked", update={"answers": answers, **_blocked("replan", message)})
        return Command(goto="start_cycle", update={"answers": answers})

    node.__name__ = "replan"
    return node


async def blocked(state: PlanReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """End: blocked, disabled, or stopped for manual review."""
    info = state.get("blocked")
    if info is not None:
        emit(runtime, "blocked", stage=STAGE, message=getattr(info, "message", str(info)))
    return {"status": "BLOCKED"}


def build_plan_review_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    overrides: PlanReviewOverrides | None = None,
    name: str = "gsd_plan_review",
) -> CompiledStateGraph[PlanReviewState, GSDContext, PlanReviewInput, PlanReviewOutput]:
    """Build plan review with its convergence loop (upstream ``review`` and ``plan-review-convergence``).

    ``checkpointer`` follows LangGraph's semantics (``None`` inherits the parent's when mounted);
    ``overrides`` replaces the plan graph or the reviewer lane.  Input: :class:`PlanReviewInput`;
    output: :class:`PlanReviewOutput` with ``status`` ``CONVERGED``, ``PARTIAL`` or ``BLOCKED``.
    """
    ov = overrides or PlanReviewOverrides()
    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        PlanReviewState,
        context_schema=GSDContext,
        input_schema=PlanReviewInput,
        output_schema=PlanReviewOutput,
    )
    add_code_node(builder, "init_node", init_node, destinations=("initial_plan", "start_cycle", "blocked"))
    add_agent_node(builder, "initial_plan", _initial_plan(ov), destinations=("start_cycle", "blocked"))
    add_code_node(builder, "start_cycle", start_cycle)
    add_code_node(builder, "dispatch_lanes", dispatch_lanes, destinations=("lane", "write_reviews"))
    add_agent_node(builder, "lane", _lane_node(ov))
    add_code_node(builder, "write_reviews", write_reviews, destinations=("consensus", "blocked"))
    add_agent_node(builder, "consensus", consensus)
    add_code_node(builder, "write_consensus", write_consensus)
    add_agent_node(builder, "summarize", summarize)
    add_code_node(builder, "grounding_gate", grounding_gate, destinations=("source_grounding", "evaluate"))
    add_agent_node(builder, "source_grounding", source_grounding)
    add_code_node(builder, "grounding_route", grounding_route, destinations=("fact_drift", "blocked"))
    add_agent_node(builder, "fact_drift", fact_drift)
    add_code_node(builder, "evaluate", evaluate, destinations=("replan", "max_cycles", "blocked", END))
    add_code_node(builder, "max_cycles", max_cycles, destinations=("blocked", END))
    add_agent_node(builder, "replan", _replan(ov), destinations=("start_cycle", "blocked"))
    add_code_node(builder, "blocked", blocked)

    builder.add_edge(START, "init_node")
    builder.add_edge("start_cycle", "dispatch_lanes")
    builder.add_edge("lane", "dispatch_lanes")
    builder.add_edge("consensus", "write_consensus")
    builder.add_edge("write_consensus", "summarize")
    builder.add_edge("summarize", "grounding_gate")
    builder.add_edge("source_grounding", "grounding_route")
    builder.add_edge("fact_drift", "evaluate")
    builder.add_edge("blocked", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


lane = _lane_node(PlanReviewOverrides())
"""A reviewer lane with no override (module-level name for the manifest's node references)."""
initial_plan = _initial_plan(PlanReviewOverrides())
"""Initial planning with the package's plan graph."""
replan = _replan(PlanReviewOverrides())
"""Replanning with the package's plan graph."""

__all__ = [
    "CONSENSUS",
    "DEFAULT_MAX_CYCLES",
    "DEFAULT_REVIEWER",
    "FACT_DRIFT",
    "GROUNDING",
    "SUMMARY",
    "GroundingResult",
    "LaneResult",
    "PlanReviewInput",
    "PlanReviewOutput",
    "PlanReviewOverrides",
    "PlanReviewState",
    "ReviewCycleSummary",
    "build_plan_review_graph",
    "lane_spec",
    "open_conflict_count",
    "review_request",
]
