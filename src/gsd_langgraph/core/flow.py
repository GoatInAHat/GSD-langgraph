"""The autonomous driver of the gsd-core edition: one phase, and the whole milestone.

Two graphs implement upstream's ``/gsd:autonomous`` (``gsd-core/workflows/autonomous.md``):

* :func:`build_phase_graph` is step 3 of the driver for **one phase**, in upstream's order:
  discuss (3a, single pass) -> context check -> UI design contract (3a.5) -> plan (3b, or plan-review
  convergence) -> plans check -> execute with ``--no-transition`` (3c) -> code review and fix (3c.5) ->
  the post-execution routing on the verification status (3d) -> transition -> UI review (3d.5).
  Every failure goes to the **blocker** (step 6): Fix and retry (at most 3 failed retries of one step,
  then ``needs_human``), Skip this phase, or Stop autonomous mode.  The text of a "Fix and retry"
  answer is contributed to the roles of the retried step, for that retry only (:func:`fix_text_hooks`).
* :func:`build_project_graph` is the whole flow: entry (new project or onboard when there is no project),
  discovery of the incomplete phases with the ``from`` / ``to`` / ``only`` filters (step 2), the
  phase loop that re-reads the roadmap after each phase (step 4), and the milestone lifecycle (step 5):
  audit, complete, cleanup, and optionally the next milestone.

Every stage is mounted as a compiled graph that a caller can replace (:class:`PhaseOverrides`,
:class:`FlowOverrides`); a stage that is not given is built from :mod:`gsd_langgraph.core`.  A stage is
called from a node with ``ainvoke`` and the run's context, so an interrupt inside it reaches the caller
and a resume continues the stage from its own checkpoint.  The only questions this module asks are the
driver's own (``core/questions/flow.toml``): the validation and gap decisions of step 3d, the blocker of
step 6, the audit decisions of step 5a and the offer of the next milestone.
"""

from __future__ import annotations

import operator
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command

from gsd_langgraph.context import GSDContext
from gsd_langgraph.core.nodes import DEFAULT_CODE_RETRY, emit, phase_number, replaceable
from gsd_langgraph.core.state import PhaseRef, StageState, merge_dicts
from gsd_langgraph.hooks import LOOP_HOST_CONTRACT, Contribution, HookInput, HookRegistry, Step, run_point
from gsd_langgraph.interaction import Question, ask, record
from gsd_langgraph.planning import PlanningTree, analyze_roadmap
from gsd_langgraph.planning.frontmatter import extract_frontmatter, splice_frontmatter_field
from gsd_langgraph.planning.gates import check_ui_plan_gate
from gsd_langgraph.planning.milestone import milestone_archived
from gsd_langgraph.planning.phase import find_phase
from gsd_langgraph.planning.phase_id import (
    compare_phase_num,
    generate_slug,
    normalize_phase_name,
    phase_directory_name,
    phase_key,
    phase_sort_key,
)
from gsd_langgraph.planning.roadmap import parse_roadmap, phase_display_name
from gsd_langgraph.planning.state import (
    parse_deferred_verification,
    record_deferred_verification,
    record_needs_human,
)
from gsd_langgraph.planning.verification import VerificationStatusError, read_verification_status
from gsd_langgraph.prompts.registry import PromptNotFound, PromptRegistry
from gsd_langgraph.prompts.render import render as render_template

try:  # a caller may use the flow without checkpointing at all
    from langgraph.types import Checkpointer
except ImportError:  # pragma: no cover - older LangGraph spelling
    Checkpointer = Any  # type: ignore[assignment,misc]

MAX_FIX_ATTEMPTS = 3
"""Upstream's retry ceiling (#3210): once the same step has failed this many "Fix and retry" attempts,
the options are not offered again and the phase is ``needs_human``."""

PhaseOutcome = Literal["passed", "deferred_human", "deferred_gaps", "skipped", "needs_human", "stopped"]

STATUS_PASSED = "passed"
STATUS_HUMAN = "human_needed"
STATUS_GAPS = "gaps_found"

# Option labels of the driver's questions (upstream's wording; ``core/questions/flow.toml``).
FIX_AND_RETRY = "Fix and retry"
SKIP_PHASE = "Skip this phase"
STOP_AUTONOMOUS = "Stop autonomous mode"
VALIDATE_NOW = "Validate now"
CONTINUE_WITHOUT_VALIDATION = "Continue without validation"
ALL_GOOD = "All good — continue"
FOUND_ISSUES = "Found issues"
RUN_GAP_CLOSURE = "Run gap closure"
CONTINUE_WITHOUT_FIXING = "Continue without fixing"
CONTINUE_ANYWAY = "Continue anyway"

# The step that "Fix and retry" returns to, by the name of the failed step.
_RETRY_TARGET: Mapping[str, str] = {
    "discuss": "discuss",
    "ui_contract": "ui_contract",
    "plan": "plan",
    "execute": "execute",
    "gap_plan": "gap_plan",
    "gap_execute": "gap_execute",
}


# The step of upstream's loop host contract that each retry target belongs to (``ui_contract`` runs
# ``plan:pre`` hooks, so it is part of the plan step and leaves the blocker's text to ``plan``).
_RETRY_STEP: Mapping[str, str] = {
    "discuss": "discuss",
    "plan": "plan",
    "gap_plan": "plan",
    "execute": "execute",
    "gap_execute": "execute",
}

FIX_TEXT_HOOK = "core.flow.blocker.fix"
"""The name of the contributions that carry the text of a "Fix and retry" answer into the retried step."""


def fix_text_hooks(hooks: HookRegistry, step: str, text: str) -> HookRegistry:
    """``hooks`` with ``text`` contributed to every role of ``step`` (upstream's loop host contract).

    The contributions are registered at the step's first point (``discuss:pre``, ``plan:pre``,
    ``execute:pre``), into each of the step's ``agentRoles``; the execute step's verifier, which
    the verify graph runs after ``verify:post``, receives it there.
    """
    contract = next(c for c in LOOP_HOST_CONTRACT if c["step"] == step)
    point = contract["points"][0]
    for role in contract["agentRoles"]:
        hooks = hooks.register(point, Contribution(name=FIX_TEXT_HOOK, into=role, text=text))
    if step == "execute":
        hooks = hooks.register("verify:post", Contribution(name=FIX_TEXT_HOOK, into="verifier", text=text))
    return hooks


def _retried(state: Mapping[str, Any], runtime: Runtime[GSDContext], node: str) -> Runtime[GSDContext]:
    """The runtime of a retried step: the blocker's text, when there is one, contributed to its roles."""
    text = str(state.get("fix_text") or "").strip()
    step = _RETRY_STEP.get(node)
    if not text or step is None:
        return runtime
    ctx = runtime.context
    return runtime.override(context=ctx.evolve(hooks=fix_text_hooks(ctx.hooks, step, text)))


# -- messages -------------------------------------------------------------------------------------
def _say(runtime: Runtime[GSDContext], key: str, *, stage: str = "phase", **values: object) -> str:
    """Render the message ``key`` of ``glue/flow.toml`` (upstream's banner or notice) and put it on the stream."""
    table = _glue(runtime)
    text = render_template(
        str(table[key]["text"]), {k: "" if v is None else str(v) for k, v in values.items()}, name=key
    )
    emit(runtime, key, stage=stage, phase=_text_or_none(values.get("phase")), message=text)
    return text


def _glue(runtime: Runtime[GSDContext]) -> Mapping[str, Any]:
    """The notices of ``glue/flow.toml``: the caller's registry, else the package's own."""
    registry = runtime.context.prompts
    if "glue/flow" not in registry and "glue/flow.toml" not in registry:
        registry = PromptRegistry.default()
    table: Mapping[str, Any] = registry.data("glue/flow")
    return table


def _text_or_none(value: object) -> str | None:
    return None if value is None or value == "" else str(value)


def _question(runtime: Runtime[GSDContext], qid: str, values: Mapping[str, object], **kw: Any) -> Question:
    try:
        spec = runtime.context.prompts.question(qid)
    except PromptNotFound:  # a caller's registry without the package data
        spec = PromptRegistry.default().question(qid)
    return spec.to_question({k: "" if v is None else str(v) for k, v in values.items()}, stage="flow", **kw)


# -- overrides ------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PhaseOverrides:
    """Replaceable subgraphs of :func:`build_phase_graph`, each a compiled graph with the stage's schema.

    ``discuss``, ``plan``, ``plan_review``, ``execute``, ``code_review`` and ``transition`` are the stages
    the driver calls.  ``execute_plan`` and ``verify`` are handed to the execute stage when this module
    builds it (they are ignored when ``execute`` is given, which carries its own).
    """

    discuss: Any = None
    plan: Any = None
    plan_review: Any = None
    execute: Any = None
    execute_plan: Any = None
    verify: Any = None
    code_review: Any = None
    transition: Any = None


@dataclass(frozen=True)
class FlowOverrides:
    """Replaceable subgraphs of :func:`build_project_graph`.

    ``phase`` replaces the whole phase graph; the others are the entry, milestone and lifecycle stages.
    ``cleanup`` is called after the milestone is archived; with none, the cleanup of the complete-milestone
    stage (which asks for approval of its dry run) is the cleanup.
    """

    phase: Any = None
    new_project: Any = None
    onboard: Any = None
    new_milestone: Any = None
    audit: Any = None
    complete: Any = None
    cleanup: Any = None


def _core_stage(factory: str, store: Any) -> Any:
    import gsd_langgraph.core as core

    return getattr(core, factory)(store=store)


async def _call(graph: Any, payload: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Mapping[str, Any]:
    """Run a stage graph from a node, with the run's context; its interrupts and resumes are its own."""
    out = await graph.ainvoke(dict(payload), context=runtime.context)
    return out if isinstance(out, Mapping) else {}


def _tree(runtime: Runtime[GSDContext]) -> PlanningTree:
    return PlanningTree(runtime.context.workspace)


# -- the phase ------------------------------------------------------------------------------------
async def resolve_phase(tree: PlanningTree, value: Any) -> PhaseRef:
    """The :class:`PhaseRef` of a phase given as a number, a mapping or a ref, from the roadmap and the disk.

    The directory is the existing one, else the one the discuss stage will create.  A phase that the
    roadmap does not list keeps an empty name.
    """
    if isinstance(value, PhaseRef):
        number = value.number
    elif isinstance(value, Mapping):
        number = str(value.get("number"))
    else:
        number = str(value)
    info = await find_phase(tree, number)
    roadmap = await tree.read_planning("ROADMAP.md")
    entry = parse_roadmap(roadmap).phase(number) if roadmap else None
    number = entry.number if entry else (info.phase_number or number)  # the roadmap's spelling: 01 is 1
    name = phase_display_name(roadmap, number) or ""
    slug = generate_slug(name) or (info.phase_slug or "")
    padded = normalize_phase_name(info.phase_number or number)
    directory = info.directory or f"{tree.phases}/{phase_directory_name(padded, slug)}"
    return PhaseRef(number=number, padded=padded, name=name, slug=slug, dir=directory)


class PhaseInput(TypedDict, total=False):
    """Input of :func:`build_phase_graph`: the phase and how the driver was asked to run it."""

    phase: PhaseRef | str | Mapping[str, Any]
    interactive: bool
    """``--interactive``: the standard discuss runs in place of smart discuss."""
    converge: bool
    """``--converge`` (``--cross-ai``): planning goes through plan-review convergence."""
    reviewers: list[str]
    max_cycles: int


class PhaseOutput(TypedDict, total=False):
    """Output of :func:`build_phase_graph`."""

    outcome: PhaseOutcome
    phase: PhaseRef | None
    message: str


class PhaseState(StageState, total=False):
    """State of :func:`build_phase_graph`."""

    interactive: bool
    converge: bool
    reviewers: list[str]
    max_cycles: int
    retries: Annotated[dict[str, int], merge_dicts]
    """Failed "Fix and retry" attempts, per step."""
    fix_text: str
    """The text of the last "Fix and retry" answer, for the retried step only."""
    step: str
    """The step that failed, to which "Fix and retry" returns."""
    plan_status: str
    problem: str
    """The blocker's description."""
    deferral: Literal["human", "gaps"] | None
    gap_round: int
    verification: str | None
    outcome: PhaseOutcome
    message: str


def _block(step: str, problem: str, **extra: Any) -> Command[Any]:
    """Go to the blocker (step 6) with the failed step and the description."""
    return Command(goto="blocker", update={"step": step, "problem": problem, **extra})


def _phase_values(state: Mapping[str, Any], **extra: object) -> dict[str, object]:
    ref = state.get("phase")
    number = phase_number(state) or ""
    name = ref.name if isinstance(ref, PhaseRef) else ""
    return {"phase": number, "name": name, **extra}


async def _verification(tree: PlanningTree, ref: PhaseRef) -> tuple[str | None, str, str | None]:
    """``(status, next_action, path)`` of the phase's VERIFICATION report; a refusal is ``(None, message, None)``."""
    try:
        read = await read_verification_status(tree, ref.dir, phase_number=ref.number)
    except VerificationStatusError as error:
        return None, str(error), None
    return read.status, read.next_action, read.file


_SCORE_RE = re.compile(r"^score:\s*(.+)$", re.MULTILINE)


def human_items(report: str) -> list[str]:
    """The human-verification items of a VERIFICATION report: its ``human_verification`` list, else the
    bullets and ``###`` headings of its "Human Verification" section."""
    meta = extract_frontmatter(report)
    listed = meta.get("human_verification") if isinstance(meta, Mapping) else None
    if isinstance(listed, list) and listed:
        return [str(item) for item in listed]
    items: list[str] = []
    inside = False
    for line in report.splitlines():
        if re.match(r"^#{1,3}\s+.*human verification", line, re.IGNORECASE):
            inside = True
            continue
        if inside and re.match(r"^##\s+", line):
            break
        if inside:
            m = re.match(r"^(?:#{3,4}\s+|[-*]\s+|\d+\.\s+)(.+)$", line.strip())
            if m:
                items.append(m.group(1).strip())
    return items


async def _record_state_section(tree: PlanningTree, update: Callable[[str], str]) -> None:
    path = tree.path("STATE.md")
    current = await tree.read(path) or ""
    await tree.write(path, update(current))


def build_phase_graph(
    *,
    checkpointer: Checkpointer = None,
    store: Any | None = None,
    overrides: PhaseOverrides | None = None,
    name: str = "gsd_phase",
) -> Any:
    """The graph of one autonomous phase (design 3.11, graph 18; ``autonomous.md`` step 3).

    Input :class:`PhaseInput`; output :class:`PhaseOutput` with ``outcome`` ``passed``, ``deferred_human``,
    ``deferred_gaps``, ``skipped`` (the person chose to skip), ``needs_human`` (a step failed three
    "Fix and retry" attempts) or ``stopped``.  ``skipped`` and the two deferrals are the outcomes after
    which a driver goes on to the next phase; ``needs_human`` and ``stopped`` end an autonomous run.

    Flow: ``init`` -> ``discuss`` -> ``check_context`` -> ``ui_contract`` -> ``plan`` -> ``check_plans`` ->
    ``execute`` -> ``review_fix`` -> ``route`` ==> ``transition`` -> ``ui_review`` (passed) | ``ask_human`` |
    ``ask_gaps`` | ``blocker``; ``ask_human`` -> ``ask_validation`` -> ``mark_passed`` -> ``transition`` |
    ``defer_human`` -> ``blocker``; ``ask_gaps`` -> ``gap_plan`` -> ``gap_execute`` -> ``route`` (one
    attempt, then ``ask_gaps_persist``) | ``defer_gaps`` -> ``blocker``.  ``review_fix`` is skipped when no
    code-review step hook is active, and a caller's ``Step(replaces="review_fix")`` takes its place.
    ``checkpointer`` follows LangGraph's semantics: ``None`` inherits the parent's when mounted.
    """
    ov = overrides or PhaseOverrides()
    discuss_graph = _lazy(ov.discuss, "build_discuss_graph", store)
    plan_graph = _lazy(ov.plan, "build_plan_graph", store)
    plan_review_graph = _lazy(ov.plan_review, "build_plan_review_graph", store)
    execute_graph = _lazy(ov.execute, "build_execute_graph", store, build=lambda: _build_execute(ov, store))
    review_graph = _lazy(ov.code_review, "build_code_review_graph", store)
    transition_graph = _lazy(ov.transition, "build_transition_graph", store)

    async def init(state: PhaseState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        tree = _tree(runtime)
        ref = await resolve_phase(tree, state.get("phase"))
        analysis = await analyze_roadmap(tree)
        total = analysis.phase_count
        percent = round(analysis.completed_phases / total * 100) if total else 0
        filled = round(percent / 100 * 8)
        # N is the roadmap's phase number and T the milestone's phase count, not the number of phases
        # left; a number above T is shown with its position (autonomous.md, step 3).
        position = next(
            (i for i, p in enumerate(analysis.phases, 1) if phase_key(p.number) == phase_key(ref.number)), 0
        )
        over = total and phase_sort_key(ref.number) > phase_sort_key(str(total))
        label = f"{ref.number} ({position}/{total})" if over else f"{ref.number}/{total}"
        _say(
            runtime,
            "phase_banner",
            phase=ref.number,
            name=ref.name,
            label=label,
            bar="█" * filled + "░" * (8 - filled),
            percent=percent,
        )
        return {
            "phase": ref,
            "mode": "interactive" if state.get("interactive") else "auto",
            "retries": {},
            "gap_round": 0,
            "deferral": None,
            "step": "",
            "problem": "",
            "blocked": None,
            "fix_text": "",
        }

    async def discuss(state: PhaseState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        tree = _tree(runtime)
        ref = await resolve_phase(tree, state.get("phase"))
        info = await find_phase(tree, ref.number)
        if info.has_context:
            _say(runtime, "context_exists", phase=ref.number)
            return {"phase": ref, "step": "discuss"}
        # The ``smart`` flag is autonomous's own discuss (single pass); ``--interactive`` runs the standard
        # discuss inline.  Both honour workflow.skip_discuss, which autonomous checks before either.
        flags: list[str] = [] if state.get("interactive") else ["smart"]
        await _call(
            discuss_graph(),
            {"phase": ref, "flags": flags, "skip_configured": True},
            _retried(state, runtime, "discuss"),
        )
        return {"phase": await resolve_phase(tree, ref), "step": "discuss", "fix_text": ""}

    async def check_context(state: PhaseState, runtime: Runtime[GSDContext]) -> Command[Any]:
        ref = await resolve_phase(_tree(runtime), state.get("phase"))
        info = await find_phase(_tree(runtime), ref.number)
        if info.has_context:
            return Command(goto="ui_contract", update={"phase": ref})
        return _block("discuss", f"Discuss for phase {ref.number} did not produce CONTEXT.md.")

    async def ui_contract(state: PhaseState, runtime: Runtime[GSDContext]) -> Command[Any]:
        """3a.5: the UI-SPEC of a frontend phase, through the active ``plan:pre`` step hooks of the ui capability."""
        ctx = runtime.context
        config = await ctx.gsd_config()
        steps = [
            h for h in ctx.hooks.active("plan:pre", config) if isinstance(h, Step) and h.capability == "ui"
        ]
        if not steps:
            return Command(goto="plan", update={"step": "ui_contract"})
        tree = _tree(runtime)
        ref = await resolve_phase(tree, state.get("phase"))
        verdict = await check_ui_plan_gate(tree, ref.number, ref.dir)
        if verdict.outcome == "unavailable":
            # The gate could not look: surface it and stop, never skip silently as if there were no frontend.
            return _block("ui_contract", verdict.message or "the UI-SPEC gate could not read its evidence")
        if not verdict.data.get("frontend") or verdict.data.get("hasUiSpec"):
            return Command(goto="plan", update={"step": "ui_contract"})
        await _run_steps("plan:pre", steps, state, runtime, ref)
        refreshed = await find_phase(tree, ref.number)
        files = await tree.files(refreshed.directory) if refreshed.directory else []
        if not any(f.endswith("UI-SPEC.md") for f in files):
            _say(runtime, "ui_spec_missing", phase=ref.number)
        return Command(goto="plan", update={"step": "ui_contract"})

    async def plan(state: PhaseState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        ref = await resolve_phase(_tree(runtime), state.get("phase"))
        runtime = _retried(state, runtime, "plan")
        if state.get("converge"):
            # --converge never falls back to plain planning: silently changing the plan-review contract is
            # the outcome upstream's converge-fail-fast step says must never happen.
            out = await _call(
                plan_review_graph(),
                {
                    "phase": ref,
                    "reviewers": list(state.get("reviewers") or []),
                    "max_cycles": state.get("max_cycles") or 3,
                },
                runtime,
            )
        else:
            out = await _call(plan_graph(), {"phase": ref}, runtime)
        return {"step": "plan", "plan_status": str(out.get("status") or "").lower(), "fix_text": ""}

    async def check_plans(state: PhaseState, runtime: Runtime[GSDContext]) -> Command[Any]:
        tree = _tree(runtime)
        ref = await resolve_phase(tree, state.get("phase"))
        info = await find_phase(tree, ref.number)
        status = state.get("plan_status") or ""
        if status in ("abandoned", "blocked"):
            # The plan stage itself refused (an abandon answer, a blocking gate): plans left on disk by an
            # earlier attempt are not an answer to that.  Not upstream's check; recorded in docs/ADAPTATIONS.md.
            return _block("plan", f"Planning for phase {ref.number} ended {status}.")
        if info.plans:
            return Command(goto="execute", update={"phase": ref})
        return _block("plan", f"Plan phase {ref.number} did not produce any plans.")

    async def execute(state: PhaseState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        ref = await resolve_phase(_tree(runtime), state.get("phase"))
        await _call(execute_graph(), {"phase": ref, "transition": False}, _retried(state, runtime, "execute"))
        return {"step": "execute", "fix_text": ""}

    async def review_fix_node(state: PhaseState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        """3c.5: review through the active ``execute:post`` code-review step hooks, then fix and auto when it finds anything."""
        ctx = runtime.context
        config = await ctx.gsd_config()
        steps = [
            h
            for h in ctx.hooks.active("execute:post", config)
            if isinstance(h, Step) and h.capability == "code-review"
        ]
        ref = await resolve_phase(_tree(runtime), state.get("phase"))
        if not steps:
            _say(runtime, "review_skipped", phase=ref.number)
            return {}
        try:
            for _ in steps:
                await _call(review_graph(), {"phase": ref}, runtime)
            status = await _review_status(_tree(runtime), ref)
            if status is not None and status not in ("clean", "skipped"):
                await _call(review_graph(), {"phase": ref, "fix": True, "auto": True}, runtime)
        except GraphBubbleUp:
            raise
        except Exception as error:  # upstream: the error is displayed as non-blocking
            _say(runtime, "review_error", phase=ref.number, error=f"{type(error).__name__}: {error}")
        return {}

    async def route(state: PhaseState, runtime: Runtime[GSDContext]) -> Command[Any]:
        """3d: the verification status decides; a status outside the closed set, or a read error, is a blocker."""
        tree = _tree(runtime)
        ref = await resolve_phase(tree, state.get("phase"))
        failed = "gap_execute" if state.get("gap_round") else "execute"
        status, next_action, _path = await _verification(tree, ref)
        update: dict[str, Any] = {"phase": ref, "verification": status}
        if status is None:
            return _block(failed, next_action, **update)
        if status == STATUS_PASSED:
            _say(runtime, "verification_passed", phase=ref.number, name=ref.name)
            return Command(goto="transition", update=update)
        if status == STATUS_HUMAN:
            return Command(goto="ask_human", update=update)
        if status == STATUS_GAPS:
            goto = "ask_gaps_persist" if state.get("gap_round") else "ask_gaps"
            return Command(goto=goto, update=update)
        # Any status other than passed / human_needed / gaps_found: execute already ran, so a non-passed
        # route after it is a real blocker; branch on the owner's answer, never on a status word (#5118).
        return _block(failed, next_action or f"verification status {status!r}", **update)

    async def ask_human(state: PhaseState, runtime: Runtime[GSDContext]) -> Command[Any]:
        tree = _tree(runtime)
        ref = await resolve_phase(tree, state.get("phase"))
        _, _, path = await _verification(tree, ref)
        items = human_items(await tree.read(path) or "") if path else []
        q = _question(
            runtime,
            "core.flow.human_needed",
            _phase_values(state),
            phase=ref.number,
            data={"human_verification": items, "verification_path": path},
        )
        answer = await ask(q, runtime, state)
        update = {"answers": record([q], [answer])}
        if answer.chose(VALIDATE_NOW):
            return Command(goto="ask_validation", update=update)
        return Command(goto="defer_human", update=update)

    async def ask_validation(state: PhaseState, runtime: Runtime[GSDContext]) -> Command[Any]:
        tree = _tree(runtime)
        ref = await resolve_phase(tree, state.get("phase"))
        _, _, path = await _verification(tree, ref)
        items = human_items(await tree.read(path) or "") if path else []
        q = _question(
            runtime,
            "core.flow.validation_result",
            _phase_values(state),
            phase=ref.number,
            data={"human_verification": items, "verification_path": path},
        )
        answer = await ask(q, runtime, state)
        update: dict[str, Any] = {"answers": record([q], [answer])}
        if answer.chose(ALL_GOOD):
            return Command(goto="mark_passed", update=update)
        reported = (answer.text or "").strip() or f"Human validation of phase {ref.number} found issues."
        return _block("execute", reported, **update)

    async def mark_passed(state: PhaseState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        tree = _tree(runtime)
        ref = await resolve_phase(tree, state.get("phase"))
        _, _, path = await _verification(tree, ref)
        if path:
            text = await tree.read(path) or ""
            await tree.write(path, splice_frontmatter_field(text, "status", "passed"))
        _say(runtime, "human_validation_passed", phase=ref.number, name=ref.name)
        return {"verification": STATUS_PASSED}

    async def defer_human(state: PhaseState, runtime: Runtime[GSDContext]) -> Command[Any]:
        return await _defer("human", "verification_deferred_human", state, runtime)

    async def ask_gaps(state: PhaseState, runtime: Runtime[GSDContext]) -> Command[Any]:
        tree = _tree(runtime)
        ref = await resolve_phase(tree, state.get("phase"))
        _, _, path = await _verification(tree, ref)
        text = await tree.read(path) if path else None
        meta = extract_frontmatter(text or "")
        score = str(meta.get("score") or "") if isinstance(meta, Mapping) else ""
        q = _question(
            runtime,
            "core.flow.gaps",
            _phase_values(state, score=score or "unknown"),
            phase=ref.number,
            data={"score": score, "verification_path": path},
        )
        answer = await ask(q, runtime, state)
        update: dict[str, Any] = {"answers": record([q], [answer])}
        if answer.chose(RUN_GAP_CLOSURE):
            return Command(goto="gap_plan", update={**update, "gap_round": 1})
        if answer.chose(CONTINUE_WITHOUT_FIXING):
            return Command(goto="defer_gaps", update=update)
        return _block("execute", f"User stopped — gaps remain in phase {ref.number}", **update)

    async def gap_plan(state: PhaseState, runtime: Runtime[GSDContext]) -> Command[Any]:
        tree = _tree(runtime)
        ref = await resolve_phase(tree, state.get("phase"))
        await _call(plan_graph(), {"phase": ref, "mode": "gaps"}, _retried(state, runtime, "gap_plan"))
        info = await find_phase(tree, ref.number)
        if not info.plans:
            return _block(
                "gap_plan",
                f"Gap closure planning for phase {ref.number} did not produce plans.",
                gap_round=1,
                fix_text="",
            )
        return Command(goto="gap_execute", update={"step": "gap_plan", "gap_round": 1, "fix_text": ""})

    async def gap_execute(state: PhaseState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        ref = await resolve_phase(_tree(runtime), state.get("phase"))
        await _call(
            execute_graph(), {"phase": ref, "transition": False}, _retried(state, runtime, "gap_execute")
        )
        return {"step": "gap_execute", "gap_round": 1, "fix_text": ""}

    async def ask_gaps_persist(state: PhaseState, runtime: Runtime[GSDContext]) -> Command[Any]:
        ref = await resolve_phase(_tree(runtime), state.get("phase"))
        _say(runtime, "gaps_persist", phase=ref.number)
        q = _question(runtime, "core.flow.gaps_persist", _phase_values(state), phase=ref.number)
        answer = await ask(q, runtime, state)
        update: dict[str, Any] = {"answers": record([q], [answer])}
        if answer.chose(CONTINUE_ANYWAY):
            return Command(goto="defer_gaps", update=update)
        return _block("execute", f"User stopped — gaps remain in phase {ref.number}", **update)

    async def defer_gaps(state: PhaseState, runtime: Runtime[GSDContext]) -> Command[Any]:
        return await _defer("gaps", "verification_deferred_gaps", state, runtime)

    async def _defer(
        kind: Literal["human", "gaps"], recorded: str, state: PhaseState, runtime: Runtime[GSDContext]
    ) -> Command[Any]:
        tree = _tree(runtime)
        ref = await resolve_phase(tree, state.get("phase"))
        await _record_state_section(
            tree, lambda text: record_deferred_verification(text, ref.number, recorded)
        )
        resume = (
            f"/gsd:verify-work {ref.number}" if kind == "human" else f"/gsd:plan-phase {ref.number} --gaps"
        )
        _say(runtime, "deferred", phase=ref.number, state=recorded, resume=resume)
        noun = "Human verification" if kind == "human" else "Verification gaps"
        return _block("execute", f"{noun} deferred for phase {ref.number}.", deferral=kind)

    async def transition(state: PhaseState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        ref = await resolve_phase(_tree(runtime), state.get("phase"))
        await _call(transition_graph(), {"phase": ref}, runtime)
        return {}

    async def ui_review(state: PhaseState, runtime: Runtime[GSDContext]) -> Command[Any]:
        """3d.5: the active ``verify:post`` step hooks that the verify stage has not already produced; advisory."""
        ctx = runtime.context
        config = await ctx.gsd_config()
        tree = _tree(runtime)
        ref = await resolve_phase(tree, state.get("phase"))
        files = await tree.files(ref.dir)
        has_ui_spec = any(f.endswith("UI-SPEC.md") for f in files)

        def produced(step: Step) -> bool:
            return bool(step.produces) and all(any(f.endswith(p) for f in files) for p in step.produces)

        steps = [
            h
            for h in ctx.hooks.active("verify:post", config)
            if isinstance(h, Step)
            and h.capability is not None
            and not produced(h)
            and not ("UI-SPEC.md" in h.consumes and not has_ui_spec)
        ]
        if steps:
            try:
                await _run_steps("verify:post", steps, state, runtime, ref)
            except GraphBubbleUp:
                raise
            except Exception as error:  # hooks at this point are advisory, not blocking
                _say(runtime, "review_error", phase=ref.number, error=f"{type(error).__name__}: {error}")
        return Command(goto=END, update={"outcome": "passed", "message": f"Phase {ref.number} passed"})

    async def blocker(state: PhaseState, runtime: Runtime[GSDContext]) -> Command[Any]:
        """Step 6: three options; Skip is the only answer by which the driver goes on to the next phase."""
        ref = await resolve_phase(_tree(runtime), state.get("phase"))
        step = state.get("step") or "execute"
        retries = dict(state.get("retries") or {})
        problem = state.get("problem") or "a step failed"
        if retries.get(step, 0) >= MAX_FIX_ATTEMPTS:
            return Command(goto="needs_human", update={"problem": problem})
        q = _question(
            runtime,
            "core.flow.blocker",
            _phase_values(state, description=problem),
            phase=ref.number,
            data={"step": step, "attempt": retries.get(step, 0), "description": problem},
        )
        answer = await ask(q, runtime, state)
        update: dict[str, Any] = {"answers": record([q], [answer])}
        if answer.chose(FIX_AND_RETRY):
            target = _RETRY_TARGET.get(step, "execute")
            return Command(
                goto=target,
                update={
                    **update,
                    "retries": {step: retries.get(step, 0) + 1},
                    "problem": "",
                    "blocked": None,
                    "fix_text": (answer.text or "").strip(),
                },
            )
        if answer.chose(SKIP_PHASE):
            _say(runtime, "phase_skipped", phase=ref.number, name=ref.name)
            deferral = state.get("deferral")
            outcome: PhaseOutcome = (
                "deferred_human"
                if deferral == "human"
                else "deferred_gaps"
                if deferral == "gaps"
                else "skipped"
            )
            return Command(goto=END, update={**update, "outcome": outcome, "message": problem})
        _say(runtime, "stopped", phase=ref.number, name=ref.name)
        return Command(goto=END, update={**update, "outcome": "stopped", "message": problem})

    async def needs_human(state: PhaseState, runtime: Runtime[GSDContext]) -> Command[Any]:
        """The retry ceiling (#3210): a terminal halt with a ``## Needs Human`` row in STATE.md."""
        tree = _tree(runtime)
        ref = await resolve_phase(tree, state.get("phase"))
        await _record_state_section(tree, lambda text: record_needs_human(text, ref.number))
        problem = state.get("problem") or ""
        _say(runtime, "needs_human", phase=ref.number, name=ref.name, problem=problem)
        return Command(goto=END, update={"outcome": "needs_human", "message": problem})

    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        PhaseState, context_schema=GSDContext, input_schema=PhaseInput, output_schema=PhaseOutput
    )
    plain: dict[str, Any] = {
        "init": init,
        "discuss": discuss,
        "plan": plan,
        "execute": execute,
        "gap_execute": gap_execute,
        "transition": transition,
    }
    for node_name, fn in plain.items():
        builder.add_node(node_name, fn)  # stage calls: the stage has its own retries
    review_fix: Any = replaceable("review_fix", review_fix_node)
    builder.add_node("review_fix", review_fix)
    code_nodes: dict[str, tuple[Any, tuple[str, ...]]] = {
        "check_context": (check_context, ("ui_contract", "blocker")),
        "ui_contract": (ui_contract, ("plan", "blocker")),
        "check_plans": (check_plans, ("execute", "blocker")),
        "mark_passed": (mark_passed, ()),
        "gap_plan": (gap_plan, ("gap_execute", "blocker")),
    }
    for node_name, (fn, dests) in code_nodes.items():
        if dests:
            builder.add_node(node_name, fn, retry_policy=DEFAULT_CODE_RETRY, destinations=dests)
        else:
            builder.add_node(node_name, fn, retry_policy=DEFAULT_CODE_RETRY)
    routed: dict[str, tuple[Any, tuple[str, ...]]] = {
        "route": (route, ("transition", "ask_human", "ask_gaps", "ask_gaps_persist", "blocker")),
        "ask_human": (ask_human, ("ask_validation", "defer_human")),
        "ask_validation": (ask_validation, ("mark_passed", "blocker")),
        "defer_human": (defer_human, ("blocker",)),
        "ask_gaps": (ask_gaps, ("gap_plan", "defer_gaps", "blocker")),
        "ask_gaps_persist": (ask_gaps_persist, ("defer_gaps", "blocker")),
        "defer_gaps": (defer_gaps, ("blocker",)),
        "ui_review": (ui_review, (END,)),
        "blocker": (
            blocker,
            ("discuss", "ui_contract", "plan", "execute", "gap_plan", "gap_execute", "needs_human", END),
        ),
        "needs_human": (needs_human, (END,)),
    }
    for node_name, (fn, dests) in routed.items():
        builder.add_node(node_name, fn, destinations=dests)

    builder.add_edge(START, "init")
    builder.add_edge("init", "discuss")
    builder.add_edge("discuss", "check_context")
    builder.add_edge("plan", "check_plans")
    builder.add_edge("execute", "review_fix")
    builder.add_edge("review_fix", "route")
    builder.add_edge("gap_execute", "route")
    builder.add_edge("mark_passed", "transition")
    builder.add_edge("transition", "ui_review")
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


def _build_execute(ov: PhaseOverrides, store: Any) -> Any:
    import gsd_langgraph.core as core

    if ov.execute_plan is None and ov.verify is None:
        return core.build_execute_graph(store=store)
    from gsd_langgraph.core.execute import ExecuteOverrides

    return core.build_execute_graph(
        store=store, overrides=ExecuteOverrides(execute_plan=ov.execute_plan, verify=ov.verify)
    )


async def _review_status(tree: PlanningTree, ref: PhaseRef) -> str | None:
    """The ``status`` of the phase's REVIEW.md frontmatter (``clean``, ``issues_found``, ``skipped``), else ``None``."""
    names = [n for n in await tree.files(ref.dir) if n == "REVIEW.md" or n.endswith("-REVIEW.md")]
    if not names:
        return None
    meta = extract_frontmatter(await tree.read(f"{ref.dir}/{names[0]}") or "")
    status = meta.get("status") if isinstance(meta, Mapping) else None
    return str(status).strip() if isinstance(status, str) and status.strip() else None


async def _run_steps(
    point: str,
    steps: Sequence[Step],
    state: Mapping[str, Any],
    runtime: Runtime[GSDContext],
    ref: PhaseRef,
) -> None:
    """Run exactly ``steps`` as the hooks of ``point`` (advisory: a halting step is not a blocker here)."""
    ctx = runtime.context
    registry = HookRegistry(tuple((point, s) for s in steps))
    sub = runtime.override(context=ctx.evolve(hooks=registry))
    hook_input = HookInput(
        point=point,
        stage="phase",
        phase=ref.number,
        paths={"phase_dir": ref.dir},
        state=dict(state),
        config=await ctx.gsd_config(),
    )
    await run_point(point, hook_input, sub)


# -- the whole flow -------------------------------------------------------------------------------
class FlowInput(TypedDict, total=False):
    """Input of :func:`build_project_graph`: what ``/gsd:autonomous`` and ``/gsd:new-project`` were given."""

    idea: str
    documents: list[str]
    auto: bool
    """Document-driven run: the questions that upstream skips under ``--auto`` are not asked."""
    interactive: bool
    from_phase: str
    to_phase: str
    only_phase: str
    converge: bool
    reviewers: list[str]
    max_cycles: int
    onboard: bool
    """With no project: map the codebase first (the onboard flow) instead of new-project."""
    next_milestone: str | bool
    """After the lifecycle: a milestone name (or ``True``) starts the next milestone without asking."""
    milestone_documents: list[str]
    """The next milestone's documents (workspace paths or text), given to the new-milestone stage with ``auto``."""


class FlowOutput(TypedDict, total=False):
    """Output of :func:`build_project_graph`."""

    status: str
    completed: list[str]
    skipped: list[str]
    deferred: list[str]
    milestone: str | None
    message: str


class FlowState(StageState, total=False):
    """State of :func:`build_project_graph`."""

    idea: str
    documents: list[str]
    auto: bool
    interactive: bool
    from_phase: str
    to_phase: str
    only_phase: str
    converge: bool
    reviewers: list[str]
    max_cycles: int
    onboard: bool
    next_milestone: str | bool
    milestone_documents: list[str]
    completed: Annotated[list[str], operator.add]
    skipped: Annotated[list[str], operator.add]
    deferred: Annotated[list[str], operator.add]
    iterations: int
    retries: Annotated[dict[str, int], merge_dicts]
    step: str
    problem: str
    acknowledged: list[str]
    milestone: str | None
    milestone_name: str | None
    status: str
    message: str
    outcome: str


_STATE_BLOCKERS = re.compile(r"^#{2,4}\s*Blockers(?:/Concerns)?\s*$", re.IGNORECASE)


def state_blockers(state_md: str) -> list[str]:
    """The blockers listed under ``Blockers/Concerns`` of STATE.md ("None yet." and the template's placeholder are none)."""
    lines = state_md.splitlines()
    out: list[str] = []
    inside = False
    for line in lines:
        if _STATE_BLOCKERS.match(line.strip()):
            inside = True
            continue
        if inside and re.match(r"^#{1,4}\s+", line):
            break
        if inside:
            m = re.match(r"^\s*[-*]\s+(.+)$", line)
            if m and not re.match(r"^(none\b|\[)", m.group(1).strip(), re.IGNORECASE):
                out.append(m.group(1).strip())
    return out


def _numeric_in_range(number: str, low: str | None, high: str | None) -> bool:
    if low is not None and compare_phase_num(number, low) < 0:
        return False
    return not (high is not None and compare_phase_num(number, high) > 0)


def build_project_graph(
    *,
    checkpointer: Checkpointer = None,
    store: Any | None = None,
    overrides: FlowOverrides | None = None,
    phase_overrides: PhaseOverrides | None = None,
    name: str = "gsd_project",
) -> Any:
    """The whole gsd-core flow (design 3.11, graph 19; ``autonomous.md`` steps 1, 2, 4, 5 and 6).

    Input :class:`FlowInput`; output :class:`FlowOutput`.  ``status`` is ``complete`` (lifecycle done),
    ``phases_complete`` (``only`` or ``to`` reached, or phases skipped: the lifecycle is not run),
    ``nothing_to_do``, ``deferred_pending`` (the queue is empty and phases await verification),
    ``stopped``, ``needs_human``, ``no_roadmap`` or ``iteration_limit``.

    Flow: ``route_entry`` -> (``new_project`` | ``onboard_project``) -> ``next`` ==> ``run_phase`` -> ``next`` ... ==>
    ``audit`` -> ``complete`` -> ``cleanup`` -> ``offer_next`` -> (``new_milestone`` -> ``next``).  The
    queue is the roadmap's incomplete phases, minus those outside ``from_phase`` / ``to_phase`` /
    ``only_phase``, those recorded under Deferred Verification in STATE.md, and those the person skipped in
    this run.  A current milestone that is already archived (``milestones/<version>-ROADMAP.md``, or the
    newest shipped entry of MILESTONES.md) queues nothing: with ``next_milestone`` the run starts
    ``new_milestone``, else it ends with ``nothing_to_do``.  The loop is bounded by
    ``limits.flow_iterations``.  ``phase_overrides`` configure the phase graph when ``overrides.phase`` is
    not given.
    """
    ov = overrides or FlowOverrides()
    phase_graph = (
        ov.phase if ov.phase is not None else build_phase_graph(store=store, overrides=phase_overrides)
    )
    new_project_graph = _lazy(ov.new_project, "build_new_project_graph", store)
    onboard_graph = _lazy(ov.onboard, "build_onboard_graph", store)
    new_milestone_graph = _lazy(ov.new_milestone, "build_new_milestone_graph", store)
    audit_graph = _lazy(ov.audit, "build_audit_milestone_graph", store)
    complete_graph = _lazy(ov.complete, "build_complete_milestone_graph", store)

    def end(status: str, message: str = "", **extra: Any) -> Command[Any]:
        return Command(goto=END, update={"status": status, "message": message, **extra})

    async def route_entry(state: FlowState, runtime: Runtime[GSDContext]) -> Command[Any]:
        tree = _tree(runtime)
        ws = runtime.context.workspace
        if not await ws.exists(tree.path("PROJECT.md")):
            return Command(goto="onboard_project" if state.get("onboard") else "new_project")
        if not await ws.exists(tree.path("ROADMAP.md")):
            if state.get("next_milestone"):
                return Command(goto="new_milestone")
            _say(runtime, "no_roadmap", stage="flow")
            return end("no_roadmap", "No ROADMAP.md found. Run /gsd:new-milestone first.")
        return Command(goto="next")

    async def new_project(state: FlowState, runtime: Runtime[GSDContext]) -> Command[Any]:
        payload = _pick(state, ("idea", "documents", "auto"))
        await _call(new_project_graph(), payload, runtime)
        return Command(goto="next")

    async def onboard(state: FlowState, runtime: Runtime[GSDContext]) -> Command[Any]:
        await _call(onboard_graph(), {}, runtime)
        if not await runtime.context.workspace.exists(_tree(runtime).path("ROADMAP.md")):
            # Onboard maps the codebase and starts new-project; a roadmap may still be missing (a hand-off).
            payload = _pick(state, ("idea", "documents", "auto"))
            await _call(new_project_graph(), payload, runtime)
        return Command(goto="next")

    async def next_phase(state: FlowState, runtime: Runtime[GSDContext]) -> Command[Any]:
        """Steps 2 and 4: discover the incomplete phases, filter, drop the deferred ones, check STATE.md for blockers."""
        ctx = runtime.context
        tree = _tree(runtime)
        iterations = int(state.get("iterations") or 0) + 1
        if iterations > ctx.limits.flow_iterations:
            return end("iteration_limit", f"the flow stopped after {ctx.limits.flow_iterations} iterations")
        update: dict[str, Any] = {"iterations": iterations}
        analysis = await analyze_roadmap(tree)
        if analysis.error == "ROADMAP.md not found":
            _say(runtime, "no_roadmap", stage="flow")
            return end("no_roadmap", "No ROADMAP.md found. Run /gsd:new-milestone first.")
        roadmap = await tree.read_planning("ROADMAP.md") or ""
        milestones = parse_roadmap(roadmap).milestones
        current_milestone = dict(milestones[-1]) if milestones else {}
        # A roadmap without milestone headings (the initial template): the milestone is STATE.md's, as the
        # audit and complete stages resolve it, so that the driver reads the report they write.  The name is
        # STATE.md's for that version, else the heading's without its version and markers.
        from gsd_langgraph.core.milestone import milestone_info

        version, name = await milestone_info(tree, current_milestone.get("version") or None)
        update["milestone"] = version
        update["milestone_name"] = name
        if update["milestone"] and await milestone_archived(tree, update["milestone"]):
            # The milestone was completed and archived: its phases and lifecycle are done.  A named or
            # wanted next milestone starts here (progress.md Route F); otherwise there is nothing to do.
            if state.get("next_milestone"):
                return Command(goto="new_milestone", update=update)
            _say(runtime, "all_complete", stage="flow")
            return end("nothing_to_do", "All phases complete! Nothing left to do.", **update)
        state_md = await tree.read_planning("STATE.md") or ""
        deferred_keys = {phase_key(p) for p in parse_deferred_verification(state_md)}
        # A phase that this run already ran is not queued again, even if the disk still reads it as incomplete
        # (a run that handled it must not loop on it): it is reported as left incomplete.
        handled = [
            *(state.get("completed") or []),
            *(state.get("skipped") or []),
            *(state.get("deferred") or []),
        ]
        run_keys = {phase_key(p) for p in handled}
        only = state.get("only_phase")
        low = state.get("from_phase") or only or None
        high = state.get("to_phase") or None
        phases = analysis.phases
        incomplete = [p for p in phases if p.disk_status != "complete"]
        filtered = [
            p
            for p in incomplete
            if _numeric_in_range(p.number, low, high) and (not only or phase_key(p.number) == phase_key(only))
        ]
        runnable = [p for p in filtered if phase_key(p.number) not in deferred_keys | run_keys]
        runnable.sort(key=lambda p: phase_sort_key(p.number))
        if iterations == 1:
            _say(
                runtime,
                "startup_banner",
                stage="flow",
                version=update["milestone"] or "",
                name=update["milestone_name"] or "",
                total=analysis.phase_count,
                complete=analysis.completed_phases,
            )
            if only:
                _say(runtime, "single_phase_mode", stage="flow", only=only)
            elif state.get("from_phase"):
                _say(runtime, "starting_from", stage="flow", from_phase=state["from_phase"])
            if state.get("to_phase"):
                _say(runtime, "stopping_after", stage="flow", to_phase=state["to_phase"])
        if runnable:
            first = runnable[0]
            blockers = state_blockers(state_md)
            if blockers and "\n".join(blockers) not in (state.get("acknowledged") or []):
                ref = await resolve_phase(tree, first.number)
                return Command(
                    goto="flow_blocker",
                    update={
                        **update,
                        "phase": ref,
                        "step": "state",
                        "problem": "; ".join(blockers),
                    },
                )
            ref = await resolve_phase(tree, first.number)
            _say(
                runtime,
                "phase_plan",
                stage="flow",
                phases="\n".join(f"| {p.number} | {p.name} | {p.disk_status} |" for p in runnable),
            )
            return Command(goto="run_phase", update={**update, "phase": ref})
        # The queue is empty.
        ran = [*(state.get("completed") or []), *(state.get("skipped") or []), *(state.get("deferred") or [])]
        if only:
            if phase_key(only) in {phase_key(p) for p in ran}:
                _say(runtime, "only_done", stage="flow", only=only)
                return end("phases_complete", f"Phase {only} done", **update)
            _say(runtime, "only_nothing", stage="flow", only=only)
            return end("nothing_to_do", f"Phase {only} is already complete. Nothing to do.", **update)
        pending_deferred = [p.number for p in incomplete if phase_key(p.number) in deferred_keys]
        if pending_deferred:
            _say(runtime, "deferred_pending", stage="flow")
            return end(
                "deferred_pending",
                "Autonomous run stopped with deferred verification phases still pending. "
                "Resume them with the commands listed in Deferred Verification.",
                **update,
            )
        remaining = [p.number for p in incomplete]
        if state.get("to_phase") and (remaining or not ran):
            if not ran:
                _say(runtime, "to_done", stage="flow", to_phase=state["to_phase"])
                return end(
                    "nothing_to_do",
                    f"All phases through {state['to_phase']} are already completed. Nothing to do.",
                    **update,
                )
            _say(runtime, "to_reached", stage="flow", to_phase=state["to_phase"], next_phase=remaining[0])
            return end("phases_complete", f"--to {state['to_phase']} reached", **update)
        if remaining:
            # Phases the person skipped stay incomplete: the milestone is not complete, so no lifecycle.
            return end("phases_complete", f"phases left incomplete: {', '.join(remaining)}", **update)
        if analysis.phase_count == 0:
            return end("nothing_to_do", "The roadmap lists no phases.", **update)
        _say(
            runtime,
            "lifecycle_banner",
            stage="flow",
            version=update["milestone"] or "",
            name=update["milestone_name"] or "",
        )
        return Command(goto="audit", update=update)

    async def run_phase(state: FlowState, runtime: Runtime[GSDContext]) -> Command[Any]:
        ref = state.get("phase")
        payload: dict[str, Any] = {
            "phase": ref,
            "interactive": bool(state.get("interactive")),
            "converge": bool(state.get("converge")),
        }
        if state.get("reviewers"):
            payload["reviewers"] = list(state["reviewers"])
        if state.get("max_cycles"):
            payload["max_cycles"] = state["max_cycles"]
        out = await _call(phase_graph, payload, runtime)
        outcome = str(out.get("outcome") or "stopped")
        number = phase_number(state) or ""
        update: dict[str, Any] = {"outcome": outcome, "step": "", "problem": ""}
        if outcome == "passed":
            return Command(goto="next", update={**update, "completed": [number]})
        if outcome == "skipped":
            return Command(goto="next", update={**update, "skipped": [number]})
        if outcome in ("deferred_human", "deferred_gaps"):
            return Command(goto="next", update={**update, "deferred": [number]})
        await _stop_summary(state, runtime)
        if outcome == "needs_human":
            return end("needs_human", str(out.get("message") or ""), **update)
        return end("stopped", str(out.get("message") or ""), **update)

    async def audit(state: FlowState, runtime: Runtime[GSDContext]) -> Command[Any]:
        """5a: the milestone audit and its three-way routing."""
        tree = _tree(runtime)
        version = state.get("milestone") or ""
        await _call(audit_graph(), {"version": version, "name": state.get("milestone_name") or ""}, runtime)
        bare = version.removeprefix(
            "v"
        )  # the report is v{version}-MILESTONE-AUDIT.md for version 1.0 or v1.0
        text = await tree.read_planning(f"v{bare}-MILESTONE-AUDIT.md")
        status = ""
        if text is not None:
            found = extract_frontmatter(text).get("status")
            status = str(found).strip() if found else ""
            if not status:
                m = re.search(r"^status:\s*(\S+)", text, re.MULTILINE)
                status = m.group(1) if m else ""
        if not status:
            return Command(
                goto="flow_blocker",
                update={
                    "step": "audit",
                    "problem": "Audit did not produce results — audit file missing or malformed.",
                },
            )
        if status == "passed":
            _say(runtime, "audit_passed", stage="flow")
            return Command(goto="complete")
        if status == "gaps_found":
            _say(runtime, "audit_gaps", stage="flow")
            return Command(goto="ask_audit_gaps")
        if status == "tech_debt":
            _say(runtime, "audit_tech_debt", stage="flow")
            return Command(goto="ask_audit_debt")
        return Command(
            goto="flow_blocker",
            update={"step": "audit", "problem": f"The milestone audit ended with status {status!r}."},
        )

    async def ask_audit_gaps(state: FlowState, runtime: Runtime[GSDContext]) -> Command[Any]:
        q = _question(runtime, "core.flow.audit_gaps", {}, data={"milestone": state.get("milestone")})
        answer = await ask(q, runtime, state)
        update: dict[str, Any] = {"answers": record([q], [answer])}
        if answer.chose("Continue anyway — accept gaps"):
            _say(runtime, "audit_gaps_accepted", stage="flow")
            return Command(goto="complete", update=update)
        return Command(
            goto="flow_blocker",
            update={
                **update,
                "step": "audit",
                "problem": "User stopped — audit gaps remain. Run /gsd:audit-milestone to review, "
                "then /gsd:complete-milestone when ready.",
            },
        )

    async def ask_audit_debt(state: FlowState, runtime: Runtime[GSDContext]) -> Command[Any]:
        q = _question(runtime, "core.flow.audit_tech_debt", {}, data={"milestone": state.get("milestone")})
        answer = await ask(q, runtime, state)
        update: dict[str, Any] = {"answers": record([q], [answer])}
        if answer.chose("Continue with tech debt"):
            _say(runtime, "audit_debt_accepted", stage="flow")
            return Command(goto="complete", update=update)
        return Command(
            goto="flow_blocker",
            update={
                **update,
                "step": "audit",
                "problem": "User stopped — tech debt to address. Run /gsd:audit-milestone to review details.",
            },
        )

    async def complete(state: FlowState, runtime: Runtime[GSDContext]) -> Command[Any]:
        """5b: complete the milestone, then verify that it archived."""
        tree = _tree(runtime)
        version = state.get("milestone") or ""
        await _call(
            complete_graph(), {"version": version, "name": state.get("milestone_name") or ""}, runtime
        )
        archived = await tree.exists(tree.path("milestones", f"v{version.removeprefix('v')}-ROADMAP.md"))
        if not archived:
            return Command(
                goto="flow_blocker",
                update={
                    "step": "complete",
                    "problem": "Complete milestone did not produce expected archive files.",
                },
            )
        return Command(goto="cleanup")

    async def cleanup(state: FlowState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        """5c: cleanup, with its own dry run and approval; the complete-milestone stage's when none is given."""
        if ov.cleanup is not None:
            await _call(ov.cleanup, {"version": state.get("milestone") or ""}, runtime)
        return {}

    async def finish(state: FlowState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        _say(
            runtime,
            "complete_banner",
            stage="flow",
            version=state.get("milestone") or "",
            name=state.get("milestone_name") or "",
        )
        return {"status": "complete", "message": "Milestone complete"}

    async def offer_next(state: FlowState, runtime: Runtime[GSDContext]) -> Command[Any]:
        wanted = state.get("next_milestone")
        if wanted:
            return Command(goto="new_milestone")
        if state.get("auto"):
            return Command(goto=END)
        q = _question(runtime, "core.flow.next_milestone", {"version": state.get("milestone") or ""})
        answer = await ask(q, runtime, state)
        update: dict[str, Any] = {"answers": record([q], [answer])}
        if answer.chose("Start the next milestone"):
            return Command(goto="new_milestone", update=update)
        return Command(goto=END, update=update)

    async def new_milestone(state: FlowState, runtime: Runtime[GSDContext]) -> Command[Any]:
        payload: dict[str, Any] = {"auto": bool(state.get("auto"))}
        wanted = state.get("next_milestone")
        if isinstance(wanted, str) and wanted:
            payload["milestone"] = wanted
        if state.get("milestone_documents"):
            payload["documents"] = list(state["milestone_documents"])
        await _call(new_milestone_graph(), payload, runtime)
        # The next milestone starts a fresh queue: nothing of this milestone's run carries over.
        return Command(
            goto="next",
            update={
                "status": "",
                "next_milestone": False,
                "milestone_documents": [],
                "from_phase": "",
                "to_phase": "",
                "only_phase": "",
            },
        )

    async def flow_blocker(state: FlowState, runtime: Runtime[GSDContext]) -> Command[Any]:
        """Step 6 for a failure outside a phase: STATE.md blockers, the audit and the completion."""
        step = state.get("step") or "state"
        retries = dict(state.get("retries") or {})
        problem = state.get("problem") or "a step failed"
        ref = state.get("phase")
        if retries.get(step, 0) >= MAX_FIX_ATTEMPTS:
            _say(
                runtime,
                "needs_human",
                stage="flow",
                phase=phase_number(state) or "",
                name="",
                problem=problem,
            )
            return end("needs_human", problem)
        if step == "state":
            q = _question(
                runtime,
                "core.flow.blocker",
                {
                    "phase": phase_number(state) or "",
                    "name": ref.name if isinstance(ref, PhaseRef) else "",
                    "description": problem,
                },
                phase=phase_number(state),
                data={"step": step, "description": problem},
            )
        else:
            q = _question(
                runtime,
                "core.flow.lifecycle_blocker",
                {
                    "version": state.get("milestone") or "",
                    "name": state.get("milestone_name") or "",
                    "description": problem,
                },
                data={"step": step, "description": problem},
            )
        answer = await ask(q, runtime, state)
        update: dict[str, Any] = {"answers": record([q], [answer])}
        if answer.chose(FIX_AND_RETRY):
            target = {"state": "next", "audit": "audit", "complete": "complete"}.get(step, "next")
            return Command(goto=target, update={**update, "retries": {step: retries.get(step, 0) + 1}})
        if answer.chose(SKIP_PHASE) and step == "state":
            number = phase_number(state) or ""
            _say(runtime, "phase_skipped", stage="flow", phase=number, name="")
            acknowledged = [*(state.get("acknowledged") or []), problem.replace("; ", "\n")]
            return Command(goto="next", update={**update, "skipped": [number], "acknowledged": acknowledged})
        _say(runtime, "stopped", stage="flow")
        await _stop_summary(state, runtime)
        return end("stopped", problem, **update)

    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        FlowState, context_schema=GSDContext, input_schema=FlowInput, output_schema=FlowOutput
    )
    stage_nodes: dict[str, tuple[Any, tuple[str, ...]]] = {
        "new_project": (new_project, ("next",)),
        "onboard_project": (onboard, ("next",)),
        "run_phase": (run_phase, ("next", END)),
        "audit": (audit, ("complete", "ask_audit_gaps", "ask_audit_debt", "flow_blocker")),
        "complete": (complete, ("cleanup", "flow_blocker")),
        "new_milestone": (new_milestone, ("next",)),
    }
    for node_name, (fn, dests) in stage_nodes.items():
        builder.add_node(node_name, fn, destinations=dests)
    code_nodes: dict[str, tuple[Any, tuple[str, ...]]] = {
        "route_entry": (route_entry, ("onboard_project", "new_project", "new_milestone", "next", END)),
        "next": (next_phase, ("run_phase", "flow_blocker", "audit", "new_milestone", END)),
    }
    for node_name, (fn, dests) in code_nodes.items():
        builder.add_node(node_name, fn, retry_policy=DEFAULT_CODE_RETRY, destinations=dests)
    asking: dict[str, tuple[Any, tuple[str, ...]]] = {
        "ask_audit_gaps": (ask_audit_gaps, ("complete", "flow_blocker")),
        "ask_audit_debt": (ask_audit_debt, ("complete", "flow_blocker")),
        "offer_next": (offer_next, ("new_milestone", END)),
        "flow_blocker": (flow_blocker, ("next", "audit", "complete", END)),
    }
    for node_name, (fn, dests) in asking.items():
        builder.add_node(node_name, fn, destinations=dests)
    builder.add_node("cleanup", cleanup)
    builder.add_node("finish", finish)
    builder.add_edge(START, "route_entry")
    builder.add_edge("cleanup", "finish")
    builder.add_edge("finish", "offer_next")
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


async def _stop_summary(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> None:
    """The stopped-summary banner of step 6: completed, skipped and remaining phases, and how to resume."""
    analysis = await analyze_roadmap(_tree(runtime))
    remaining = [p.number for p in analysis.phases if p.disk_status != "complete"]
    only, to = state.get("only_phase"), state.get("to_phase")
    following = next(
        (n for n in remaining if n not in (state.get("skipped") or [])), remaining[0] if remaining else ""
    )
    resume = (f"--only {only}" if only else f"--from {following}") + (f" --to {to}" if to else "")
    _say(
        runtime,
        "stopped_summary",
        stage="flow",
        completed=", ".join(state.get("completed") or []) or "none",
        skipped=", ".join(state.get("skipped") or []) or "none",
        remaining=", ".join(remaining) or "none",
        resume=resume,
    )


def _pick(state: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    return {k: state[k] for k in keys if k in state}


def _lazy(
    override: Any, factory: str, store: Any, *, build: Callable[[], Any] | None = None
) -> Callable[[], Any]:
    """A stage that is built on first use, so a flow that never reaches it never needs it."""
    cache: list[Any] = []

    def get() -> Any:
        if override is not None:
            return override
        if not cache:
            cache.append(build() if build is not None else _core_stage(factory, store))
        return cache[0]

    return get


__all__ = [
    "ALL_GOOD",
    "CONTINUE_ANYWAY",
    "CONTINUE_WITHOUT_FIXING",
    "CONTINUE_WITHOUT_VALIDATION",
    "FIX_AND_RETRY",
    "FIX_TEXT_HOOK",
    "FOUND_ISSUES",
    "MAX_FIX_ATTEMPTS",
    "RUN_GAP_CLOSURE",
    "SKIP_PHASE",
    "STOP_AUTONOMOUS",
    "VALIDATE_NOW",
    "FlowInput",
    "FlowOutput",
    "FlowOverrides",
    "FlowState",
    "PhaseInput",
    "PhaseOutcome",
    "PhaseOutput",
    "PhaseOverrides",
    "PhaseState",
    "build_phase_graph",
    "build_project_graph",
    "fix_text_hooks",
    "human_items",
    "resolve_phase",
    "state_blockers",
]
