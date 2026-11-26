"""The execute stage: waves of plans run by executor agents, merged, gated, spot-checked and verified.

Two graphs implement upstream's ``execute-phase`` and ``execute-plan`` (design 3.11, graphs 8 and 9):

* :func:`build_execute_plan_graph` runs **one plan**: it isolates a workspace by key, routes the plan to
  its executor (the plan's ``agent_hint`` through ``GSDContext.executors``, else ``gsd-executor``), runs
  one agent, answers a checkpoint (auto-mode rules, then the caller's policy, then the person) and
  resumes with a fresh continuation agent that is given the completed-tasks table, and checks the
  result (SUMMARY, key files, the plan's commits on its branch).
* :func:`build_execute_graph` runs **a phase**: gates, plan discovery, waves in order, the plans of a
  wave in parallel by ``Send`` (each child carries only its ``workspace_key`` and calls the idempotent
  ``WorkspaceFactory.isolate`` itself) or one after another, integration by keys in plan order, the
  post-merge build and test gate, tracking, the ``execute:wave:*`` hook points, the spot-check, and the
  call of the verify graph.  The verify graph is reached lazily, through ``core`` (a caller or a test
  mounts its own through :class:`ExecuteOverrides`).

Agents commit as upstream tells them to (design D11): the executor commits per task and commits its
SUMMARY in the workspace it was given; ``self_check`` and ``spot_check_wave`` find those commits by the
subject of the commit (``type(NN-MM): ...``, zero-pad tolerant), on the branch of the workspace.  A
caller that owns history does so in ``WorkspaceFactory.integrate``.

Nodes a caller's ``Step(replaces=...)`` may replace: ``cross_ai`` (the delegation of marked plans to an
external command), ``post_merge_gate`` and ``spot_check``.  A node that asks never also does work: a
node re-runs from its start when an interrupt resumes, so work and question live in separate nodes.

What is not carried (recorded with its reason in ``prompts/core-execute.toml`` and in the design): the
harness machinery of worktree manifests, isolation sentinels, completion reconciliation of abnormal
session ends and stall surveillance, which the checkpointer, the model and tool call limits and the
workspace factory replace.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Send
from pydantic import BaseModel, Field

from gsd_langgraph.agents import (
    AgentLimitReached,
    AgentReply,
    AgentResult,
    AgentSpec,
    add_agent_node,
    run_agent,
)
from gsd_langgraph.context import GSDContext
from gsd_langgraph.core.nodes import (
    DEFAULT_CODE_RETRY,
    add_code_node,
    add_hook_point,
    ask_node,
    emit,
    lazy_graph,
    phase_number,
    replaceable,
)
from gsd_langgraph.core.state import PhaseRef, PlanRef, StageState, merge_dicts
from gsd_langgraph.interaction import Answer, Question, Rule
from gsd_langgraph.planning import phase as planning_phase
from gsd_langgraph.planning import plans as planning_plans
from gsd_langgraph.planning import roadmap as planning_roadmap
from gsd_langgraph.planning import state as planning_state
from gsd_langgraph.planning import summary as planning_summary
from gsd_langgraph.planning import uat as planning_uat
from gsd_langgraph.planning.commands import post_merge_gate
from gsd_langgraph.planning.coverage import find_duplicate_threat_ids, threat_id_report
from gsd_langgraph.planning.frontmatter import extract_frontmatter
from gsd_langgraph.planning.requirements import revert_phase_requirements
from gsd_langgraph.planning.tdd import tdd_applicable
from gsd_langgraph.planning.tree import PlanningTree
from gsd_langgraph.planning.verification import (
    VerificationStatusError,
    read_verification_status,
)
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.workspace.protocol import GitWorkspace, Workspace, WorkspaceError

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

STAGE = "execute"
CHECKPOINT_MARKER = "## CHECKPOINT REACHED"
COMPLETE_MARKER = "## PLAN COMPLETE"
EXECUTOR_ROLE = "core/agents/gsd-executor"
DEFAULT_EXECUTOR = "gsd-executor"
EXECUTOR_PROMPT = "core/workflows/execute-phase/detail/executor-prompt"
MAX_EXECUTOR_ATTEMPTS = 3
"""Bound on person-driven retries of one plan's executor (added bound, design D8)."""
MAX_FIX_ROUNDS = 3
"""Bound on 'Fix now' rounds after a post-merge failure of one wave (added bound, design D8)."""
MAX_INTEGRATION_RETRIES = 2
"""Bound on re-attempts of an unmergeable wave in fresh worktrees (added bound, design D8)."""

STOP_LABELS = ("Skip this plan", "Abort phase execution")
"""The two ways out of an unresolvable checkpoint (execute-phase.md, failure_handling)."""

_PACKAGE_VERIFICATION = (
    "Package verification required before install",
    "Package install failed — human verification required",
)


# -- results of the executor ----------------------------------------------------------------------
class CompletedTask(BaseModel):
    """A row of the Completed Tasks table of a checkpoint return."""

    task: str = ""
    name: str = ""
    commit: str = ""
    files: str = ""


class DecisionOption(BaseModel):
    """An option of a ``checkpoint:decision``."""

    id: str
    name: str = ""
    pros: str = ""
    cons: str = ""


class PlanComplete(AgentResult):
    """The executor's ``## PLAN COMPLETE`` return."""

    marker: Literal["## PLAN COMPLETE"] = "## PLAN COMPLETE"
    plan: str = ""
    tasks: str = ""
    summary: str = ""
    commits: list[str] = Field(default_factory=list)
    duration: str = ""


class CheckpointReached(AgentResult):
    """The executor's ``## CHECKPOINT REACHED`` return."""

    marker: Literal["## CHECKPOINT REACHED"] = "## CHECKPOINT REACHED"
    type: Literal["human-verify", "decision", "human-action"] = "human-verify"
    gate: Literal["blocking", "blocking-human"] = "blocking"
    plan: str = ""
    progress: str = ""
    completed_tasks: list[CompletedTask] = Field(default_factory=list)
    current_task: str = ""
    status: str = ""
    blocked_by: str = ""
    details: str = ""
    awaiting: str = ""
    options: list[DecisionOption] = Field(default_factory=list)
    auto_select: str | None = None


ExecutorResult = PlanComplete | CheckpointReached
"""What an executor agent returns: upstream's two return markers."""


def _apply_glue(model: type[BaseModel]) -> None:
    """Declare the glue texts of ``glue/execute.toml`` for a result model's tool schema (applied per run)."""
    from gsd_langgraph.results import GLUE_ATTR, Glue

    entry = f"result.{model.__name__}"
    fields = {name: f"{entry}.{name}" for name in model.model_fields if name != "marker"}
    setattr(model, GLUE_ATTR, Glue("glue/execute", f"{entry}.description", fields))


for _model in (PlanComplete, CheckpointReached):
    _apply_glue(_model)


class PlanOutcome(BaseModel):
    """What one plan came to: the output of the execute-plan graph and the entry of the phase's results."""

    plan_id: str
    status: Literal["complete", "checkpoint_declined", "failed", "skipped"]
    summary_path: str | None = None
    deviations: list[str] = Field(default_factory=list)
    self_check: str = "not_found"
    commits: list[str] = Field(default_factory=list)
    note: str = ""
    stop: bool = False
    """True when the person chose to stop the run (the phase stops after the wave)."""


# -- schemas --------------------------------------------------------------------------------------
class ExecutePlanInput(TypedDict, total=False):
    """Input of :func:`build_execute_plan_graph`."""

    phase: PhaseRef | str
    plan: PlanRef
    workspace_key: str
    isolated: bool
    sequential: bool
    continuation: dict[str, Any] | None
    contributions: dict[str, list[str]]
    mode: Literal["interactive", "auto"]
    tdd: bool
    prior_summaries: list[str]


class ExecutePlanOutput(TypedDict, total=False):
    """Output of :func:`build_execute_plan_graph`."""

    plan_id: str
    status: str
    summary_path: str | None
    deviations: list[str]
    self_check: str
    outcome: PlanOutcome
    answers: list[Any]


class ExecutePlanState(StageState, total=False):
    """State of the execute-plan graph."""

    plan: PlanRef
    workspace_key: str
    isolated: bool
    sequential: bool
    tdd: bool
    prior_summaries: list[str]
    executor: str
    executor_kind: str
    result: Any
    attempts: int
    check_reasons: list[str]
    check_passed: bool
    checkpoint: dict[str, Any] | None
    resume: dict[str, Any] | None
    declined: bool
    outcome: PlanOutcome
    plan_id: str
    status: str
    summary_path: str | None
    deviations: list[str]
    self_check: str
    continuation: dict[str, Any] | None
    commits: list[str]
    retry: bool
    end_status: str | None
    stop: bool


class ExecuteInput(TypedDict, total=False):
    """Input of :func:`build_execute_graph`: what upstream's arguments said."""

    phase: PhaseRef | str
    wave: int | None
    gaps_only: bool
    interactive: bool
    transition: bool
    cross_ai: bool | None
    tdd: bool
    mode: Literal["interactive", "auto"]


class ExecuteOutput(TypedDict, total=False):
    """Output of :func:`build_execute_graph`."""

    status: str
    verification_path: str | None
    waves_done: int
    results: dict[str, PlanOutcome]
    reason: str
    blocked: Any
    next_phase: str | None


class ExecuteState(StageState, total=False):
    """State of the execute graph."""

    wave: int | None
    gaps_only: bool
    interactive: bool
    transition: bool
    cross_ai: bool | None
    tdd: bool
    phase_dir: str
    plans: dict[str, PlanRef]
    waves: list[list[str]]
    wave_index: int
    wave_ids: list[str]
    sequential: bool
    isolated: dict[str, bool]
    seq_index: int
    results: Annotated[dict[str, PlanOutcome], merge_dicts]
    skip_ids: list[str]
    resume_at: str
    failures: int
    status: str
    reason: str
    verification_path: str | None
    waves_done: int
    conflicts: dict[str, str]
    integration_retries: int
    wave_failed: bool
    failure_output: str
    fix_rounds: int
    fix_kind: str
    spot_failures: dict[str, str]
    cross_ai_queue: list[str]
    cross_ai_failure: dict[str, Any] | None
    interactive_queue: list[str]
    interactive_index: int
    interactive_pick: str
    verify: dict[str, Any]
    next_phase: str | None
    antipatterns: list[str]
    resume_conflicts: list[dict[str, Any]]
    hook_failure: str
    rerun_ids: list[str]
    wiring_rows: list[str]
    gate_ok: bool
    spot_attempts: dict[str, int]
    prior_summaries: list[str]


@dataclass(frozen=True)
class ExecutePlanOverrides:
    """Replaceable parts of :func:`build_execute_plan_graph`.

    ``executor`` runs every plan in place of the routing of ``GSDContext.executors`` (an
    :class:`~gsd_langgraph.agents.AgentSpec`, or a compiled graph run as the executor's subgraph with
    the input ``{phase, plan, workspace_key, task, resume, continuation}``).  ``self_check`` replaces the
    plan's self-check: ``async (state, runtime) -> update`` with the keys ``check_passed``,
    ``check_reasons``, ``summary_path``, ``self_check``, ``deviations`` and ``commits``.
    ``check_commits=False`` keeps the built-in self-check and drops its commit probe, for a caller whose
    orchestrator commits itself or whose executor does not commit with upstream's subjects
    (``type(NN-MM): ...``).  An active ``Step(replaces="check_plan")`` also skips the built-in check (the
    plan then counts as checked; the step runs at the point where it is registered).
    """

    executor: Any = None
    self_check: Callable[[Mapping[str, Any], Runtime[GSDContext]], Awaitable[Mapping[str, Any]]] | None = None
    check_commits: bool = True


@dataclass(frozen=True)
class ExecuteOverrides:
    """Replaceable subgraphs of the execute stage, each a compiled graph with the stage's schema.

    ``execute_plan`` takes :class:`ExecutePlanInput` and returns :class:`ExecutePlanOutput`;
    ``verify`` takes ``{"phase": ..., "re_verification": bool}`` and returns the verify graph's output
    (``status``, ``verification_path``, ``gaps``, ``human_items``, ``next_action``); ``transition``
    takes ``{"phase": ..., "post_completion": True}``.
    """

    execute_plan: Any = None
    verify: Any = None
    transition: Any = None


# -- small helpers --------------------------------------------------------------------------------
def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _tree(ws: Workspace) -> PlanningTree:
    return PlanningTree(ws)


def _phase_ref(info: planning_phase.PhaseInfo, display: str | None) -> PhaseRef:
    number = info.phase_number or ""
    return PhaseRef(
        number=number,
        padded=number,
        name=display or info.phase_slug or info.phase_name or "",
        slug=info.phase_slug or "",
        dir=info.directory or "",
    )


async def _resolve_phase(
    tree: PlanningTree, phase: PhaseRef | Mapping[str, Any] | str | int
) -> PhaseRef | None:
    """A :class:`PhaseRef` for a phase given as a ref, a mapping or a number (``None`` when not found)."""
    if isinstance(phase, Mapping):
        phase = PhaseRef.model_validate(dict(phase))
    if isinstance(phase, PhaseRef) and phase.dir:
        return phase
    number = phase.number if isinstance(phase, PhaseRef) else str(phase)
    info = await planning_phase.find_phase(tree, number)
    if not info.found:
        return None
    roadmap = await tree.read_planning("ROADMAP.md")
    display = planning_roadmap.phase_display_name(roadmap, info.phase_number)
    return _phase_ref(info, display)


def _phase_of(state: Mapping[str, Any]) -> PhaseRef:
    phase = state.get("phase")
    if isinstance(phase, PhaseRef):
        return phase
    if isinstance(phase, Mapping):
        return PhaseRef.model_validate(dict(phase))
    raise ValueError("the execute stage has no resolved phase")


def _plan_number(plan_id: str) -> str:
    match = re.match(r"^.*?-(\d+[A-Za-z]?)(?:-|$)", plan_id)
    return match.group(1) if match else plan_id


def _plan_file(plan: PlanRef) -> str:
    return plan.path.rsplit("/", 1)[-1]


def _summary_path(phase: PhaseRef, plan: PlanRef) -> str:
    """The workspace-relative path of the plan's SUMMARY (the first candidate name)."""
    return f"{phase.dir}/{planning_plans.summary_candidates(_plan_file(plan))[0]}"


async def _existing_summary(tree: PlanningTree, phase: PhaseRef, plan: PlanRef) -> str | None:
    for name in planning_plans.summary_candidates(_plan_file(plan)):
        path = f"{phase.dir}/{name}"
        if await tree.exists(path):
            return path
    return None


def _is_auto(state: Mapping[str, Any], config: Any) -> bool:
    """Auto mode: the input mode, the chain flag or the user's auto-advance preference (``check auto-mode``)."""
    if state.get("mode") == "auto":
        return True
    workflow = config.workflow
    return bool(workflow.auto_chain_active or workflow.auto_advance)


async def _git_available(ws: Workspace) -> bool:
    if not isinstance(ws, GitWorkspace):
        return False
    try:
        probe = await ws.run("git rev-parse --is-inside-work-tree")
    except Exception:
        return False
    return probe.exit_code == 0 and probe.stdout.strip() == "true"


def _token_regex(token: str) -> str:
    """A zero-pad tolerant regex for a phase or plan token (``03`` matches ``3`` and ``03``)."""
    match = re.match(r"^(\d+)(.*)$", token)
    if match:
        return "0*" + str(int(match.group(1))) + re.escape(match.group(2))
    return re.escape(token)


def plan_subject_pattern(plan_id: str) -> re.Pattern[str]:
    """The pattern of a commit subject that belongs to a plan: ``type(NN-MM[-suffix]): ...``.

    Anchored on the subject, zero-pad tolerant, tolerant of a decimal, N-segment or letter-suffixed
    phase number (upstream's evaluation-scope resolver, #4003, #4619, #4748).
    """
    head, _, rest = plan_id.partition("-")
    tail = rest.split("-")[0] if rest else ""
    scope = _token_regex(head) + (r"-" + _token_regex(tail) if tail else "")
    return re.compile(rf"^[a-z]+(?:\([^)]*\))?\((?:[^)]*[:/ ])?{scope}(?:-[^)]*)?\)", re.IGNORECASE)


async def plan_commits(ws: Workspace, plan_id: str, *, max_commits: int = 30) -> list[tuple[str, str]] | None:
    """The plan's commits on the branch of ``ws``: ``[(sha, subject)]``, newest first.

    Bounded to the latest reachable tag (the milestone marker).  ``None`` when the commits could not
    be looked at (no git, or a failed git call): never to be read as "no commits".
    """
    if not await _git_available(ws):
        return None
    tag = await ws.run("git describe --tags --abbrev=0")
    bound = f" {tag.stdout.strip()}..HEAD" if tag.exit_code == 0 and tag.stdout.strip() else ""
    log = await ws.run(f"git log -n 500 --format=%H%x09%s{bound}")
    if log.exit_code != 0:
        empty_repo = "does not have any commits" in log.stderr
        return [] if empty_repo else None
    pattern = plan_subject_pattern(plan_id)
    found: list[tuple[str, str]] = []
    for line in log.stdout.splitlines():
        sha, _, subject = line.partition("\t")
        if sha and pattern.match(subject):
            found.append((sha, subject))
            if len(found) >= max_commits:
                break
    return found


async def _commit_planning(
    runtime: Runtime[GSDContext],
    ws: Workspace,
    paths: Sequence[str],
    message: str,
    *,
    removed: Sequence[str] = (),
) -> str | None:
    """Commit planning files through ``GitWorkspace.commit`` as ``gsd-tools commit`` does.

    Skipped (with an event) when ``commit_docs`` is off, when the workspace has no git, or when the
    paths are gitignored: ``gsd-tools commit`` answers ``skipped`` there and a caller must not fall
    back to a forced add.
    """
    config = await runtime.context.gsd_config()
    if not config.effective_commit_docs:
        emit(runtime, "commit_skipped", stage=STAGE, message="commit_docs is false", paths=list(paths))
        return None
    if not await _git_available(ws):
        emit(runtime, "commit_skipped", stage=STAGE, message="the workspace has no git", paths=list(paths))
        return None
    assert isinstance(ws, GitWorkspace)
    existing: list[str] = []
    for path in paths:
        if not await ws.exists(path):
            continue
        ignored = await ws.run(f"git check-ignore -q -- '{path}'")
        if ignored.exit_code == 0:
            emit(runtime, "commit_skipped", stage=STAGE, message=f"{path} is gitignored", paths=[path])
            continue
        existing.append(path)
    existing.extend(removed)
    if not existing:
        return None
    try:
        sha = await ws.commit(message, existing)
    except WorkspaceError as error:
        # ``gsd-tools commit`` answers ``commit_failed`` and never fails the stage: a hook that refuses
        # the commit is reported, and the files stay as they are for the person to commit.
        emit(runtime, "commit_failed", stage=STAGE, message=str(error), paths=existing)
        return None
    emit(runtime, "commit", stage=STAGE, message=message, sha=sha, paths=existing)
    return sha


# -- prompt assembly ------------------------------------------------------------------------------
_BRANCH_NAMESPACE = "'^((worktree-)?agent-|worktree-wf_)[A-Za-z0-9._/-]+$'"


def _fenced_block(text: str, marker: str) -> str:
    """The fenced code block that contains ``marker``, fence lines included."""
    pos = text.index(marker)
    start = text.rfind("```", 0, pos)
    start = text.rfind("\n", 0, start) + 1
    end = text.index("```", pos) + 3
    return text[start:end]


def _shell_single_quote(value: str) -> str:
    return value.replace("'", "'\\''")


def project_root_pin_block(registry: PromptRegistry, root: str) -> str:
    """The step-0p guard of ``references/worktree-path-safety.md`` bound to ``root`` (build-time embed).

    The composition contract: ``{PINNED_ROOT}`` is substituted by the orchestrator's root, shell
    single-quoted, in the one line that assigns it; the unbound-pin check below it keeps its literal.
    """
    text = registry.text("core/references/worktree-path-safety")
    block = _fenced_block(text, "# gsd:guard=supplied-root-pin")
    return block.replace("PINNED_ROOT='{PINNED_ROOT}'", f"PINNED_ROOT='{_shell_single_quote(root)}'", 1)


def worktree_branch_check_block(registry: PromptRegistry, *, expected_base: str, branch: str) -> str:
    """The ``<worktree_branch_check>`` block of ``references/worktree-branch-check.md`` for one dispatch.

    ``{EXPECTED_BASE}`` is the base's HEAD captured before the dispatch and ``{EXPECTED_BASE_ALTERNATE}``
    is empty, as upstream's contract says.  The one adaptation: the guard asserts a per-agent branch in
    the ``agent-*`` namespace of the original harness; here the branch is the one the workspace factory
    made, so the namespace pattern also accepts exactly that branch (the guard stays verify-only and
    fail-closed, and still refuses ``main``, ``master``, ``develop``, ``trunk`` and ``release/*``).
    """
    text = registry.text("core/references/worktree-branch-check")
    start = text.index("<worktree_branch_check>")
    end = text.index("</worktree_branch_check>") + len("</worktree_branch_check>")
    block = text[start:end]
    escaped = re.sub(r"([.+*?()\[\]{}|^$\\])", r"\\\1", branch)
    block = block.replace(
        _BRANCH_NAMESPACE, f"'^(((worktree-)?agent-|worktree-wf_)[A-Za-z0-9._/-]+|{escaped})$'"
    )
    return block.replace("{EXPECTED_BASE_ALTERNATE}", "").replace("{EXPECTED_BASE}", expected_base)


def assemble_execution_context(
    registry: PromptRegistry, *, compact: bool, tdd: bool, context_window: int
) -> str:
    """The files the spawn prompt's ``<execution_context>`` lists, inlined verbatim in the listed order.

    ``execute-plan.md``, the SUMMARY template (its compact variant when compact content is on),
    ``checkpoints.md``, ``tdd.md`` for a TDD plan, ``worktree-path-safety.md`` and, from a 200000-token
    window up, ``executor-examples.md``.
    """
    keys = ["core/workflows/execute-plan", "core/templates/summary", "core/references/checkpoints"]
    if tdd:
        keys.append("core/references/tdd")
    keys.append("core/references/worktree-path-safety")
    if context_window >= 200_000:
        keys.append("core/references/executor-examples")
    return "\n\n".join(registry.text(key, compact=compact).strip("\n") for key in keys)


def success_criteria_block(registry: PromptRegistry, *, sequential: bool) -> str:
    """The ``<success_criteria>`` block of the chosen mode."""
    key = "core/workflows/execute-phase/detail/" + (
        "success-criteria-sequential" if sequential else "success-criteria"
    )
    return registry.text(key).strip("\n")


def execution_mode_block(registry: PromptRegistry, *, sequential: bool, project_root_pin: str = "") -> str:
    """The ``<parallel_execution>`` block, or the ``<sequential_execution>`` and ``<project_root_pin>`` blocks."""
    if not sequential:
        return registry.text("core/workflows/execute-phase/detail/parallel-execution").strip("\n")
    return registry.render(
        "core/workflows/execute-phase/detail/sequential-execution", {"project_root_pin": project_root_pin}
    ).strip("\n")


async def agent_skills_block(ws: Workspace, config: Any, agent_type: str) -> str:
    """The ``<agent_skills>`` block of ``query agent-skills <type>``: the configured skills that resolve.

    Project-relative entries whose ``SKILL.md`` exists become ``@path/SKILL.md`` lines; an entry the
    workspace does not hold is skipped.  Empty when nothing resolves.
    """
    raw = config.agent_skills.get(agent_type)
    entries = [raw] if isinstance(raw, str) else list(raw or [])
    lines: list[str] = []
    for entry in entries:
        if entry.startswith("global:") or entry.startswith("/") or ".." in entry.split("/"):
            continue
        folder = entry.strip().rstrip("/")
        if await ws.exists(f"{folder}/SKILL.md"):
            lines.append(f"- @{folder}/SKILL.md")
    if not lines:
        return ""
    return "<agent_skills>\nRead these user-configured skills:\n" + "\n".join(lines) + "\n</agent_skills>"


async def _toplevel(ws: Workspace) -> str | None:
    root = getattr(ws, "root", None)
    if root is not None:
        return str(root)
    result = await ws.run("git rev-parse --show-toplevel")
    return result.stdout.strip() if result.exit_code == 0 and result.stdout.strip() else None


async def render_executor_prompt(
    state: Mapping[str, Any],
    runtime: Runtime[GSDContext],
    *,
    workspace: Workspace,
) -> str:
    """The human message of one executor run: the carried spawn prompt of execute-phase, rendered.

    Paths only: the executor reads the files itself.  The isolated mode embeds the
    ``<worktree_branch_check>`` guard when the worktree is still at the base it was forked from; the
    sequential mode embeds the root pin and its ``<required_reading>`` root.
    """
    ctx = runtime.context
    config = await ctx.gsd_config()
    compact = await ctx.compact()
    phase = _phase_of(state)
    plan = state["plan"]
    assert isinstance(plan, PlanRef)
    sequential = bool(state.get("sequential")) or not state.get("isolated", True)
    registry = ctx.prompts
    tree = _tree(ctx.workspace)
    plan_text = await tree.read(plan.path) or ""
    tdd = plan_tdd_applicable(plan_text, config, flag=bool(state.get("tdd")))
    window = ctx.limits.context_window
    project_root_pin = ""
    project_root_expr = "$(git rev-parse --show-toplevel 2>/dev/null)"
    if sequential:
        root = await _toplevel(ctx.workspace)
        if root:
            project_root_pin = project_root_pin_block(registry, root)
            project_root_expr = "'" + _shell_single_quote(root) + "'"
    branch_check = ""
    if not sequential and isinstance(workspace, GitWorkspace) and await _git_available(workspace):
        base_head = await ctx.workspace.head() if isinstance(ctx.workspace, GitWorkspace) else ""
        if base_head and await workspace.head() == base_head:
            branch = (await workspace.run("git rev-parse --abbrev-ref HEAD")).stdout.strip()
            if branch and branch != "HEAD":
                branch_check = worktree_branch_check_block(registry, expected_base=base_head, branch=branch)
    prior = list(state.get("prior_summaries") or [])
    values = {
        "plan_number": _plan_number(plan.id),
        "phase_number": phase.number,
        "phase_name": phase.name or phase.slug,
        "plan_id": plan.id,
        "phase_dir": phase.dir,
        "plan_file": _plan_file(plan),
        "worktree_branch_check": branch_check,
        "execution_mode": execution_mode_block(
            registry, sequential=sequential, project_root_pin=project_root_pin
        ),
        "execution_context": assemble_execution_context(
            registry, compact=compact, tdd=tdd, context_window=window
        ),
        "project_root_expr": project_root_expr,
        "enriched_context": "true" if window >= 500_000 else "false",
        "prior_wave_summaries": " ${PROJECT_ROOT}/".join(prior),
        "instruction_file": config.instruction_file or "CLAUDE.md",
        "agent_skills": await agent_skills_block(ctx.workspace, config, DEFAULT_EXECUTOR),
        "success_criteria": success_criteria_block(registry, sequential=sequential),
    }
    return registry.render(EXECUTOR_PROMPT, values, trim=False)


def completed_tasks_table(tasks: Sequence[CompletedTask | Mapping[str, Any]]) -> str:
    """The Completed Tasks table of a checkpoint return, as the executor's return format writes it."""
    rows = [CompletedTask.model_validate(t) if isinstance(t, Mapping) else t for t in tasks]
    head = "| Task | Name | Commit | Files |\n| ---- | ---- | ------ | ----- |"
    body = "\n".join(f"| {r.task} | {r.name} | {r.commit} | {r.files} |" for r in rows)
    return head + ("\n" + body if body else "")


def continuation_prompt(prompt: str, registry: PromptRegistry, resume: Mapping[str, Any]) -> str:
    """The prompt of a continuation agent: the spawn prompt, then the glue built from checkpoint_handling's placeholders."""
    glue = registry.data("glue/execute")
    instructions = _render(
        glue["resume_instructions"]["text"], {"type": resume["type"], "gate": resume["gate"]}
    )
    tail = _render(
        glue["continuation_prompt"]["text"],
        {
            "completed_tasks_table": resume["completed_tasks_table"],
            "resume_task_number": resume["resume_task_number"],
            "resume_task_name": resume["resume_task_name"],
            "user_response": resume["user_response"],
            "resume_instructions": instructions,
        },
    )
    return prompt.rstrip("\n") + "\n\n" + tail


def _render(template: str, values: Mapping[str, object]) -> str:
    from gsd_langgraph.prompts.render import render as render_template

    return render_template(template, values)


# -- checkpoints ----------------------------------------------------------------------------------
def checkpoint_is_blocking_human(result: Any) -> bool:
    """The carve-out of checkpoint_handling: never auto-approved, never auto-selected.

    A ``blocking-human`` gate (an unmet precondition reports it), or a checkpoint whose
    ``<what-built>`` is a package-legitimacy verification.
    """
    gate = str(getattr(result, "gate", "blocking"))
    text = " ".join(str(getattr(result, name, "")) for name in ("details", "blocked_by", "status", "body"))
    precondition = "precondition not met" in text.lower()
    return gate == "blocking-human" or precondition or any(p in text for p in _PACKAGE_VERIFICATION)


def checkpoint_auto_rule(question: Question, state: Mapping[str, Any]) -> Answer | None:
    """Upstream's auto-mode rules for a checkpoint, as a :data:`~gsd_langgraph.interaction.Rule`.

    ``human-verify`` is approved and a ``decision`` with ``auto_select`` takes it; ``human-action``
    always asks, and so does anything the carve-out names (``blocking-human``, an unmet precondition,
    a package-legitimacy checkpoint) and a decision without ``auto_select``.
    """
    data = question.data
    if not data.get("auto") or data.get("blocking_human"):
        return None
    kind = data.get("type")
    if kind == "human-verify":
        return Answer(choice="approved")
    if kind == "decision" and data.get("auto_select"):
        return Answer(choice=str(data["auto_select"]))
    return None


def _checkpoint_options(result: Any) -> list[tuple[str, str]]:
    kind = str(getattr(result, "type", "human-verify"))
    out: list[tuple[str, str]] = []
    if kind == "human-verify":
        out.append(("approved", "the checkpoint is verified; describe any issue in your own words instead"))
    elif kind == "human-action":
        out.append(("done", "the manual step is complete"))
    else:
        for opt in getattr(result, "options", ()) or ():
            detail = " — ".join(
                x
                for x in (opt.name, f"+ {opt.pros}" if opt.pros else "", f"- {opt.cons}" if opt.cons else "")
                if x
            )
            out.append((opt.id, detail))
    out.extend((label, "") for label in STOP_LABELS)
    return out


# -- the execute-plan graph -----------------------------------------------------------------------
def _plan_of(state: Mapping[str, Any]) -> PlanRef:
    plan = state["plan"]
    return plan if isinstance(plan, PlanRef) else PlanRef.model_validate(dict(plan))


async def _plan_workspace(state: Mapping[str, Any], ctx: GSDContext) -> Workspace:
    """The workspace of the plan: ``isolate(base, key)`` when isolated (idempotent), else the base."""
    if state.get("isolated", True):
        return await ctx.workspaces.isolate(ctx.workspace, state["workspace_key"])
    return ctx.workspace


async def isolate_plan(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Resolve the phase and isolate the plan's workspace by key (idempotent: a re-run finds its worktree)."""
    ctx = runtime.context
    plan = _plan_of(state)
    phase = await _resolve_phase(_tree(ctx.workspace), state["phase"])
    if phase is None:
        raise ValueError(f"phase {state['phase']!r} not found")
    key = state.get("workspace_key") or plan.id
    if state.get("isolated", True):
        await ctx.workspaces.isolate(ctx.workspace, key)
    emit(runtime, "plan_start", stage=STAGE, phase=phase.number, message=plan.id, workspace_key=key)
    return {
        "phase": phase,
        "plan": plan,
        "workspace_key": key,
        "attempts": 0,
        "resume": state.get("continuation"),
    }


def _executor_target(
    ctx: GSDContext, state: Mapping[str, Any], config: Any, override: Any = None
) -> tuple[str, Any]:
    """``(name, AgentSpec or compiled graph)`` for the plan: the override, the mapped specialist, else ``gsd-executor``."""
    if override is not None:
        return getattr(override, "name", None) or "executor", override
    plan = _plan_of(state)
    hint = (plan.agent_hint or "").strip().strip('"')
    if config.workflow.agent_hint_routing and hint:
        target = ctx.executors.get(hint)
        if target is not None:
            return hint, target
    return DEFAULT_EXECUTOR, AgentSpec(role=EXECUTOR_ROLE, result=ExecutorResult, into="executor")


async def route_executor(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Per-plan executor routing (``per-plan-executor-routing.md``).

    With ``workflow.agent_hint_routing`` on and a non-empty ``agent_hint`` that ``GSDContext.executors``
    maps, that executor (an :class:`~gsd_langgraph.agents.AgentSpec`, or a compiled graph run as a
    subgraph); otherwise ``gsd-executor``.  An unmapped hint falls back to ``gsd-executor``, as
    ``resolve-agent`` does, with a note on the custom stream.
    """
    ctx = runtime.context
    config = await ctx.gsd_config()
    plan = _plan_of(state)
    name, target = _executor_target(ctx, state, config)
    hint = (plan.agent_hint or "").strip().strip('"')
    if config.workflow.agent_hint_routing and hint and name == DEFAULT_EXECUTOR:
        emit(
            runtime,
            "executor_fallback",
            stage=STAGE,
            phase=phase_number(state),
            message=f"note: plan {plan.id} agent_hint='{hint}' does not resolve; using the default executor {DEFAULT_EXECUTOR}",
        )
    kind = (
        "graph" if not isinstance(target, AgentSpec) else ("spec" if name != DEFAULT_EXECUTOR else "default")
    )
    return {"executor": name, "executor_kind": kind}


def _normalise_result(result: Any) -> Any:
    """A returned model, or the ``result`` of a custom graph's output, as the executor result."""
    if isinstance(result, Mapping):
        result = result.get("result", result)
    if isinstance(result, Mapping) and result.get("marker") == CHECKPOINT_MARKER:
        return CheckpointReached.model_validate(dict(result))
    if isinstance(result, Mapping) and result.get("marker") == COMPLETE_MARKER:
        return PlanComplete.model_validate(dict(result))
    return result


async def run_executor(
    state: Mapping[str, Any], runtime: Runtime[GSDContext], *, override: Any = None
) -> dict[str, Any]:
    """Run the plan's executor: exactly one agent run (or one subgraph run) in the plan's workspace.

    The prompt is the carried spawn prompt of execute-phase; after a checkpoint the same prompt is
    followed by the continuation glue (the completed-tasks table, the resume point, the answer).
    ``override`` is :attr:`ExecutePlanOverrides.executor`.
    """
    ctx = runtime.context
    config = await ctx.gsd_config()
    plan = _plan_of(state)
    phase = _phase_of(state)
    ws = await _plan_workspace(state, ctx)
    prompt = await render_executor_prompt(state, runtime, workspace=ws)
    resume = state.get("resume")
    if resume:
        prompt = continuation_prompt(prompt, ctx.prompts, resume)
    name, target = _executor_target(ctx, state, config, override)
    attempts = int(state.get("attempts", 0)) + 1
    emit(
        runtime, "executor", stage=STAGE, phase=phase.number, message=f"{plan.id} -> {name}", attempt=attempts
    )
    if isinstance(target, AgentSpec):
        spec = target if target.result is not None else replace(target, result=ExecutorResult)
        into = spec.into or "executor"
        result = await run_agent(
            spec,
            prompt,
            runtime,
            workspace=ws,
            contributions=(state.get("contributions") or {}).get(into, ()),
            state=state,
            stage=STAGE,
            phase=phase.number,
        )
    else:
        out = await target.ainvoke(
            {
                "phase": phase,
                "plan": plan,
                "workspace_key": state["workspace_key"],
                "task": prompt,
                "resume": resume,
                "continuation": resume,
            },
            context=ctx.with_workspace(ws),
        )
        result = out
    return {"result": _normalise_result(result), "attempts": attempts, "resume": None}


def after_executor(state: Mapping[str, Any]) -> str:
    """A checkpoint return goes to its question; anything else is checked on disk."""
    if getattr(state.get("result"), "marker", None) == CHECKPOINT_MARKER:
        return "resolve_checkpoint"
    return "check_plan"


async def _deviations(tree: PlanningTree, summary_path: str) -> list[str]:
    text = await tree.read(summary_path) or ""
    match = re.search(r"^##\s*Deviations from Plan\s*$([\s\S]*?)(?=^## |\Z)", text, re.M)
    if not match:
        return []
    return [
        line.strip()
        for line in match.group(1).splitlines()
        if line.strip().startswith(("**[Rule", "[Node Repair"))
    ]


async def check_plan(
    state: Mapping[str, Any], runtime: Runtime[GSDContext], *, check_commits: bool = True
) -> dict[str, Any]:
    """The plan's self-check, on the disk and in git of its workspace (completion reconciliation's two probes).

    Complete means: a SUMMARY exists, the first key files it names exist, it does not say
    ``Self-Check: FAILED``, and the plan's commits are on the branch of the workspace.  A run that ended
    without a result (a limit, a plain-text end) is judged by the same evidence: both probes or neither.
    A workspace without git cannot answer the commit probe, which is then not asked; neither is it with
    ``check_commits=False`` (:attr:`ExecutePlanOverrides.check_commits`).
    """
    ctx = runtime.context
    plan = _plan_of(state)
    phase = _phase_of(state)
    ws = await _plan_workspace(state, ctx)
    tree = _tree(ws)
    reasons: list[str] = []
    result = state.get("result")
    summary = await _existing_summary(tree, phase, plan)
    check = "not_found"
    deviations: list[str] = []
    if summary is None:
        reasons.append("no SUMMARY.md")
    else:
        verified = await planning_summary.verify_summary(tree, summary, check_commits=False)
        check = verified.self_check
        if verified.files_missing:
            reasons.append("key files missing: " + ", ".join(verified.files_missing))
        if verified.self_check == "failed":
            reasons.append("the SUMMARY says Self-Check: FAILED")
        deviations = await _deviations(tree, summary)
    commits = await plan_commits(ws, plan.id) if check_commits else None
    shas: list[str] = []
    if commits is not None:
        shas = [sha for sha, _ in commits]
        if not commits:
            reasons.append("no commit of the plan on this branch")
    if reasons and isinstance(result, AgentLimitReached):
        reasons.insert(0, f"the executor stopped at its {result.limit} limit")
    elif reasons and (isinstance(result, AgentReply) or result is None):
        reasons.insert(0, "the executor returned no PLAN COMPLETE or CHECKPOINT REACHED")
    passed = not reasons
    return {
        "check_passed": passed,
        "check_reasons": reasons,
        "summary_path": summary,
        "self_check": check,
        "deviations": deviations,
        "commits": shas,
    }


def after_check(state: Mapping[str, Any]) -> str:
    return "finish" if state.get("check_passed") else "resolve_failure"


def _failure_question(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Question:
    plan = _plan_of(state)
    phase = _phase_of(state)
    spec = runtime.context.prompts.question("core.execute.plan_failed")
    options = [(label, desc) for label, desc in spec.options]
    if int(state.get("attempts", 0)) >= MAX_EXECUTOR_ATTEMPTS:
        options = [(label, desc) for label, desc in options if label != "Retry plan"]
    return spec.to_question(
        {"plan_id": plan.id, "reason": "; ".join(state.get("check_reasons") or ["no reason recorded"])},
        phase=phase.number,
        stage=STAGE,
        options=options,
        data={
            "plan": plan.id,
            "reasons": list(state.get("check_reasons") or []),
            "attempts": state.get("attempts", 0),
        },
    )


def _failure_then(state: Mapping[str, Any], qs: list[Question], answers: list[Answer]) -> dict[str, Any]:
    answer = answers[0]
    if answer.chose("Retry plan"):
        return {"retry": True, "resume": None}
    return {"retry": False, "declined": False, "end_status": "failed", "stop": answer.chose("Stop")}


def after_failure(state: Mapping[str, Any]) -> str:
    return "executor" if state.get("retry") else "finish"


def _checkpoint_question_builder(
    state: Mapping[str, Any], runtime: Runtime[GSDContext]
) -> Awaitable[Question]:
    async def build() -> Question:
        ctx = runtime.context
        result = state["result"]
        plan = _plan_of(state)
        phase = _phase_of(state)
        config = await ctx.gsd_config()
        kind = str(getattr(result, "type", "human-verify"))
        spec = ctx.prompts.question("core.execute.checkpoint")
        table = completed_tasks_table(getattr(result, "completed_tasks", ()) or ())
        details = str(getattr(result, "details", "") or getattr(result, "body", ""))
        awaiting = str(getattr(result, "awaiting", ""))
        sections = [
            f"### Completed Tasks\n\n{table}" if getattr(result, "completed_tasks", None) else "",
            f"### Current Task\n\n**Task {getattr(result, 'current_task', '')}**\n"
            f"**Status:** {getattr(result, 'status', '')}\n**Blocked by:** {getattr(result, 'blocked_by', '')}"
            if getattr(result, "current_task", "")
            else "",
            f"### Checkpoint Details\n\n{details}" if details else "",
        ]
        text = "\n\n".join(s for s in sections if s)
        awaiting_block = f"### Awaiting\n\n{awaiting}" if awaiting else ""
        return spec.to_question(
            {
                "type": kind,
                "plan": f"{plan.id}",
                "progress": str(getattr(result, "progress", "")),
                "details": text,
                "awaiting": awaiting_block,
            },
            phase=phase.number,
            stage=STAGE,
            options=_checkpoint_options(result),
            data={
                "type": kind,
                "gate": str(getattr(result, "gate", "blocking")),
                "plan": plan.id,
                "progress": str(getattr(result, "progress", "")),
                "completed_tasks": [t.model_dump() for t in getattr(result, "completed_tasks", ())],
                "current_task": str(getattr(result, "current_task", "")),
                "details": details,
                "awaiting": awaiting,
                "auto_select": getattr(result, "auto_select", None),
                "auto": _is_auto(state, config),
                "blocking_human": checkpoint_is_blocking_human(result),
            },
        )

    return build()


def _checkpoint_then(state: Mapping[str, Any], qs: list[Question], answers: list[Answer]) -> dict[str, Any]:
    answer = answers[0]
    result = state["result"]
    if any(answer.chose(label) for label in STOP_LABELS):
        return {
            "declined": True,
            "end_status": "checkpoint_declined",
            "stop": answer.chose("Abort phase execution"),
        }
    response = answer.value if answer.choice is None or not answer.text else f"{answer.value}\n{answer.text}"
    current = str(getattr(result, "current_task", ""))
    number, _, name = current.partition(":")
    number = number.replace("Task", "").strip()
    return {
        "declined": False,
        "resume": {
            "type": str(getattr(result, "type", "human-verify")),
            "gate": str(getattr(result, "gate", "blocking")),
            "completed_tasks_table": completed_tasks_table(getattr(result, "completed_tasks", ()) or ()),
            "resume_task_number": number or current,
            "resume_task_name": name.strip() or current,
            "user_response": response,
            "by": answer.by,
        },
    }


def _checkpoint_rules() -> Sequence[Rule]:
    def rule(question: Question, state: Mapping[str, Any]) -> Answer | None:
        found = checkpoint_auto_rule(question, state)
        return found

    return (rule,)


resolve_checkpoint: Any = ask_node(
    _checkpoint_question_builder, rules=_checkpoint_rules(), then=_checkpoint_then
)
"""The checkpoint question (auto-mode rules, then the policy, then the person) and what the answer means."""

resolve_plan_failure: Any = ask_node(_failure_question, then=_failure_then)
"""The question after a failed plan: retry, continue (the plan stays failed), or stop."""


def after_checkpoint(state: Mapping[str, Any]) -> str:
    return "finish" if state.get("declined") else "continuation"


async def finish_plan(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The plan's outcome: complete, declined at a checkpoint, failed, or skipped."""
    plan = _plan_of(state)
    if state.get("declined"):
        status = "checkpoint_declined"
    elif state.get("check_passed"):
        status = "complete"
    else:
        status = str(state.get("end_status") or "failed")
    outcome = PlanOutcome(
        plan_id=plan.id,
        status=status,  # type: ignore[arg-type]
        summary_path=state.get("summary_path"),
        deviations=list(state.get("deviations") or []),
        self_check=str(state.get("self_check") or "not_found"),
        commits=list(state.get("commits") or []),
        note="; ".join(state.get("check_reasons") or []) if status != "complete" else "",
        stop=bool(state.get("stop")),
    )
    emit(runtime, "plan_end", stage=STAGE, phase=phase_number(state), message=f"{plan.id} {status}")
    return {
        "outcome": outcome,
        "plan_id": plan.id,
        "status": status,
        "summary_path": outcome.summary_path,
        "deviations": outcome.deviations,
        "self_check": outcome.self_check,
    }


def build_execute_plan_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    overrides: ExecutePlanOverrides | None = None,
    name: str = "gsd_execute_plan",
) -> CompiledStateGraph[ExecutePlanState, GSDContext, ExecutePlanInput, ExecutePlanOutput]:
    """Execute one plan: isolate, route to its executor, answer checkpoints, check the result.

    ``checkpointer`` follows LangGraph's semantics (``None`` inherits the parent's when mounted); the
    caller supplies the store.  A re-run after a crash finds the plan's workspace again (``isolate`` is
    idempotent by key) and its commits, and an interrupted agent resumes from its last completed step.
    ``overrides`` (:class:`ExecutePlanOverrides`) replaces the executor or the self-check, or drops the
    self-check's commit probe; ``check_plan`` is also replaceable by a ``Step(replaces="check_plan")``.
    """
    ov = overrides or ExecutePlanOverrides()

    async def executor(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
        return await run_executor(state, runtime, override=ov.executor)

    async def check(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
        if ov.self_check is not None:
            return dict(await ov.self_check(state, runtime))
        return await check_plan(state, runtime, check_commits=ov.check_commits)

    async def checked_or_replaced(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
        update: dict[str, Any] = dict(await replaceable("check_plan", check)(state, runtime))
        if "check_passed" not in update:  # replaced by a step: the step owns the check
            update = {**update, "check_passed": True, "check_reasons": []}
        return update

    executor.__name__ = "run_executor"
    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        ExecutePlanState,
        context_schema=GSDContext,
        input_schema=ExecutePlanInput,
        output_schema=ExecutePlanOutput,
    )
    add_code_node(builder, "isolate", isolate_plan)
    add_code_node(builder, "route_executor", route_executor)
    add_agent_node(builder, "executor", executor)
    add_agent_node(builder, "continuation", executor)
    add_code_node(builder, "check_plan", checked_or_replaced)
    builder.add_node("resolve_checkpoint", resolve_checkpoint)
    builder.add_node("resolve_failure", resolve_plan_failure)
    add_code_node(builder, "finish", finish_plan)
    builder.add_edge(START, "isolate")
    builder.add_edge("isolate", "route_executor")
    builder.add_edge("route_executor", "executor")
    builder.add_conditional_edges("executor", after_executor, ["resolve_checkpoint", "check_plan"])
    builder.add_conditional_edges("continuation", after_executor, ["resolve_checkpoint", "check_plan"])
    builder.add_conditional_edges("resolve_checkpoint", after_checkpoint, ["continuation", "finish"])
    builder.add_conditional_edges("check_plan", after_check, ["finish", "resolve_failure"])
    builder.add_conditional_edges("resolve_failure", after_failure, ["executor", "finish"])
    builder.add_edge("finish", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


# -- the execute-phase graph: gates and discovery ---------------------------------------------------
def _finish(status: str, reason: str = "", **extra: Any) -> dict[str, Any]:
    """An update that ends the stage with ``status`` (the routers read ``status``)."""
    return {"status": status, "reason": reason, **extra}


def _end_or(next_node: str) -> Callable[[Mapping[str, Any]], str]:
    def route(state: Mapping[str, Any]) -> str:
        return END if state.get("status") else next_node

    return route


async def init_phase(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Resolve the phase and check that it has plans (the init bundle's ``phase_found`` and ``plan_count``)."""
    ctx = runtime.context
    tree = _tree(ctx.workspace)
    phase = await _resolve_phase(tree, state["phase"])
    if phase is None:
        return _finish("blocked", f"Error — phase {state['phase']!r} not found (phase directory not found).")
    scan = await planning_plans.scan_phase_plans(tree, phase.dir)
    if scan.plan_count == 0:
        return _finish("blocked", f"Error — no plans found in {phase.dir}.", phase=phase)
    emit(
        runtime,
        "validate_phase",
        stage=STAGE,
        phase=phase.number,
        message=f"Found {scan.plan_count} plans in {phase.dir} ({scan.plan_count - scan.summary_count} incomplete)",
    )
    return {
        "phase": phase,
        "phase_dir": phase.dir,
        "wave_index": 0,
        "failures": 0,
        "waves_done": 0,
        "skip_ids": [],
        "results": {},
        "transition": state.get("transition", True),
    }


def _antipattern_rows(text: str) -> list[str]:
    """The ``blocking`` rows of the Critical Anti-Patterns table of a ``.continue-here.md``."""
    match = re.search(r"^##\s*Critical Anti-Patterns\s*$([\s\S]*?)(?=^## |\Z)", text, re.M | re.I)
    if not match:
        return []
    rows: list[str] = []
    for line in match.group(1).splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 4 and cells[2].lower() == "blocking":
            rows.append(f"{cells[0]} — {cells[1]} (prevention mechanism: {cells[3]})")
    return rows


async def scan_gates(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The hard stops before any dispatch: duplicate threat IDs, commits without a SUMMARY, blocking anti-patterns.

    The threat-ID gate (#4683) is a hard stop.  The safe-resume gate looks for plans with commits and
    no SUMMARY (a plan with a non-terminal async-job manifest is a legal ``external_job_waiting``
    deferral and is left out of the run).  The questions are asked by :func:`resolve_gate_questions`.
    """
    ctx = runtime.context
    tree = _tree(ctx.workspace)
    phase = _phase_of(state)
    duplicates = await find_duplicate_threat_ids(tree, phase.dir)
    if duplicates:
        return _finish("blocked", threat_id_report(duplicates, phase.number), phase=phase)
    index = await planning_plans.index_phase(tree, phase.dir, phase.number)
    manifests = [p for p in await ctx.workspace.glob(".planning/async-jobs/*.json")]
    manifest_text = "\n".join([await tree.read(m) or "" for m in manifests])
    skip: list[str] = []
    conflicts: list[dict[str, Any]] = []
    for record in index.plans:
        if record.has_summary:
            continue
        if manifest_text and record.id in manifest_text:
            skip.append(record.id)
            emit(runtime, "external_job_waiting", stage=STAGE, phase=phase.number, message=record.id)
            continue
        commits = await plan_commits(ctx.workspace, record.id)
        if commits:
            conflicts.append(
                {"plan_id": record.id, "commits": [f"{sha[:10]} {subject}" for sha, subject in commits]}
            )
    here = await tree.read(f"{phase.dir}/.continue-here.md")
    return {
        "skip_ids": skip,
        "resume_conflicts": conflicts,
        "antipatterns": _antipattern_rows(here) if here else [],
    }


async def resolve_gate_questions(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Ask the safe-resume options and the blocking-anti-pattern checks (one interrupt for all of them).

    ``close out manually`` stops the stage before any dispatch; ``mark-and-skip`` leaves the plan out of
    the run; ``re-execute from scratch`` goes on (reverting partial commits is the person's act).
    """
    from gsd_langgraph.interaction import ask_many, record

    ctx = runtime.context
    phase = _phase_of(state)
    registry = ctx.prompts
    questions: list[Question] = []
    safe = registry.question("core.execute.safe_resume")
    for item in state.get("resume_conflicts") or []:
        questions.append(
            safe.to_question(
                {"plan_id": item["plan_id"], "commits": "\n".join(item["commits"])},
                phase=phase.number,
                stage=STAGE,
                data=dict(item),
            )
        )
    check_text = registry.text("core/workflows/execute-phase/detail/blocking-antipatterns")
    anti = registry.question("core.execute.blocking_antipattern")
    for row in state.get("antipatterns") or []:
        questions.append(
            anti.to_question(
                {
                    "antipattern_check": check_text,
                    "continue_here": f"{phase.dir}/.continue-here.md",
                    "antipattern": row,
                },
                phase=phase.number,
                stage=STAGE,
                data={"antipattern": row},
            )
        )
    if not questions:
        return {}
    answers = await ask_many(questions, runtime, state)
    update: dict[str, Any] = {"answers": record(questions, answers)}
    skip = list(state.get("skip_ids") or [])
    for q, a in zip(questions, answers, strict=True):
        if q.id != "core.execute.safe_resume":
            continue
        plan_id = str(q.data.get("plan_id"))
        if a.chose("close out manually"):
            return {
                **update,
                **_finish(
                    "blocked",
                    f"Safe-resume gate: plan {plan_id} has commits and no SUMMARY.md; close it out manually "
                    "(inspect the commits, write SUMMARY.md, then update STATE and ROADMAP) and run the phase again.",
                ),
            }
        if a.chose("mark-and-skip"):
            skip.append(plan_id)
    update["skip_ids"] = skip
    return update


async def plan_branching(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """``handle_branching``: the protected-branch warning for ``none``, the phase or milestone branch otherwise.

    A new branch is forked off ``origin/<default>`` as upstream does (#2916); a repository with no
    ``origin`` remote at all has no remote base to fork from and forks off the local default branch.
    """
    ctx = runtime.context
    ws = ctx.workspace
    if not await _git_available(ws):
        return {}
    config = await ctx.gsd_config()
    strategy = str(config.git.branching_strategy)
    phase = _phase_of(state)
    current = (await ws.run("git branch --show-current")).stdout.strip()
    default = config.git.base_branch
    if not default:
        sym = await ws.run("git symbolic-ref --quiet --short refs/remotes/origin/HEAD")
        default = (
            sym.stdout.strip().removeprefix("origin/")
            if sym.exit_code == 0 and sym.stdout.strip()
            else "main"
        )
    if strategy == "none":
        protected = config.git.protected_branches or [default, "main", "master", "develop", "trunk"]
        if current and any(
            current == p or (p.endswith("*") and current.startswith(p[:-1])) for p in protected
        ):
            emit(
                runtime,
                "protected_branch",
                stage=STAGE,
                phase=phase.number,
                message=f"⚠ Current branch '{current}' is a protected branch; branching_strategy=none will continue here.",
            )
        return {}
    if strategy == "phase":
        branch = str(config.git.phase_branch_template).format(
            phase=phase.number, slug=phase.slug or phase.name
        )
    elif strategy == "milestone":
        state_text = await _tree(ws).read_planning("STATE.md") or ""
        milestone = str(extract_frontmatter(state_text).get("milestone") or "milestone")
        branch = str(config.git.milestone_branch_template).format(
            milestone=milestone, slug=phase.slug or phase.name
        )
    else:
        return {}
    quoted = _shell_single_quote(branch)
    if (await ws.run(f"git show-ref --verify --quiet 'refs/heads/{quoted}'")).exit_code == 0:
        switched = await ws.run(f"git switch '{quoted}'")
        if switched.exit_code != 0:
            return _finish(
                "blocked", f"ERROR: Could not switch to existing branch '{branch}'. {switched.stderr.strip()}"
            )
        return {}
    has_origin = (await ws.run("git remote get-url origin")).exit_code == 0
    base = default
    if has_origin:
        fetched = await ws.run(
            f"git fetch --quiet origin '{_shell_single_quote(default)}'", timeout=ctx.limits.command_timeout
        )
        have_ref = (
            await ws.run(
                f"git show-ref --verify --quiet 'refs/remotes/origin/{_shell_single_quote(default)}'"
            )
        ).exit_code == 0
        if fetched.exit_code != 0 and not have_ref:
            return _finish(
                "blocked",
                f"ERROR: fetch origin/{default} failed and no local copy exists. Refusing to create '{branch}' off current HEAD (#2916).",
            )
        base = f"origin/{default}"
    made = await ws.run(f"git checkout -b '{quoted}' '{_shell_single_quote(base)}' --no-track")
    if made.exit_code != 0:
        return _finish(
            "blocked", f"ERROR: Could not create '{branch}' from {base} (#2916). {made.stderr.strip()}"
        )
    return {}


def plan_uses_isolation(plan: PlanRef, submodule_paths: Sequence[str], *, use_worktrees: bool) -> bool:
    """The per-plan worktree decision (``per-plan-worktree-gate.md`` Part 1).

    A plan whose declared paths touch a git submodule is not isolated: the executor's commit protocol
    cannot handle submodule commits inside an isolated worktree.  Paths are normalised (a leading
    ``./`` and a trailing ``/`` stripped) and matched in both directions and by the literal prefix of
    a glob; a plan that declares no paths in a submodule project is not isolated either (the safe
    fallback).
    """
    if not use_worktrees:
        return False
    if not submodule_paths:
        return True
    declared = [p.removeprefix("./").rstrip("/") for p in plan.files_modified if p.strip()]
    if not declared:
        return False
    for raw in submodule_paths:
        sm = raw.removeprefix("./").rstrip("/")
        if not sm:
            continue
        for pf in declared:
            if pf == sm or pf.startswith(sm + "/") or sm.startswith(pf + "/"):
                return False
            if any(ch in pf for ch in "*?["):
                prefix = re.split(r"[*?\[]", pf, maxsplit=1)[0].rstrip("/")
                if prefix and (sm == prefix or sm.startswith(prefix + "/") or prefix.startswith(sm + "/")):
                    return False
    return True


async def _submodule_paths(ws: Workspace) -> list[str]:
    if not await ws.exists(".gitmodules"):
        return []
    result = await ws.run("git config --file .gitmodules --get-regexp '^submodule\\..*\\.path$'")
    if result.exit_code != 0:
        return []
    return [line.split(None, 1)[1].strip() for line in result.stdout.splitlines() if " " in line]


def plan_tdd_applicable(plan_text: str, config: Any, *, flag: bool = False) -> bool:
    """TDD applicability of a plan (``tdd-applicability-resolution.md``): the flag, ``type: tdd``, ``tdd="true"``, then ``workflow.tdd_mode``."""
    return tdd_applicable(plan_text, config_tdd_mode=bool(config.workflow.tdd_mode), cli_flag=flag).applicable


async def discover_plans(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Plan discovery and grouping (``discover_and_group_plans`` and ``ready-wave-gate.md``).

    Skips a plan with a SUMMARY, one blocked by a halted plan (named), one that is not ready (named),
    and, with ``gaps_only`` or a wave filter, the plans outside it.  A wave filter refuses to run while
    an earlier wave still has incomplete matching plans.  When nothing is left, the first matching
    condition decides, in upstream's order: a filter is active; stuck on a halt; waiting on
    predecessors; all plans summarized, then by the owner's answer on the verification (resume at the
    phase gates, resume at the roadmap update, finished, or report its ``next_action``).
    """
    ctx = runtime.context
    tree = _tree(ctx.workspace)
    phase = _phase_of(state)
    index = await planning_plans.index_phase(tree, phase.dir, phase.number)
    if index.error:
        return _finish("blocked", index.error)
    wave_filter = state.get("wave")
    gaps_only = bool(state.get("gaps_only"))
    skip_ids = set(state.get("skip_ids") or [])
    selected: list[planning_plans.PlanRecord] = []
    blocked_skips: list[planning_plans.PlanRecord] = []
    waiting: list[planning_plans.PlanRecord] = []
    # A plan whose only missing predecessors are plans of this run is DAG-ready once they have
    # completed: readiness is checked again, from a fresh index, when its wave starts
    # (start_wave), so a plan is never dispatched over an incomplete predecessor (#4628).
    pool = {r.id for r in index.plans if not r.has_summary and not r.blocked_by and r.id not in skip_ids}
    for record in index.plans:
        if record.has_summary or record.id in skip_ids:
            continue
        if record.blocked_by:
            blocked_skips.append(record)
            emit(
                runtime,
                "plan_skipped",
                stage=STAGE,
                phase=phase.number,
                message=f"Skipping {record.id}: blocked by halted {', '.join(record.blocked_by)}",
            )
            continue
        if record.ready is False and not all(dep in pool for dep in record.unresolved_dependencies):
            waiting.append(record)
            emit(
                runtime,
                "plan_skipped",
                stage=STAGE,
                phase=phase.number,
                message=f"Skipping {record.id}: incomplete predecessor {', '.join(record.unresolved_dependencies)}",
            )
            continue
        if gaps_only and not record.gap_closure:
            continue
        if wave_filter is not None and record.wave != wave_filter:
            continue
        selected.append(record)
    if wave_filter is not None:
        lower = [
            r
            for r in index.plans
            if not r.has_summary
            and r.id not in skip_ids
            and r.wave < int(wave_filter)
            and (not gaps_only or r.gap_closure)
        ]
        if lower:
            return _finish(
                "blocked",
                f"Wave {wave_filter} cannot run: incomplete plans remain in earlier waves ({', '.join(r.id for r in lower)}). "
                "Finish earlier waves first.",
            )
    if not selected:
        return await _all_filtered(state, runtime, phase, tree, blocked_skips, waiting)
    plans = {
        r.id: PlanRef(
            id=r.id,
            path=f"{phase.dir}/{r.file}",
            wave=r.wave,
            depends_on=r.depends_on,
            files_modified=r.files_modified,
            autonomous=r.autonomous,
            agent_hint=r.agent_hint,
            gap_closure=r.gap_closure,
        )
        for r in selected
    }
    by_wave: dict[int, list[str]] = {}
    for r in selected:
        by_wave.setdefault(r.wave, []).append(r.id)
    waves = [by_wave[w] for w in sorted(by_wave)]
    emit(
        runtime,
        "execution_plan",
        stage=STAGE,
        phase=phase.number,
        message=f"Phase {phase.number}: {phase.name} — {len(selected)} matching plans across {len(waves)} wave(s)",
        waves=[{"wave": w, "plans": by_wave[w]} for w in sorted(by_wave)],
        wave_filter=wave_filter,
    )
    state_text = await tree.read_planning("STATE.md")
    if state_text is not None:
        moved = planning_state.begin_phase(
            state_text,
            phase=phase.number,
            name=phase.name or None,
            plan_count=len(index.plans),
            today=datetime.now(UTC).strftime("%Y-%m-%d"),
        )
        if moved.content != state_text:
            await tree.write(tree.path("STATE.md"), moved.content)
    return {"plans": plans, "waves": waves, "wave_index": 0, "resume_at": ""}


async def _all_filtered(
    state: Mapping[str, Any],
    runtime: Runtime[GSDContext],
    phase: PhaseRef,
    tree: PlanningTree,
    blocked_skips: Sequence[planning_plans.PlanRecord],
    waiting: Sequence[planning_plans.PlanRecord],
) -> dict[str, Any]:
    """The all-filtered decision (#2868, #2830, #4628, #3684, #5118): evaluated in this order, the first match decides."""
    if state.get("gaps_only") or state.get("wave") is not None:
        return _finish("stopped", "No matching incomplete plans")
    if blocked_skips:
        ids = ", ".join(r.id for r in blocked_skips)
        halts = ", ".join(sorted({b for r in blocked_skips for b in r.blocked_by}))
        return _finish(
            "blocked",
            f"Phase stuck: {ids} blocked by halted {halts} — resolve the halt, do not resume verification.",
        )
    if waiting:
        ids = ", ".join(r.id for r in waiting)
        deps = ", ".join(sorted({d for r in waiting for d in r.unresolved_dependencies}))
        return _finish(
            "blocked",
            f"Phase waiting: {ids} await incomplete predecessors {deps} — dispatch the ready wave, then re-run.",
        )
    try:
        read = await read_verification_status(tree, phase.dir, phase_number=phase.number)
    except VerificationStatusError as error:
        return _finish("blocked", f"verification status failed: {error}")
    if read.route == "execute-phase":
        emit(
            runtime,
            "resume",
            stage=STAGE,
            phase=phase.number,
            message=f"All plans are summarized but verification is {read.status} — resuming at the phase gates (#2868).",
        )
        return {"resume_at": "verify", "waves": [], "plans": {}}
    analysis = await planning_roadmap.analyze_roadmap(tree)
    marked = any(
        p.number.lstrip("0") == phase.number.lstrip("0") and p.roadmap_complete for p in analysis.phases
    )
    if read.status == "passed" and marked:
        return _finish("passed", "No matching incomplete plans", verification_path=read.file)
    if read.status == "passed":
        emit(
            runtime,
            "resume",
            stage=STAGE,
            phase=phase.number,
            message=f"Phase {phase.number} is verified but never marked complete — resuming at update_roadmap (#3684).",
        )
        return {"resume_at": "update", "waves": [], "plans": {}, "verification_path": read.file}
    status = read.status if read.status in ("gaps_found", "human_needed") else "blocked"
    reason = read.next_action + (f" Next: {read.next_command}" if read.next_command else "")
    return _finish(status, reason, verification_path=read.file)


def after_discover(state: Mapping[str, Any]) -> str:
    if state.get("status"):
        return END
    if state.get("resume_at") == "verify":
        return "aggregate_results"
    if state.get("resume_at") == "update":
        return "complete_phase_node"
    if state.get("interactive"):
        return "interactive_pick"
    return "start_pre"


async def noop(state: Mapping[str, Any]) -> dict[str, Any]:
    """A node that only joins edges (a hook point needs a source node)."""
    return {}


# -- cross-AI delegation ----------------------------------------------------------------------------
def _valid_summary(text: str) -> bool:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return any(ln.lstrip().startswith("#") for ln in lines) and any(
        not ln.lstrip().startswith("#") for ln in lines
    )


async def cross_ai_prepare(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Mark the plans for cross-AI execution: all ready plans with ``--cross-ai``, none with ``--no-cross-ai``, else those whose ``cross_ai: true`` agrees with the config."""
    ctx = runtime.context
    config = await ctx.gsd_config()
    flag = state.get("cross_ai")
    if flag is False:
        return {"cross_ai_queue": []}
    tree = _tree(ctx.workspace)
    queue: list[str] = []
    index = await planning_plans.index_phase(tree, _phase_of(state).dir, _phase_of(state).number)
    ready_ids = {r.id for r in index.plans if r.ready}
    for plan_id, plan in (state.get("plans") or {}).items():
        if plan_id not in ready_ids:
            continue
        text = await tree.read(plan.path) or ""
        marked = flag is True or (
            bool(config.workflow.cross_ai_execution)
            and extract_frontmatter(text).get("cross_ai") in (True, "true")
        )
        if marked:
            queue.append(plan_id)
    if queue and not str(config.workflow.cross_ai_command).strip():
        return _finish(
            "blocked",
            "Plans are marked for cross-AI execution but workflow.cross_ai_command is unset: "
            'set it with `gsd_run query config-set workflow.cross_ai_command "<command>"`.',
        )
    return {"cross_ai_queue": queue, "cross_ai_failure": None}


async def cross_ai_run(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Run the external command for the next marked plan, with the prompt on its standard input.

    The prompt (the plan's ``<objective>`` and ``<tasks>`` and PROJECT.md) goes through a file read by
    ``cat``, never through the shell's interpolation.  A zero exit with a valid SUMMARY is written as
    the plan's SUMMARY and the plan leaves the run; anything else is the question of
    :func:`cross_ai_decide`.
    """
    queue = list(state.get("cross_ai_queue") or [])
    if not queue:
        return {}
    ctx = runtime.context
    config = await ctx.gsd_config()
    ws = ctx.workspace
    tree = _tree(ws)
    phase = _phase_of(state)
    plan_id = queue[0]
    plan = state["plans"][plan_id]
    text = await tree.read(plan.path) or ""
    parts = [text_block for tag in ("objective", "tasks") if (text_block := _element(text, tag))]
    project = await tree.read_planning("PROJECT.md") or ""
    prompt = "\n\n".join([*parts, "## Project context\n\n" + project]).strip() + "\n"
    prompt_path = tree.path(".tmp", f"cross-ai-{plan_id}.prompt.md")
    await ws.write_text(prompt_path, prompt)
    if await _git_available(ws) and (await ws.run("git diff --quiet HEAD")).exit_code != 0:
        emit(
            runtime,
            "warning",
            stage=STAGE,
            phase=phase.number,
            message="WARNING: dirty working tree detected — the external AI command may produce uncommitted changes that conflict with existing modifications",
        )
    timeout = float(config.workflow.cross_ai_timeout)
    result = await ws.run(f"cat '{prompt_path}' | {config.workflow.cross_ai_command}", timeout=timeout)
    await ws.remove(prompt_path)
    if result.exit_code == 0 and not result.timed_out and _valid_summary(result.stdout):
        summary = _summary_path(phase, plan)
        await ws.write_text(summary, result.stdout)
        emit(
            runtime,
            "cross_ai",
            stage=STAGE,
            phase=phase.number,
            message=f"{plan_id} handled by the external command",
        )
        plans = dict(state["plans"])
        del plans[plan_id]
        waves = [[i for i in w if i != plan_id] for w in state["waves"]]
        outcome = PlanOutcome(
            plan_id=plan_id, status="complete", summary_path=summary, self_check="not_found", note="cross-AI"
        )
        return {
            "cross_ai_queue": queue[1:],
            "cross_ai_failure": None,
            "plans": plans,
            "waves": [w for w in waves if w],
            "results": {plan_id: outcome},
        }
    error = result.stderr.strip() or (
        "timed out" if result.timed_out else "the output is not a valid SUMMARY"
    )
    return {
        "cross_ai_failure": {
            "plan_id": plan_id,
            "exit_code": 124 if result.timed_out else result.exit_code,
            "error": error,
        }
    }


def _element(text: str, tag: str) -> str:
    match = re.search(rf"<{tag}>[\s\S]*?</{tag}>", text)
    return match.group(0) if match else ""


def after_cross_ai(state: Mapping[str, Any]) -> str:
    if state.get("status"):
        return END
    if state.get("cross_ai_failure"):
        return "cross_ai_decide"
    return "cross_ai_run" if state.get("cross_ai_queue") else "begin_waves"


async def cross_ai_decide(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The failure of the external command: retry, skip (the normal executor takes the plan), or abort."""
    from gsd_langgraph.interaction import ask, record

    failure = state["cross_ai_failure"]
    phase = _phase_of(state)
    question = runtime.context.prompts.question("core.execute.cross_ai_failure").to_question(
        {"plan_id": failure["plan_id"], "exit_code": failure["exit_code"], "error": failure["error"]},
        phase=phase.number,
        stage=STAGE,
        data=dict(failure),
    )
    answer = await ask(question, runtime, state)
    update: dict[str, Any] = {"answers": record([question], [answer]), "cross_ai_failure": None}
    if answer.chose("abort"):
        return {**update, **_finish("stopped", "Cross-AI execution aborted; state preserved for resume.")}
    if answer.chose("skip"):
        update["cross_ai_queue"] = list(state.get("cross_ai_queue") or [])[1:]
    return update


def after_cross_ai_decide(state: Mapping[str, Any]) -> str:
    if state.get("status"):
        return END
    return "cross_ai_run" if state.get("cross_ai_queue") else "begin_waves"


# -- waves ------------------------------------------------------------------------------------------
async def between_waves_check(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The pre-wave dependency check of waves 2 and up (``execute-phase-between-wave-reset.md`` 7b).

    For each upcoming plan, its ``must_haves.key_links`` are verified; a link into a file that a plan
    of the current wave still promises is pending, not failed.  Exit 69 (could not look) is a gap too:
    a plan that cannot be read is never treated as wired.
    """
    index = int(state.get("wave_index", 0))
    if index == 0 or state.get("rerun_ids"):
        return {"wiring_rows": []}
    ctx = runtime.context
    tree = _tree(ctx.workspace)
    rows: list[str] = []
    for plan_id in state["waves"][index]:
        plan = state["plans"][plan_id]
        check = await planning_summary.verify_key_links(tree, plan.path)
        if check.exit_code in (0, 66):
            continue
        if check.exit_code == 69:
            rows.append(f"| {plan_id} | could not look | {check.error} |")
            continue
        for link in check.links:
            if not link.verified and not link.pending:
                rows.append(f"| {plan_id} | {link.from_} -> {link.to} | {link.via}: {link.detail} |")
    return {"wiring_rows": rows}


def after_between(state: Mapping[str, Any]) -> str:
    return "wiring_gap" if state.get("wiring_rows") else "start_wave"


async def wiring_gap(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Present the Cross-Plan Wiring Gap rows: investigate and fix before continuing, or continue with cascade risk."""
    from gsd_langgraph.interaction import ask, record

    header = "| Plan | Link | Detail |\n|------|------|--------|"
    question = runtime.context.prompts.question("core.execute.wiring_gap").to_question(
        {"rows": header + "\n" + "\n".join(state["wiring_rows"])},
        phase=phase_number(state),
        stage=STAGE,
        data={"rows": list(state["wiring_rows"])},
    )
    answer = await ask(question, runtime, state)
    update: dict[str, Any] = {"answers": record([question], [answer]), "wiring_rows": []}
    if answer.chose("Investigate and fix before continuing"):
        return {
            **update,
            **_finish("stopped", "Cross-plan wiring gap: investigate and fix before continuing."),
        }
    return update


async def start_wave(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Begin a wave: its plan ids, the overlap check, the per-plan isolation decision, sequential or parallel.

    Two plans of a wave that declare a common file in ``files_modified`` run one at a time (a planning
    defect, warned as upstream warns); so do all plans when the factory does not run in parallel,
    when ``parallelization`` is off, when worktrees are off, or when two plans would run unisolated
    on the main working tree.
    """
    ctx = runtime.context
    config = await ctx.gsd_config()
    tree = _tree(ctx.workspace)
    phase = _phase_of(state)
    index = int(state.get("wave_index", 0))
    rerun = list(state.get("rerun_ids") or [])
    wave_ids = rerun or list(state["waves"][index])
    plans: dict[str, PlanRef] = state["plans"]
    fresh = await planning_plans.index_phase(tree, phase.dir, phase.number)
    ready_now = {r.id for r in fresh.plans if r.ready or r.has_summary}
    for pid in [p for p in wave_ids if p not in ready_now]:
        record = fresh.plan(pid)
        why = ", ".join(record.blocked_by or record.unresolved_dependencies)
        emit(
            runtime,
            "plan_skipped",
            stage=STAGE,
            phase=phase.number,
            message=f"Skipping {pid}: incomplete predecessor {why}",
        )
    wave_ids = [p for p in wave_ids if p in ready_now and not fresh.plan(p).has_summary]
    submodules = await _submodule_paths(ctx.workspace)
    use_worktrees = bool(config.workflow.use_worktrees)
    isolated = {
        pid: plan_uses_isolation(plans[pid], submodules, use_worktrees=use_worktrees) for pid in wave_ids
    }
    overlap = planning_plans.partition_by_file_overlap([(pid, plans[pid].files_modified) for pid in wave_ids])
    has_overlap = len(overlap) > 1
    if has_overlap:
        shared = sorted(
            {
                f
                for a in wave_ids
                for b in wave_ids
                if a < b
                for f in set(plans[a].files_modified) & set(plans[b].files_modified)
            }
        )
        emit(
            runtime,
            "warning",
            stage=STAGE,
            phase=phase.number,
            message=f"⚠ Intra-wave files_modified overlap detected in Wave {index + 1}: plans share {', '.join(shared)}. "
            "Running these plans sequentially to avoid parallel worktree conflicts.",
        )
    unisolated = sum(1 for v in isolated.values() if not v)
    sequential = (
        has_overlap
        or not ctx.workspaces.parallel
        or not config.parallelization_enabled
        or not use_worktrees
        or unisolated > 1
    )
    prior: list[str] = []
    for earlier in state["waves"][:index]:
        for pid in earlier:
            found = await _existing_summary(tree, phase, plans[pid])
            if found:
                prior.append(found)
    if len(wave_ids) and not rerun:
        emit(
            runtime,
            "wave_start",
            stage=STAGE,
            phase=phase.number,
            message=f"[checkpoint] phase {phase.number} wave {index + 1}/{len(state['waves'])} starting, {len(wave_ids)} plan(s), "
            f"{len(state.get('results') or {})}/{len(plans)} plans done",
            sequential=sequential,
        )
    return {
        "wave_ids": wave_ids,
        "isolated": isolated,
        "sequential": sequential,
        "seq_index": 0,
        "rerun_ids": [],
        "conflicts": {},
        "wave_failed": False,
        "gate_ok": True,
        "fix_rounds": 0,
        "spot_failures": {},
        "failure_output": "",
        "hook_failure": "",
        "prior_summaries": prior,
    }


def _plan_input(state: Mapping[str, Any], plan_id: str, *, sequential: bool) -> dict[str, Any]:
    return {
        "phase": _phase_of(state),
        "plan": state["plans"][plan_id],
        "workspace_key": plan_id,
        "isolated": bool((state.get("isolated") or {}).get(plan_id, True)),
        "sequential": sequential,
        "contributions": dict(state.get("contributions") or {}),
        "mode": state.get("mode"),
        "tdd": bool(state.get("tdd")),
        "prior_summaries": list(state.get("prior_summaries") or []),
    }


def dispatch_wave(state: Mapping[str, Any]) -> list[Send] | str:
    """Parallel: one ``Send`` per plan, each carrying only the plan and its ``workspace_key``; sequential: one at a time."""
    if not state.get("wave_ids"):
        return "next_wave"
    if state.get("sequential"):
        return "seq_run"
    return [Send("run_plan", _plan_input(state, pid, sequential=False)) for pid in state["wave_ids"]]


def _outcome_of(out: Any, plan_id: str) -> PlanOutcome:
    if isinstance(out, Mapping):
        found = out.get("outcome")
        if isinstance(found, PlanOutcome):
            return found
        if isinstance(found, Mapping):
            return PlanOutcome.model_validate(dict(found))
        status = str(out.get("status") or "failed")
        return PlanOutcome(
            plan_id=str(out.get("plan_id") or plan_id),
            status=status if status in ("complete", "checkpoint_declined", "failed", "skipped") else "failed",  # type: ignore[arg-type]
            summary_path=out.get("summary_path"),
            deviations=list(out.get("deviations") or []),
            self_check=str(out.get("self_check") or "not_found"),
        )
    return PlanOutcome(plan_id=plan_id, status="failed", note="the plan graph returned nothing")


def _answers_of(out: Any) -> list[Any]:
    """The questions a plan's run asked (its ``answers`` channel), for the phase's own record."""
    return list(out.get("answers") or []) if isinstance(out, Mapping) else []


def make_run_plan(
    plan_graph: Any,
) -> Callable[[Mapping[str, Any], Runtime[GSDContext]], Awaitable[dict[str, Any]]]:
    """The node run by one ``Send`` task: the execute-plan graph on the plan carried by the argument."""

    async def run_plan(arg: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
        plan = arg["plan"]
        out = await plan_graph.ainvoke(dict(arg), context=runtime.context)
        return {"results": {plan.id: _outcome_of(out, plan.id)}, "answers": _answers_of(out)}

    return run_plan


def make_seq_run(
    plan_graph: Any,
) -> Callable[[Mapping[str, Any], Runtime[GSDContext]], Awaitable[dict[str, Any]]]:
    """The node of the sequential loop: the next plan of the wave, run alone."""

    async def seq_run(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
        index = int(state.get("seq_index", 0))
        plan_id = state["wave_ids"][index]
        out = await plan_graph.ainvoke(_plan_input(state, plan_id, sequential=True), context=runtime.context)
        return {
            "results": {plan_id: _outcome_of(out, plan_id)},
            "answers": _answers_of(out),
            "seq_index": index + 1,
        }

    return seq_run


async def seq_merge(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """After a sequential plan that ran isolated: merge its work now, so the next plan forks from it."""
    index = int(state.get("seq_index", 0)) - 1
    plan_id = state["wave_ids"][index]
    outcome = (state.get("results") or {}).get(plan_id)
    if (
        outcome is None
        or outcome.status != "complete"
        or not (state.get("isolated") or {}).get(plan_id, True)
    ):
        return {}
    ctx = runtime.context
    report = await ctx.workspaces.integrate(ctx.workspace, [plan_id])
    return {"conflicts": dict(report.conflicts)} if report.conflicts else {}


def after_seq(state: Mapping[str, Any]) -> str:
    if state.get("conflicts"):
        return "resolve_integration"
    return "seq_run" if int(state.get("seq_index", 0)) < len(state["wave_ids"]) else "integrate_wave"


async def integrate_wave(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Merge the wave's isolated work into the project, by keys in plan order (idempotent).

    A conflict is reported, never resolved here: the question of :func:`resolve_integration` follows.
    """
    ctx = runtime.context
    results: Mapping[str, PlanOutcome] = state.get("results") or {}
    keys = [
        pid
        for pid in state["wave_ids"]
        if (state.get("isolated") or {}).get(pid, True)
        and results.get(pid) is not None
        and results[pid].status == "complete"
    ]
    if not keys:
        return {"conflicts": {}}
    report = await ctx.workspaces.integrate(ctx.workspace, keys)
    emit(
        runtime,
        "integrate",
        stage=STAGE,
        phase=phase_number(state),
        message=f"merged {', '.join(report.merged) or '-'}; already merged {', '.join(report.already_merged) or '-'}",
        conflicts=dict(report.conflicts),
    )
    conflicts = dict(report.conflicts)
    for pid in report.pending:
        conflicts.setdefault(pid, "not merged: it follows a conflicting plan in the merge order")
    return {"conflicts": conflicts}


def after_integrate(state: Mapping[str, Any]) -> str:
    return "resolve_integration" if state.get("conflicts") else "run_wave_hooks"


async def resolve_integration(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """An integration conflict: re-attempt in fresh worktrees, leave the rejected worktrees unmerged, or stop.

    The worktree-isolation contract holds through recovery (worktree-recovery-policy.md): the default is
    a safe halt and no option edits the primary checkout.
    """
    from gsd_langgraph.interaction import ask, record

    ctx = runtime.context
    conflicts: dict[str, str] = dict(state["conflicts"])
    spec = ctx.prompts.question("core.execute.integration")
    options = list(spec.options)
    if int(state.get("integration_retries", 0)) >= MAX_INTEGRATION_RETRIES:
        options = [(label, desc) for label, desc in options if not label.startswith("Re-attempt")]
    question = spec.to_question(
        {
            "wave": int(state.get("wave_index", 0)) + 1,
            "conflicts": "\n".join(f"{k}: {v}" for k, v in conflicts.items()),
        },
        phase=phase_number(state),
        stage=STAGE,
        options=options,
        data={"conflicts": conflicts},
    )
    answer = await ask(question, runtime, state)
    update: dict[str, Any] = {"answers": record([question], [answer]), "conflicts": {}}
    if answer.chose("Stop"):
        return {
            **update,
            **_finish("stopped", "Worktree merge conflicts: stopped; the worktrees are left in place."),
        }
    if answer.chose("Re-attempt in a fresh, narrowly-scoped worktree"):
        for pid in conflicts:
            await ctx.workspaces.discard(ctx.workspace, pid)
        update["results"] = {
            pid: PlanOutcome(plan_id=pid, status="failed", note="re-attempt after a merge conflict")
            for pid in conflicts
        }
        update["rerun_ids"] = list(conflicts)
        update["integration_retries"] = int(state.get("integration_retries", 0)) + 1
        return update
    update["results"] = {
        pid: PlanOutcome(plan_id=pid, status="failed", note=f"not merged: {why}")
        for pid, why in conflicts.items()
    }
    return update


def after_resolve_integration(state: Mapping[str, Any]) -> str:
    if state.get("status"):
        return END
    return "start_wave" if state.get("rerun_ids") else "run_wave_hooks"


async def run_wave_hooks(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 5: the pre-commit hooks of the project, once after the merge, when ``workflow.worktree_skip_hooks`` opted out of per-commit hooks."""
    ctx = runtime.context
    config = await ctx.gsd_config()
    reset = {"hook_failure": "", "fix_kind": "", "wave_failed": False}
    if not config.get("workflow.worktree_skip_hooks", False):
        return reset
    ws = ctx.workspace
    if not await _git_available(ws):
        return reset
    dirty = (await ws.run("git status --porcelain")).stdout.strip()
    stash = f"gsd-post-wave-hook-{phase_number(state)}"
    stashed = bool(dirty) and (await ws.run(f"git stash push -u -m {stash}")).exit_code == 0
    result = await ws.run("git hook run pre-commit", timeout=ctx.limits.command_timeout)
    if stashed:
        await ws.run("git stash pop")
    if result.exit_code != 0:
        return {**reset, "hook_failure": (result.stdout + result.stderr).strip() or "pre-commit hooks failed"}
    return reset


def after_wave_hooks(state: Mapping[str, Any]) -> str:
    return "wave_hooks_ask" if state.get("hook_failure") else "post_merge_gate"


async def wave_hooks_ask(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Pre-commit hooks failed after the merge: fix the hook issues now, or continue to the next wave."""
    from gsd_langgraph.interaction import ask, record

    question = runtime.context.prompts.question("core.execute.hooks_failed").to_question(
        {"output": state["hook_failure"]},
        phase=phase_number(state),
        stage=STAGE,
        data={"output": state["hook_failure"]},
    )
    answer = await ask(question, runtime, state)
    update: dict[str, Any] = {"answers": record([question], [answer])}
    if answer.chose("Fix hook issues now") and int(state.get("fix_rounds", 0)) < MAX_FIX_ROUNDS:
        update.update({"fix_kind": "hooks", "failure_output": state["hook_failure"], "wave_failed": True})
    else:
        update["hook_failure"] = ""
    return update


def after_hooks_ask(state: Mapping[str, Any]) -> str:
    return (
        "fix_post_merge"
        if state.get("fix_kind") == "hooks" and state.get("wave_failed")
        else "post_merge_gate"
    )


async def run_post_merge_gate(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The post-merge build and test gate (``post-merge-gate.md``): build, then tests, bounded at 300 and 600 seconds.

    A failure counts in ``failures`` (the cumulative tally across waves); a timeout is reported and
    non-blocking but is inconclusive: the tracking update is skipped, as upstream skips it.
    """
    ctx = runtime.context
    config = await ctx.gsd_config()
    result = await post_merge_gate(ctx.workspace, config)
    for run in result.runs:
        if run.message:
            emit(runtime, "post_merge_gate", stage=STAGE, phase=phase_number(state), message=run.message)
    timed_out = any(r.timed_out for r in result.runs)
    output = "\n".join(
        f"$ {r.command}\n{r.output.strip()}"
        for r in result.runs
        if r.command and r.failed and r.output.strip()
    )
    first_lines = "\n".join(output.splitlines()[:10]) if output else ""
    return {
        "wave_failed": result.failed,
        "gate_ok": not result.failed and not timed_out,
        "failure_output": first_lines,
        "failures": int(state.get("failures", 0)) + result.failures,
        "fix_kind": "",
    }


def after_post_merge(state: Mapping[str, Any]) -> str:
    return "post_merge_decision" if state.get("wave_failed") else "track_wave"


async def post_merge_decision(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 5.8: after a failed gate, fix now (recommended) or continue; the second and later failures strongly recommend fixing."""
    from gsd_langgraph.interaction import ask, record

    failures = int(state.get("failures", 0))
    spec = runtime.context.prompts.question("core.execute.post_merge_failure")
    options = list(spec.options)
    if int(state.get("fix_rounds", 0)) >= MAX_FIX_ROUNDS:
        options = [(label, desc) for label, desc in options if not label.startswith("Fix now")]
    note = (
        'Note: more than one failure has accumulated, so "Fix now" is strongly recommended — compounding '
        "failures across multiple waves become exponentially harder to diagnose."
        if failures > 1
        else ""
    )
    question = spec.to_question(
        {
            "failure_count": failures,
            "wave": int(state.get("wave_index", 0)) + 1,
            "failed": "some",
            "failure_output": state.get("failure_output", ""),
            "compounding_note": note,
        },
        phase=phase_number(state),
        stage=STAGE,
        options=options,
        data={"failures": failures, "output": state.get("failure_output", "")},
    )
    answer = await ask(question, runtime, state)
    update: dict[str, Any] = {"answers": record([question], [answer])}
    update["fix_kind"] = "tests" if answer.chose("Fix now (recommended)") else ""
    return update


def after_decision(state: Mapping[str, Any]) -> str:
    return "fix_post_merge" if state.get("fix_kind") else "track_wave"


FIX_ROLE = "core/workflows/execute-phase/detail/post-merge-fix"
FIX_SPEC = AgentSpec(role=FIX_ROLE, result=None, tools=["Read", "Write", "Edit", "Bash", "Grep", "Glob"])


async def fix_post_merge(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """'Fix now': one agent run on the merged project, then the gate runs again.

    The role's text is the instruction of step 5.8; its task is the glue line and the failing output.
    """
    ctx = runtime.context
    glue = ctx.prompts.data("glue/execute")
    wave = int(state.get("wave_index", 0)) + 1
    task = "\n\n".join(
        [
            glue["inputs_intro"]["text"],
            f"<wave>{wave}</wave>",
            f"<failure_output>\n{state.get('failure_output', '')}\n</failure_output>",
        ]
    )
    result = await run_agent(
        FIX_SPEC, task, runtime, workspace=ctx.workspace, state=state, stage=STAGE, phase=phase_number(state)
    )
    emit(runtime, "post_merge_fix", stage=STAGE, phase=phase_number(state), message=type(result).__name__)
    return {"fix_rounds": int(state.get("fix_rounds", 0)) + 1}


def after_fix(state: Mapping[str, Any]) -> str:
    return "run_wave_hooks" if state.get("fix_kind") == "hooks" else "post_merge_gate"


async def track_wave(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 5.7: the roadmap's plan progress and its commit, only when the gate passed (a failed or timed-out gate leaves plans in progress)."""
    ctx = runtime.context
    if not state.get("gate_ok", True):
        emit(
            runtime,
            "tracking_skipped",
            stage=STAGE,
            phase=phase_number(state),
            message="⚠ Skipping tracking update — the post-merge gate failed or was inconclusive. Plans remain in-progress until tests pass.",
        )
        return {}
    ws = ctx.workspace
    tree = _tree(ws)
    phase = _phase_of(state)
    roadmap = await tree.read_planning("ROADMAP.md")
    if roadmap is None:
        return {}
    scan = await planning_plans.scan_phase_plans(tree, phase.dir)
    updated = planning_roadmap.update_plan_progress(
        roadmap, phase.number, scan.summary_count, scan.plan_count
    )
    paths: list[str] = []
    if updated != roadmap:
        await tree.write(tree.path("ROADMAP.md"), updated)
        paths.append(tree.path("ROADMAP.md"))
    if paths:
        paths.append(tree.path("STATE.md"))
        await _commit_planning(
            runtime,
            ws,
            paths,
            f"docs(phase-{phase.number}): update tracking after wave {int(state.get('wave_index', 0)) + 1}",
        )
    return {}


async def spot_check_wave(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 6: spot-check every claim of the wave before reporting it complete.

    For each SUMMARY: its first two key files exist, the plan's commits are on this branch (exit 69,
    could not look, fails the check and is never "no commits yet"), no ``Self-Check: FAILED``.  A plan
    that did not complete is a failure with its reason.
    """
    ctx = runtime.context
    tree = _tree(ctx.workspace)
    phase = _phase_of(state)
    results: Mapping[str, PlanOutcome] = state.get("results") or {}
    failures: dict[str, str] = {}
    for pid in state["wave_ids"]:
        outcome = results.get(pid)
        plan = state["plans"][pid]
        if outcome is None:
            failures[pid] = "no result"
            continue
        if outcome.status in ("skipped",):
            continue
        if outcome.status != "complete":
            failures[pid] = outcome.note or outcome.status
            continue
        reasons: list[str] = []
        summary = await _existing_summary(tree, phase, plan)
        if summary is None:
            reasons.append("no SUMMARY.md on the project after the merge")
        else:
            verified = await planning_summary.verify_summary(tree, summary, check_commits=False)
            if verified.files_missing:
                reasons.append("key files missing: " + ", ".join(verified.files_missing))
            if verified.self_check == "failed":
                reasons.append("## Self-Check: FAILED")
        commits = await plan_commits(ctx.workspace, pid)
        if commits is not None and not commits:
            reasons.append("no commit of the plan on this branch")
        if reasons:
            failures[pid] = "; ".join(reasons)
    done = sum(1 for o in results.values() if o.status == "complete")
    emit(
        runtime,
        "wave_end",
        stage=STAGE,
        phase=phase.number,
        message=f"[checkpoint] phase {phase.number} wave {int(state.get('wave_index', 0)) + 1}/{len(state['waves'])} complete, "
        f"{done}/{len(state['plans'])} plans done ({len(state['wave_ids']) - len(failures)}/{len(state['wave_ids'])} ok)",
    )
    return {"spot_failures": failures}


def after_spot_check(state: Mapping[str, Any]) -> str:
    return "resolve_spot_check" if state.get("spot_failures") else "next_wave"


async def resolve_spot_check(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """A failed spot-check: "Retry plan?" or "Continue with remaining waves?" per failed plan (one interrupt).

    A plan the person chose to stop (``stop`` on its outcome) ends the run after this wave.  When every
    plan of the wave failed the cause is systemic and the run stops with a report.
    """
    from gsd_langgraph.interaction import ask_many, record

    ctx = runtime.context
    failures: dict[str, str] = dict(state["spot_failures"])
    results: Mapping[str, PlanOutcome] = state.get("results") or {}
    spec = ctx.prompts.question("core.execute.spot_check_failed")
    attempts = dict(state.get("spot_attempts") or {})
    ids = list(failures)
    questions = [
        spec.to_question(
            {"plan_id": pid, "reasons": failures[pid]},
            phase=phase_number(state),
            stage=STAGE,
            options=[
                o
                for o in spec.options
                if o[0] != "Retry plan" or attempts.get(pid, 0) < MAX_EXECUTOR_ATTEMPTS
            ],
            data={"plan": pid, "reasons": failures[pid]},
        )
        for pid in ids
        if not results.get(pid, PlanOutcome(plan_id=pid, status="failed")).stop
    ]
    stopped = [pid for pid in ids if results.get(pid) is not None and results[pid].stop]
    update: dict[str, Any] = {}
    if stopped:
        return _finish("stopped", f"Stopped at plan(s) {', '.join(stopped)} as requested.")
    answers = await ask_many(questions, runtime, state)
    update["answers"] = record(questions, answers)
    retry = [pid for pid, a in zip(ids, answers, strict=True) if a.chose("Retry plan")]
    if retry:
        update["rerun_ids"] = retry
        for pid in retry:
            attempts[pid] = attempts.get(pid, 0) + 1
        update["spot_attempts"] = attempts
        update["spot_failures"] = {}
        return update
    if len(failures) == len(state["wave_ids"]) and all(
        results.get(pid) is not None and results[pid].status == "failed" for pid in ids
    ):
        return {
            **update,
            **_finish(
                "stopped", "All plans in the wave failed: a systemic issue; stopped for investigation."
            ),
        }
    return update


def after_resolve_spot(state: Mapping[str, Any]) -> str:
    if state.get("status"):
        return END
    return "start_wave" if state.get("rerun_ids") else "next_wave"


async def next_wave(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Proceed to the next wave."""
    return {
        "wave_index": int(state.get("wave_index", 0)) + 1,
        "waves_done": int(state.get("waves_done", 0)) + 1,
    }


def after_next_wave(state: Mapping[str, Any]) -> str:
    return "between_waves" if int(state.get("wave_index", 0)) < len(state["waves"]) else "aggregate_results"


# -- interactive mode -------------------------------------------------------------------------------
async def interactive_pick(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Interactive mode (``--interactive``): plans one by one, inline, with the menu execute / review first / skip / stop."""
    from gsd_langgraph.interaction import ask, record

    ctx = runtime.context
    phase = _phase_of(state)
    queue = state.get("interactive_queue")
    plans: dict[str, PlanRef] = state["plans"]
    if queue is None:
        queue = [pid for wave in state["waves"] for pid in wave]
    index = int(state.get("interactive_index", 0))
    if index >= len(queue):
        return {"interactive_queue": queue, "interactive_pick": "done"}
    plan = plans[queue[index]]
    tree = _tree(ctx.workspace)
    text = await tree.read(plan.path) or ""
    objective = re.sub(r"</?objective>", "", _element(text, "objective")).strip() or "(none)"
    question = ctx.prompts.question("core.execute.interactive_plan").to_question(
        {
            "plan_id": plan.id,
            "plan_name": extract_frontmatter(text).get("name") or plan.id,
            "objective": objective,
            "task_count": len(re.findall(r"^\s*<task[\s>]", text, re.M)),
        },
        phase=phase.number,
        stage=STAGE,
        data={"plan": plan.id},
    )
    answer = await ask(question, runtime, state)
    choice = "execute"
    for label in ("Execute", "Review first", "Skip", "Stop"):
        if answer.chose(label):
            choice = label.lower().replace(" ", "_")
    return {"interactive_queue": queue, "interactive_pick": choice, "answers": record([question], [answer])}


def after_pick(state: Mapping[str, Any]) -> str:
    return {
        "execute": "interactive_run",
        "review_first": "interactive_review",
        "skip": "interactive_next",
        "stop": "interactive_stop",
        "done": "aggregate_results",
    }[state["interactive_pick"]]


async def interactive_review(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Review first: show the full plan file, ask again (Execute, Modify, Skip)."""
    from gsd_langgraph.interaction import ask, record

    plan = state["plans"][state["interactive_queue"][int(state.get("interactive_index", 0))]]
    text = await _tree(runtime.context.workspace).read(plan.path) or ""
    question = runtime.context.prompts.question("core.execute.interactive_review").to_question(
        {"plan_text": text}, phase=phase_number(state), stage=STAGE, data={"plan": plan.id}
    )
    answer = await ask(question, runtime, state)
    pick = "execute"
    if answer.chose("Skip"):
        pick = "skip"
    elif answer.chose("Modify"):
        pick = "stop"
    return {"interactive_pick": pick, "answers": record([question], [answer])}


def after_review(state: Mapping[str, Any]) -> str:
    return {"execute": "interactive_run", "skip": "interactive_next", "stop": "interactive_stop"}[
        state["interactive_pick"]
    ]


def make_interactive_run(
    plan_graph: Any,
) -> Callable[[Mapping[str, Any], Runtime[GSDContext]], Awaitable[dict[str, Any]]]:
    """Run the picked plan inline: the plan graph in the shared workspace, no isolation."""

    async def interactive_run(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
        plan_id = state["interactive_queue"][int(state.get("interactive_index", 0))]
        arg = _plan_input({**state, "isolated": {plan_id: False}}, plan_id, sequential=True)
        out = await plan_graph.ainvoke(arg, context=runtime.context)
        return {
            "results": {plan_id: _outcome_of(out, plan_id)},
            "answers": _answers_of(out),
            "interactive_index": int(state.get("interactive_index", 0)) + 1,
        }

    return interactive_run


async def interactive_next(state: Mapping[str, Any]) -> dict[str, Any]:
    """A skipped plan: on to the next one."""
    return {"interactive_index": int(state.get("interactive_index", 0)) + 1}


async def interactive_stop(state: Mapping[str, Any]) -> dict[str, Any]:
    """Stop (end execution, save progress)."""
    return _finish("stopped", "Execution stopped by the person; progress is saved.")


# -- the end of the phase ---------------------------------------------------------------------------
async def aggregate_results(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """After all waves: the aggregate, and the partial-wave stop.

    With a wave filter that leaves incomplete plans anywhere in the phase, the run stops here:
    phase-level verification and completion are intentionally skipped.
    """
    ctx = runtime.context
    tree = _tree(ctx.workspace)
    phase = _phase_of(state)
    results: Mapping[str, PlanOutcome] = state.get("results") or {}
    done = [r for r in results.values() if r.status == "complete"]
    emit(
        runtime,
        "aggregate",
        stage=STAGE,
        phase=phase.number,
        message=f"## Phase {phase.number}: {phase.name} Execution Complete — Waves: {len(state.get('waves') or [])} | Plans: {len(done)}/{len(state.get('plans') or {})} complete",
        deviations=[d for r in results.values() for d in r.deviations],
    )
    if state.get("wave") is not None:
        index = await planning_plans.index_phase(tree, phase.dir, phase.number)
        remaining = [
            r for r in index.plans if not r.has_summary and (not state.get("gaps_only") or r.gap_closure)
        ]
        if remaining:
            return _finish(
                "partial",
                f"Wave {state['wave']} Complete. Selected wave finished successfully. This phase still has incomplete plans "
                f"({', '.join(r.id for r in remaining)}), so phase-level verification and completion were intentionally skipped.",
            )
    return {}


def after_aggregate(state: Mapping[str, Any]) -> str:
    return END if state.get("status") else "verify_phase"


def _core_factory(name: str, store: Any = None) -> Callable[[], Any]:
    """A builder of the ``gsd_langgraph.core`` factory ``name`` (imported when first built: the stages import each other)."""

    def build() -> Any:
        import importlib

        return getattr(importlib.import_module("gsd_langgraph.core"), name)(store=store)

    return build


def make_verify_phase(
    override: Any, store: Any = None
) -> Callable[[Mapping[str, Any], Runtime[GSDContext]], Awaitable[dict[str, Any]]]:
    """Verify the phase goal: the verify graph, which runs the shared verification step in its order.

    The graph is built once, on first use, through ``gsd_langgraph.core`` with the factory's ``store``
    (a stub is mounted through :class:`ExecuteOverrides`).  A status outside the closed set, or a verification read error, is
    reported with the report's ``next_action``, never as "no results".
    """

    verify_graph = lazy_graph(override, _core_factory("build_verify_graph", store))

    async def verify_phase(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
        ctx = runtime.context
        tree = _tree(ctx.workspace)
        phase = _phase_of(state)
        graph = verify_graph()
        try:
            before = await read_verification_status(tree, phase.dir, phase_number=phase.number)
            re_verification = before.status in ("passed", "gaps_found", "human_needed")
            out = await graph.ainvoke({"phase": phase, "re_verification": re_verification}, context=ctx)
        except VerificationStatusError as error:
            return _finish("blocked", f"verification status failed: {error}")
        verify = dict(out) if isinstance(out, Mapping) else {}
        return {"verify": verify, "verification_path": verify.get("verification_path")}

    return verify_phase


verify_phase = make_verify_phase(None)
"""The verify node with the lazily built verify graph (the factory passes its override to :func:`make_verify_phase`)."""


def after_verify(state: Mapping[str, Any]) -> str:
    if state.get("status"):
        return END
    status = (state.get("verify") or {}).get("status")
    return {
        "passed": "complete_phase_node",
        "human_needed": "persist_human_items",
        "gaps_found": "revert_requirements",
    }.get(str(status), "verify_blocked")


async def verify_blocked(state: Mapping[str, Any]) -> dict[str, Any]:
    """A status outside the closed set: reported with the report's ``next_action`` and ``next_command``."""
    verify = state.get("verify") or {}
    detail = str(verify.get("next_action") or "")
    status = verify.get("status")
    return _finish("blocked", f"Verification status {status!r}: {detail}".strip())


async def persist_human_items(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """``human_needed``: merge the human verification items into ``NN-UAT.md``, never reset (#5845).

    A UAT file that holds recorded results is merged in place: recorded results stay, items already
    present are left, new ones are appended as pending, the summary is recomputed.  Nothing to append,
    nothing written and nothing committed.
    """
    ctx = runtime.context
    ws = ctx.workspace
    tree = _tree(ws)
    phase = _phase_of(state)
    verify = state.get("verify") or {}
    items = [
        {"description": str(i.get("description", "")), "expected": str(i.get("expected", ""))}
        if isinstance(i, Mapping)
        else {"description": str(i), "expected": ""}
        for i in verify.get("human_items") or []
    ]
    uat = f"{phase.dir}/{phase.number}-UAT.md"
    existing = await tree.read(uat)
    text, changed = planning_uat.merge_human_items(
        existing,
        items,
        phase_label=f"{phase.number}-{phase.slug or phase.name}",
        source=f"{phase.number}-VERIFICATION.md",
        now=_now(),
    )
    if changed:
        await tree.write(uat, text)
        await _commit_planning(
            runtime, ws, [uat], f"test({phase.number}): persist human verification items as UAT"
        )
    emit(
        runtime,
        "human_needed",
        stage=STAGE,
        phase=phase.number,
        message=f"## ◷ Phase {phase.number}: {phase.name} — Human Verification Needed. Tests saved to {phase.number}-UAT.md.",
        items=items,
    )
    return _finish(
        "human_needed",
        f"{len(items)} item(s) require human testing; tests saved to {uat}",
        verification_path=state.get("verification_path"),
    )


async def revert_requirements(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """``gaps_found``: revert this phase's own requirement ids out of ``Complete`` (#2388) and commit."""
    ctx = runtime.context
    ws = ctx.workspace
    tree = _tree(ws)
    phase = _phase_of(state)
    roadmap = await tree.read_planning("ROADMAP.md") or ""
    section = (
        planning_roadmap.get_roadmap_phase_section(
            planning_roadmap.current_milestone_scope(roadmap, None), phase.number
        )
        or ""
    )
    line = planning_roadmap.extract_phase_field_multiline(section, "Requirements") if section else None
    ids = [i for i in planning_roadmap.cited_req_ids(line) if i.upper() != "TBD"] if line else []
    req_path = tree.path("REQUIREMENTS.md")
    requirements = await tree.read(req_path)
    if ids and requirements is not None:
        reverted = revert_phase_requirements(requirements, ids)
        if reverted.content != requirements:
            await tree.write(req_path, reverted.content)
            await _commit_planning(
                runtime,
                ws,
                [req_path],
                f"docs(phase-{phase.number}): revert premature Complete requirements after gaps found",
            )
    emit(
        runtime,
        "gaps_found",
        stage=STAGE,
        phase=phase.number,
        message=f"## ⚠ Phase {phase.number}: {phase.name} — Gaps Found",
    )
    gaps = (state.get("verify") or {}).get("gaps")
    return _finish(
        "gaps_found", f"{len(gaps or [])} gap(s) found", verification_path=state.get("verification_path")
    )


async def complete_phase_node(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """``update_roadmap``: mark the phase complete (roadmap, state, requirements traceability) and commit the tracking files."""
    ctx = runtime.context
    ws = ctx.workspace
    tree = _tree(ws)
    phase = _phase_of(state)
    try:
        done = await planning_phase.complete_phase(tree, phase.number)
    except planning_phase.PhaseCompleteRefused as refused:
        return _finish("blocked", str(refused), verification_path=state.get("verification_path"))
    if done.warnings:
        emit(
            runtime,
            "warnings",
            stage=STAGE,
            phase=phase.number,
            message=f"## Phase {phase.number} marked complete with {len(done.warnings)} warnings",
            warnings=done.warnings,
        )
    files = [tree.path("ROADMAP.md"), tree.path("STATE.md"), tree.path("REQUIREMENTS.md")]
    files += [
        f"{phase.dir}/{n}"
        for n in await tree.files(phase.dir)
        if n.endswith("-VERIFICATION.md") or n == "VERIFICATION.md"
    ]
    await _commit_planning(runtime, ws, files, f"docs(phase-{phase.number}): complete phase execution")
    return {"next_phase": done.next_phase}


async def copy_learnings(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """``auto_copy_learnings`` (when ``features.global_learnings`` is on): copy the phase's learnings to the global store.

    The extraction of the learnings is the ``extract-learnings`` stage of the milestone package; only
    the copy is done here.  Neither ever blocks the phase.
    """
    ctx = runtime.context
    config = await ctx.gsd_config()
    if not config.get("features.global_learnings", False):
        return {}
    try:
        from gsd_langgraph.planning.cli import run_in_process

        result = await run_in_process(["query", "learnings.copy"], ctx.workspace)
        if result.exit_code != 0:
            emit(
                runtime,
                "warning",
                stage=STAGE,
                phase=phase_number(state),
                message="⚠ Learnings copy failed — continuing",
            )
    except Exception:
        emit(
            runtime,
            "warning",
            stage=STAGE,
            phase=phase_number(state),
            message="⚠ Learnings copy failed — continuing",
        )
    return {}


def _norm_phase(num: str) -> str:
    return re.sub(r"^0*(?=\d)", "", num.replace('"', ""))


async def close_phase_todos(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Auto-close todos whose ``resolves_phase`` matches this phase (#2433): move them to the completed directory."""
    ctx = runtime.context
    ws = ctx.workspace
    tree = _tree(ws)
    phase = _phase_of(state)
    pending = tree.path("todos", "pending")
    completed = tree.path("todos", "completed")
    closed: list[str] = []
    added: list[str] = []
    removed: list[str] = []
    for name in await tree.files(pending):
        if not name.endswith(".md"):
            continue
        text = await tree.read(f"{pending}/{name}") or ""
        resolves = extract_frontmatter(text).get("resolves_phase")
        if resolves is None or _norm_phase(str(resolves)) != _norm_phase(phase.number):
            continue
        await tree.write(f"{completed}/{name}", text)
        await ws.remove(f"{pending}/{name}")
        closed.append(name)
        added.append(f"{completed}/{name}")
        removed.append(f"{pending}/{name}")
    if closed:
        await _commit_planning(
            runtime,
            ws,
            [*added, tree.path("STATE.md")],
            f"docs(phase-{phase.number}): close {len(closed)} resolved todo(s)",
            removed=removed,
        )
        emit(
            runtime,
            "todos_closed",
            stage=STAGE,
            phase=phase.number,
            message=f"◆ Closed {len(closed)} todo(s) for Phase {phase.number}",
            todos=closed,
        )
    return {}


def after_close_todos(state: Mapping[str, Any]) -> str:
    return "run_transition" if state.get("transition", True) else "execute_done"


async def execute_done(state: Mapping[str, Any]) -> dict[str, Any]:
    """The phase passed verification and is complete."""
    return _finish("passed", "", waves_done=int(state.get("waves_done", 0)))


async def blocked(state: Mapping[str, Any]) -> dict[str, Any]:
    """A blocking gate of a loop point stopped the stage."""
    info = state.get("blocked")
    return _finish("blocked", getattr(info, "message", "") or "blocked by a gate")


def make_run_transition(
    override: Any, store: Any = None
) -> Callable[[Mapping[str, Any], Runtime[GSDContext]], Awaitable[dict[str, Any]]]:
    """``delegate_post_completion_to_transition`` (#1526): the transition graph in post-completion mode (it begins at ``evolve_project``)."""
    transition_graph = lazy_graph(override, _core_factory("build_transition_graph", store))

    async def run_transition(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
        graph = transition_graph()
        out = await graph.ainvoke(
            {"phase": _phase_of(state), "post_completion": True}, context=runtime.context
        )
        next_phase = out.get("next_phase") if isinstance(out, Mapping) else None
        return {"next_phase": next_phase or state.get("next_phase")}

    return run_transition


run_transition = make_run_transition(None)
"""The transition node with the lazily built transition graph."""


# -- the factory ------------------------------------------------------------------------------------
def _paths(state: Mapping[str, Any]) -> Mapping[str, str]:
    phase = state.get("phase")
    directory = getattr(phase, "dir", "") if phase is not None else ""
    return {"phase_dir": directory} if directory else {}


def _route_cross_ai_prepare(state: Mapping[str, Any]) -> str:
    if state.get("status"):
        return END
    return "cross_ai_run" if state.get("cross_ai_queue") else "begin_waves"


def build_execute_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    overrides: ExecuteOverrides | None = None,
    name: str = "gsd_execute",
) -> CompiledStateGraph[ExecuteState, GSDContext, ExecuteInput, ExecuteOutput]:
    """Execute a phase: gates, discovery, waves, integration, the post-merge gate, spot-checks, verification.

    Input :class:`ExecuteInput` (``phase``, ``wave``, ``gaps_only``, ``interactive``, ``cross_ai``,
    ``transition``); output :class:`ExecuteOutput` with ``status`` ``passed``, ``human_needed``,
    ``gaps_found``, ``partial``, ``stopped`` or ``blocked``.  The plans of a wave run in parallel by
    ``Send`` (each child carries its ``workspace_key`` and isolates its workspace itself) when the
    workspace factory runs in parallel and the wave has no ``files_modified`` overlap; otherwise one
    at a time in plan order.  ``checkpointer`` and ``store`` are the caller's (``None`` inherits the
    parent's when mounted); resume with ``durability="sync"`` repeats only the step in flight.

    ``overrides`` replaces a subgraph: ``execute_plan``, ``verify``, ``transition``.  Loop points:
    ``execute:pre``, ``execute:wave:pre``, ``execute:wave:post``; a ``Step(replaces="cross_ai" |
    "post_merge_gate" | "spot_check")`` takes the place of that node.
    """
    ov = overrides or ExecuteOverrides()
    plan_graph = ov.execute_plan if ov.execute_plan is not None else build_execute_plan_graph(store=store)
    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        ExecuteState, context_schema=GSDContext, input_schema=ExecuteInput, output_schema=ExecuteOutput
    )

    def code(node_name: str, fn: Callable[..., Any]) -> None:
        add_code_node(builder, node_name, fn, retry_policy=DEFAULT_CODE_RETRY)

    def plain(node_name: str, fn: Callable[..., Any]) -> None:
        builder.add_node(node_name, fn)

    code("init", init_phase)
    code("scan_gates", scan_gates)
    plain("resolve_gate_questions", resolve_gate_questions)
    code("plan_branching", plan_branching)
    code("discover", discover_plans)
    plain("start_pre", noop)
    code("cross_ai_prepare", replaceable("cross_ai", cross_ai_prepare))
    code("cross_ai_run", cross_ai_run)
    plain("cross_ai_decide", cross_ai_decide)
    plain("begin_waves", noop)
    code("between_waves", between_waves_check)
    plain("wiring_gap", wiring_gap)
    code("start_wave", start_wave)
    plain("dispatch", noop)
    add_agent_node(builder, "run_plan", make_run_plan(plan_graph))
    add_agent_node(builder, "seq_run", make_seq_run(plan_graph))
    code("seq_merge", seq_merge)
    code("integrate_wave", integrate_wave)
    plain("resolve_integration", resolve_integration)
    code("run_wave_hooks", run_wave_hooks)
    plain("wave_hooks_ask", wave_hooks_ask)
    code("post_merge_gate", replaceable("post_merge_gate", run_post_merge_gate))
    plain("post_merge_decision", post_merge_decision)
    add_agent_node(builder, "fix_post_merge", fix_post_merge)
    code("track_wave", track_wave)
    code("spot_check_wave", replaceable("spot_check", spot_check_wave))
    plain("resolve_spot_check", resolve_spot_check)
    code("next_wave", next_wave)
    plain("interactive_pick", interactive_pick)
    plain("interactive_review", interactive_review)
    add_agent_node(builder, "interactive_run", make_interactive_run(plan_graph))
    plain("interactive_next", interactive_next)
    plain("interactive_stop", interactive_stop)
    code("aggregate_results", aggregate_results)
    add_agent_node(builder, "verify_phase", make_verify_phase(ov.verify, store))
    plain("verify_blocked", verify_blocked)
    code("persist_human_items", persist_human_items)
    code("revert_requirements", revert_requirements)
    code("complete_phase_node", complete_phase_node)
    code("copy_learnings", copy_learnings)
    code("close_phase_todos", close_phase_todos)
    add_agent_node(builder, "run_transition", make_run_transition(ov.transition, store))
    plain("execute_done", execute_done)
    plain("blocked", blocked)

    builder.add_edge(START, "init")
    builder.add_conditional_edges("init", _end_or("scan_gates"), ["scan_gates", END])
    builder.add_conditional_edges(
        "scan_gates", _end_or("resolve_gate_questions"), ["resolve_gate_questions", END]
    )
    builder.add_conditional_edges(
        "resolve_gate_questions", _end_or("plan_branching"), ["plan_branching", END]
    )
    builder.add_conditional_edges("plan_branching", _end_or("discover"), ["discover", END])
    builder.add_conditional_edges(
        "discover",
        after_discover,
        ["aggregate_results", "complete_phase_node", "interactive_pick", "start_pre", END],
    )
    add_hook_point(
        builder,
        "execute:pre",
        stage=STAGE,
        source="start_pre",
        next_node="cross_ai_prepare",
        blocked_node="blocked",
        paths=_paths,
    )
    builder.add_conditional_edges(
        "cross_ai_prepare", _route_cross_ai_prepare, ["cross_ai_run", "begin_waves", END]
    )
    builder.add_conditional_edges(
        "cross_ai_run", after_cross_ai, ["cross_ai_decide", "cross_ai_run", "begin_waves", END]
    )
    builder.add_conditional_edges(
        "cross_ai_decide", after_cross_ai_decide, ["cross_ai_run", "begin_waves", END]
    )
    builder.add_conditional_edges(
        "begin_waves",
        lambda state: "between_waves" if state.get("waves") else "aggregate_results",
        ["between_waves", "aggregate_results"],
    )
    builder.add_conditional_edges("between_waves", after_between, ["wiring_gap", "start_wave"])
    builder.add_conditional_edges("wiring_gap", _end_or("start_wave"), ["start_wave", END])
    add_hook_point(
        builder,
        "execute:wave:pre",
        stage=STAGE,
        source="start_wave",
        next_node="dispatch",
        blocked_node="blocked",
        paths=_paths,
    )
    builder.add_conditional_edges("dispatch", dispatch_wave, ["run_plan", "seq_run", "next_wave"])
    builder.add_edge("run_plan", "integrate_wave")
    builder.add_edge("seq_run", "seq_merge")
    builder.add_conditional_edges(
        "seq_merge", after_seq, ["resolve_integration", "seq_run", "integrate_wave"]
    )
    builder.add_conditional_edges(
        "integrate_wave", after_integrate, ["resolve_integration", "run_wave_hooks"]
    )
    builder.add_conditional_edges(
        "resolve_integration", after_resolve_integration, ["start_wave", "run_wave_hooks", END]
    )
    builder.add_conditional_edges("run_wave_hooks", after_wave_hooks, ["wave_hooks_ask", "post_merge_gate"])
    builder.add_conditional_edges("wave_hooks_ask", after_hooks_ask, ["fix_post_merge", "post_merge_gate"])
    builder.add_conditional_edges("post_merge_gate", after_post_merge, ["post_merge_decision", "track_wave"])
    builder.add_conditional_edges("post_merge_decision", after_decision, ["fix_post_merge", "track_wave"])
    builder.add_conditional_edges("fix_post_merge", after_fix, ["run_wave_hooks", "post_merge_gate"])
    add_hook_point(
        builder,
        "execute:wave:post",
        stage=STAGE,
        source="track_wave",
        next_node="spot_check_wave",
        blocked_node="blocked",
        paths=_paths,
    )
    builder.add_conditional_edges("spot_check_wave", after_spot_check, ["resolve_spot_check", "next_wave"])
    builder.add_conditional_edges("resolve_spot_check", after_resolve_spot, ["start_wave", "next_wave", END])
    builder.add_conditional_edges("next_wave", after_next_wave, ["between_waves", "aggregate_results"])
    builder.add_conditional_edges(
        "interactive_pick",
        after_pick,
        [
            "interactive_run",
            "interactive_review",
            "interactive_next",
            "interactive_stop",
            "aggregate_results",
        ],
    )
    builder.add_conditional_edges(
        "interactive_review", after_review, ["interactive_run", "interactive_next", "interactive_stop"]
    )
    builder.add_edge("interactive_run", "interactive_pick")
    builder.add_edge("interactive_next", "interactive_pick")
    builder.add_edge("interactive_stop", END)
    builder.add_conditional_edges("aggregate_results", after_aggregate, ["verify_phase", END])
    builder.add_conditional_edges(
        "verify_phase",
        after_verify,
        ["complete_phase_node", "persist_human_items", "revert_requirements", "verify_blocked", END],
    )
    builder.add_edge("verify_blocked", END)
    builder.add_edge("persist_human_items", END)
    builder.add_edge("revert_requirements", END)
    builder.add_conditional_edges("complete_phase_node", _end_or("copy_learnings"), ["copy_learnings", END])
    builder.add_edge("copy_learnings", "close_phase_todos")
    builder.add_conditional_edges("close_phase_todos", after_close_todos, ["run_transition", "execute_done"])
    builder.add_edge("run_transition", "execute_done")
    builder.add_edge("execute_done", END)
    builder.add_edge("blocked", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


__all__ = [
    "CheckpointReached",
    "CompletedTask",
    "DecisionOption",
    "ExecuteInput",
    "ExecuteOutput",
    "ExecuteOverrides",
    "ExecutePlanOverrides",
    "ExecutePlanInput",
    "ExecutePlanOutput",
    "ExecutorResult",
    "PlanComplete",
    "PlanOutcome",
    "agent_skills_block",
    "assemble_execution_context",
    "build_execute_graph",
    "build_execute_plan_graph",
    "checkpoint_auto_rule",
    "checkpoint_is_blocking_human",
    "completed_tasks_table",
    "continuation_prompt",
    "execution_mode_block",
    "plan_commits",
    "plan_subject_pattern",
    "plan_tdd_applicable",
    "plan_uses_isolation",
    "project_root_pin_block",
    "render_executor_prompt",
    "success_criteria_block",
    "worktree_branch_check_block",
]
