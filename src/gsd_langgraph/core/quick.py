"""The quick paths of the gsd-core edition (graph 17): ``build_quick_graph``, ``build_fast_graph`` and ``build_quick_batch_graph``.

**Quick** (``quick.md``) is a task outside the roadmap, kept in ``.planning/quick/<id>-<slug>/``, with the
method's guarantees: a plan, atomic commits, a SUMMARY, STATE.md's "Quick Tasks Completed" table.  The flags
are upstream's and compose: ``discuss`` (a conversation that locks decisions in ``<id>-CONTEXT.md``),
``research`` (one focused researcher), ``validate`` (the plan checker with at most two iterations, and the
verifier) and ``full`` (all three; also the code review).  Flow: ``load`` → ``ask_description`` → ``init``
(→ ``branch``) → [``research`` and ``discussion``, in the order ``workflow.research_before_questions``
sets] → ``plan:pre`` → ``plan`` (the planner, then with ``validate`` the checker loop, a graph of its own:
:func:`build_plan_check_graph`) → ``executor`` → ``review`` (full mode) → ``verify`` (validate mode) →
``state`` → ``commit``.

**Fast** (``fast.md``) does a trivial task inline in one role, with no plan and no subagent.

**Quick batch** (``quick-batch.md``) runs several quick tasks as a DAG.  One coordinator (this graph) owns
every shared write (the manifest ``.planning/quick-batches/<id>/BATCH.json``, STATE.md, the integration of
isolated work); the leaves (researcher, planner, checker, executor, verifier) return results only.  Items are
planned a dependency layer at a time (each plan's ``depends_on`` and ``files_modified`` recompute the waves),
then executed wave by wave: the items of a wave are ``Send`` tasks that carry only a workspace key, each
executor runs in ``ctx.workspaces.isolate(base, key)``, and ``integrate`` merges the wave in its order.  With
a factory that is not ``parallel`` the items of a wave run one at a time (upstream's ``isolation = none``).
An item whose merge conflicts is ``failed`` and its isolation is kept for diagnosis; an item whose
dependency failed is ``blocked``.

Hook points: ``quick:pre`` and ``quick:post`` (the port's), ``plan:pre`` (its contributions into the role
``planner`` are injected into the planner's prompt, as upstream's step 5 does) and ``execute:post`` (generic
steps; the code review is the stage's own step, run only when the ``code-review`` capability is active).
Departures from the original, each recorded here: the isolation of a Claude Code harness worktree and its
base check are the workspace factory's; the executor's ``CHECKPOINT REACHED`` ends a quick task as
``checkpoint`` (upstream's workflow is silent on it); an empty verification, a failed probe and the model's
limits are routed as upstream routes a missing result.
"""

from __future__ import annotations

import json
import operator
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypedDict

from langgraph.config import get_config
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Send
from pydantic import BaseModel, Field

from gsd_langgraph.agents import AgentLimitReached, AgentSpec, conversation_graph
from gsd_langgraph.context import GSDContext
from gsd_langgraph.core.execute import EXECUTOR_ROLE, CheckpointReached, ExecutorResult
from gsd_langgraph.core.milestone import (
    ORCHESTRATOR,
    Overrides,
    add_any,
    glued_model,
    question,
    quote_args,
    render_inputs,
)
from gsd_langgraph.core.nodes import add_code_node, add_hook_point, agent_node, ask_node, emit, replaceable
from gsd_langgraph.core.plan import CHECKER, PLANNER, RESEARCHER, CheckerResult, RevisionConflict
from gsd_langgraph.core.state import Issue, StageState
from gsd_langgraph.hooks import BlockedInfo
from gsd_langgraph.interaction import Answer, Question
from gsd_langgraph.planning import PlanningTree
from gsd_langgraph.planning.frontmatter import extract_frontmatter
from gsd_langgraph.planning.phase_id import generate_slug
from gsd_langgraph.planning.plans import partition_by_file_overlap
from gsd_langgraph.planning.probes import probe_phase_verify_commands
from gsd_langgraph.planning.state import state_replace_field_with_fallback
from gsd_langgraph.planning.verification import VerificationStatusError, read_verification_status
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.workspace.protocol import GitWorkspace, Workspace

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

_Q = "core.lifecycle"
_WORKFLOW = "core/workflows/quick"
_STEPS = "core/workflows/quick/steps"
_BATCH = "core/workflows/quick-batch/steps"
QUICK_DIR = ".planning/quick"
BATCHES_DIR = ".planning/quick-batches"
MAX_PLAN_CHECKS = 2
"""Upstream's cap of the quick plan-checker loop (``iteration_count`` < 2 revises)."""
_BASE36 = "0123456789abcdefghijklmnopqrstuvwxyz"
_TASK_LINE = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+(.+?)\s*$")


# =============================================================================================================
# helpers
# =============================================================================================================
def base36(value: int, width: int = 3) -> str:
    """``value`` in base 36, zero-padded to ``width`` characters."""
    digits = ""
    while value:
        value, rest = divmod(value, 36)
        digits = _BASE36[rest] + digits
    return digits.rjust(width, "0")


def quick_id_at(moment: datetime, offset: int = 0) -> str:
    """A quick id ``YYMMDD-xxx``: the date and the base-36 two-second block of the day (``offset`` blocks later)."""
    block = (moment.hour * 3600 + moment.minute * 60 + moment.second) // 2 + offset
    return f"{moment:%y%m%d}-{base36(block)}"


def make_slug(description: str) -> str:
    """Lowercase, hyphens, at most 40 characters (the success criteria of ``quick.md``)."""
    return generate_slug(description, 40) or "task"


def quick_dir_of(quick_id: str, slug: str) -> str:
    """``.planning/quick/<id>-<slug>``"""
    return f"{QUICK_DIR}/{quick_id}-{slug}"


async def _skills(runtime: Runtime[GSDContext], agent: str) -> str:
    """``${AGENT_SKILLS_<ROLE>}``: the block ``gsd-tools agent-skills <agent>`` prints (empty when there is none)."""
    try:
        from gsd_langgraph.planning.cli import run_in_process

        result = await run_in_process(["agent-skills", agent], runtime.context.workspace)
    except Exception:  # an absent verb never blocks a spawn
        return ""
    return result.stdout.strip() if result.exit_code == 0 else ""


def _fragments(state: Mapping[str, Any], role: str) -> str:
    return "\n\n".join((state.get("contributions") or {}).get(role, ()))


def _issues_yaml(issues: Sequence[Issue]) -> str:
    return "\n".join(
        "- "
        + json.dumps({k: v for k, v in i.model_dump().items() if v not in (None, "")}, ensure_ascii=False)
        for i in issues
    )


def _blocked(message: str, **data: Any) -> dict[str, Any]:
    return {"status": "blocked", "blocked": BlockedInfo(message=message, data=data)}


async def _submodule_paths(ws: Workspace) -> str:
    if not await ws.exists(".gitmodules"):
        return ""
    result = await ws.run("git config --file .gitmodules --get-regexp '^submodule\\..*\\.path$'")
    return (
        "\n".join(line.split(None, 1)[1] for line in result.stdout.splitlines() if " " in line)
        if result.ok
        else ""
    )


def quick_row(
    quick_id: str | None,
    slug: str,
    description: str,
    date: str,
    commit: str,
    status: str | None,
    ordinal: int = 1,
) -> str:
    """A row of STATE.md's Quick Tasks table (upstream's schema-backed ``quick-tasks-append``).

    The description is escaped (``|`` as ``\\|``, no line breaks), so a pipe in it cannot rag the table.
    """
    cell = re.sub(r"\s+", " ", description).replace("|", "\\|").strip()
    directory = f"[{quick_id}-{slug}](./quick/{quick_id}-{slug}/)" if quick_id else "—"
    columns = [quick_id or str(ordinal), cell, date, commit]
    if status is not None:
        columns.append(status)
    columns.append(directory)
    return "| " + " | ".join(columns) + " |"


def append_quick_row(state_md: str, row: str, with_status: bool) -> str:
    """Append ``row`` to the ``### Quick Tasks Completed`` table, creating the section after ``### Blockers/Concerns``."""
    header = (
        "| # | Description | Date | Commit | Status | Directory |\n|---|-------------|------|--------|--------|-----------|\n"
        if with_status
        else "| # | Description | Date | Commit | Directory |\n|---|-------------|------|--------|-----------|\n"
    )
    match = re.search(r"^### Quick Tasks Completed[^\n]*\n", state_md, re.M)
    if match is None:
        section = f"### Quick Tasks Completed\n\n{header}{row}\n"
        blockers = re.search(r"^### Blockers/Concerns[^\n]*\n", state_md, re.M)
        if blockers is None:
            return state_md.rstrip("\n") + "\n\n" + section
        after = state_md[blockers.end() :]
        nxt = re.search(r"^#{1,3} ", after, re.M)
        at = blockers.end() + (nxt.start() if nxt else len(after))
        return state_md[:at].rstrip("\n") + "\n\n" + section + "\n" + state_md[at:]
    after = state_md[match.end() :]
    lines = after.splitlines(keepends=True)
    end = 0
    in_table = False
    for i, line in enumerate(lines):
        if line.lstrip().startswith("|"):
            in_table = True
            end = i + 1
        elif in_table or (line.strip() and not line.lstrip().startswith("|")):
            break
    if not in_table:
        return state_md[: match.end()] + "\n" + header + row + "\n" + after
    lines.insert(end, row + "\n")
    return state_md[: match.end()] + "".join(lines)


async def record_quick_task(
    tree: PlanningTree,
    *,
    quick_id: str | None,
    slug: str,
    description: str,
    commit: str,
    status: str | None,
    today: str,
) -> bool:
    """Step 7: the Quick Tasks row and the ``Last activity`` line of STATE.md.  False when STATE.md is absent."""
    text = await tree.read_planning("STATE.md")
    if text is None:
        return False
    text = append_quick_row(
        text, quick_row(quick_id, slug, description, today, commit, status), status is not None
    )
    activity = (
        f"{today} - Completed quick task {quick_id}: {description}"
        if quick_id
        else f"{today} - Completed fast task: {description}"
    )
    text = state_replace_field_with_fallback(text, "Last activity", "Last Activity", activity)
    await tree.write(tree.path("STATE.md"), text)
    return True


async def _short_head(ws: Workspace) -> str:
    if not isinstance(ws, GitWorkspace):
        return ""
    result = await ws.run("git rev-parse --short HEAD")
    return result.stdout.strip() if result.ok else ""


async def _commit(ctx: GSDContext, message: str, paths: Sequence[str]) -> str | None:
    """Stage ``paths`` and commit (``.planning/`` excluded when ``commit_docs`` is off); ``None`` without git."""
    ws = ctx.workspace
    if not isinstance(ws, GitWorkspace):
        return None
    files = list(paths)
    if not (await ctx.gsd_config()).effective_commit_docs:
        files = [f for f in files if not f.startswith(".planning/")]
        if not files:
            return None
    files = [f for f in files if await ws.exists(f)]
    return await ws.commit(message, files) if files else None


# =============================================================================================================
# the plan-check graph: the planner, and with validate the checker loop (steps 5 and 5.5)
# =============================================================================================================
class PlanCheckInput(TypedDict, total=False):
    """Input of :func:`build_plan_check_graph`: one item's planning (a quick task, or an item of a batch)."""

    kind: Literal["quick", "batch"]
    quick_id: str
    quick_dir: str
    description: str
    validate_mode: bool
    discuss_mode: bool
    research_mode: bool
    state_path: str
    project_path: str
    catalog: str
    contributions: dict[str, list[str]]
    batch_id: str


class PlanCheckOutput(TypedDict, total=False):
    """Output of :func:`build_plan_check_graph`."""

    status: Literal["planned", "failed", "aborted"]
    plan_path: str | None
    reason: str | None
    iterations: int


class PlanCheckState(PlanCheckInput, total=False):
    """State of :func:`build_plan_check_graph`."""

    planner: Any
    checker: Any
    iteration: int
    conflicts: int
    last_conflict: str | None
    resolution: str
    probe: str
    status: str
    plan_path: str | None
    reason: str | None
    iterations: int
    decision: str


def _tmpl(state: Mapping[str, Any], quick: str, batch: str) -> str:
    return quick if state.get("kind", "quick") == "quick" else batch


def _dir_key(state: Mapping[str, Any]) -> str:
    return "quick_dir" if state.get("kind", "quick") == "quick" else "item_dir"


def build_plan_check_graph(
    *, checkpointer: Any = None, overrides: Overrides | None = None, name: str = "gsd_quick_plan_check"
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """The planner and its checker loop for one item: ``plan`` → ``exists`` → [``probe`` → ``check`` → route → ``revise``] → END.

    ``status`` is ``planned`` (the plan is on disk and passed the check, or the person chose Force proceed),
    ``failed`` (no plan was written, or the item's plan check ended unresolved: batch items only) or ``aborted``
    (the person chose Abort).  The loop is upstream's: at most two checker runs; a plan-checker return with a
    BLOCKER or WARNING entry is ``## ISSUES FOUND``, an INFO-only return is advisory; a ``## REVISION_CONFLICT``
    spends no iteration and asks which resolution to take, and the same ``required_property`` twice in a row or
    a third conflict ends the loop at the escalation question.
    """
    ov = dict(overrides or {})

    async def values(
        state: Mapping[str, Any],
        runtime: Runtime[GSDContext],
        role: str,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {
            "description": state.get("description", ""),
            "quick_id": state.get("quick_id", ""),
            "quick_dir": state.get("quick_dir", ""),
            "item_dir": state.get("quick_dir", ""),
            "discuss_mode": bool(state.get("discuss_mode")),
            "research_mode": bool(state.get("research_mode")),
            "validate_mode": bool(state.get("validate_mode")),
            "state_path": state.get("state_path", ".planning/STATE.md"),
            "project_path": state.get("project_path", ".planning/PROJECT.md"),
            "task_catalog": state.get("catalog", ""),
            "contributions": _fragments(state, "planner"),
            "agent_skills_planner": await _skills(runtime, "gsd-planner"),
            "agent_skills_checker": await _skills(runtime, "gsd-plan-checker"),
        }
        out.update(extra or {})
        return out

    async def plan_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
        template = _tmpl(state, f"{_WORKFLOW}/planner", f"{_BATCH}/planner")
        return runtime.context.prompts.render(template, await values(state, runtime, "planner"))

    async def revise_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
        checker: CheckerResult = state["checker"]
        template = _tmpl(state, f"{_STEPS}/revision", f"{_BATCH}/revision")
        text = runtime.context.prompts.render(
            template, await values(state, runtime, "planner", {"issues": _issues_yaml(checker.issues)})
        )
        if state.get("resolution"):
            text += "\n\n" + render_inputs(
                runtime.context.prompts, {"Conflict resolution chosen by the person": state["resolution"]}
            )
        return text

    async def check_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
        template = _tmpl(state, f"{_STEPS}/checker", f"{_BATCH}/checker")
        return runtime.context.prompts.render(
            template, await values(state, runtime, "checker", {"verify_paths": state.get("probe", "")})
        )

    def planner_spec(_s: Mapping[str, Any], _c: GSDContext) -> AgentSpec:
        return replace(PLANNER, into=None)

    def checker_spec(_s: Mapping[str, Any], _c: GSDContext) -> AgentSpec:
        return CHECKER

    async def after_plan(state: PlanCheckState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        """The planner's return, and the plan on disk: upstream's "Planner failed to create ..." error."""
        path = f"{state['quick_dir']}/{state['quick_id']}-PLAN.md"
        result = state.get("planner")
        exists = await runtime.context.workspace.exists(path)
        if exists and not isinstance(result, AgentLimitReached):
            return {"plan_path": path, "iteration": 1, "conflicts": 0}
        return {
            "status": "failed",
            "reason": f"Planner failed to create {state['quick_id']}-PLAN.md",
            "plan_path": None,
        }

    async def probe(state: PlanCheckState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        """The deterministic verify-command path probe: its JSON goes to the checker, ``unresolvable`` included."""
        ws = runtime.context.workspace
        try:
            result = await probe_phase_verify_commands(PlanningTree(ws), state["quick_dir"])
            return {"probe": result.model_dump_json(indent=2)}
        except Exception as error:  # the probe could not look: said so, never an empty value
            return {"probe": json.dumps({"status": "unresolvable", "readError": str(error)})}

    async def route_check(state: PlanCheckState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        checker = state.get("checker")
        if not isinstance(checker, CheckerResult):
            return {"decision": "escalate"}
        for info in checker.infos:
            emit(runtime, "advisory", stage="quick", message=f"{info.dimension}: {info.description}")
        if checker.passed:
            return {"decision": "done"}
        if state.get("iteration", 1) < MAX_PLAN_CHECKS:
            return {"decision": "revise"}
        return {"decision": "escalate"}

    async def after_revise(state: PlanCheckState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        result = state.get("planner")
        if isinstance(result, RevisionConflict):
            props = [c.required_property for c in result.conflicts]
            conflicts = state.get("conflicts", 0) + 1
            repeated = bool(props) and props[0] == state.get("last_conflict")
            last = props[0] if props else None
            if repeated or conflicts >= 3:
                return {"conflicts": conflicts, "last_conflict": last, "decision": "escalate"}
            return {"conflicts": conflicts, "last_conflict": last, "decision": "conflict"}
        return {
            "iteration": state.get("iteration", 1) + 1,
            "decision": "check",
            "last_conflict": None,
            "resolution": "",
        }

    def conflict_question(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Question:
        result: RevisionConflict = state["planner"]
        table = "\n".join(
            f"- {c.dimension} {c.plan}: {c.required_property} conflicts with {c.conflicts_with}; alternatives: {c.alternatives}"
            for c in result.conflicts
        )
        qid = _tmpl(state, f"{_Q}.quick.conflict", f"{_Q}.batch.conflict")
        return question(
            runtime.context,
            qid,
            {"table": table, "quick_id": state.get("quick_id", "")},
            data={"conflicts": [c.model_dump() for c in result.conflicts]},
            stage="quick",
        )

    def after_conflict(state: Mapping[str, Any], qs: list[Question], answers: list[Answer]) -> dict[str, Any]:
        return {
            "resolution": answers[0].value
            + (f"\n{answers[0].text}" if answers[0].choice and answers[0].text else ""),
            "decision": "revise",
        }

    def escalation_question(
        state: Mapping[str, Any], runtime: Runtime[GSDContext]
    ) -> Question | list[Question]:
        if state.get("decision") != "escalate":
            return []
        checker = state.get("checker")
        issues = checker.issues if isinstance(checker, CheckerResult) else []
        counted = [i for i in issues if i.severity != "info"]
        qid = _tmpl(state, f"{_Q}.quick.max_iterations", f"{_Q}.batch.item_check_exhausted")
        return question(
            runtime.context,
            qid,
            {"count": len(counted), "issues": _issues_yaml(counted), "quick_id": state.get("quick_id", "")},
            data={"issues": [i.model_dump() for i in counted]},
            stage="quick",
        )

    def after_escalation(
        state: Mapping[str, Any], qs: list[Question], answers: list[Answer]
    ) -> dict[str, Any]:
        if not qs:
            return {}
        if answers[0].chose(qs[0].options[0].label):
            return {"decision": "done"}
        if state.get("kind", "quick") == "quick":
            return {"status": "aborted", "reason": "Abort", "decision": "aborted"}
        return {
            "status": "failed",
            "reason": "plan-checker issues unresolved after 2 iterations",
            "decision": "failed",
        }

    async def finish(state: PlanCheckState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        if state.get("status") in ("failed", "aborted"):
            return {"iterations": state.get("iteration", 1)}
        return {"status": "planned", "iterations": state.get("iteration", 1)}

    planner = ov.get("planner", agent_node(planner_spec, plan_task, output_key="planner", stage="quick"))
    reviser = ov.get("revise", agent_node(planner_spec, revise_task, output_key="planner", stage="quick"))
    checker_node = ov.get(
        "checker", agent_node(checker_spec, check_task, output_key="checker", stage="quick")
    )

    def after_plan_route(s: Mapping[str, Any]) -> str:
        return "finish" if s.get("status") == "failed" else ("probe" if s.get("validate_mode") else "finish")

    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        PlanCheckState, context_schema=GSDContext, input_schema=PlanCheckInput, output_schema=PlanCheckOutput
    )
    add_any(builder, "plan", replaceable("plan", planner), retry_policy=None)
    add_code_node(builder, "exists", after_plan)
    add_code_node(builder, "probe", probe)
    add_any(builder, "check", replaceable("check", checker_node), retry_policy=None)
    add_code_node(builder, "route", route_check)
    add_any(builder, "revise", replaceable("revise", reviser), retry_policy=None)
    add_code_node(builder, "after_revise", after_revise)
    add_any(builder, "conflict", ask_node(conflict_question, then=after_conflict))
    add_any(builder, "escalate", ask_node(escalation_question, then=after_escalation))
    add_code_node(builder, "finish", finish)
    builder.add_edge(START, "plan")
    builder.add_edge("plan", "exists")
    builder.add_conditional_edges("exists", after_plan_route, ["probe", "finish"])
    builder.add_edge("probe", "check")
    builder.add_edge("check", "route")
    builder.add_conditional_edges(
        "route",
        lambda s: {"done": "finish", "revise": "revise"}.get(s.get("decision", ""), "escalate"),
        ["finish", "revise", "escalate"],
    )
    builder.add_edge("revise", "after_revise")
    builder.add_conditional_edges(
        "after_revise",
        lambda s: {"check": "check", "conflict": "conflict"}.get(s.get("decision", ""), "escalate"),
        ["check", "conflict", "escalate"],
    )
    builder.add_edge("conflict", "revise")
    builder.add_edge("escalate", "finish")
    builder.add_edge("finish", END)
    return builder.compile(checkpointer=checkpointer, name=name)


# =============================================================================================================
# quick
# =============================================================================================================
class QuickInput(TypedDict, total=False):
    """Input of :func:`build_quick_graph`: upstream's arguments (``--full``, ``--validate``, ``--discuss``, ``--research``)."""

    description: str
    full: bool
    validate: bool
    discuss: bool
    research: bool
    quick_id: str
    """A fixed id (default: one generated from the clock)."""


class QuickOutput(TypedDict, total=False):
    """Output of :func:`build_quick_graph`."""

    status: Literal["complete", "blocked", "aborted", "checkpoint"]
    quick_id: str | None
    quick_dir: str | None
    summary_path: str | None
    verification_status: str | None
    commit: str | None
    blocked: BlockedInfo | None


class QuickState(StageState, QuickInput, total=False):
    """State of :func:`build_quick_graph`."""

    slug: str
    quick_dir: str
    date: str
    discuss_mode: bool
    research_mode: bool
    validate_mode: bool
    full_mode: bool
    status: str
    asks: int
    plan: dict[str, Any]
    research_result: Any
    discussion_status: str
    executor: Any
    review: str | None
    review_result: Any
    verify_result: Any
    _changed: list[str]
    verification_status: str | None
    reruns: int
    summary_path: str | None
    commit: str | None
    branch_name: str | None
    _verify_choice: str
    _verify_read: str | None
    _verify_summary: str


def normalise_flags(state: Mapping[str, Any]) -> dict[str, bool]:
    """Upstream's step 1: ``full`` sets the three; all three set make ``full``."""
    full = bool(state.get("full"))
    discuss = full or bool(state.get("discuss"))
    research = full or bool(state.get("research"))
    validate = full or bool(state.get("validate"))
    return {
        "full_mode": full or (discuss and research and validate),
        "discuss_mode": discuss,
        "research_mode": research,
        "validate_mode": validate,
    }


def _banner(flags: Mapping[str, Any]) -> str:
    names = [
        n
        for n, on in (
            ("DISCUSS", flags["discuss_mode"]),
            ("RESEARCH", flags["research_mode"]),
            ("VALIDATE", flags["validate_mode"]),
        )
        if on
    ]
    if flags["full_mode"]:
        return "QUICK TASK (FULL)"
    return f"QUICK TASK ({' + '.join(names)})" if names else "QUICK TASK"


async def quick_load(state: QuickState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 1: normalise the flags."""
    return {**normalise_flags(state), "asks": 0, "description": str(state.get("description") or "").strip()}


def _description_question(
    state: Mapping[str, Any], runtime: Runtime[GSDContext]
) -> Question | list[Question]:
    return (
        []
        if state.get("description")
        else question(runtime.context, f"{_Q}.quick.description", stage="quick")
    )


def _after_description(state: Mapping[str, Any], qs: list[Question], answers: list[Answer]) -> dict[str, Any]:
    if not qs:
        return {}
    return {
        "description": (answers[0].text or answers[0].value or "").strip(),
        "asks": state.get("asks", 0) + 1,
    }


async def quick_init(state: QuickState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Steps 2 to 4: the project must have a ROADMAP.md; the id, the slug and the directory of the task."""
    ctx = runtime.context
    tree = PlanningTree(ctx.workspace)
    if not state.get("description"):
        return _blocked("Please provide a task description.")
    if not await tree.exists(tree.path("ROADMAP.md")):
        return _blocked("Quick mode requires an active project with ROADMAP.md. Run /gsd:new-project first.")
    now = datetime.now(UTC)
    slug = make_slug(state["description"])
    quick_id = state.get("quick_id") or quick_id_at(now)
    config = await ctx.gsd_config()
    template = config.git.quick_branch_template
    branch = template.format(quick_id=quick_id, slug=slug, date=now.strftime("%Y%m%d")) if template else None
    emit(runtime, "banner", stage="quick", message=_banner(state), quick_id=quick_id)
    return {
        "quick_id": quick_id,
        "slug": slug,
        "quick_dir": quick_dir_of(quick_id, slug),
        "date": now.date().isoformat(),
        "branch_name": branch,
    }


async def quick_branch(state: QuickState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 2.5: the quick-task branch forks off the default branch, never off the current HEAD (#2916)."""
    name = state.get("branch_name")
    ws = runtime.context.workspace
    if not name or not isinstance(ws, GitWorkspace):
        return {}
    base = (
        await ws.run("git symbolic-ref --quiet --short refs/remotes/origin/HEAD")
    ).stdout.strip().removeprefix("origin/") or "main"
    if (await ws.run(f"git show-ref --verify --quiet {quote_args(f'refs/heads/{name}')}")).ok:
        result = await ws.run(f"git switch {quote_args(name)}")
        if not result.ok:
            return _blocked(f"Could not switch to existing quick-task branch '{name}'.")
        return {}
    fetched = await ws.run(f"git fetch --quiet origin {quote_args(base)}")
    if (
        not fetched.ok
        and not (
            await ws.run(f"git show-ref --verify --quiet {quote_args(f'refs/remotes/origin/{base}')}")
        ).ok
    ):
        return _blocked(
            f"Could not fetch origin/{base} and no local copy exists. Refusing to create '{name}' off the current HEAD (#2916). Resolve the remote/network issue and retry."
        )
    result = await ws.run(f"git checkout -b {quote_args(name)} {quote_args(f'origin/{base}')} --no-track")
    if not result.ok:
        return _blocked(f"Could not create '{name}' from origin/{base} (#2916).")
    return {}


def _research_first(state: Mapping[str, Any], config: Any) -> bool:
    return (
        bool(config.workflow.research_before_questions)
        and bool(state.get("research_mode"))
        and bool(state.get("discuss_mode"))
    )


async def _first_step(state: QuickState, runtime: Runtime[GSDContext]) -> str:
    config = await runtime.context.gsd_config()
    if state.get("discuss_mode") and not _research_first(state, config):
        return "discussion"
    if state.get("research_mode"):
        return "research"
    return "plan_pre"


def _after_discussion(state: Mapping[str, Any]) -> str:
    return "research" if state.get("research_mode") and not state.get("research_result") else "plan_pre"


async def _after_research(state: QuickState, runtime: Runtime[GSDContext]) -> str:
    config = await runtime.context.gsd_config()
    if state.get("discuss_mode") and _research_first(state, config) and not state.get("discussion_status"):
        return "discussion"
    return "plan_pre"


def _research_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Any:
    async def build() -> str:
        return runtime.context.prompts.render(
            f"{_STEPS}/research-phase",
            {
                "description": state["description"],
                "quick_dir": state["quick_dir"],
                "quick_id": state["quick_id"],
                "state_path": ".planning/STATE.md",
                "project_path": ".planning/PROJECT.md",
                "discuss_mode": bool(state.get("discuss_mode")),
                "agent_skills_researcher": await _skills(runtime, "gsd-phase-researcher"),
            },
        )

    return build()


async def research_check(state: QuickState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """After the researcher: a missing file is a warning, never a stop (research is advisory input)."""
    path = f"{state['quick_dir']}/{state['quick_id']}-RESEARCH.md"
    if not await runtime.context.workspace.exists(path):
        emit(
            runtime,
            "warning",
            stage="quick",
            message="Research agent did not produce output — proceeding to planning without research.",
        )
    else:
        emit(runtime, "research", stage="quick", message=f"Research complete: {path}")
    return {}


def discussion_graph() -> Any:
    """The conversation of ``--discuss`` (a session-model role, :func:`gsd_langgraph.agents.conversation_graph`)."""

    async def written(state: Mapping[str, Any], ctx: GSDContext) -> bool:
        watch = (state.get("contributions") or {}).get("_watch") or []
        return bool(watch) and await ctx.workspace.exists(watch[0])

    result = glued_model(
        PromptRegistry.default(), "QuickDiscussionDone", "result_quick_discussion", ("written", "skipped")
    )
    spec = AgentSpec(
        role=f"{_STEPS}/discussion-phase",
        result=result,
        tools=("Read", "Write", "Edit", "Glob", "Grep", "AskUserQuestion"),
        phase_type="discuss",
    )
    return conversation_graph(spec, done=written, name="conversation:quick-discussion")


async def quick_discussion(
    state: QuickState, runtime: Runtime[GSDContext], *, conversation: Any
) -> dict[str, Any]:
    ctx = runtime.context
    path = f"{state['quick_dir']}/{state['quick_id']}-CONTEXT.md"
    task = render_inputs(
        ctx.prompts,
        {
            "DESCRIPTION": state["description"],
            "QUICK_DIR": state["quick_dir"],
            "quick_id": state["quick_id"],
            "date": state["date"],
            "CONTEXT.md to write": path,
        },
    )
    emit(runtime, "banner", stage="quick", message="DISCUSSING QUICK TASK")
    out = await conversation.ainvoke({"task": task, "contributions": {"_watch": [path]}}, get_config())
    return {"discussion_status": str(out.get("status", "")), "answers": list(out.get("answers") or [])}


def _quick_plan_input(state: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": "quick",
        "quick_id": state["quick_id"],
        "quick_dir": state["quick_dir"],
        "description": state["description"],
        "validate_mode": bool(state.get("validate_mode")),
        "discuss_mode": bool(state.get("discuss_mode")),
        "research_mode": bool(state.get("research_mode")),
        "state_path": ".planning/STATE.md",
        "project_path": ".planning/PROJECT.md",
        "contributions": dict(state.get("contributions") or {}),
    }


def _executor_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Any:
    async def build() -> str:
        return runtime.context.prompts.render(
            f"{_WORKFLOW}/executor",
            {
                "quick_id": state["quick_id"],
                "quick_dir": state["quick_dir"],
                "state_path": ".planning/STATE.md",
                "discuss_mode": bool(state.get("discuss_mode")),
                "research_mode": bool(state.get("research_mode")),
                "agent_skills_executor": await _skills(runtime, "gsd-executor"),
                "submodule_paths": await _submodule_paths(runtime.context.workspace),
            },
        )

    return build()


def _executor_spec(_s: Mapping[str, Any], _c: GSDContext) -> AgentSpec:
    return AgentSpec(role=EXECUTOR_ROLE, result=ExecutorResult, into="executor")


async def executor_check(state: QuickState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """After the executor: the SUMMARY must exist (upstream: "Executor failed to create ...-SUMMARY.md")."""
    result = state.get("executor")
    path = f"{state['quick_dir']}/{state['quick_id']}-SUMMARY.md"
    if isinstance(result, CheckpointReached):
        return {
            **_blocked(f"The executor stopped at a checkpoint: {result.awaiting or result.details}"),
            "status": "checkpoint",
        }
    if not await runtime.context.workspace.exists(path):
        return _blocked(f"Executor failed to create {state['quick_id']}-SUMMARY.md")
    return {"summary_path": path}


async def _changed_files(state: Mapping[str, Any], ctx: GSDContext) -> list[str]:
    """The quick task's files: the union of the commits that name its id, planning artifacts and lockfiles excluded."""
    ws = ctx.workspace
    if not isinstance(ws, GitWorkspace):
        return []
    log = await ws.run(f"git log --format=%H --grep={quote_args(state['quick_id'])}")
    files: list[str] = []
    for sha in log.stdout.split():
        tree = await ws.run(f"git diff-tree --no-commit-id --name-only -r {sha}")
        files.extend(f for f in tree.stdout.splitlines() if f and f not in files)
    skip = re.compile(
        r"^\.planning/|(?:^|/)(?:package-lock\.json|yarn\.lock|pnpm-lock\.yaml|uv\.lock|poetry\.lock|Cargo\.lock)$"
    )
    return [f for f in files if not skip.search(f)]


async def _review_active(ctx: GSDContext) -> bool:
    config = await ctx.gsd_config()
    return any(
        getattr(h, "capability", None) == "code-review" for h in ctx.hooks.active("execute:post", config)
    )


async def review_gate(state: QuickState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 6.25: skipped unless full mode, an active code-review capability and changed files."""
    ctx = runtime.context
    if not state.get("full_mode"):
        return {"review": None, "_changed": []}
    if not await _review_active(ctx):
        emit(
            runtime, "skipped", stage="quick", message="Code review skipped (code-review capability inactive)"
        )
        return {"review": None, "_changed": []}
    files = await _changed_files(state, ctx)
    if not files:
        emit(runtime, "skipped", stage="quick", message="No source files changed — skipping code review.")
        return {"review": None, "_changed": []}
    return {"_changed": files}


def _review_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    return runtime.context.prompts.render(
        f"{_WORKFLOW}/reviewer",
        {
            "changed_files": " ".join(state.get("_changed") or []),
            "quick_dir": state["quick_dir"],
            "quick_id": state["quick_id"],
        },
    )


def _review_spec(_s: Mapping[str, Any], _c: GSDContext) -> AgentSpec:
    return AgentSpec(role="core/agents/gsd-code-reviewer", result=None)


def _verify_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Any:
    async def build() -> str:
        return runtime.context.prompts.render(
            f"{_STEPS}/verifier",
            {
                "quick_dir": state["quick_dir"],
                "description": state["description"],
                "quick_id": state["quick_id"],
                "agent_skills_verifier": await _skills(runtime, "gsd-verifier"),
            },
        )

    return build()


def _verify_spec(_s: Mapping[str, Any], _c: GSDContext) -> AgentSpec:
    return AgentSpec(role="core/agents/gsd-verifier", result=None)


async def verify_status(state: QuickState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Read the verification status through its one owner; route as step 6.5's table does."""
    tree = PlanningTree(runtime.context.workspace)
    try:
        read = await read_verification_status(tree, state["quick_dir"], phase_number="")
        status = read.status or "missing"
    except VerificationStatusError as error:
        return _blocked(f"verification.status refused this task's report: {error}")
    if status == "passed":
        return {"verification_status": "Verified", "_verify_read": None}
    if status == "human_needed":
        emit(
            runtime, "verification", stage="quick", message="Items need a manual check (see VERIFICATION.md)"
        )
        return {"verification_status": "Needs Review", "_verify_read": None}
    return {"_verify_read": status}


def _verify_question(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Question | list[Question]:
    status = state.get("_verify_read")
    if not status:
        return []
    if state.get("reruns", 0) >= runtime.context.limits.verify_gap_rounds:
        return []
    if status == "gaps_found":
        return question(
            runtime.context,
            f"{_Q}.quick.verify_gaps",
            {"summary": f"See {state['quick_dir']}/{state['quick_id']}-VERIFICATION.md"},
            stage="quick",
        )
    return question(runtime.context, f"{_Q}.quick.verify_unusable", {"status": status}, stage="quick")


def _after_verify_question(
    state: Mapping[str, Any], qs: list[Question], answers: list[Answer]
) -> dict[str, Any]:
    status = state.get("_verify_read")
    if not status:
        return {}
    if not qs:  # no question asked: the re-run bound is spent, so accept
        label = "Gaps" if status == "gaps_found" else f"Unverified ({status})"
        return {"verification_status": label, "_verify_choice": "accept"}
    if answers[0].chose(qs[0].options[0].label):
        return {
            "_verify_choice": "rerun_executor" if status == "gaps_found" else "rerun_verifier",
            "reruns": state.get("reruns", 0) + 1,
        }
    label = "Gaps" if status == "gaps_found" else f"Unverified ({status})"
    return {"verification_status": label, "_verify_choice": "accept"}


async def quick_state(state: QuickState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 7: STATE.md's Quick Tasks row (a Status column with ``validate``) and the activity line."""
    ctx = runtime.context
    tree = PlanningTree(ctx.workspace)
    commit = await _short_head(ctx.workspace)
    validate = bool(state.get("validate_mode"))
    await record_quick_task(
        tree,
        quick_id=state["quick_id"],
        slug=state["slug"],
        description=state["description"],
        commit=commit,
        status=(state.get("verification_status") or "Unverified") if validate else None,
        today=state["date"],
    )
    return {}


async def quick_commit(state: QuickState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 8: stage and commit the task's artifacts; it always runs, an already-committed file is fine."""
    ctx = runtime.context
    d, qid = state["quick_dir"], state["quick_id"]
    names = [
        "PLAN",
        "SUMMARY",
        *(["CONTEXT"] if state.get("discuss_mode") else []),
        *(["RESEARCH"] if state.get("research_mode") else []),
        *(["VERIFICATION"] if state.get("validate_mode") else []),
        "REVIEW",
        "deferred-items",
    ]
    paths = [".planning/STATE.md", *[f"{d}/{qid}-{n}.md" for n in names]]
    await _commit(ctx, f"docs(quick-{qid}): {state['description']}", paths)
    commit = await _short_head(ctx.workspace)
    emit(
        runtime,
        "quick_complete",
        stage="quick",
        message=f"QUICK TASK COMPLETE: {qid}: {state['description']}",
        commit=commit,
    )
    return {"commit": commit or None, "status": "complete"}


def build_quick_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    overrides: Overrides | None = None,
    name: str = "gsd_quick",
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """The quick stage (``/gsd:quick``): a small task with the method's guarantees (module docstring).

    Input: the description and the flags ``full``, ``validate``, ``discuss``, ``research``.  Output:
    ``{status, quick_id, quick_dir, summary_path, verification_status, commit}``; ``status`` is ``complete``,
    ``blocked`` (no ROADMAP.md, no plan, no SUMMARY, a blocking hook), ``aborted`` (the person chose Abort at
    the plan checker) or ``checkpoint`` (the executor stopped at one).  ``overrides`` replaces ``plan`` (a
    compiled graph with the plan-check graph's input and output), ``research``, ``executor``, ``review`` or
    ``verify``; a caller's ``Step(replaces=<node>)`` does the same through the hook registry.
    """
    ov = dict(overrides or {})
    conversation = discussion_graph()
    plan_graph = ov.get("plan") or build_plan_check_graph()

    async def discussion(state: QuickState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        return await quick_discussion(state, runtime, conversation=conversation)

    async def plan(state: QuickState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        out = await plan_graph.ainvoke(_quick_plan_input(state), get_config(), context=runtime.context)
        if out.get("status") == "planned":
            emit(runtime, "plan", stage="quick", message=f"Plan created: {out.get('plan_path')}")
            return {"plan": dict(out)}
        status = "aborted" if out.get("status") == "aborted" else "blocked"
        return {**_blocked(str(out.get("reason") or "planning failed")), "plan": dict(out), "status": status}

    research = ov.get(
        "research",
        agent_node(
            lambda s, c: replace(RESEARCHER, into=None),
            _research_task,
            output_key="research_result",
            stage="quick",
        ),
    )
    executor = ov.get(
        "executor", agent_node(_executor_spec, _executor_task, output_key="executor", stage="quick")
    )
    reviewer = ov.get(
        "review", agent_node(_review_spec, _review_task, output_key="review_result", stage="quick")
    )
    verifier = ov.get(
        "verify", agent_node(_verify_spec, _verify_task, output_key="verify_result", stage="quick")
    )

    async def blocked(state: QuickState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        info = state.get("blocked")
        emit(runtime, "blocked", stage="quick", message=info.message if info else "")
        return {
            "status": state.get("status") if state.get("status") in ("aborted", "checkpoint") else "blocked"
        }

    def go(next_node: str) -> Callable[[Mapping[str, Any]], str]:
        return lambda s: "blocked" if s.get("status") in ("blocked", "aborted", "checkpoint") else next_node

    def after_description(state: Mapping[str, Any]) -> str:
        if state.get("description"):
            return "init"
        return "ask_description" if state.get("asks", 0) < 3 else "init"

    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        QuickState, context_schema=GSDContext, input_schema=QuickInput, output_schema=QuickOutput
    )
    add_code_node(builder, "load", quick_load)
    add_any(builder, "ask_description", ask_node(_description_question, then=_after_description))
    add_code_node(builder, "init", quick_init)
    add_code_node(builder, "branch", quick_branch)
    add_any(builder, "route", lambda state: {})
    add_any(builder, "discussion", discussion, retry_policy=None)
    add_any(builder, "research", replaceable("research", research), retry_policy=None)
    add_code_node(builder, "research_check", research_check)
    add_any(builder, "plan_pre", lambda state: {})
    add_any(builder, "plan", plan, retry_policy=None)
    add_any(builder, "executor", replaceable("executor", executor), retry_policy=None)
    add_code_node(builder, "executor_check", executor_check)
    add_code_node(builder, "review_gate", review_gate)
    add_any(builder, "review", replaceable("review", reviewer), retry_policy=None)
    add_any(builder, "verify_gate", lambda state: {})
    add_any(builder, "verify", replaceable("verify", verifier), retry_policy=None)
    add_code_node(builder, "verify_status", verify_status)
    add_any(builder, "verify_ask", ask_node(_verify_question, then=_after_verify_question))
    add_code_node(builder, "state", quick_state)
    add_code_node(builder, "commit", quick_commit)
    add_any(builder, "blocked", blocked)

    builder.add_edge(START, "load")
    builder.add_edge("load", "ask_description")
    builder.add_conditional_edges("ask_description", after_description, ["init", "ask_description"])
    builder.add_conditional_edges("init", go("branch"), ["branch", "blocked"])
    builder.add_conditional_edges("branch", go("pre"), ["pre", "blocked"])
    add_any(builder, "pre", lambda state: {})
    add_hook_point(builder, "quick:pre", stage="quick", source="pre", next_node="route")
    builder.add_conditional_edges("route", _first_step, ["discussion", "research", "plan_pre"])
    builder.add_conditional_edges("discussion", _after_discussion, ["research", "plan_pre"])
    builder.add_edge("research", "research_check")
    builder.add_conditional_edges("research_check", _after_research, ["discussion", "plan_pre"])
    add_hook_point(builder, "plan:pre", stage="quick", source="plan_pre", next_node="plan")
    builder.add_conditional_edges("plan", go("executor"), ["executor", "blocked"])
    builder.add_edge("executor", "executor_check")
    builder.add_conditional_edges("executor_check", go("review_gate"), ["review_gate", "blocked"])
    builder.add_conditional_edges(
        "review_gate", lambda s: "review" if s.get("_changed") else "verify_gate", ["review", "verify_gate"]
    )
    builder.add_edge("review", "verify_gate")
    builder.add_conditional_edges(
        "verify_gate", lambda s: "verify" if s.get("validate_mode") else "state", ["verify", "state"]
    )
    builder.add_edge("verify", "verify_status")
    builder.add_conditional_edges("verify_status", go("verify_ask"), ["verify_ask", "blocked"])
    builder.add_conditional_edges(
        "verify_ask",
        lambda s: {"rerun_executor": "executor", "rerun_verifier": "verify"}.get(
            s.get("_verify_choice", ""), "state"
        ),
        ["executor", "verify", "state"],
    )
    builder.add_edge("state", "commit")
    add_hook_point(builder, "quick:post", stage="quick", source="commit", next_node=END, blocked_node=None)
    builder.add_edge("blocked", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


# =============================================================================================================
# fast
# =============================================================================================================
class FastInput(TypedDict, total=False):
    """Input of :func:`build_fast_graph`."""

    task: str


class FastOutput(TypedDict, total=False):
    """Output of :func:`build_fast_graph`."""

    status: Literal["done", "redirected", "blocked"]
    task: str


class FastState(StageState, total=False):
    """State of :func:`build_fast_graph`."""

    task: str
    asks: int
    result: Any
    status: str


def _fast_question(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Question | list[Question]:
    return [] if state.get("task") else question(runtime.context, f"{_Q}.fast.task", stage="fast")


def _after_fast_question(
    state: Mapping[str, Any], qs: list[Question], answers: list[Answer]
) -> dict[str, Any]:
    return (
        {"task": (answers[0].text or answers[0].value or "").strip(), "asks": state.get("asks", 0) + 1}
        if qs
        else {}
    )


def _fast_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    ctx = runtime.context
    command = ctx.prompts.expand_includes(
        ctx.prompts.render("core/commands/fast", {"arguments": state["task"]})
    ).strip()
    return command + "\n\n" + render_inputs(ctx.prompts, {"TASK": state["task"]})


def _fast_spec(_s: Mapping[str, Any], ctx: GSDContext) -> AgentSpec:
    result = glued_model(ctx.prompts, "FastDone", "result_fast", ("done", "redirected"))
    return AgentSpec(
        role="core/workflows/fast",
        result=result,
        tools=("Read", "Write", "Edit", "Bash", "Grep", "Glob"),
        into=ORCHESTRATOR,
    )


def build_fast_graph(
    *, checkpointer: Any = None, store: Any = None, overrides: Overrides | None = None, name: str = "gsd_fast"
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """The fast stage (``/gsd:fast``): a trivial task done inline by one role, with no plan and no subagent.

    Input ``{task}``; output ``{status, task}``.  An empty task is asked for (upstream's question); the role
    redirects a task that is not trivial (``status`` ``redirected``) and otherwise does it, commits it and logs
    it in STATE.md, as ``fast.md`` says.
    """
    ov = dict(overrides or {})
    role = ov.get("fast", agent_node(_fast_spec, _fast_task, output_key="result", stage="fast"))

    async def finish(state: FastState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        outcome = getattr(state.get("result"), "outcome", None)
        return {"status": "redirected" if outcome == "redirected" else "done"}

    async def no_task(state: FastState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        return {"status": "blocked", **_blocked("Please provide a task description.")}

    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        FastState, context_schema=GSDContext, input_schema=FastInput, output_schema=FastOutput
    )
    add_any(builder, "ask", ask_node(_fast_question, then=_after_fast_question))
    add_any(builder, "fast", replaceable("fast", role), retry_policy=None)
    add_any(builder, "finish", finish)
    add_any(builder, "no_task", no_task)
    builder.add_edge(START, "ask")
    builder.add_conditional_edges(
        "ask",
        lambda s: "fast" if s.get("task") else ("ask" if s.get("asks", 0) < 3 else "no_task"),
        ["fast", "ask", "no_task"],
    )
    builder.add_edge("fast", "finish")
    builder.add_edge("finish", END)
    builder.add_edge("no_task", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


# =============================================================================================================
# quick batch
# =============================================================================================================
class BatchError(ValueError):
    """A batch that cannot be created or resumed (a task list too short, an unknown or cyclic dependency, a diverged base)."""


class BatchItem(BaseModel):
    """One task of a batch: its id, its status and what its plan declared."""

    quick_id: str
    description: str
    status: Literal["pending", "complete", "failed", "human_needed", "blocked"] = "pending"
    wave: int = 0
    depends_on: list[str] = Field(default_factory=list)
    planned_files: list[str] = Field(default_factory=list)
    failure_reason: str | None = None
    commit: str | None = None
    verification: str | None = None

    @property
    def slug(self) -> str:
        """The slug of the description."""
        return make_slug(self.description)

    @property
    def directory(self) -> str:
        """``.planning/quick/<id>-<slug>``"""
        return quick_dir_of(self.quick_id, self.slug)


class BatchManifest(BaseModel):
    """``.planning/quick-batches/<id>/BATCH.json``: the coordinator's record, written by no leaf."""

    batch_id: str
    base_revision: str = ""
    items: list[BatchItem] = Field(default_factory=list)

    def item(self, quick_id: str) -> BatchItem:
        """The item with ``quick_id``."""
        return next(i for i in self.items if i.quick_id == quick_id)

    def path(self) -> str:
        """The manifest's path."""
        return f"{BATCHES_DIR}/{self.batch_id}/BATCH.json"


def parse_task_list(text: str) -> list[str]:
    """A bulleted (``-``, ``*``) or numbered (``1.``, ``1)``) task list: at least two items, order kept, duplicates kept."""
    items = [m.group(1) for line in text.splitlines() if (m := _TASK_LINE.match(line))]
    if len(items) < 2:
        raise BatchError(f"quick-batch requires at least 2 explicit tasks, found {len(items)}")
    return items


def compute_waves(items: Sequence[BatchItem]) -> list[list[str]]:
    """The waves of a batch: dependency layers (Kahn), each split so that no two items of a wave share a file.

    Raises :class:`BatchError` for a dependency on an unknown id, on itself, or a cycle.
    """
    ids = {i.quick_id for i in items}
    for i in items:
        for dep in i.depends_on:
            if dep == i.quick_id or dep not in ids:
                raise BatchError(f"{i.quick_id}: depends on {dep!r}, which is not another item of the batch")
    remaining = {i.quick_id: set(i.depends_on) for i in items}
    done: set[str] = set()
    waves: list[list[str]] = []
    by_id = {i.quick_id: i for i in items}
    while remaining:
        layer = [q for q in remaining if remaining[q] <= done]
        if not layer:
            raise BatchError(f"the dependency graph of the batch has a cycle among {sorted(remaining)}")
        for stage in partition_by_file_overlap([(q, by_id[q].planned_files) for q in layer]):
            waves.append(stage)
        done.update(layer)
        for q in layer:
            del remaining[q]
    return waves


def assign_waves(manifest: BatchManifest) -> None:
    """Set each item's ``wave`` from :func:`compute_waves` (items already failed or complete keep theirs out of it)."""
    live = [i for i in manifest.items if i.status in ("pending", "blocked")]
    done = {i.quick_id for i in manifest.items if i.status == "complete"}
    view = [i.model_copy(update={"depends_on": [d for d in i.depends_on if d not in done]}) for i in live]
    for n, wave in enumerate(compute_waves(view)):
        for q in wave:
            manifest.item(q).wave = n


def effective_concurrency(jobs: int | str, items: int, *, mutating: bool, parallel: bool) -> int:
    """``min(items, jobs)``; an isolation-less (``parallel`` False) mutating wave runs one at a time (rows 3, 4, 6, 12)."""
    if mutating and not parallel:
        return 1
    return max(1, items if jobs == "auto" else min(items, int(jobs)))


async def _write_manifest(ws: Workspace, manifest: BatchManifest) -> None:
    await ws.write_text(manifest.path(), manifest.model_dump_json(indent=2) + "\n")


async def create_batch(
    ws: Workspace, descriptions: Sequence[str], *, now: datetime | None = None
) -> BatchManifest:
    """``quick-batch create``: ids, a manifest on disk, every item pending in wave 0."""
    moment = now or datetime.now(UTC)
    existing = {p.split("/")[2][:10] for p in await ws.glob(f"{QUICK_DIR}/*/*")} | {
        p.split("/")[-2] for p in await ws.glob(f"{BATCHES_DIR}/*/BATCH.json")
    }
    ids: list[str] = []
    offset = 0
    while len(ids) < len(descriptions):
        candidate = quick_id_at(moment, offset)
        offset += 1
        if candidate not in existing and candidate not in ids:
            ids.append(candidate)
    base = ""
    if isinstance(ws, GitWorkspace):
        base = await ws.head()
    manifest = BatchManifest(
        batch_id=f"batch-{ids[0]}",
        base_revision=base,
        items=[BatchItem(quick_id=q, description=d) for q, d in zip(ids, descriptions, strict=True)],
    )
    await _write_manifest(ws, manifest)
    return manifest


async def load_batch(ws: Workspace, batch_id: str) -> BatchManifest:
    """``quick-batch resume``: load a batch; an unknown id or a base revision that is no ancestor of ``HEAD`` is refused."""
    path = f"{BATCHES_DIR}/{batch_id}/BATCH.json"
    if not await ws.exists(path):
        raise BatchError(f"unknown batch id: {batch_id}")
    manifest = BatchManifest.model_validate_json(await ws.read_text(path))
    if manifest.base_revision and isinstance(ws, GitWorkspace):
        result = await ws.run(f"git merge-base --is-ancestor {quote_args(manifest.base_revision)} HEAD")
        if not result.ok:
            raise BatchError(
                f"base revision {manifest.base_revision[:8]} of batch {batch_id} is not an ancestor of HEAD (the base diverged)"
            )
    for item in manifest.items:  # blocked items whose dependency recovered are pending again
        if item.status == "blocked" and all(
            manifest.item(d).status != "failed"
            for d in item.depends_on
            if d in {i.quick_id for i in manifest.items}
        ):
            item.status = "pending"
    return manifest


class BatchInput(TypedDict, total=False):
    """Input of :func:`build_quick_batch_graph`: upstream's arguments, typed."""

    tasks: str | list[str]
    jobs: int | str
    validate: bool
    research: bool
    resume: str


class BatchOutput(TypedDict, total=False):
    """Output of :func:`build_quick_batch_graph`."""

    status: Literal["complete", "partial", "blocked"]
    batch_id: str | None
    items: list[dict[str, Any]]
    blocked: BlockedInfo | None


class BatchState(StageState, BatchInput, total=False):
    """State of :func:`build_quick_batch_graph`."""

    manifest: dict[str, Any]
    status: str
    researched: Annotated[list[str], operator.add]
    planned: Annotated[list[str], operator.add]
    executed: Annotated[list[str], operator.add]
    verified: Annotated[dict[str, str], lambda a, b: {**(a or {}), **(b or {})}]
    batch_id: str | None
    items: list[dict[str, Any]]
    rounds: int
    wave: int | None
    merged: list[str]


class ItemSend(TypedDict, total=False):
    """The argument of a ``Send`` of the batch: only the item's id (its workspace key) and what a leaf renders."""

    quick_id: str
    batch_id: str
    validate: bool
    research: bool


def _manifest(state: Mapping[str, Any]) -> BatchManifest:
    return BatchManifest.model_validate(state["manifest"])


def _task_catalog(manifest: BatchManifest) -> str:
    rows = "\n".join(f"| {i.quick_id} | {i.description} |" for i in manifest.items)
    return f"| quick_id | description |\n|---|---|\n{rows}"


async def _plan_files(ws: Workspace, item: BatchItem) -> list[str]:
    return [p for p in [f"{item.directory}/{item.quick_id}-PLAN.md"] if await ws.exists(p)]


_SEEDED = ("PLAN", "CONTEXT", "RESEARCH")
_COLLECTED = ("SUMMARY", "deferred-items")


async def _copy_artifacts(
    src: Workspace, dst: Workspace, item: BatchItem, names: Sequence[str], *, overwrite: bool
) -> list[str]:
    """Copy an item's planning artifacts between the base and an isolated workspace (nothing when they are one)."""
    if src is dst or src.id == dst.id:
        return []
    copied: list[str] = []
    for name in names:
        path = f"{item.directory}/{item.quick_id}-{name}.md"
        if await src.exists(path) and (overwrite or not await dst.exists(path)):
            await dst.write_text(path, await src.read_text(path))
            copied.append(path)
    return copied


def build_quick_batch_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    overrides: Overrides | None = None,
    name: str = "gsd_quick_batch",
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """The quick-batch stage (``/gsd:quick-batch``): several quick tasks planned, executed and merged as a DAG.

    Input ``{tasks | resume, jobs?, validate?, research?}`` (``--discuss`` and ``--full`` do not exist: upstream
    rejects them); output ``{status, batch_id, items}``.  Flow: ``load`` → [``research``: one ``Send`` per item]
    → ``plan`` (a dependency layer at a time: one ``Send`` per item runs the plan-check graph; the plans'
    ``depends_on`` and ``files_modified`` recompute the waves) → ``execute`` (wave by wave: one ``Send`` per
    item, carrying only its workspace key) → ``merge`` (``WorkspaceFactory.integrate`` in the wave's order) →
    [``verify``: one ``Send`` per merged item] → ``complete`` (STATE.md rows, the final commit).  Each fan-out
    sends at most ``effective_concurrency`` items per superstep, so ``jobs`` bounds the parallelism.
    ``overrides`` replaces ``researcher``, ``executor`` or ``verifier`` (agent nodes taking a ``Send`` argument).
    """
    ov = dict(overrides or {})
    plan_graph = ov.get("plan") or build_plan_check_graph()

    async def load(state: BatchState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        ctx = runtime.context
        ws = ctx.workspace
        if not await ws.exists(".planning/ROADMAP.md"):
            return {
                "status": "blocked",
                **_blocked(
                    "quick-batch requires an active project with ROADMAP.md. Run /gsd:new-project first."
                ),
            }
        try:
            if state.get("resume"):
                manifest = await load_batch(ws, str(state["resume"]))
            else:
                tasks = state.get("tasks") or ""
                text = tasks if isinstance(tasks, str) else "\n".join(f"- {t}" for t in tasks)
                manifest = await create_batch(ws, parse_task_list(text))
            jobs = state.get("jobs", "auto")
            if jobs != "auto" and (not isinstance(jobs, int) or jobs <= 0):
                raise BatchError(f'quick-batch --jobs must be "auto" or a positive integer, got {jobs!r}')
        except BatchError as error:
            return {"status": "blocked", **_blocked(str(error))}
        emit(
            runtime,
            "banner",
            stage="quick-batch",
            message=f"QUICK BATCH {manifest.batch_id}: {len(manifest.items)} item(s)",
        )
        return {
            "manifest": manifest.model_dump(),
            "batch_id": manifest.batch_id,
            "rounds": 0,
            "researched": [],
            "planned": [],
            "executed": [],
            "verified": {},
        }

    def conc(state: Mapping[str, Any], runtime: Runtime[GSDContext], n: int, *, mutating: bool) -> int:
        return effective_concurrency(
            state.get("jobs", "auto"), n, mutating=mutating, parallel=runtime.context.workspaces.parallel
        )

    def send_arg(state: Mapping[str, Any], quick_id: str) -> ItemSend:
        return {
            "quick_id": quick_id,
            "batch_id": _manifest(state).batch_id,
            "validate": bool(state.get("validate")),
            "research": bool(state.get("research")),
        }

    # -- research ------------------------------------------------------------------------------------------
    async def research_router(state: BatchState, runtime: Runtime[GSDContext]) -> list[Send] | str:
        if not state.get("research"):
            return "plan_router"
        manifest = _manifest(state)
        todo = [
            i
            for i in manifest.items
            if i.status == "pending"
            and i.quick_id not in state.get("researched", [])
            and not await runtime.context.workspace.exists(f"{i.directory}/{i.quick_id}-RESEARCH.md")
        ]
        if not todo:
            return "plan_router"
        return [
            Send("research_one", send_arg(state, i.quick_id))
            for i in todo[: conc(state, runtime, len(todo), mutating=False)]
        ]

    def research_task(item_state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Any:
        async def build() -> str:
            manifest = await load_batch(runtime.context.workspace, item_state["batch_id"])
            item = manifest.item(item_state["quick_id"])
            return runtime.context.prompts.render(
                f"{_BATCH}/researcher",
                {
                    "description": item.description,
                    "item_dir": item.directory,
                    "quick_id": item.quick_id,
                    "state_path": ".planning/STATE.md",
                    "project_path": ".planning/PROJECT.md",
                    "agent_skills_researcher": await _skills(runtime, "gsd-phase-researcher"),
                },
            )

        return build()

    research_one_agent = ov.get(
        "researcher",
        agent_node(
            lambda s, c: replace(RESEARCHER, into=None),
            research_task,
            stage="quick-batch",
            update=lambda s, r: {"researched": [s["quick_id"]]},
        ),
    )

    # -- planning ------------------------------------------------------------------------------------------
    async def plan_router(state: BatchState, runtime: Runtime[GSDContext]) -> list[Send] | str:
        manifest = _manifest(state)
        ws = runtime.context.workspace
        if state.get("rounds", 0) > len(manifest.items) * 2:
            return "execute_router"
        todo = [
            i
            for i in manifest.items
            if i.status == "pending"
            and i.quick_id not in state.get("planned", [])
            and not await _plan_files(ws, i)
        ]
        if not todo:
            return "plan_persist"
        lowest = min(i.wave for i in todo)
        layer = [i for i in todo if i.wave == lowest]
        return [
            Send("plan_one", send_arg(state, i.quick_id))
            for i in layer[: conc(state, runtime, len(layer), mutating=False)]
        ]

    async def plan_one(item_state: ItemSend, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        ws = runtime.context.workspace
        manifest = await load_batch(ws, item_state["batch_id"])
        item = manifest.item(item_state["quick_id"])
        config = get_config()
        out = await plan_graph.ainvoke(
            {
                "kind": "batch",
                "quick_id": item.quick_id,
                "quick_dir": item.directory,
                "description": item.description,
                "validate_mode": bool(item_state.get("validate")),
                "research_mode": bool(item_state.get("research")),
                "state_path": ".planning/STATE.md",
                "project_path": ".planning/PROJECT.md",
                "catalog": _task_catalog(manifest),
                "batch_id": manifest.batch_id,
            },
            config,
            context=runtime.context,
        )
        update: dict[str, Any] = {"planned": [item.quick_id]}
        if out.get("status") != "planned":
            update["verified"] = {item.quick_id: f"failed: {out.get('reason') or 'planning failed'}"}
        return update

    async def plan_persist(state: BatchState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        """Step 4, items 6 and 8: failed planners are marked; ``depends_on`` / ``files_modified`` recompute the waves."""
        ws = runtime.context.workspace
        manifest = _manifest(state)
        for item in manifest.items:
            if item.status != "pending":
                continue
            failure = state.get("verified", {}).get(item.quick_id, "")
            if failure.startswith("failed:"):
                item.status, item.failure_reason = "failed", failure.removeprefix("failed: ")
                continue
            path = f"{item.directory}/{item.quick_id}-PLAN.md"
            if item.quick_id in state.get("planned", []) and await ws.exists(path):
                fm = extract_frontmatter(await ws.read_text(path))
                item.depends_on = [str(d) for d in (fm.get("depends_on") or [])]
                item.planned_files = [str(f) for f in (fm.get("files_modified") or [])]
            elif item.quick_id in state.get("planned", []):
                item.status, item.failure_reason = (
                    "failed",
                    f"Planner failed to create {item.quick_id}-PLAN.md",
                )
        try:
            assign_waves(manifest)
        except BatchError as error:
            emit(runtime, "warning", stage="quick-batch", message=str(error))
            for item in manifest.items:
                if item.status == "pending":
                    item.depends_on = []
            assign_waves(manifest)
        _propagate_blocked(manifest)
        await _write_manifest(ws, manifest)
        return {"manifest": manifest.model_dump(), "rounds": state.get("rounds", 0) + 1}

    def after_persist(state: Mapping[str, Any]) -> str:
        manifest = _manifest(state)
        unplanned = [
            i for i in manifest.items if i.status == "pending" and i.quick_id not in state.get("planned", [])
        ]
        return (
            "plan_router"
            if unplanned and state.get("rounds", 0) <= len(manifest.items) * 2
            else "execute_router"
        )

    # -- execution -----------------------------------------------------------------------------------------
    async def execute_router(state: BatchState, runtime: Runtime[GSDContext]) -> list[Send] | str:
        manifest = _manifest(state)
        ws = runtime.context.workspace
        ready = [
            i
            for i in manifest.items
            if i.status == "pending"
            and i.quick_id not in state.get("executed", [])
            and all(
                manifest.item(d).status == "complete" or manifest.item(d).quick_id in state.get("merged", [])
                for d in i.depends_on
            )
            and await _plan_files(ws, i)
        ]
        if not ready:
            return "verify_router"
        lowest = min(i.wave for i in ready)
        wave = [i for i in ready if i.wave == lowest]
        return [
            Send("execute_one", send_arg(state, i.quick_id))
            for i in wave[: conc(state, runtime, len(wave), mutating=True)]
        ]

    def execute_task(item_state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Any:
        async def build() -> str:
            manifest = await load_batch(runtime.context.workspace, item_state["batch_id"])
            item = manifest.item(item_state["quick_id"])
            return runtime.context.prompts.render(
                f"{_BATCH}/executor",
                {
                    "quick_id": item.quick_id,
                    "item_dir": item.directory,
                    "state_path": ".planning/STATE.md",
                    "agent_skills_executor": await _skills(runtime, "gsd-executor"),
                    "batch_id": manifest.batch_id,
                    "submodule_paths": await _submodule_paths(runtime.context.workspace),
                },
            )

        return build()

    execute_one_agent = ov.get(
        "executor",
        agent_node(
            _executor_spec,
            execute_task,
            stage="quick-batch",
            workspace_key=lambda s: s["quick_id"],
            update=lambda s, r: {"executed": [s["quick_id"]]},
        ),
    )

    async def execute_item(item_state: ItemSend, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        """One item's executor in its own isolation: the plan goes in, the SUMMARY comes out (docs are the coordinator's)."""
        ctx = runtime.context
        isolated = await ctx.workspaces.isolate(ctx.workspace, item_state["quick_id"])
        item = (await load_batch(ctx.workspace, item_state["batch_id"])).item(item_state["quick_id"])
        await _copy_artifacts(ctx.workspace, isolated, item, _SEEDED, overwrite=False)
        out = await execute_one_agent(item_state, runtime)
        await _copy_artifacts(isolated, ctx.workspace, item, _COLLECTED, overwrite=True)
        return dict(out)

    async def merge(state: BatchState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        """Step 7: the wave is integrated in its order; a conflicting item is failed and its isolation kept."""
        ctx = runtime.context
        manifest = _manifest(state)
        keys = [
            i.quick_id
            for i in manifest.items
            if i.quick_id in state.get("executed", [])
            and i.quick_id not in state.get("merged", [])
            and i.status == "pending"
        ]
        by_wave = sorted(
            keys, key=lambda q: (manifest.item(q).wave, [i.quick_id for i in manifest.items].index(q))
        )
        if ctx.workspaces.parallel and by_wave:
            report = await ctx.workspaces.integrate(ctx.workspace, by_wave)
            for key, why in report.conflicts.items():
                item = manifest.item(key)
                item.status, item.failure_reason = "failed", f"merge_failed: {why}"
            for key in report.pending:
                emit(
                    runtime,
                    "pending",
                    stage="quick-batch",
                    message=f"{key} waits for a conflicting earlier item",
                )
            merged = [k for k in by_wave if manifest.item(k).status == "pending" and k not in report.pending]
        else:
            merged = by_wave
        for key in merged:
            item = manifest.item(key)
            if not await ctx.workspace.exists(f"{item.directory}/{item.quick_id}-SUMMARY.md"):
                item.status, item.failure_reason = (
                    "failed",
                    f"Executor failed to create {item.quick_id}-SUMMARY.md",
                )
        merged = [k for k in merged if manifest.item(k).status == "pending"]
        _propagate_blocked(manifest)
        await _write_manifest(ctx.workspace, manifest)
        return {"manifest": manifest.model_dump(), "merged": [*state.get("merged", []), *merged]}

    # -- verification --------------------------------------------------------------------------------------
    async def verify_router(state: BatchState, runtime: Runtime[GSDContext]) -> list[Send] | str:
        if not state.get("validate"):
            return "complete"
        manifest = _manifest(state)
        todo = [
            i
            for i in manifest.items
            if i.status == "pending"
            and i.quick_id in state.get("merged", [])
            and f"v:{i.quick_id}" not in state.get("verified", {})
        ]
        if not todo:
            return "complete"
        return [
            Send("verify_one", send_arg(state, i.quick_id))
            for i in todo[: conc(state, runtime, len(todo), mutating=False)]
        ]

    def verify_task(item_state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Any:
        async def build() -> str:
            manifest = await load_batch(runtime.context.workspace, item_state["batch_id"])
            item = manifest.item(item_state["quick_id"])
            return runtime.context.prompts.render(
                f"{_BATCH}/verifier",
                {
                    "item_dir": item.directory,
                    "quick_id": item.quick_id,
                    "description": item.description,
                    "agent_skills_verifier": await _skills(runtime, "gsd-verifier"),
                },
            )

        return build()

    async def verify_update(
        item_state: ItemSend, runtime: Runtime[GSDContext], result: Any
    ) -> dict[str, Any]:
        manifest = await load_batch(runtime.context.workspace, item_state["batch_id"])
        item = manifest.item(item_state["quick_id"])
        try:
            read = await read_verification_status(
                PlanningTree(runtime.context.workspace), item.directory, phase_number=""
            )
            status = read.status or "missing"
        except VerificationStatusError as error:
            return {"verified": {f"v:{item.quick_id}": f"fail: {error}"}}
        route = {"passed": "complete", "human_needed": "human_needed"}.get(status, "fail")
        return {"verified": {f"v:{item.quick_id}": f"{route}: {status}"}}

    verify_agent = agent_node(
        lambda s, c: AgentSpec(role="core/agents/gsd-verifier", result=None),
        verify_task,
        stage="quick-batch",
        update=lambda s, r: {},
    )

    async def verify_default(item_state: ItemSend, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        await verify_agent(item_state, runtime)
        return await verify_update(item_state, runtime, None)

    verify_node = ov.get("verifier", verify_default)

    # -- completion ----------------------------------------------------------------------------------------
    async def complete(state: BatchState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        """Step 9: ``complete`` only for an item that merged and (with validate) verified; STATE.md rows; the final commit."""
        ctx = runtime.context
        manifest = _manifest(state)
        tree = PlanningTree(ctx.workspace)
        today = datetime.now(UTC).date().isoformat()
        head = await _short_head(ctx.workspace)
        files: list[str] = [".planning/STATE.md", manifest.path()]
        for item in manifest.items:
            verdict = state.get("verified", {}).get(f"v:{item.quick_id}", "")
            if item.status == "pending" and item.quick_id in state.get("merged", []):
                if state.get("validate") and not verdict.startswith("complete"):
                    if verdict.startswith("human_needed"):
                        item.status, item.verification = "human_needed", verdict
                    else:
                        item.status, item.failure_reason, item.verification = (
                            "failed",
                            verdict or "verification produced no result",
                            verdict,
                        )
                else:
                    item.status, item.commit, item.verification = "complete", head or None, verdict or None
                    await record_quick_task(
                        tree,
                        quick_id=item.quick_id,
                        slug=item.slug,
                        description=item.description,
                        commit=head,
                        status=("Verified" if state.get("validate") else None),
                        today=today,
                    )
            files.extend(
                f"{item.directory}/{item.quick_id}-{n}.md"
                for n in ("PLAN", "SUMMARY", "RESEARCH", "VERIFICATION")
            )
        _propagate_blocked(manifest)
        await _write_manifest(ctx.workspace, manifest)
        await _commit(ctx, f"docs(quick-batch-{manifest.batch_id}): {len(manifest.items)} item(s)", files)
        counts = {
            s: sum(i.status == s for i in manifest.items)
            for s in ("complete", "failed", "human_needed", "blocked")
        }
        emit(
            runtime,
            "quick_batch_complete",
            stage="quick-batch",
            message=f"QUICK BATCH COMPLETE: {manifest.batch_id}",
            counts=counts,
        )
        status = "complete" if counts["complete"] == len(manifest.items) else "partial"
        return {
            "status": status,
            "manifest": manifest.model_dump(),
            "items": [i.model_dump() for i in manifest.items],
        }

    async def finish_output(state: BatchState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        return {}

    async def blocked(state: BatchState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        info = state.get("blocked")
        emit(runtime, "blocked", stage="quick-batch", message=info.message if info else "")
        return {"status": "blocked"}

    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        BatchState, context_schema=GSDContext, input_schema=BatchInput, output_schema=BatchOutput
    )
    add_code_node(builder, "load", load)
    add_any(builder, "pre", lambda state: {})
    add_any(builder, "research_router", lambda state: {})
    add_any(builder, "research_one", research_one_agent, retry_policy=None)
    add_any(builder, "plan_router", lambda state: {})
    add_any(builder, "plan_one", plan_one, retry_policy=None)
    add_code_node(builder, "plan_persist", plan_persist)
    add_any(builder, "execute_router", lambda state: {})
    add_any(builder, "execute_one", execute_item, retry_policy=None)
    add_code_node(builder, "merge", merge)
    add_any(builder, "verify_router", lambda state: {})
    add_any(builder, "verify_one", verify_node, retry_policy=None)
    add_code_node(builder, "complete", complete)
    add_any(builder, "blocked", blocked)

    builder.add_edge(START, "load")
    builder.add_conditional_edges(
        "load", lambda s: "blocked" if s.get("status") == "blocked" else "pre", ["pre", "blocked"]
    )
    add_hook_point(builder, "quick:pre", stage="quick-batch", source="pre", next_node="research_router")
    builder.add_conditional_edges("research_router", research_router, ["research_one", "plan_router"])
    builder.add_edge("research_one", "research_router")
    builder.add_conditional_edges("plan_router", plan_router, ["plan_one", "plan_persist", "execute_router"])
    builder.add_edge("plan_one", "plan_router")
    builder.add_conditional_edges("plan_persist", after_persist, ["plan_router", "execute_router"])
    builder.add_conditional_edges("execute_router", execute_router, ["execute_one", "verify_router"])
    builder.add_edge("execute_one", "merge")
    builder.add_edge("merge", "execute_router")
    builder.add_conditional_edges("verify_router", verify_router, ["verify_one", "complete"])
    builder.add_edge("verify_one", "verify_router")
    add_hook_point(
        builder, "quick:post", stage="quick-batch", source="complete", next_node=END, blocked_node=None
    )
    builder.add_edge("blocked", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


def _propagate_blocked(manifest: BatchManifest) -> None:
    """A pending item whose dependency failed (or is blocked) is blocked (``resumeBatch``'s propagation)."""
    changed = True
    while changed:
        changed = False
        for item in manifest.items:
            if item.status == "pending" and any(
                manifest.item(d).status in ("failed", "blocked")
                for d in item.depends_on
                if d in {i.quick_id for i in manifest.items}
            ):
                item.status, item.failure_reason, changed = "blocked", "a dependency failed", True


__all__ = [
    "BATCHES_DIR",
    "MAX_PLAN_CHECKS",
    "QUICK_DIR",
    "BatchError",
    "BatchItem",
    "BatchManifest",
    "FastInput",
    "FastOutput",
    "PlanCheckInput",
    "PlanCheckOutput",
    "QuickInput",
    "QuickOutput",
    "append_quick_row",
    "assign_waves",
    "build_fast_graph",
    "build_plan_check_graph",
    "build_quick_batch_graph",
    "build_quick_graph",
    "compute_waves",
    "create_batch",
    "effective_concurrency",
    "load_batch",
    "make_slug",
    "normalise_flags",
    "parse_task_list",
    "quick_id_at",
    "quick_row",
    "record_quick_task",
]
