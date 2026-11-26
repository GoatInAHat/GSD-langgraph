"""Node builders shared by the stage graphs: loop points, questions, agents, commits.

* :func:`hook_point` builds the node of a loop point (upstream's dispatch rules, run by
  :func:`gsd_langgraph.hooks.run_point`); :func:`point_router` is the edge into it, which skips an
  empty point at run time.
* :func:`ask_node` asks at most once per node (rules, policy, one interrupt) and records the answers.
* :func:`agent_node` runs one agent per node; add it with :func:`add_agent_node` (no retry policy,
  the node timeout, the error handler that turns limits into :class:`~gsd_langgraph.agents.AgentLimitReached`).
* :func:`add_code_node` adds a deterministic node with the retry policy of transient I/O errors.
* :func:`commit_node` commits planning files through ``GitWorkspace.commit`` when ``commit_docs`` holds.
* :func:`replaceable` lets a caller's ``Step(replaces=name)`` take a node's place.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from langchain_core.tools import BaseTool
from langgraph.graph import StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, RetryPolicy
from pydantic import BaseModel

from gsd_langgraph.agents import AgentSpec, add_agent_node, run_agent
from gsd_langgraph.context import GSDContext, default_code_retry
from gsd_langgraph.core.state import PhaseRef
from gsd_langgraph.hooks import HookInput, HookReport, point_router, run_point
from gsd_langgraph.interaction import Answer, Question, Rule, ask_many, record
from gsd_langgraph.workspace.protocol import GitWorkspace, WorkspaceError

DEFAULT_CODE_RETRY: RetryPolicy = default_code_retry()
"""The retry policy of deterministic nodes, fixed when a graph is built (:func:`gsd_langgraph.context.default_code_retry`)."""


def lazy_graph(override: Any, build: Callable[[], Any]) -> Callable[[], Any]:
    """The sub-stage graph a node runs: ``override`` when given, else ``build()``, built once and kept.

    A factory calls this at build time and the node calls the result, so the default subgraph is
    compiled once per factory call (not per execution) and still only when it is first needed, which
    keeps the import cycles between stages lazy.  ``build`` should pass the factory's ``store`` on.
    """
    cache: list[Any] = []

    def get() -> Any:
        if override is not None:
            return override
        if not cache:
            cache.append(build())
        return cache[0]

    return get


async def _maybe(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def phase_number(state: Mapping[str, Any]) -> str | None:
    """The phase number of a stage state (``phase`` as a :class:`PhaseRef`, a mapping or a string)."""
    phase = state.get("phase")
    if phase is None:
        return None
    if isinstance(phase, PhaseRef):
        return phase.number
    if isinstance(phase, Mapping):
        value = phase.get("number")
        return None if value is None else str(value)
    return str(phase)


def emit(
    runtime: Runtime[GSDContext],
    kind: str,
    *,
    stage: str = "",
    phase: str | None = None,
    message: str = "",
    **data: Any,
) -> None:
    """Write a progress event on the custom stream (nothing is printed, nothing is kept in state)."""
    runtime.stream_writer({"kind": kind, "stage": stage, "phase": phase, "message": message, "data": data})


# -- loop points --------------------------------------------------------------------------------
def hook_point(
    point: str,
    *,
    stage: str,
    paths: Callable[[Mapping[str, Any]], Mapping[str, str]] | None = None,
    exclude_capabilities: Sequence[str] = (),
) -> Callable[[Mapping[str, Any], Runtime[GSDContext]], Awaitable[dict[str, Any]]]:
    """The node of a loop point.

    It returns ``contributions`` (role -> fragments, for the ``contributions`` channel),
    ``hook_reports``, ``hook_outputs`` (step name -> the mapping the step returned) and ``blocked`` (a :class:`~gsd_langgraph.hooks.BlockedInfo` when a blocking
    gate blocked or a halting step failed, else ``None``).  Route after it with :func:`blocked_router`.
    ``exclude_capabilities`` names capabilities whose hooks at this point the stage runs with nodes
    of its own (for instance the phase researcher of the ``research`` capability in the plan graph).
    """

    async def node(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
        config = await runtime.context.gsd_config()
        given = dict(paths(state)) if paths else {}
        ref = state.get("phase")
        if isinstance(ref, PhaseRef) and ref.dir and "phase_dir" not in given:
            given["phase_dir"] = ref.dir  # gates read it before falling back to find_phase
        hook_input = HookInput(
            point=point,
            stage=stage,
            phase=phase_number(state),
            paths=given,
            state=dict(state),
            config=config,
        )
        result = await run_point(point, hook_input, runtime, exclude_capabilities=exclude_capabilities)
        emit(
            runtime,
            "hooks",
            stage=stage,
            phase=hook_input.phase,
            message=point,
            reports=[r.model_dump() for r in result.reports],
        )
        return {
            "contributions": {k: list(v) for k, v in result.contributions.items()},
            "hook_reports": result.reports,
            "hook_outputs": {k: dict(v) for k, v in result.outputs.items()},
            "blocked": result.blocked,
        }

    node.__name__ = f"hooks_{point.replace(':', '_')}"
    return node


def blocked_router(next_node: str, blocked_node: str = "blocked") -> Callable[[Mapping[str, Any]], str]:
    """After a hook node: to ``blocked_node`` when the point blocked, else to ``next_node``."""

    def route(state: Mapping[str, Any]) -> str:
        return blocked_node if state.get("blocked") is not None else next_node

    return route


def add_hook_point(
    builder: StateGraph[Any, Any, Any, Any],
    point: str,
    *,
    stage: str,
    source: str,
    next_node: str,
    blocked_node: str | None = "blocked",
    paths: Callable[[Mapping[str, Any]], Mapping[str, str]] | None = None,
    exclude_capabilities: Sequence[str] = (),
    name: str | None = None,
) -> str:
    """Wire a loop point between ``source`` and ``next_node``: router edge, hook node, blocked route.

    Returns the hook node's name (``hooks_<point>`` by default).
    """
    node_name = name or f"hooks_{point.replace(':', '_')}"
    hook_node: Any = hook_point(point, stage=stage, paths=paths, exclude_capabilities=exclude_capabilities)
    builder.add_node(node_name, hook_node)
    builder.add_conditional_edges(
        source,
        point_router(point, node_name, next_node, exclude_capabilities=exclude_capabilities),
        [node_name, next_node],
    )
    if blocked_node is None:
        builder.add_edge(node_name, next_node)
    else:
        builder.add_conditional_edges(
            node_name, blocked_router(next_node, blocked_node), [next_node, blocked_node]
        )
    return node_name


def replaceable(
    name: str,
    node: Callable[..., Any],
) -> Callable[[Mapping[str, Any], Runtime[GSDContext]], Awaitable[Any]]:
    """Wrap a node so that an active ``Step(replaces=name)`` skips it (the step runs at its own point)."""

    async def wrapped(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Any:
        config = await runtime.context.gsd_config()
        replacing = runtime.context.hooks.replacing(name, config)
        if replacing:
            emit(runtime, "replaced", message=name, by=[s.name for s in replacing])
            return {
                "hook_reports": [
                    HookReport(
                        point=name,
                        hook=s.name,
                        kind="step",
                        outcome="skip",
                        message=f"{name} replaced by {s.name}",
                        capability=s.capability,
                    )
                    for s in replacing
                ]
            }
        params = inspect.signature(node).parameters
        out = node(state, runtime) if len(params) >= 2 else node(state)
        return await _maybe(out)

    wrapped.__name__ = getattr(node, "__name__", name)
    return wrapped


# -- questions ----------------------------------------------------------------------------------
QuestionBuilder = Callable[[Mapping[str, Any], Runtime[GSDContext]], Any]


def ask_node(
    questions: QuestionBuilder,
    *,
    rules: Sequence[Rule] = (),
    then: Callable[[Mapping[str, Any], list[Question], list[Answer]], Any] | None = None,
) -> Callable[[Mapping[str, Any], Runtime[GSDContext]], Awaitable[Any]]:
    """A node that asks at most once: ``questions(state, runtime)`` builds one question or several.

    The answers are recorded in the ``answers`` channel; ``then(state, questions, answers)`` adds the
    stage's own update (a dict) or routing (a ``Command``), and may be async.
    """

    async def node(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Any:
        built = await _maybe(questions(state, runtime))
        qs: list[Question] = [built] if isinstance(built, Question) else list(built or [])
        if not qs:
            out = await _maybe(then(state, [], [])) if then else {}
            return out
        answers = await ask_many(qs, runtime, state, rules=rules)
        records = {"answers": record(qs, answers)}
        if then is None:
            return records
        out = await _maybe(then(state, qs, answers))
        if isinstance(out, Command):
            update = dict(out.update or {}) if isinstance(out.update, Mapping) else {}
            return Command(goto=out.goto, update={**records, **update}, graph=out.graph)
        return {**records, **(out or {})}

    return node


# -- agents -------------------------------------------------------------------------------------
def agent_node(
    spec: AgentSpec | Callable[[Mapping[str, Any], GSDContext], AgentSpec],
    task: Callable[[Mapping[str, Any], Runtime[GSDContext]], Any],
    *,
    output_key: str = "result",
    stage: str = "",
    workspace_key: Callable[[Mapping[str, Any]], str | None] | None = None,
    extra_tools: Callable[[Mapping[str, Any], Runtime[GSDContext]], Sequence[BaseTool]] | None = None,
    update: Callable[[Mapping[str, Any], BaseModel], Any] | None = None,
) -> Callable[[Mapping[str, Any], Runtime[GSDContext]], Awaitable[Any]]:
    """A node that runs exactly one agent and writes its result to ``output_key``.

    ``task(state, runtime)`` renders the spawn prompt (sync or async).  ``workspace_key(state)``,
    when it returns a key, runs the agent in ``ctx.workspaces.isolate(ctx.workspace, key)`` (the
    factory is idempotent, so a re-run finds its own worktree).  Contributions collected for the
    role (``spec.into``) are appended to its system prompt.  ``update(state, result)`` replaces the
    default ``{output_key: result}`` update (it may return a ``Command``).
    """

    async def node(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Any:
        ctx = runtime.context
        resolved = spec(state, ctx) if callable(spec) and not isinstance(spec, AgentSpec) else spec
        assert isinstance(resolved, AgentSpec)
        prompt = await _maybe(task(state, runtime))
        workspace = ctx.workspace
        key = workspace_key(state) if workspace_key else None
        if key:
            workspace = await ctx.workspaces.isolate(ctx.workspace, key)
        into = resolved.into
        contributions: Sequence[str] = ()
        if into:
            contributions = (state.get("contributions") or {}).get(into, ())
        result = await run_agent(
            resolved,
            str(prompt),
            runtime,
            workspace=workspace,
            contributions=contributions,
            extra_tools=list(extra_tools(state, runtime)) if extra_tools else (),
            state=state,
            stage=stage,
            phase=phase_number(state),
        )
        if update is not None:
            return await _maybe(update(state, result))
        return {output_key: result}

    return node


def add_code_node(
    builder: StateGraph[Any, Any, Any, Any],
    name: str,
    node: Callable[..., Any],
    *,
    retry_policy: RetryPolicy | None = DEFAULT_CODE_RETRY,
    **kwargs: Any,
) -> None:
    """Add a deterministic node with the retry policy of transient workspace I/O errors."""
    builder.add_node(name, node, retry_policy=retry_policy, **kwargs)


# -- commits ------------------------------------------------------------------------------------
def commit_node(
    message: str | Callable[[Mapping[str, Any]], str],
    paths: Sequence[str] | Callable[[Mapping[str, Any]], Sequence[str]],
    *,
    output_key: str | None = None,
    respect_commit_docs: bool = True,
) -> Callable[[Mapping[str, Any], Runtime[GSDContext]], Awaitable[dict[str, Any]]]:
    """A node that commits ``paths`` with ``message`` through ``GitWorkspace.commit``.

    Skipped (an event says why) when the workspace has no git, or when ``respect_commit_docs`` and
    the project's ``commit_docs`` is off, as upstream's ``gsd-tools commit`` does.  Committing is
    idempotent: with nothing staged it records no commit.
    """

    async def node(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
        ctx = runtime.context
        text = message(state) if callable(message) else message
        files = list(paths(state) if callable(paths) else paths)
        if respect_commit_docs and not (await ctx.gsd_config()).effective_commit_docs:
            emit(runtime, "commit_skipped", message="commit_docs is false", paths=files)
            return {output_key: None} if output_key else {}
        workspace = ctx.workspace
        if not isinstance(workspace, GitWorkspace):
            emit(runtime, "commit_skipped", message="the workspace has no git", paths=files)
            return {output_key: None} if output_key else {}
        existing = [f for f in files if await workspace.exists(f)]
        try:
            sha = await workspace.commit(text, existing) if existing or not files else None
        except (
            WorkspaceError
        ) as exc:  # LocalWorkspace outside a repository: no git, as upstream outside a repo
            emit(runtime, "commit_skipped", message=f"the workspace has no git ({exc})", paths=files)
            return {output_key: None} if output_key else {}
        emit(runtime, "commit", message=text, sha=sha, paths=existing)
        return {output_key: sha} if output_key else {}

    return node


__all__ = [
    "DEFAULT_CODE_RETRY",
    "add_agent_node",
    "add_code_node",
    "add_hook_point",
    "agent_node",
    "ask_node",
    "blocked_router",
    "commit_node",
    "emit",
    "hook_point",
    "phase_number",
    "point_router",
    "replaceable",
]
