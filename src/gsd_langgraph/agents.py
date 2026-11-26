"""The agent runner and the conversation loop.

:func:`run_agent` runs one upstream role as a fresh agent: ``langchain.agents.create_agent`` with
the role's system prompt (context profile, agent body, contributions, language directive), the
role's tools (its frontmatter ``tools:`` intersected with the tools present), structured output
through ``ToolStrategy`` and the middleware of :func:`agent_middleware`.  It is invoked with one
human message, the rendered spawn prompt, as upstream's subagents were.

Rules of the graph code built on it:

* **one agent run per node or per ``Send`` task**, never two in one node function;
* agent nodes get no ``RetryPolicy`` (it would restart the whole agent run): transient model and
  tool errors are retried inside the agent by middleware;
* the model-call limit, the tool-call limit and a timeout end the run with an
  :class:`AgentLimitReached` value, which the stage routes as upstream routes an empty or
  truncated return.

What resume guarantees: the agent graph is invoked inside its node with the node's config, so it
inherits the checkpointer and is checkpointed as a namespaced subgraph.  After an interrupt inside
one of its tools it resumes at that tool call; after an exception or a crash it resumes from its
last completed step, so the model calls before it are not repeated.  The step in flight when the
crash happened runs again.  Use ``durability="sync"`` for crash-exact resume.

:func:`conversation_graph` runs a conversational role (upstream's discussion and questioning
roles, which talk to the person in plain text and end their turn): one agent turn per node; a turn
that ends in plain text is checked by the recoveries, then by ``done``, then relayed to the person
as a free-text question, and the answer continues the same history.
"""

from __future__ import annotations

import asyncio
import operator
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    ModelRetryMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
    ToolRetryMiddleware,
)
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, ToolException
from langgraph.errors import GraphBubbleUp, NodeTimeoutError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime
from langgraph.types import Command
from pydantic import BaseModel, ValidationError

from gsd_langgraph.context import GSDContext
from gsd_langgraph.guards.middleware import GuardContext
from gsd_langgraph.interaction import AnsweredQuestion, Question, ask
from gsd_langgraph.models import role_name
from gsd_langgraph.prompts.registry import RoleSpec
from gsd_langgraph.results import describe_strategy
from gsd_langgraph.skills import CORE_SKILL_DIRS, PI_SKILL_DIRS, build_catalog
from gsd_langgraph.tools.catalog import select_tools
from gsd_langgraph.tools.env import ToolEnv
from gsd_langgraph.workspace.protocol import Workspace, WorkspaceError

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph


@dataclass(frozen=True)
class AgentSpec:
    """One upstream role run as an agent.

    ``role`` is the prompt registry key of the agent definition (``core/agents/gsd-planner``).
    ``result`` is the structured return (a pydantic model or a union of them, discriminated on the
    upstream marker); ``None`` means the agent's final text is its result (:class:`AgentReply`).
    ``tools`` overrides the role's frontmatter list (globs allowed).  ``model_role`` is the
    :class:`~gsd_langgraph.models.ModelRegistry` key (default: the role's bare name).  ``into`` is
    the name under which loop-point contributions target this role (``planner``, ``executor``, ...).
    """

    role: str
    result: Any = None
    tools: Sequence[str] | None = None
    model_role: str | None = None
    phase_type: str | None = None
    into: str | None = None
    exclude_tools: Sequence[str] = ()

    @property
    def name(self) -> str:
        """The bare role name (``gsd-planner``)."""
        return role_name(self.role)


class AgentResult(BaseModel):
    """Base of structured role results: the upstream return marker and the markdown returned with it."""

    marker: str
    body: str = ""


class AgentReply(BaseModel):
    """The final text of an agent run that has no structured result (or that ended without one)."""

    text: str = ""


class AgentLimitReached(BaseModel):
    """Returned, not raised, when a model-call limit, a tool-call limit or a timeout ends a run."""

    limit: Literal["model_calls", "tool_calls", "timeout"]
    partial: str = ""


class _AgentTimeout(TimeoutError):
    """The run's own bound (``limits.node_timeout``) expired; any other ``TimeoutError`` is not a limit."""


# -- middleware ---------------------------------------------------------------------------------
_TRANSIENT_NAMES = frozenset(
    {
        "APIConnectionError",
        "APITimeoutError",
        "RateLimitError",
        "InternalServerError",
        "ServiceUnavailableError",
        "OverloadedError",
        "ConnectError",
        "ReadTimeout",
        "ConnectTimeout",
        "RemoteProtocolError",
    }
)


def transient_model_error(error: BaseException) -> bool:
    """Whether a model error is worth retrying: connection, timeout, rate limit, 5xx, or a retryable ModelError."""
    if isinstance(error, GraphBubbleUp | ValidationError):
        return False
    retryable = getattr(error, "is_retryable", None)
    if isinstance(retryable, bool):
        return retryable
    if any(cls.__name__ in _TRANSIENT_NAMES for cls in type(error).__mro__):
        return True
    status = getattr(error, "status_code", None)
    if isinstance(status, int) and (status in (408, 409, 429) or status >= 500):
        return True
    return isinstance(error, ConnectionError | TimeoutError)


def tool_error_reaches_model(error: BaseException) -> bool:
    """Every failure of a tool call but a graph interrupt is the model's to read."""
    return not isinstance(error, GraphBubbleUp)


def tool_error_text(error: Exception) -> str:
    """The text a failed tool call returns to the model."""
    return f"Error: {error}"


class ToolErrorToModel(ToolRetryMiddleware):
    """LangChain's tool retry middleware with no retry: a failed tool call becomes the model's error message."""

    def __init__(self) -> None:
        super().__init__(max_retries=0, retry_on=tool_error_reaches_model, on_failure=tool_error_text)


def transient_tool_error(error: BaseException) -> bool:
    """Whether a tool error is worth retrying: connection and timeout errors, transient ``OSError``."""
    if isinstance(error, GraphBubbleUp | ToolException | WorkspaceError | ValidationError | ValueError):
        return False
    if isinstance(
        error, FileNotFoundError | IsADirectoryError | NotADirectoryError | PermissionError | FileExistsError
    ):
        return False
    return isinstance(error, ConnectionError | TimeoutError | OSError)


def agent_middleware(
    spec: AgentSpec,
    ctx: GSDContext,
    *,
    guard_context: GuardContext | None = None,
    summary_model: Any = None,
) -> list[AgentMiddleware]:  # type: ignore[type-arg]
    """The middleware of an agent run, in this order.

    0. a tool call that fails (any exception but a graph interrupt) returns ``Error: <message>`` to the
       model, as the upstream runtime returns a failed tool's error, instead of ending the run;
    1. the tool guards of ``ctx.guards`` (``wrap_tool_call``; omitted without a ``guard_context``);
    2. ``ToolRetryMiddleware(max_retries=limits.tool_retries)``, transient tool errors only;
    3. ``ModelRetryMiddleware(max_retries=limits.model_retries)``, transient model errors only, and
       :class:`LeakedToolCallRetry` (a tool call that the server left as text) with the same bound;
    4. ``ModelFallbackMiddleware(*fallbacks)`` when the registry has fallbacks for the role;
    5. ``ModelCallLimitMiddleware(run_limit=limits.agent_model_calls, exit_behavior="error")``;
    6. ``ToolCallLimitMiddleware(run_limit=limits.agent_tool_calls, exit_behavior="error")``;
    7. ``SummarizationMiddleware`` triggered at ``summarize_at`` of the context window (in tokens).
    """
    limits = ctx.limits
    out: list[Any] = [ToolErrorToModel()]
    if guard_context is not None:
        out.extend(ctx.guards.middleware(guard_context))
    out.append(
        ToolRetryMiddleware(
            max_retries=limits.tool_retries,
            retry_on=transient_tool_error,
            on_failure="continue",
            initial_delay=limits.retry_initial_delay,
        )
    )
    out.append(
        ModelRetryMiddleware(
            max_retries=limits.model_retries,
            retry_on=transient_model_error,
            on_failure="error",
            initial_delay=limits.retry_initial_delay,
        )
    )
    out.append(LeakedToolCallRetry(max_retries=limits.model_retries))
    model_key = spec.model_role or spec.name
    fallbacks = ctx.models.fallbacks_for(model_key, max_output_tokens=limits.max_output_tokens)
    if fallbacks:
        out.append(ModelFallbackMiddleware(*fallbacks))
    out.append(ModelCallLimitMiddleware(run_limit=limits.agent_model_calls, exit_behavior="error"))
    out.append(ToolCallLimitMiddleware(run_limit=limits.agent_tool_calls, exit_behavior="error"))
    summary = summary_model or ctx.models.for_role(model_key, phase_type=spec.phase_type)
    out.append(
        SummarizationMiddleware(
            summary,
            trigger=("tokens", max(1, int(limits.context_window * limits.summarize_at))),
        )
    )
    return out


LEAKED_TOOL_CALL = re.compile(
    r"<[|\uff5c]DSML[|\uff5c]|<[|\uff5c]tool[▁_]calls?[▁_](?:section[▁_])?begin[|\uff5c]>|<tool_call>|<function=\w"
)
"""Tool-call markup of open-weights chat templates that reached the text because the server did not parse it."""


def leaked_tool_call(message: BaseMessage) -> bool:
    """Whether ``message`` is an AI turn without tool calls whose text is an unparsed tool call."""
    return (
        isinstance(message, AIMessage)
        and not message.tool_calls
        and LEAKED_TOOL_CALL.search(message_text(message)) is not None
    )


class LeakedToolCallRetry(AgentMiddleware):  # type: ignore[type-arg]
    """Asks the model again when its turn is a tool call that the server left as text.

    The turn carries the model's own tool-call markup instead of a tool call; read as text it would end
    the agent or go to the person as a question.  It is a transport failure of the turn, so it is
    retried as a failed model call is, at most ``max_retries`` times; the last answer stands.
    """

    def __init__(self, max_retries: int) -> None:
        super().__init__()
        self.max_retries = max_retries

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        response = handler(request)
        for _ in range(self.max_retries):
            if not _leaked(response):
                break
            response = handler(request)
        return response

    async def awrap_model_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        response = await handler(request)
        for _ in range(self.max_retries):
            if not _leaked(response):
                break
            response = await handler(request)
        return response


def _leaked(response: Any) -> bool:
    messages = response.result if hasattr(response, "result") else [response]
    return any(leaked_tool_call(m) for m in messages)


# -- running ------------------------------------------------------------------------------------
def message_text(message: BaseMessage | None) -> str:
    """The text content of a message (string content or the text blocks of a list)."""
    if message is None:
        return ""
    content = message.content
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, Mapping) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "\n".join(parts)


def last_ai_text(messages: Sequence[BaseMessage]) -> str:
    """The text of the last AI message."""
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            return message_text(message)
    return ""


@dataclass(frozen=True)
class _Prepared:
    agent: Any
    config: dict[str, Any]


async def project_context_block(prompts: Any, workspace: Workspace, instruction_file: str | None) -> str:
    """The project's instruction file under ``# Project Context`` (``gsd-agent-core/src/system-prompt.ts:74-81``).

    The original harness loaded the project's instruction file into every agent session (Claude Code
    its ``CLAUDE.md``, gsd-pi its context files); the carried prompts rely on it.  ``instruction_file``
    is ``config.instruction_file``; ``""`` when it is unset or the file does not exist.
    """
    from gsd_langgraph.pi.literals import lit

    if not instruction_file:
        return ""
    try:
        if not await workspace.exists(instruction_file):
            return ""
        content = await workspace.read_text(instruction_file)
    except (OSError, WorkspaceError):
        return ""
    return (
        lit(prompts, "context.project_heading")
        + lit(prompts, "context.project_lead")
        + lit(prompts, "context.project_file", instruction_file, content)
    )


async def _prepare(
    spec: AgentSpec,
    runtime: Runtime[GSDContext],
    *,
    workspace: Workspace | None = None,
    contributions: Sequence[str] = (),
    extra_tools: Sequence[BaseTool] = (),
    state: Mapping[str, Any] | None = None,
    stage: str | None = None,
    phase: str | None = None,
    system_prompt: str | None = None,
    catalog: Any = None,
    compact: bool | None = None,
    name: str | None = None,
) -> _Prepared:
    ctx = runtime.context
    ws = workspace or ctx.workspace
    config = await ctx.gsd_config()
    is_pi = spec.role.startswith("pi/")
    if compact is None:
        compact = False if is_pi else await ctx.compact()
    language = await ctx.response_language()
    if system_prompt is not None and spec.role not in ctx.prompts:
        # A child with an explicit system prompt and no role file (the harness's built-in general-purpose
        # agent): every tool of the environment, as that agent had.
        role = RoleSpec(key=spec.role, name=spec.role.rsplit("/", 1)[-1], description="", tools=(), body="")
    else:
        role = ctx.prompts.role(spec.role, compact=compact)
    prompt = (
        system_prompt
        if system_prompt is not None
        else ctx.prompts.system_prompt(
            spec.role,
            compact=compact,
            contributions=contributions,
            context_profile=config.context if isinstance(config.context, str) else None,
            language=language,
        )
    )
    if not is_pi:
        # The original harness loaded the project's instruction file into every session of the core edition.
        prompt = (prompt or "").rstrip("\n") + await project_context_block(
            ctx.prompts, ws, config.instruction_file
        )
        prompt = prompt if prompt.strip() else ""
    if catalog is None:
        catalog = await build_catalog(
            ws,
            sources=ctx.skills,
            prompts=ctx.prompts,
            config=config,
            dirs=PI_SKILL_DIRS if is_pi else CORE_SKILL_DIRS,
            agent_type=role.name,
            include_package=is_pi,
        )
    env = ToolEnv(
        runtime=runtime, workspace=ws, role=spec.role, compact=compact, skills=catalog, state=state or {}
    )
    exclude = list(spec.exclude_tools)
    if config.workflow.text_mode and not is_pi:
        exclude.append("AskUserQuestion")
    tools = select_tools(
        spec.tools if spec.tools is not None else (role.tools or None),
        env,
        extra=extra_tools,
        exclude=exclude,
    )
    model_key = spec.model_role or spec.name
    model = ctx.models.for_role(
        model_key, phase_type=spec.phase_type, max_output_tokens=ctx.limits.max_output_tokens
    )
    window = (await ctx.gsd_pi_config()).context_window_override if is_pi else None
    middleware = agent_middleware(
        spec,
        ctx.evolve(limits=replace(ctx.limits, context_window=window)) if window else ctx,
        guard_context=GuardContext(workspace=ws, config=config, prompts=ctx.prompts, role=spec.role),
    )
    response_format = (
        describe_strategy(ToolStrategy(spec.result), ctx.prompts) if spec.result is not None else None
    )
    label = name or spec.name
    agent = create_agent(
        model,
        tools,
        system_prompt=prompt or None,  # an explicit empty prompt sends no system message
        response_format=response_format,
        middleware=middleware,
        name=label.replace(":", "_"),
    )
    run_config: dict[str, Any] = {
        "run_name": f"gsd:{label}",
        "tags": ["gsd", label],
        "metadata": {"gsd_role": label, "gsd_stage": stage or "", "gsd_phase": phase or ""},
    }
    return _Prepared(agent, run_config)


def _limit_from(error: BaseException) -> AgentLimitReached | None:
    if isinstance(error, ModelCallLimitExceededError):
        return AgentLimitReached(limit="model_calls")
    if isinstance(error, ToolCallLimitExceededError):
        return AgentLimitReached(limit="tool_calls")
    if isinstance(error, NodeTimeoutError | _AgentTimeout):
        return AgentLimitReached(limit="timeout")
    return None


_LIMITS = (ModelCallLimitExceededError, ToolCallLimitExceededError, _AgentTimeout)


async def _invoke(prepared: _Prepared, messages: list[AnyMessage], timeout: float | None) -> dict[str, Any]:
    """Invoke the agent; when ``timeout`` is set and it expires, raise :class:`_AgentTimeout`.

    A ``TimeoutError`` raised by a tool or by the model transport (after the retries of the middleware)
    is not the run's bound and propagates unchanged, to the node's retry policy or the caller.
    """
    call = prepared.agent.ainvoke({"messages": messages}, prepared.config)
    if timeout is None:
        result: dict[str, Any] = await call
        return result
    try:
        async with asyncio.timeout(timeout) as bound:
            result = await call
    except TimeoutError as error:
        if bound.expired():
            raise _AgentTimeout(f"agent run exceeded limits.node_timeout ({timeout}s)") from error
        raise
    return result


@dataclass(frozen=True)
class AgentRun:
    """The outcome of :func:`invoke_agent`: the final messages, the structured response, or the limit that ended it."""

    messages: list[BaseMessage]
    structured: Any = None
    limit: AgentLimitReached | None = None


async def invoke_agent(
    spec: AgentSpec,
    task: str,
    runtime: Runtime[GSDContext],
    *,
    workspace: Workspace | None = None,
    contributions: Sequence[str] = (),
    extra_tools: Sequence[BaseTool] = (),
    state: Mapping[str, Any] | None = None,
    stage: str | None = None,
    phase: str | None = None,
    system_prompt: str | None = None,
    catalog: Any = None,
    compact: bool | None = None,
    name: str | None = None,
) -> AgentRun:
    """Run ``spec`` on ``task`` in a fresh context; the one preparation every agent of the package shares.

    ``catalog`` replaces the skills catalogue the role would get, ``compact`` the configured compact
    setting, and ``name`` the label of the run (its run name, tags and agent name).  A call limit or
    ``limits.node_timeout`` ends the run with ``limit`` set; any other error propagates.
    """
    return await _run(
        spec,
        [HumanMessage(content=task)],
        runtime,
        workspace=workspace,
        contributions=contributions,
        extra_tools=extra_tools,
        state=state,
        stage=stage,
        phase=phase,
        system_prompt=system_prompt,
        catalog=catalog,
        compact=compact,
        name=name,
    )


async def _run(
    spec: AgentSpec, messages: list[AnyMessage], runtime: Runtime[GSDContext], **prepare: Any
) -> AgentRun:
    prepared = await _prepare(spec, runtime, **prepare)
    try:
        out = await _invoke(prepared, messages, runtime.context.limits.node_timeout)
    except _LIMITS as error:
        return AgentRun([], None, _limit_from(error))
    return AgentRun(list(out.get("messages", [])), out.get("structured_response"))


async def run_agent(
    spec: AgentSpec,
    task: str,
    runtime: Runtime[GSDContext],
    *,
    workspace: Workspace | None = None,
    contributions: Sequence[str] = (),
    extra_tools: Sequence[BaseTool] = (),
    state: Mapping[str, Any] | None = None,
    stage: str | None = None,
    phase: str | None = None,
    system_prompt: str | None = None,
) -> BaseModel:
    """Run ``spec`` on ``task`` in a fresh context and return its result.

    Returns an instance of ``spec.result`` when the agent ended with its structured result; an
    :class:`AgentReply` with the final text when it ended without one (or has no result model);
    an :class:`AgentLimitReached` when a call limit or ``limits.node_timeout`` ended it.
    """
    run = await invoke_agent(
        spec,
        task,
        runtime,
        workspace=workspace,
        contributions=contributions,
        extra_tools=extra_tools,
        state=state,
        stage=stage,
        phase=phase,
        system_prompt=system_prompt,
    )
    if run.limit is not None:
        return run.limit
    if isinstance(run.structured, BaseModel):
        return run.structured
    return AgentReply(text=last_ai_text(run.messages))


# -- agent nodes --------------------------------------------------------------------------------
def limit_error_handler(output_key: str = "result") -> Callable[..., Any]:
    """An ``error_handler`` for agent nodes: limits and timeouts become an :class:`AgentLimitReached` update.

    Any other error is raised again, so the run fails as it would without a handler.
    """
    from langgraph.errors import NodeError

    def handler(state: Any, error: NodeError) -> dict[str, Any]:
        limit = _limit_from(error.error)
        if limit is None:
            raise error.error
        return {output_key: limit}

    return handler


def add_agent_node(
    builder: StateGraph[Any, Any, Any, Any],
    name: str,
    node: Callable[..., Any],
    *,
    output_key: str = "result",
    timeout: float | None = None,
    **kwargs: Any,
) -> None:
    """Add an agent node: no retry policy (a retry would restart the whole agent run).

    The model-call limit, the tool-call limit and ``limits.node_timeout`` are turned into an
    :class:`AgentLimitReached` result inside :func:`run_agent`, so the node needs no error handler.
    That matters for resume: in LangGraph 1.2 a node that has an ``error_handler`` and raises is
    marked as handled, and a later resume never runs it again, which would make the agent's
    completed steps unreachable after an injected exception.  A build-time ``timeout`` (LangGraph's
    ``NodeTimeoutError``) is opt-in; when given, :func:`limit_error_handler` is attached and maps the
    timeout to :class:`AgentLimitReached` under ``output_key``, with that trade-off.
    """
    if timeout is not None:
        builder.add_node(
            name,
            node,
            retry_policy=None,
            timeout=timeout,
            error_handler=limit_error_handler(output_key),
            **kwargs,
        )
    else:
        builder.add_node(name, node, retry_policy=None, **kwargs)


# -- conversation loop --------------------------------------------------------------------------
class ConversationState(TypedDict, total=False):
    """State of :func:`conversation_graph`."""

    task: str
    messages: Annotated[list[AnyMessage], add_messages]
    turns: int
    recovery_counts: dict[str, int]
    result: Any
    status: str
    stop_reason: str
    last_text: str
    last_had_tools: bool
    answers: Annotated[list[AnsweredQuestion], operator.add]
    system_started: bool
    contributions: dict[str, list[str]]


class ConversationInput(TypedDict, total=False):
    """Input of :func:`conversation_graph`: a task (the first human message) or a history."""

    task: str
    messages: list[AnyMessage]
    system_started: bool
    contributions: dict[str, list[str]]


class ConversationOutput(TypedDict, total=False):
    """Output of :func:`conversation_graph`."""

    result: Any
    status: str
    stop_reason: str
    turns: int
    messages: list[AnyMessage]
    answers: list[AnsweredQuestion]


@dataclass(frozen=True)
class Recovery:
    """A bounded corrective nudge after a plain-text turn (upstream's ``guided-unit-completion.ts`` shape).

    ``check(state, runtime, attempt)`` is a pure check of the turn that returns upstream's corrective
    message (``attempt`` is this nudge's number, starting at 1) or ``None`` when it does not apply.
    While ``attempt <= cap`` the message is appended as a human message and the turn runs again.
    Past the cap: ``on_exhausted="relay"`` lets the loop go on (to ``done``, then the person),
    ``"stop"`` ends the conversation with status ``"stopped"`` and ``stop_message`` as the reason.
    ``reset_on_tool_use`` clears the count after a turn that called a tool.
    """

    name: str
    check: Callable[[Mapping[str, Any], Runtime[GSDContext], int], Awaitable[str | None]]
    cap: int = 2
    on_exhausted: Literal["relay", "stop"] = "relay"
    stop_message: str = ""
    reset_on_tool_use: bool = False


def conversation_graph(
    spec: AgentSpec,
    *,
    done: Callable[[Mapping[str, Any], GSDContext], Awaitable[bool]] | None = None,
    recoveries: Sequence[Recovery] = (),
    extra_tools: Callable[[Mapping[str, Any], Runtime[GSDContext]], Sequence[BaseTool]] | None = None,
    contributions_key: str | None = None,
    max_turns: int | None = None,
    checkpointer: Any = None,
    name: str | None = None,
    system_prompt: str | None = None,
    catalog: Any = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """A conversational role as a graph of three nodes: ``turn``, ``classify`` and ``relay``.

    * ``turn`` runs one agent invocation over the stored history (its first message is ``task``).
    * ``classify`` routes: a structured result ends the loop (status ``"complete"``); a plain-text
      turn goes through ``recoveries`` in order, then ``done(state, ctx)`` (status ``"done"``),
      then ``relay``.  A call limit ends it (status ``"limit"``); ``max_turns`` (default
      ``limits.flow_iterations``) bounds the loop (status ``"turn_limit"``).
    * ``relay`` sends the turn's text to the person as a free-text question (id
      ``"<role>.conversation"``, ``data={"turn": n}``), appends the answer and goes back to ``turn``.

    Each node does one thing, so a resume after the person's answer runs no agent turn twice.
    ``checkpointer`` follows LangGraph's semantics (``None`` inherits the parent's when mounted).
    ``system_prompt`` and ``catalog`` replace the role's system prompt and skills catalogue, as in
    :func:`invoke_agent`.
    """
    role = spec.name
    question_id = f"{role}.conversation"

    async def turn(state: ConversationState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        history = list(state.get("messages") or [])
        new_task: list[AnyMessage] = []
        if not history:
            new_task = [HumanMessage(content=state.get("task", ""))]
            history = list(new_task)
        contributions: Sequence[str] = ()
        if contributions_key:
            contributions = (state.get("contributions") or {}).get(contributions_key, ())
        tools = list(extra_tools(state, runtime)) if extra_tools else []
        run = await _run(
            spec,
            history,
            runtime,
            contributions=contributions,
            extra_tools=tools,
            state=state,
            stage=role,
            system_prompt=system_prompt,
            catalog=catalog,
        )
        if run.limit is not None:
            return {
                "messages": new_task,
                "result": run.limit,
                "turns": state.get("turns", 0) + 1,
                "last_text": "",
                "last_had_tools": False,
            }
        produced = run.messages
        known = {m.id for m in history if m.id}
        fresh = [m for m in produced if not (m.id and m.id in known)]
        had_tools = any(isinstance(m, ToolMessage) for m in fresh) or any(
            isinstance(m, AIMessage) and m.tool_calls for m in fresh
        )
        structured = run.structured
        return {
            "messages": new_task + fresh,
            "turns": state.get("turns", 0) + 1,
            "result": structured if isinstance(structured, BaseModel) else None,
            "last_text": last_ai_text(fresh),
            "last_had_tools": had_tools,
        }

    async def classify(state: ConversationState, runtime: Runtime[GSDContext]) -> Command[Any]:
        result = state.get("result")
        if isinstance(result, AgentLimitReached):
            return Command(goto=END, update={"status": "limit", "stop_reason": result.limit})
        if result is not None:
            return Command(goto=END, update={"status": "complete"})
        counts = dict(state.get("recovery_counts") or {})
        if state.get("last_had_tools"):
            for recovery in recoveries:
                if recovery.reset_on_tool_use:
                    counts.pop(recovery.name, None)
        for recovery in recoveries:
            attempt = counts.get(recovery.name, 0) + 1
            message = await recovery.check(state, runtime, attempt)
            if message is None:
                continue
            counts[recovery.name] = attempt
            if attempt <= recovery.cap:
                return Command(
                    goto="turn",
                    update={"recovery_counts": counts, "messages": [HumanMessage(content=message)]},
                )
            if recovery.on_exhausted == "stop":
                return Command(
                    goto=END,
                    update={
                        "recovery_counts": counts,
                        "status": "stopped",
                        "stop_reason": recovery.stop_message or recovery.name,
                    },
                )
        if done is not None and await done(state, runtime.context):
            return Command(goto=END, update={"recovery_counts": counts, "status": "done"})
        bound = max_turns if max_turns is not None else runtime.context.limits.flow_iterations
        if state.get("turns", 0) >= bound:
            return Command(goto=END, update={"recovery_counts": counts, "status": "turn_limit"})
        return Command(goto="relay", update={"recovery_counts": counts})

    async def relay(state: ConversationState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        n = state.get("turns", 0)
        question = Question(
            id=question_id,
            text=state.get("last_text", ""),
            free_text=True,
            stage=role,
            source=question_id,
            data={"turn": n},
        )
        answer = await ask(question, runtime, state)
        reply = answer.text if answer.text is not None else answer.value
        if answer.choice is not None and answer.text:
            reply = f"{answer.value}\n{answer.text}"
        return {"messages": [HumanMessage(content=reply)], "answers": [AnsweredQuestion.of(question, answer)]}

    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        ConversationState,
        context_schema=GSDContext,
        input_schema=ConversationInput,
        output_schema=ConversationOutput,
    )
    add_agent_node(builder, "turn", turn)
    builder.add_node("classify", classify, destinations=("turn", "relay", END))
    builder.add_node("relay", relay)
    builder.add_edge(START, "turn")
    builder.add_edge("turn", "classify")
    builder.add_edge("relay", "turn")
    return builder.compile(checkpointer=checkpointer, name=name or f"conversation:{role}")


__all__ = [
    "AgentLimitReached",
    "AgentRun",
    "AgentReply",
    "AgentResult",
    "AgentSpec",
    "ConversationInput",
    "ConversationOutput",
    "ConversationState",
    "Recovery",
    "add_agent_node",
    "agent_middleware",
    "conversation_graph",
    "invoke_agent",
    "last_ai_text",
    "limit_error_handler",
    "message_text",
    "project_context_block",
    "run_agent",
    "transient_model_error",
    "transient_tool_error",
]
