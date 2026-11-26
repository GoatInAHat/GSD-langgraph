"""What a run is given: models, workspace, prompts, hooks, guards, policy, limits.

Every graph of the package declares :class:`GSDContext` as its context schema.  Nodes read it as
``runtime.context`` (``get_runtime(GSDContext).context`` in a router).  Nothing of a run lives
anywhere else: registries are immutable values passed here, and the package keeps no module-level
state.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from langgraph.types import RetryPolicy
from pydantic import ValidationError

from gsd_langgraph.config import GSDConfig, PiConfig
from gsd_langgraph.models import ModelRegistry
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.workspace.protocol import Workspace, WorkspaceFactory
from gsd_langgraph.workspace.shared import SharedWorkspaceFactory

if TYPE_CHECKING:
    from langchain_core.tools import BaseTool

    from gsd_langgraph.agents import AgentSpec
    from gsd_langgraph.guards.middleware import GuardSet
    from gsd_langgraph.hooks import HookRegistry
    from gsd_langgraph.interaction import AnswerPolicy
    from gsd_langgraph.skills import SkillSource


def transient_io_errors(error: Exception) -> bool:
    """Retry predicate of deterministic nodes: ``OSError`` and ``asyncio.TimeoutError`` from workspace I/O.

    It never retries a node timeout, an agent limit, an interrupt or a validation error.
    """
    from langgraph.errors import GraphBubbleUp, NodeTimeoutError

    if isinstance(error, NodeTimeoutError | GraphBubbleUp | ValidationError | ValueError):
        return False
    if type(error).__name__ in {
        "AgentLimitError",
        "ModelCallLimitExceededError",
        "ToolCallLimitExceededError",
    }:
        return False
    if isinstance(error, FileNotFoundError | IsADirectoryError | NotADirectoryError | PermissionError):
        return False
    return isinstance(error, OSError | asyncio.TimeoutError)


def default_code_retry() -> RetryPolicy:
    """The retry policy of deterministic nodes: three attempts on transient workspace I/O errors.

    A retry policy is fixed when a graph is built (``add_node(retry_policy=...)``), not read from the
    run's context, so it is not a field of :class:`Limits`; the capability factories take a
    ``retry_policy`` argument, and a caller that wants another policy for a stage builds its own graph
    around the stage's nodes.
    """
    return RetryPolicy(max_attempts=3, initial_interval=0.5, retry_on=transient_io_errors)


@dataclass(frozen=True, kw_only=True)
class Limits:
    """Bounds of a run.  Upstream's values where upstream states them; the others are added bounds."""

    context_window: int = 200_000
    """Upstream's default ``CONTEXT_WINDOW``; drives prompt assembly and task ceilings."""
    max_output_tokens: int | None = None
    """Passed to models that accept it (``ModelRegistry.for_role``)."""
    agent_model_calls: int = 60
    """``ModelCallLimitMiddleware`` run limit per agent run (added bound)."""
    agent_tool_calls: int = 200
    """``ToolCallLimitMiddleware`` run limit per agent run (added bound)."""
    summarize_at: float = 0.85
    """``SummarizationMiddleware`` trigger, as a fraction of the context window."""
    model_retries: int = 2
    """``ModelRetryMiddleware``: transient model errors, retried inside the agent."""
    tool_retries: int = 2
    """``ToolRetryMiddleware``: transient tool errors, retried inside the agent."""
    retry_initial_delay: float = 1.0
    """First back-off delay of the two retry middlewares, in seconds."""
    node_timeout: float | None = None
    """Seconds, applied to agent nodes; a timeout routes to the node's fallback branch."""
    command_timeout: float = 600.0
    """Seconds for a command that has no bound of its own: gsd-pi's ``bash`` without ``timeout_ms``, and the
    test, hook and fetch commands the package runs (upstream's test gate: 600 s).  gsd-core's ``Bash`` keeps
    its own 120 s default and 600 s cap."""
    roadmap_revisions: int = 3
    """Added bound on roadmap revise loops."""
    verify_gap_rounds: int = 2
    """Added bound on the gap-closure loop outside autonomous mode."""
    flow_iterations: int = 500
    """Added bound on the whole-flow loop (gsd-pi's liveness cap, applied to both editions)."""
    compact_content: bool | None = None
    """``None``: upstream's rule (``workflow.compact_content``).  ``True``/``False`` forces it."""


@dataclass(frozen=True, kw_only=True)
class GSDContext:
    """The context schema of every graph of the package (see the module docstring)."""

    models: ModelRegistry
    workspace: Workspace
    """The project root."""
    workspaces: WorkspaceFactory = field(default_factory=SharedWorkspaceFactory)
    """Isolation per plan or task; :class:`~gsd_langgraph.workspace.git.GitWorktreeFactory` optional."""
    prompts: PromptRegistry = field(default_factory=PromptRegistry.default)
    hooks: HookRegistry = field(default_factory=lambda: _default_hooks())
    guards: GuardSet = field(default_factory=lambda: _default_guards())
    """Upstream's tool guards; ``GuardSet.none()`` disables them."""
    policy: AnswerPolicy | None = None
    """Answers questions in the person's place; ``None``: every unanswered question interrupts."""
    config: GSDConfig | None = None
    """``None``: read ``.planning/config.json`` with upstream's defaults."""
    pi_config: PiConfig | None = None
    """``None``: read ``.gsd/PREFERENCES.md`` with upstream's defaults."""
    limits: Limits = field(default_factory=Limits)
    tools: Sequence[BaseTool] = ()
    """Extra tools by upstream name (``WebSearch``, ``WebFetch``, ``mcp__context7__*``, browser tools)."""
    skills: Sequence[SkillSource] = ()
    """Skills the caller supplies, besides the project skills found in the workspace."""
    executors: Mapping[str, AgentSpec | Any] = field(default_factory=dict)
    """A plan's ``agent_hint`` -> its specialist executor (an ``AgentSpec`` or a compiled graph)."""
    language: str | None = None
    """``response_language``: when set, every role is told to answer in it."""

    async def gsd_config(self) -> GSDConfig:
        """``config`` if given, else ``.planning/config.json`` of the workspace with upstream's defaults."""
        if self.config is not None:
            return self.config
        return await GSDConfig.load(self.workspace)

    async def gsd_pi_config(self) -> PiConfig:
        """``pi_config`` if given, else ``.gsd/PREFERENCES.md`` of the workspace."""
        if self.pi_config is not None:
            return self.pi_config
        return await PiConfig.load(self.workspace)

    async def compact(self) -> bool:
        """Whether compact content is on: ``limits.compact_content`` if set, else the config key."""
        if self.limits.compact_content is not None:
            return self.limits.compact_content
        return bool((await self.gsd_config()).workflow.compact_content)

    async def response_language(self) -> str | None:
        """``language`` if set, else the config's ``response_language``."""
        if self.language:
            return self.language
        return (await self.gsd_config()).response_language

    def with_workspace(self, workspace: Workspace) -> GSDContext:
        """The same context over another workspace (an isolated worktree, for instance)."""
        return replace(self, workspace=workspace)

    def evolve(self, **changes: Any) -> GSDContext:
        """A copy with fields replaced."""
        return replace(self, **changes)


def _default_hooks() -> HookRegistry:
    from gsd_langgraph.hooks import HookRegistry

    return HookRegistry.default()


def _default_guards() -> GuardSet:
    from gsd_langgraph.guards.middleware import GuardSet

    return GuardSet.default()
