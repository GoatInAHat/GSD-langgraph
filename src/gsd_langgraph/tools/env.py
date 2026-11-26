"""What a tool is bound to: the agent's workspace, its role, and the run it belongs to."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from langchain_core.tools import BaseTool, StructuredTool

from gsd_langgraph.models import role_name
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.skills import SkillCatalog
from gsd_langgraph.workspace.protocol import Workspace

if TYPE_CHECKING:
    from langgraph.runtime import Runtime

    from gsd_langgraph.context import GSDContext


@dataclass(frozen=True)
class ToolEnv:
    """The binding of an agent's tools.

    ``runtime`` is the runtime of the graph node that runs the agent: tools that ask the person
    or delegate to a child agent use its context and its interrupt.  ``workspace`` is the
    workspace the agent works in (an isolated worktree for an executor of a parallel wave).
    """

    runtime: Runtime[GSDContext]
    workspace: Workspace
    role: str
    compact: bool = False
    skills: SkillCatalog = field(default_factory=SkillCatalog)
    state: Mapping[str, Any] = field(default_factory=dict)

    @property
    def context(self) -> GSDContext:
        """The run's context."""
        return self.runtime.context

    @property
    def prompts(self) -> PromptRegistry:
        """The run's prompt registry (serves virtual installer paths)."""
        return self.runtime.context.prompts

    @property
    def role_name(self) -> str:
        """The bare role name (``gsd-planner``)."""
        return role_name(self.role)


def make_tool(
    name: str,
    description: str,
    schema: Mapping[str, Any],
    coroutine: Callable[..., Awaitable[Any]],
) -> BaseTool:
    """A tool with an exact JSON-schema argument list (upstream's names, including ``-i`` style keys)."""
    return StructuredTool.from_function(
        coroutine=coroutine,
        name=name,
        description=description,
        args_schema=dict(schema),
        handle_tool_error=True,
    )
