"""Running one gsd-pi unit agent: ``system.md`` with the skills catalogue and tool guidelines, a fresh context.

Every unit of the edition runs in a fresh session whose system prompt is ``system.md``
(``pi/prompts/system``), followed by the ``<available_skills>`` catalogue scoped to the unit type
and the prompt guidelines of the unit's ``gsd_*`` tools (the harness appends the guidelines of its
active tools to a custom system prompt, ``gsd-agent-core/src/system-prompt.ts:85-93``).  The
unit's prompt is the one human message.

:func:`run_unit_agent` builds the agent from the core's public pieces (``select_tools``,
``agent_middleware``, ``build_catalog``) and returns the agent's final messages, because the unit
node collects the row operations of the ``gsd_*`` tool messages from them.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langchain_core.messages import AnyMessage, BaseMessage, HumanMessage
from langchain_core.tools import BaseTool
from langgraph.errors import GraphBubbleUp
from langgraph.runtime import Runtime

from gsd_langgraph.agents import AgentLimitReached, AgentSpec, agent_middleware, last_ai_text
from gsd_langgraph.context import GSDContext
from gsd_langgraph.guards.middleware import GuardContext
from gsd_langgraph.pi.args import tool_guidelines
from gsd_langgraph.pi.skills import available_skills_block
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.skills import PI_SKILL_DIRS, SkillCatalog, build_catalog
from gsd_langgraph.tools.catalog import select_tools
from gsd_langgraph.tools.env import ToolEnv
from gsd_langgraph.workspace.protocol import Workspace

SYSTEM_KEY = "pi/prompts/system"
FILE_TOOLS: tuple[str, ...] = ("read", "write", "edit", "find", "grep", "ls", "bash")


def unit_system_prompt(
    prompts: PromptRegistry,
    catalog: SkillCatalog,
    unit_type: str | None,
    gsd_tool_names: Sequence[str],
    *,
    contributions: Sequence[str] = (),
) -> str:
    """``system.md``, the scoped skills catalogue, contributions of hooks, then the tool guidelines."""
    text = prompts.text(SYSTEM_KEY).strip()
    text += available_skills_block(prompts, catalog, unit_type)
    for fragment in contributions:
        if fragment and fragment.strip():
            text += "\n\n" + fragment.strip()
    guidelines = [
        g for name in gsd_tool_names if name.startswith("gsd_") for g in _safe_guidelines(name, prompts)
    ]
    if guidelines:
        text += "\n\n" + "\n".join(guidelines)
    return text + "\n"


def _safe_guidelines(name: str, prompts: PromptRegistry) -> list[str]:
    try:
        return tool_guidelines(name, prompts)
    except KeyError:
        return []


async def unit_catalog(ctx: GSDContext, workspace: Workspace) -> SkillCatalog:
    """The skills catalogue of the edition: project skills, the caller's skills, the carried skills."""
    config = await ctx.gsd_config()
    return await build_catalog(
        workspace,
        sources=ctx.skills,
        prompts=ctx.prompts,
        config=config,
        dirs=PI_SKILL_DIRS,
        include_package=True,
    )


@dataclass(frozen=True)
class UnitRun:
    """The outcome of one unit agent: its final messages, its last text, and a limit when one ended it."""

    messages: list[BaseMessage]
    text: str
    limit: AgentLimitReached | None = None


async def run_unit_agent(
    runtime: Runtime[GSDContext],
    *,
    role: str,
    model_role: str,
    task: str,
    workspace: Workspace,
    system_prompt: str,
    tools: Sequence[str],
    extra_tools: Sequence[BaseTool] = (),
    catalog: SkillCatalog | None = None,
    stage: str = "pi",
    phase: str | None = None,
) -> UnitRun:
    """Run one agent over ``task`` in a fresh context and return its messages.

    ``role`` is the prompt key of the role (``pi/prompts/system`` for units, ``pi/agents/<name>``
    for subagents); ``tools`` are the upstream tool names it gets besides ``extra_tools`` (the
    ``gsd_*`` tools of the unit); ``model_role`` is the key looked up in the model registry
    (``pi:<unit-type>``, ``pi:scout``...).
    """
    ctx = runtime.context
    config = await ctx.gsd_config()
    spec = AgentSpec(role=role, tools=tuple(tools), model_role=model_role)
    env = ToolEnv(
        runtime=runtime,
        workspace=workspace,
        role=role,
        compact=False,
        skills=catalog or await unit_catalog(ctx, workspace),
        state={},
    )
    selected = select_tools(tuple(tools), env, extra=extra_tools)
    model = ctx.models.for_role(model_role, max_output_tokens=ctx.limits.max_output_tokens)
    middleware = agent_middleware(
        spec,
        ctx,
        guard_context=GuardContext(workspace=workspace, config=config, prompts=ctx.prompts, role=role),
    )
    agent = create_agent(
        model, selected, system_prompt=system_prompt, middleware=middleware, name=model_role.replace(":", "_")
    )
    run_config: dict[str, Any] = {
        "run_name": f"gsd:{model_role}",
        "tags": ["gsd", model_role],
        "metadata": {"gsd_role": model_role, "gsd_stage": stage, "gsd_phase": phase or ""},
    }
    messages: list[AnyMessage] = [HumanMessage(content=task)]
    try:
        runnable: Any = agent
        call = runnable.ainvoke({"messages": messages}, run_config)
        if ctx.limits.node_timeout is None:
            out = await call
        else:
            async with asyncio.timeout(ctx.limits.node_timeout):
                out = await call
    except GraphBubbleUp:
        raise
    except ModelCallLimitExceededError:
        return UnitRun([], "", AgentLimitReached(limit="model_calls"))
    except ToolCallLimitExceededError:
        return UnitRun([], "", AgentLimitReached(limit="tool_calls"))
    except TimeoutError:
        return UnitRun([], "", AgentLimitReached(limit="timeout"))
    final: list[BaseMessage] = list(out.get("messages", []))
    return UnitRun(final, last_ai_text(final))


__all__ = ["FILE_TOOLS", "SYSTEM_KEY", "UnitRun", "run_unit_agent", "unit_catalog", "unit_system_prompt"]
