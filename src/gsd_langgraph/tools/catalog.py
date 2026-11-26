"""Which tools an agent gets: its role's frontmatter ``tools:`` intersected with the tools present.

Frontmatter entries may be globs (``mcp__context7__*``), matched with ``fnmatch``.  The tools
present are the package's own (file, shell, ask, skill and delegation tools under upstream's
names) and the caller's ``GSDContext.tools`` (``WebSearch``, ``WebFetch``, ``mcp__*`` research
tools, browser tools), which are used under the name the caller gave them.  A frontmatter tool
that nobody supplies is simply absent: upstream prompts already say what to do when a tool is
unavailable.  A role with no ``tools:`` line gets every tool of its edition, as the harnesses gave
it.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Callable, Sequence

from langchain_core.tools import BaseTool

from gsd_langgraph.tools.ask import ASK_TOOLS
from gsd_langgraph.tools.delegate import DELEGATE_TOOLS
from gsd_langgraph.tools.env import ToolEnv
from gsd_langgraph.tools.files import CORE_FILE_TOOLS, PI_FILE_TOOLS
from gsd_langgraph.tools.shell import SHELL_TOOLS
from gsd_langgraph.tools.skill import SKILL_TOOLS

ToolFactory = Callable[[ToolEnv], BaseTool]

BUILTIN_TOOLS: dict[str, ToolFactory] = {
    **CORE_FILE_TOOLS,
    **PI_FILE_TOOLS,
    **SHELL_TOOLS,
    **ASK_TOOLS,
    **SKILL_TOOLS,
    **DELEGATE_TOOLS,
}
"""Every tool the package implements, by upstream name."""

CORE_DEFAULT_TOOLS: tuple[str, ...] = (
    "Read",
    "Write",
    "Edit",
    "Glob",
    "Grep",
    "Bash",
    "Skill",
    "AskUserQuestion",
    "Agent",
)
PI_DEFAULT_TOOLS: tuple[str, ...] = (
    "read",
    "write",
    "edit",
    "find",
    "grep",
    "ls",
    "bash",
    "ask_user_questions",
    "subagent",
)


def default_tool_names(role: str) -> tuple[str, ...]:
    """The tools of a role without a ``tools:`` line: its edition's set."""
    return PI_DEFAULT_TOOLS if role.startswith("pi/") else CORE_DEFAULT_TOOLS


def matches(patterns: Sequence[str], name: str) -> bool:
    """True when ``name`` matches one of the frontmatter entries (exact or glob)."""
    return any(p == name or fnmatch.fnmatchcase(name, p) for p in patterns)


def select_tools(
    patterns: Sequence[str] | None,
    env: ToolEnv,
    *,
    extra: Sequence[BaseTool] = (),
    exclude: Sequence[str] = (),
) -> list[BaseTool]:
    """Build the agent's tools: requested names (globs allowed) that the package or the caller provides.

    ``extra`` tools (a stage's own tools, such as gsd-pi's ``gsd_*`` tools) are always included;
    ``exclude`` removes names (text mode removes the ask tool).
    """
    wanted = list(patterns) if patterns else list(default_tool_names(env.role))
    chosen: dict[str, BaseTool] = {}
    for name, factory in BUILTIN_TOOLS.items():
        if name not in exclude and matches(wanted, name):
            chosen[name] = factory(env)
    for tool in env.context.tools:
        if tool.name not in exclude and matches(wanted, tool.name) and tool.name not in chosen:
            chosen[tool.name] = tool
    for tool in extra:
        if tool.name not in exclude:
            chosen[tool.name] = tool
    return list(chosen.values())
