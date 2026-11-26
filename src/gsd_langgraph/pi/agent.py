"""Running one gsd-pi unit agent: the unit system prompt and a fresh context.

Every unit of the edition runs in a fresh session whose system prompt follows upstream's assembly
(``bootstrap/system-context.ts:303-457`` and ``gsd-agent-core/src/system-prompt.ts:60-100``, which
appends to a custom system prompt), in this order:

1. ``system.md`` (``pi/prompts/system``), the GSD system context;
2. the ``GSD Skill Preferences`` block of the preferences (``renderPreferencesForSystemPrompt``),
   when any skill preference, custom instruction or language is set;
3. the knowledge block (``loadKnowledgeBlock``): the project's ``KNOWLEDGE.md``, capped at 12 000
   characters;
4. the ``<available_skills>`` catalogue scoped to the unit type, and the fragments contributed by
   hooks into ``pi:<unit-type>``;
5. the project context (the project's instruction file under ``# Project Context``), the current date
   and the working directory;
6. the prompt guidelines of the unit's ``gsd_*`` tools.

Not carried, each with its reason in ``docs/ADAPTATIONS.md``: the runtime contract, the codebase map,
the worktree block, the subagent-model block, the global ``~/.gsd`` knowledge file and the memory
block.  A caller supplies any of them as a :class:`~gsd_langgraph.hooks.Contribution` into
``pi:<unit-type>``.  The unit's prompt is the one human message.

:func:`run_unit_agent` runs the agent through the core's :func:`~gsd_langgraph.agents.invoke_agent`
and returns its final messages, because the unit node collects the row operations of the ``gsd_*``
tool messages from them.
"""

from __future__ import annotations

import datetime
from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.messages import BaseMessage
from langchain_core.tools import BaseTool
from langgraph.runtime import Runtime

from gsd_langgraph.agents import (
    AgentLimitReached,
    AgentSpec,
    invoke_agent,
    last_ai_text,
    project_context_block,
)
from gsd_langgraph.config import PiConfig
from gsd_langgraph.context import GSDContext
from gsd_langgraph.pi import paths
from gsd_langgraph.pi.args import tool_guidelines
from gsd_langgraph.pi.literals import lit
from gsd_langgraph.pi.skills import available_skills_block
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.skills import PI_SKILL_DIRS, SkillCatalog, build_catalog
from gsd_langgraph.workspace.protocol import Workspace

SYSTEM_KEY = "pi/prompts/system"
FILE_TOOLS: tuple[str, ...] = ("read", "write", "edit", "find", "grep", "ls", "bash")
KNOWLEDGE_MAX_CHARS = 12_000  # system-context.ts:41 (DEFAULT_KNOWLEDGE_MAX_CHARS)


def preferences_block(prompts: PromptRegistry, config: PiConfig, catalog: SkillCatalog | None = None) -> str:
    """``renderPreferencesForSystemPrompt`` (``preferences.ts:1093``), without resolved paths.

    Returns ``""`` when no skill preference, rule, custom instruction or language is set: upstream
    loads the block only when a preferences file exists, and an empty one says nothing.
    """
    if not (
        config.always_use_skills
        or config.prefer_skills
        or config.avoid_skills
        or config.skill_rules
        or config.custom_instructions
        or config.language
    ):
        return ""
    known = {s.name.strip().lower() for s in catalog.skills} if catalog is not None else None

    def fmt(ref: str) -> str:
        name = ref.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].removesuffix(".md").lower()
        if known is not None and name not in known:
            return lit(prompts, "prefs.not_found", ref)
        return ref

    lines = [
        lit(prompts, "prefs.heading"),
        lit(prompts, "prefs.policy"),
        lit(prompts, "prefs.load"),
        lit(prompts, "prefs.override"),
    ]
    for key, skills in (
        ("prefs.always", config.always_use_skills),
        ("prefs.prefer", config.prefer_skills),
        ("prefs.avoid", config.avoid_skills),
    ):
        if skills:
            lines.append(lit(prompts, key))
            lines += [lit(prompts, "prefs.item", fmt(s)) for s in skills]
    if config.skill_rules:
        lines.append(lit(prompts, "prefs.rules"))
        for rule in config.skill_rules:
            data = rule if isinstance(rule, dict) else {}
            lines.append(lit(prompts, "prefs.when", data.get("when", "")))
            for key, field in (
                ("prefs.use", "use"),
                ("prefs.rule_prefer", "prefer"),
                ("prefs.rule_avoid", "avoid"),
            ):
                values = data.get(field) or []
                if values:
                    lines.append(lit(prompts, key, ", ".join(fmt(str(v)) for v in values)))
    if config.custom_instructions:
        lines.append(lit(prompts, "prefs.instructions"))
        lines += [lit(prompts, "prefs.instruction", i) for i in config.custom_instructions]
    if config.language:
        safe = config.language.replace("\r", " ").replace("\n", " ")[:50]
        lines.append(lit(prompts, "prefs.language", safe))
    return "\n".join(lines)


async def knowledge_block(prompts: PromptRegistry, workspace: Workspace) -> str:
    """``loadKnowledgeBlock`` (``system-context.ts:628``) over the project's ``KNOWLEDGE.md``."""
    rel = paths.root_file("KNOWLEDGE")
    try:
        content = (await workspace.read_text(rel)).strip() if await workspace.exists(rel) else ""
    except OSError:
        content = ""
    if not content:
        return ""
    body = lit(prompts, "system.knowledge_project", rel, content)
    if len(body) > KNOWLEDGE_MAX_CHARS:
        suffix = lit(prompts, "system.knowledge_truncated")
        body = body[: max(0, KNOWLEDGE_MAX_CHARS - len(suffix))].rstrip() + suffix
    return lit(prompts, "system.knowledge_block", body)


async def unit_system_prompt(
    prompts: PromptRegistry,
    catalog: SkillCatalog,
    unit_type: str | None,
    gsd_tool_names: Sequence[str],
    *,
    contributions: Sequence[str] = (),
    workspace: Workspace | None = None,
    config: PiConfig | None = None,
    instruction_file: str | None = None,
    working_directory: str = ".",
    today: datetime.date | None = None,
) -> str:
    """The unit system prompt, in the order of the module docstring."""
    text = prompts.text(SYSTEM_KEY).strip()
    if config is not None:
        prefs = preferences_block(prompts, config, catalog)
        if prefs:
            text += "\n\n" + prefs
    if workspace is not None:
        text += await knowledge_block(prompts, workspace)
    text += available_skills_block(prompts, catalog, unit_type)
    for fragment in contributions:
        if fragment and fragment.strip():
            text += "\n\n" + fragment.strip()
    if workspace is not None:
        text += await project_context_block(prompts, workspace, instruction_file)
    date = (today or datetime.date.today()).isoformat()
    text += lit(prompts, "context.date", date)
    text += lit(prompts, "context.cwd", working_directory)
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
    (``pi:<unit-type>``, ``pi:scout``...).  The run is :func:`gsd_langgraph.agents.invoke_agent`,
    the one preparation every agent of the package shares.
    """
    spec = AgentSpec(role=role, tools=tuple(tools), model_role=model_role)
    run = await invoke_agent(
        spec,
        task,
        runtime,
        workspace=workspace,
        extra_tools=extra_tools,
        stage=stage,
        phase=phase,
        system_prompt=system_prompt,
        catalog=catalog or await unit_catalog(runtime.context, workspace),
        compact=False,
        name=model_role,
    )
    if run.limit is not None:
        return UnitRun([], "", run.limit)
    return UnitRun(list(run.messages), last_ai_text(run.messages))


__all__ = [
    "FILE_TOOLS",
    "SYSTEM_KEY",
    "UnitRun",
    "knowledge_block",
    "preferences_block",
    "run_unit_agent",
    "unit_catalog",
    "unit_system_prompt",
]
