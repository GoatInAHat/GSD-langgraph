"""The ``Skill`` tool of gsd-core agents (Claude Code's schema: ``skill``, optional ``args``).

It serves a skill from the agent's catalogue (:mod:`gsd_langgraph.skills`): project skills found
in the workspace, skills named by the ``agent_skills`` config, and skills the caller supplies.
The answer is the skill's ``SKILL.md`` with the skill's base directory and its file list, so the
agent can ``Read`` further files of the skill as the skill instructs.
"""

from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool, ToolException

from gsd_langgraph.tools.env import ToolEnv, make_tool
from gsd_langgraph.tools.files import read_any

SKILL_DESCRIPTION = (
    'Execute a skill within the main conversation. Pass the skill\'s name (for example "code-review"); the '
    "skill's instructions are returned for you to follow. Available skills are the project's skills and the "
    "skills supplied for this run."
)


def _skill_tool(env: ToolEnv) -> BaseTool:
    async def skill(skill: str, args: str | None = None, **_: Any) -> str:
        found = env.skills.find(skill)
        if found is None:
            names = ", ".join(s.name for s in env.skills.skills) or "(none)"
            raise ToolException(f"Unknown skill: {skill}. Available skills: {names}")
        body = await read_any(env, found.location)
        files = "\n".join(f"- {f}" for f in found.files if f != "SKILL.md")
        parts = [f"Base directory for this skill: {found.directory}", "", body.rstrip("\n")]
        if files:
            parts += ["", "Files in this skill:", files]
        if args:
            parts += ["", f"ARGUMENTS: {args}"]
        return "\n".join(parts)

    schema = {
        "type": "object",
        "properties": {
            "skill": {"type": "string", "description": 'The skill name (for example "code-review")'},
            "args": {"type": "string", "description": "Optional arguments for the skill"},
        },
        "required": ["skill"],
    }
    return make_tool("Skill", SKILL_DESCRIPTION, schema, skill)


SKILL_TOOLS = {"Skill": _skill_tool}
