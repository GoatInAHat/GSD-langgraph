"""Skills: discovery in the workspace, caller skills, carried skills, and the Skill tool."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from gsd_langgraph import GSDConfig, PromptRegistry, SkillSource
from gsd_langgraph.skills import CORE_SKILL_DIRS, PI_SKILL_DIRS, build_catalog, normalize_skill_name
from gsd_langgraph.testing import make_context
from gsd_langgraph.tools.env import ToolEnv
from gsd_langgraph.tools.files import CORE_FILE_TOOLS
from gsd_langgraph.tools.skill import SKILL_TOOLS
from gsd_langgraph.workspace import LocalWorkspace


def skill_md(name: str, description: str) -> str:
    return f"---\nname: {name}\ndescription: {description}\n---\n# {name}\n\nRules of {name}.\n"


async def seed(workspace: LocalWorkspace) -> None:
    await workspace.write_text(".claude/skills/api-style/SKILL.md", skill_md("api-style", "API conventions"))
    await workspace.write_text(".claude/skills/api-style/rules/naming.md", "Use nouns.\n")
    await workspace.write_text(".agents/skills/testing/SKILL.md", skill_md("testing", "How we test"))
    await workspace.write_text(".gsd/skills/pi-only/SKILL.md", skill_md("pi-only", "Only for gsd-pi"))
    await workspace.write_text(".claude/skills/no-frontmatter/SKILL.md", "Plain skill body.\n")
    await workspace.write_text("docs/skills/configured/SKILL.md", skill_md("configured", "From agent_skills"))


async def test_discovery_directories(workspace: LocalWorkspace) -> None:
    await seed(workspace)
    core = await build_catalog(workspace, dirs=CORE_SKILL_DIRS)
    assert sorted(s.name for s in core.skills) == ["api-style", "no-frontmatter", "testing"]
    assert core.find("no-frontmatter").description == "Skill: no-frontmatter"  # type: ignore[union-attr]
    assert "rules/naming.md" in core.find("API-STYLE").files  # type: ignore[union-attr]
    pi = await build_catalog(workspace, dirs=PI_SKILL_DIRS)
    assert "pi-only" in [s.name for s in pi.skills]


async def test_agent_skills_config_and_caller_and_package_skills(
    workspace: LocalWorkspace, tmp_path: Path
) -> None:
    await seed(workspace)
    config = GSDConfig.from_mapping(
        {"agent_skills": {"gsd-executor": ["docs/skills/configured", "global:x"]}}
    )
    caller = SkillSource(
        name="house-style", files={"SKILL.md": skill_md("house-style", "Ours"), "ref.md": "R"}
    )
    data = tmp_path / "data" / "pi" / "skills" / "tdd"
    data.mkdir(parents=True)
    (data / "SKILL.md").write_text(skill_md("tdd", "Test first"))
    prompts = PromptRegistry.from_directory(tmp_path / "data")
    catalog = await build_catalog(
        workspace,
        sources=[caller],
        prompts=prompts,
        config=config,
        agent_type="gsd-executor",
        include_package=True,
    )
    names = [s.name for s in catalog.skills]
    assert {"configured", "house-style", "tdd"} <= set(names)
    assert catalog.find("house-style").location == "~/.claude/skills/house-style/SKILL.md"  # type: ignore[union-attr]
    assert catalog.find("tdd").location == "~/.gsd/agent/skills/tdd/SKILL.md"  # type: ignore[union-attr]
    other = await build_catalog(workspace, config=config, agent_type="gsd-planner")
    assert "configured" not in [s.name for s in other.skills]


def env_for(workspace: LocalWorkspace, catalog: Any) -> ToolEnv:
    ctx = make_context(workspace)
    return ToolEnv(
        runtime=SimpleNamespace(context=ctx),
        workspace=workspace,
        role="core/agents/gsd-toy",  # type: ignore[arg-type]
        skills=catalog,
    )


async def test_skill_tool_serves_project_and_caller_skills(workspace: LocalWorkspace) -> None:
    await seed(workspace)
    caller = SkillSource(
        name="house-style", files={"SKILL.md": skill_md("house-style", "Ours"), "ref.md": "REF"}
    )
    catalog = await build_catalog(workspace, sources=[caller])
    env = env_for(workspace, catalog)
    tool = SKILL_TOOLS["Skill"](env)
    project = await tool.ainvoke({"skill": "api-style"})
    assert project.startswith("Base directory for this skill: .claude/skills/api-style")
    assert "Rules of api-style." in project and "- rules/naming.md" in project
    ours = await tool.ainvoke({"skill": "house-style", "args": "--strict"})
    assert "Rules of house-style." in ours and "- ref.md" in ours and "ARGUMENTS: --strict" in ours
    missing = await tool.ainvoke({"skill": "absent"})
    assert "Unknown skill: absent" in missing
    read = CORE_FILE_TOOLS["Read"](env)
    assert "REF" in await read.ainvoke({"file_path": "~/.claude/skills/house-style/ref.md"})


def test_skill_source_from_directory(tmp_path: Path) -> None:
    folder = tmp_path / "my-skill"
    (folder / "rules").mkdir(parents=True)
    (folder / "SKILL.md").write_text(skill_md("mine", "Mine"))
    (folder / "rules" / "a.md").write_text("A")
    source = SkillSource.from_directory(folder)
    assert (
        source.name == "mine"
        and source.description == "Mine"
        and set(source.files) == {"SKILL.md", "rules/a.md"}
    )
    assert normalize_skill_name("  My-Skill ") == "my-skill"
