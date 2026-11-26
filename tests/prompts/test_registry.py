"""The prompt registry: overrides, compact variants, virtual installer paths, roles, questions, data."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gsd_langgraph.prompts import PromptNotFound, PromptRegistry, find_references
from gsd_langgraph.skills import SkillCatalog
from gsd_langgraph.testing import make_context
from gsd_langgraph.tools.env import ToolEnv
from gsd_langgraph.tools.files import CORE_FILE_TOOLS, PI_FILE_TOOLS
from gsd_langgraph.workspace import LocalWorkspace

AGENT = """---
name: gsd-example
description: An example agent.
tools: Read, Write, Bash, mcp__context7__*
color: blue
---
<role>
Full instructions.
</role>
"""
AGENT_COMPACT = """---
name: gsd-example
tools: Read
---
Compact instructions.
"""

FILES = {
    "core/agents/gsd-example.md": AGENT,
    "core/agents/gsd-example.compact.md": AGENT_COMPACT,
    "core/references/foo.md": "FOO REFERENCE\n",
    "core/references/foo.compact.md": "FOO COMPACT\n",
    "core/references/response-language-directive.md": "LANGUAGE DIRECTIVE\n",
    "core/templates/summary.md": "SUMMARY TEMPLATE\n",
    "core/workflows/outer.md": "Before\n@~/.claude/gsd-core/references/foo.md\nAfter @not-a-line-include\n",
    "core/contexts/dev.md": "DEV CONTEXT\n",
    "pi/templates/plan.md": "PI PLAN TEMPLATE\n",
    "pi/skills/demo/SKILL.md": "---\nname: demo\ndescription: d\n---\nDEMO SKILL\n",
    "core/questions/example.toml": (
        '[[question]]\nid = "core.example.research"\ntext = "Research phase {{n}} first?"\n'
        'options = [{label = "Research first (Recommended)", description = "Investigate {{n}}"}, "Skip research"]\n'
        'recommended = "Research first (Recommended)"\nsource = "gsd-core/gsd-core/workflows/plan-phase.md:100"\n'
    ),
    "core/guards.toml": '[write_guard]\ntext = "refused"\n',
    "core/data.json": '{"a": 1}\n',
}


@pytest.fixture
def registry(tmp_path: Path) -> PromptRegistry:
    root = tmp_path / "data"
    for rel, text in FILES.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return PromptRegistry.from_directory(root)


def test_keys_and_texts(registry: PromptRegistry) -> None:
    assert registry.text("core/references/foo") == "FOO REFERENCE\n"
    assert registry.text("core/references/foo.md") == "FOO REFERENCE\n"
    assert "core/guards.toml" in registry
    with pytest.raises(PromptNotFound):
        registry.text("core/references/absent")


def test_override_entry_by_entry_returns_a_new_registry(registry: PromptRegistry) -> None:
    changed = registry.with_override("core/references/foo", "MINE\n")
    assert changed.text("core/references/foo") == "MINE\n"
    assert registry.text("core/references/foo") == "FOO REFERENCE\n"
    assert changed.text("core/templates/summary") == "SUMMARY TEMPLATE\n"
    added = registry.with_override("core/agents/gsd-new", "---\nname: gsd-new\n---\nbody\n")
    assert added.role("core/agents/gsd-new").body == "body\n"


def test_compact_variant_when_one_exists(registry: PromptRegistry) -> None:
    assert registry.text("core/references/foo", compact=True) == "FOO COMPACT\n"
    assert registry.text("core/templates/summary", compact=True) == "SUMMARY TEMPLATE\n"
    assert registry.role("core/agents/gsd-example", compact=True).body.strip() == "Compact instructions."


def test_override_of_a_base_key_wins_over_its_compact_variant(registry: PromptRegistry) -> None:
    mine = "---\nname: gsd-example\n---\nMine.\n"
    changed = registry.with_override("core/agents/gsd-example", mine)
    assert changed.text("core/agents/gsd-example") == mine
    assert changed.text("core/agents/gsd-example", compact=True) == mine
    assert changed.role("core/agents/gsd-example", compact=True).body.strip() == "Mine."
    assert changed.system_prompt("core/agents/gsd-example", compact=True).strip() == "Mine."
    both = changed.with_override("core/agents/gsd-example.compact", "---\nname: gsd-example\n---\nShort.\n")
    assert both.role("core/agents/gsd-example", compact=True).body.strip() == "Short."
    assert both.role("core/agents/gsd-example").body.strip() == "Mine."
    only_compact = registry.with_override("core/references/foo.compact", "C\n")
    assert only_compact.text("core/references/foo", compact=True) == "C\n"
    assert only_compact.text("core/references/foo") == "FOO REFERENCE\n"


def test_role_frontmatter(registry: PromptRegistry) -> None:
    role = registry.role("core/agents/gsd-example")
    assert role.name == "gsd-example"
    assert role.tools == ("Read", "Write", "Bash", "mcp__context7__*")
    assert role.color == "blue"
    assert role.body.startswith("<role>")
    assert "tools:" not in role.body


@pytest.mark.parametrize(
    ("path", "key"),
    [
        ("@~/.claude/gsd-core/references/foo.md", "core/references/foo"),
        ("~/.claude/gsd-core/references/foo.md", "core/references/foo"),
        ("$HOME/.claude/gsd-core/references/foo.md", "core/references/foo"),
        ("@$HOME/.claude/gsd-core/references/foo.md", "core/references/foo"),
        ("${HOME}/.claude/gsd-core/templates/summary.md", "core/templates/summary"),
        ("/home/someone/.claude/gsd-core/references/foo.md", "core/references/foo"),
        ("./.claude/gsd-core/workflows/outer.md", "core/workflows/outer"),
        ("gsd-core/references/foo.md", "core/references/foo"),
        ("~/.claude/agents/gsd-example.md", "core/agents/gsd-example"),
        ("~/.gsd/agent/extensions/gsd/templates/plan.md", "pi/templates/plan"),
        ("~/.gsd/agent/skills/demo/SKILL.md", "pi/skills/demo/SKILL"),
        ("~/.claude/gsd-core/references/absent.md", None),
        ("src/app.py", None),
    ],
)
def test_virtual_installer_paths_every_form(registry: PromptRegistry, path: str, key: str | None) -> None:
    assert registry.resolve_virtual(path) == key


def test_virtual_files_lists_canonical_paths(registry: PromptRegistry) -> None:
    files = registry.virtual_files()
    assert files["~/.claude/gsd-core/references/foo.md"] == "core/references/foo"
    assert files["~/.gsd/agent/extensions/gsd/templates/plan.md"] == "pi/templates/plan"
    assert not any(k.endswith(".compact.md") for k in files)


def test_system_prompt_order(registry: PromptRegistry) -> None:
    prompt = registry.system_prompt(
        "core/agents/gsd-example",
        compact=False,
        contributions=["CONTRIB ONE", "CONTRIB TWO"],
        context_profile="dev",
        language="Portuguese",
    )
    order = [
        prompt.index(s)
        for s in (
            "DEV CONTEXT",
            "Full instructions.",
            "CONTRIB ONE",
            "CONTRIB TWO",
            "LANGUAGE DIRECTIVE",
            "response_language: Portuguese",
        )
    ]
    assert order == sorted(order)
    bare = registry.system_prompt("core/agents/gsd-example", compact=False)
    assert "DEV CONTEXT" not in bare and "LANGUAGE DIRECTIVE" not in bare


def test_questions_are_rendered_with_their_recommendation(registry: PromptRegistry) -> None:
    spec = registry.question("core.example.research")
    assert spec.stage == "example" and spec.source.endswith("plan-phase.md:100")
    question = spec.to_question({"n": "3"}, data={"x": 1}, phase="3")
    assert question.text == "Research phase 3 first?"
    assert question.recommended == "Research first (Recommended)"
    assert question.options[0].description == "Investigate 3"
    assert question.options[1].label == "Skip research"
    assert question.data == {"x": 1} and question.phase == "3"


def test_data_files(registry: PromptRegistry) -> None:
    assert registry.data("core/guards") == {"write_guard": {"text": "refused"}}
    assert registry.data("core/guards.toml") == {"write_guard": {"text": "refused"}}
    assert registry.data("core/data") == {"a": 1}


def test_expand_includes_replaces_include_lines_only(registry: PromptRegistry) -> None:
    expanded = registry.expand_includes(registry.text("core/workflows/outer"))
    assert expanded == "Before\nFOO REFERENCE\nAfter @not-a-line-include\n"
    assert "FOO COMPACT" in registry.expand_includes(registry.text("core/workflows/outer"), compact=True)


def test_find_references() -> None:
    text = (
        "Read @~/.claude/gsd-core/references/a.md and `gsd-core/templates/b.md`, then "
        "$HOME/.claude/gsd-core/workflows/c.md. Not this: src/gsd-core/references/x.md or gsd-core/bin/gsd-tools.cjs."
    )
    assert find_references(text) == [
        "~/.claude/gsd-core/references/a.md",
        "gsd-core/templates/b.md",
        "$HOME/.claude/gsd-core/workflows/c.md",
    ]


def registry_texts(registry: PromptRegistry) -> dict[str, str]:
    return {k: registry.text(k) for k in registry.keys()}


def _env(
    registry: PromptRegistry, workspace: LocalWorkspace, *, compact: bool = False, pi: bool = False
) -> ToolEnv:
    ctx = make_context(workspace, prompts=registry_texts(registry))
    runtime: Any = SimpleNamespace(context=ctx)
    return ToolEnv(
        runtime=runtime,
        workspace=workspace,
        role="pi/agents/x" if pi else "core/agents/gsd-example",
        compact=compact,
        skills=SkillCatalog(),
    )


async def test_read_tool_serves_virtual_paths_read_only(
    registry: PromptRegistry, workspace: LocalWorkspace
) -> None:
    env = _env(registry, workspace)
    read = CORE_FILE_TOOLS["Read"](env)
    out = await read.ainvoke({"file_path": "@~/.claude/gsd-core/references/foo.md"})
    assert out == "     1\tFOO REFERENCE"
    write = CORE_FILE_TOOLS["Write"](env)
    refused = await write.ainvoke({"file_path": "~/.claude/gsd-core/references/foo.md", "content": "x"})
    assert "outside the workspace" in refused
    assert not (workspace.root / "~").exists()
    compact_read = CORE_FILE_TOOLS["Read"](_env(registry, workspace, compact=True))
    assert "FOO COMPACT" in await compact_read.ainvoke({"file_path": "gsd-core/references/foo.md"})
    pi_read = PI_FILE_TOOLS["read"](_env(registry, workspace, pi=True))
    assert (
        await pi_read.ainvoke({"path": "~/.gsd/agent/extensions/gsd/templates/plan.md"})
        == "PI PLAN TEMPLATE\n"
    )


async def test_workspace_file_wins_over_virtual(registry: PromptRegistry, workspace: LocalWorkspace) -> None:
    await workspace.write_text("gsd-core/references/foo.md", "PROJECT-LOCAL COPY\n")
    read = CORE_FILE_TOOLS["Read"](_env(registry, workspace))
    assert "PROJECT-LOCAL COPY" in await read.ainvoke({"file_path": "gsd-core/references/foo.md"})
    assert "FOO REFERENCE" in await read.ainvoke({"file_path": "~/.claude/gsd-core/references/foo.md"})


def test_default_registry_loads_package_data() -> None:
    registry = PromptRegistry.default()
    assert isinstance(list(registry.keys()), list)


def test_a_workflow_role_has_its_includes_expanded_and_an_agent_does_not() -> None:
    registry = PromptRegistry(
        {
            "core/references/rule": "RULE TEXT\n",
            "core/workflows/w": "<required_reading>\n@~/.claude/gsd-core/references/rule.md\n</required_reading>\nDo it.\n",
            "core/agents/a": "---\nname: a\n---\n@~/.claude/gsd-core/references/rule.md\n",
        }
    )
    assert "RULE TEXT" in registry.system_prompt("core/workflows/w")
    assert "@~/.claude/gsd-core/references/rule.md" in registry.system_prompt("core/agents/a")
