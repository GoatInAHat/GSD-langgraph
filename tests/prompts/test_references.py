"""Every reference a carried file makes to another upstream file resolves to a carried file.

A reference is an ``@``-include, a path an agent is told to read, or a template path, in any
installer form (``@~/.claude/gsd-core/references/x.md``, ``$HOME/.claude/...``,
``gsd-core/templates/...``).  It must resolve to a carried file (one the registry serves), or have
been removed by a declared change of the file that made it.  An omitted file is not enough.
"""

from __future__ import annotations

from pathlib import Path

from gsd_langgraph.prompts import PromptRegistry, find_references

RESOLVABLE_DIRS = ("references/", "templates/", "workflows/", "contexts/", "agents/", "commands/")

# Paths inside a worked example of a carried file that name an artefact of the example, not an upstream file
# (the verifier's few-shot example cites a workflow that does not exist upstream either).
FICTITIOUS = frozenset(
    {("core/references/few-shot-examples/verifier", "gsd-core/workflows/context-bridge.md")}
)


def _resolvable_kind(ref: str) -> bool:
    return any(f"/{d}" in ref or ref.startswith(f"gsd-core/{d}") for d in RESOLVABLE_DIRS)


def unresolved(registry: PromptRegistry) -> list[tuple[str, str]]:
    """``(key, reference)`` for every reference of a carried text that the registry cannot serve."""
    out: list[tuple[str, str]] = []
    for key in registry.keys():
        if key.endswith((".toml", ".json")):
            continue
        for ref in find_references(registry.text(key)):
            if (key, ref) in FICTITIOUS:
                continue
            if _resolvable_kind(ref) and registry.resolve_virtual(ref) is None:
                out.append((key, ref))
    return out


def test_references_of_generated_data_resolve() -> None:
    problems = unresolved(PromptRegistry.default())
    assert not problems, problems[:30]


def test_the_rule_on_a_synthetic_registry(tmp_path: Path) -> None:
    root = tmp_path / "data"
    (root / "core" / "agents").mkdir(parents=True)
    (root / "core" / "references").mkdir(parents=True)
    (root / "core" / "agents" / "gsd-a.md").write_text(
        "Read @~/.claude/gsd-core/references/present.md and ~/.claude/gsd-core/references/missing.md\n"
    )
    (root / "core" / "references" / "present.md").write_text("ok\n")
    registry = PromptRegistry.from_directory(root)
    assert unresolved(registry) == [("core/agents/gsd-a", "~/.claude/gsd-core/references/missing.md")]
