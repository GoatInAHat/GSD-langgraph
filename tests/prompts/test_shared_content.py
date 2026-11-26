"""The shared prompt files of the gsd-core edition (``prompts/shared-core.toml``).

The package carries the agent definitions, references, templates, contexts and capability fragments
of gsd-core as text.  These tests check the parts of that vendoring that the provenance test cannot:

* every agent frontmatter parses as YAML, globs in ``tools:`` included, and the registry reads it;
* every reference in a carried file resolves to a carried file, or was removed by a declared change
  (an omitted file is not enough);
* no carried file contains the launcher snippet that finds ``gsd-tools`` across runtimes;
* files without a declared change are byte-identical to upstream, and every upstream file of the five
  blocks is carried or omitted.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from gsd_langgraph.prompts import PromptRegistry, find_references

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "src" / "gsd_langgraph" / "prompts" / "data"
MANIFEST = ROOT / "prompts" / "shared-core.toml"
BLOCKS = (
    "agents/",
    "gsd-core/references/",
    "gsd-core/templates/",
    "gsd-core/contexts/",
    "capabilities/",
)

# What identifies the launcher snippet (upstream's references/gsd-run-resolver.md and its inline copies).
LAUNCHER_MARKERS = ("_GSD_SHIM_NAME", "_GSD_RUNTIME_ROOT", "_gsd_at()", "_gsd_id_ok()", "gsd-run-resolver")

# Reference kinds that must resolve; installer files of the user (settings.json, mcp.json,
# USER-PROFILE.md) are not carried content and are not checked.
RESOLVABLE_DIRS = ("references/", "templates/", "workflows/", "contexts/", "agents/", "commands/")
# Kinds whose files are carried by the stage packages that own the workflows and commands.
STAGE_OWNED_DIRS = ("workflows/", "commands/")
# The workflow files that carried shared files cite (by path, in prose or as a pointer).  Each is a
# carried file of the design's table (section 4.2), written by the stage package that owns the stage;
# an entry here that no manifest carries yet is waiting for that package, a new entry is a new
# dependency of the shared files and has to be added knowingly.
EXPECTED_FROM_STAGE_PACKAGES = frozenset(
    {
        "core/workflows/complete-milestone",
        "core/workflows/discuss-phase",
        "core/workflows/discuss-phase/modes/auto",
        "core/workflows/discuss-phase/templates/discussion-log",
        "core/workflows/execute-phase",
        "core/workflows/execute-phase/steps/verify-phase-goal",
        "core/workflows/execute-plan",
        "core/workflows/mvp-phase",
        "core/workflows/new-project",
        "core/workflows/plan-phase",
        "core/workflows/plan-phase/steps/chunked-planning-mode",
        "core/workflows/review",
        "core/workflows/transition",
        "core/workflows/verify-work",
    }
)
# Paths inside a worked example of a carried file that name an artefact of the example, not a file.
FICTITIOUS = frozenset(
    {
        ("core/references/few-shot-examples/verifier", "core/workflows/context-bridge"),
        ("core/references/few-shot-examples/verifier", "core/commands/gsd/misc"),
    }
)
# Install-relative references the regular expression of the registry does not cover.
RELATIVE_RE = re.compile(
    r"(?<![\w.~/-])((?:gsd-core/)?(?:references|templates|contexts|workflows)/[A-Za-z0-9_./-]+\.(?:md|json))"
)
FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n", re.DOTALL)


def _load_tool(name: str) -> ModuleType:
    path = ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_gsd_tools_{name}", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


vendor = _load_tool("vendor_prompts")


@pytest.fixture(scope="module")
def manifest() -> Any:
    parsed = [m for m in vendor.load_manifests() if m.path.name == MANIFEST.name]
    assert parsed, f"{MANIFEST} is missing"
    return parsed[0]


@pytest.fixture(scope="module")
def entries(manifest: Any) -> dict[str, dict[str, Any]]:
    """Target (under prompts/data) -> manifest entry."""
    return {str(e["target"]): e for e in manifest.files}


def _key(target: str) -> str:
    return target[:-3] if target.endswith(".md") else target


def _text(target: str) -> str:
    return (DATA / target).read_text(encoding="utf-8")


def _prose_targets(entries: dict[str, dict[str, Any]]) -> Iterator[str]:
    for target in sorted(entries):
        if target.endswith(".md"):
            yield target


def _all_manifest_keys() -> set[str]:
    return {_key(str(e["target"])) for m in vendor.load_manifests() for e in m.files}


# ---------------------------------------------------------------------------------------------
# the carried set
# ---------------------------------------------------------------------------------------------


def test_every_upstream_file_of_the_five_blocks_is_carried_or_omitted(manifest: Any) -> None:
    carried = {e["source"] for e in manifest.files}
    omitted = {e["path"] for m in vendor.load_manifests() for e in m.omits}
    with (ROOT / "upstream" / "INVENTORY.tsv").open(encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle, delimiter="\t") if r["repo"] == "gsd-core"]
    in_blocks = [f"gsd-core/{r['path']}" for r in rows if r["path"].startswith(BLOCKS)]
    assert len(in_blocks) == 298
    neither = [p for p in in_blocks if p not in carried and p not in omitted]
    assert not neither, neither[:20]
    assert carried <= set(in_blocks)
    assert not carried & omitted
    # the two files that the revision of the design moved to carried
    assert "gsd-core/gsd-core/references/gates.md" in carried
    assert "gsd-core/gsd-core/references/planner-load-graph-context.md" in carried


def test_the_launcher_file_itself_is_not_carried(manifest: Any) -> None:
    assert "gsd-core/gsd-core/references/gsd-run-resolver.md" not in {e["source"] for e in manifest.files}
    assert not (DATA / "core/references/gsd-run-resolver.md").exists()


def test_carried_files_exist_and_are_not_empty(entries: dict[str, dict[str, Any]]) -> None:
    for target in entries:
        assert (DATA / target).is_file(), target
        assert _text(target).strip(), target


def test_files_without_a_declared_change_are_byte_identical_to_upstream(
    entries: dict[str, dict[str, Any]],
) -> None:
    changed = 0
    for target, entry in entries.items():
        upstream = (ROOT / "upstream" / entry["source"]).read_bytes()
        if entry.get("change"):
            changed += 1
            assert _text(target) != upstream.decode("utf-8"), f"a declared change changed nothing: {target}"
        else:
            assert (DATA / target).read_bytes() == upstream, target
    assert changed >= 20


def test_every_change_is_an_r1_or_r2_change_with_a_reason(entries: dict[str, dict[str, Any]]) -> None:
    """Shared files change only for the runtime (R1, R2), or (S1) where they name an orchestration file the port made code."""
    for target, entry in entries.items():
        for change in entry.get("change", []):
            assert change["code"] in {"R1", "R2"} or (change["code"] == "S1" and change.get("node")), (
                target,
                change["code"],
            )
            assert len(str(change["reason"])) > 30, (target, change)
            assert change["code"] in entry["codes"], (target, change["code"])


def test_json_data_files_parse(entries: dict[str, dict[str, Any]]) -> None:
    jsons = [t for t in entries if t.endswith(".json")]
    assert len(jsons) == 16 + 1 + 15  # fixtures, the config template, the capability manifests
    for target in jsons:
        json.loads(_text(target))


# ---------------------------------------------------------------------------------------------
# 1. frontmatter of the agents
# ---------------------------------------------------------------------------------------------


def _agents(entries: dict[str, dict[str, Any]]) -> list[str]:
    return [t for t in _prose_targets(entries) if t.startswith("core/agents/")]


def test_there_are_fifty_agent_files(entries: dict[str, dict[str, Any]]) -> None:
    agents = _agents(entries)
    assert len(agents) == 50
    assert sum(1 for t in agents if t.endswith(".compact.md")) == 29 - 7  # compact variants carried


def test_every_agent_frontmatter_parses_with_its_tools(entries: dict[str, dict[str, Any]]) -> None:
    registry = PromptRegistry.default()
    globs_seen = 0
    for target in _agents(entries):
        text = _text(target)
        match = FRONTMATTER_RE.match(text)
        assert match, f"{target}: no frontmatter"
        meta = yaml.safe_load(match.group(1))  # strict: a YAML error fails here
        assert isinstance(meta, dict), target
        stem = Path(target).name.removesuffix(".md").removesuffix(".compact")
        assert meta.get("name") == stem, (target, meta.get("name"))
        assert str(meta.get("description", "")).strip(), target
        raw = meta.get("tools")
        assert raw, f"{target}: no tools"
        expected = (
            [t.strip() for t in raw.split(",") if t.strip()]
            if isinstance(raw, str)
            else [str(t).strip() for t in raw]
        )
        assert expected and all(t.replace("_", "").replace("*", "").isalnum() for t in expected), (
            target,
            expected,
        )
        compact = target.endswith(".compact.md")
        role = registry.role(f"core/agents/{stem}", compact=compact)
        assert role.name == stem
        assert list(role.tools) == expected, (target, role.tools, expected)
        assert role.body.strip().startswith("<role>") or role.body.strip(), target
        globs_seen += sum("*" in t for t in role.tools)
    assert globs_seen > 20, "globs in tools: (mcp__context7__*, ...) must come through the registry"


def test_the_registry_serves_the_compact_variant_at_the_same_key() -> None:
    registry = PromptRegistry.default()
    full = registry.text("core/agents/gsd-code-reviewer")
    compact = registry.text("core/agents/gsd-code-reviewer", compact=True)
    assert compact != full and len(compact) < len(full)
    # an agent with no compact variant answers with its full text
    assert registry.text("core/agents/gsd-planner", compact=True) == registry.text("core/agents/gsd-planner")


def test_a_context_profile_leads_the_system_prompt() -> None:
    registry = PromptRegistry.default()
    assert {"dev", "research", "review"} <= {
        k.rsplit("/", 1)[1] for k in registry.keys() if k.startswith("core/contexts/")
    }
    prompt = registry.system_prompt("core/agents/gsd-executor", compact=False, context_profile="dev")
    profile = registry.text("core/contexts/dev").strip()
    body = registry.role("core/agents/gsd-executor").body.strip()
    assert prompt.index(profile) < prompt.index(body[:200])


# ---------------------------------------------------------------------------------------------
# 2. references resolve
# ---------------------------------------------------------------------------------------------


def _references(key: str, text: str) -> list[str]:
    refs = [r for r in find_references(text) if "*" not in r]
    for match in RELATIVE_RE.finditer(text):
        refs.append(match.group(1))
    return list(dict.fromkeys(refs))


def _resolvable_kind(ref: str) -> bool:
    return any(
        f"/{d}" in ref or ref.startswith(d) or ref.startswith(f"gsd-core/{d}") for d in RESOLVABLE_DIRS
    )


def _key_of_reference(registry: PromptRegistry, ref: str) -> str | None:
    key = registry.resolve_virtual(ref)
    if key is not None:
        return key
    bare = ref if ref.startswith("gsd-core/") else f"gsd-core/{ref}"
    return registry.resolve_virtual(bare)


def _placeholder_registry(tmp_path: Path) -> PromptRegistry:
    """A registry that holds a (possibly empty) file for every target of every manifest."""
    for target in _all_manifest_keys():
        path = tmp_path / (target if "." in Path(target).name else f"{target}.md")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text("placeholder\n", encoding="utf-8")
    return PromptRegistry.from_directory(tmp_path)


def _normalised(ref: str) -> str:
    """The registry key a reference names, whether or not a file exists there."""
    path = ref.lstrip("@")
    for prefix in (
        "~/.claude/gsd-core/",
        "$HOME/.claude/gsd-core/",
        "${HOME}/.claude/gsd-core/",
        "gsd-core/",
    ):
        if path.startswith(prefix):
            return _key(f"core/{path[len(prefix) :]}")
    for prefix, to in (
        ("~/.claude/agents/", "core/agents/"),
        ("~/.claude/commands/gsd/", "core/commands/"),
        ("~/.claude/capabilities/", "core/capabilities/"),
    ):
        if path.startswith(prefix):
            return _key(to + path[len(prefix) :])
    return _key(f"core/{path}")


def unresolved(tmp_path: Path, entries: dict[str, dict[str, Any]]) -> list[tuple[str, str, str]]:
    """``(carried key, reference, key it names)`` for every reference that no carried file answers."""
    registry = _placeholder_registry(tmp_path)
    out: list[tuple[str, str, str]] = []
    for target in _prose_targets(entries):
        key = _key(target)
        for ref in _references(key, _text(target)):
            if not _resolvable_kind(ref):
                continue
            named = _normalised(ref)
            if (key, named) in FICTITIOUS:
                continue
            if _key_of_reference(registry, ref) is None:
                out.append((key, ref, named))
    return out


def test_every_reference_resolves_to_a_carried_file_or_was_removed(
    tmp_path: Path, entries: dict[str, dict[str, Any]]
) -> None:
    missing = unresolved(tmp_path, entries)
    stage_owned = [m for m in missing if any(f"/{d}" in f"/{m[2][5:]}" for d in STAGE_OWNED_DIRS)]
    others = [m for m in missing if m not in stage_owned]
    assert not others, f"dangling references to files that are not carried: {others[:20]}"
    # a reference into the stage packages' files must be one the design expects them to carry
    unexpected = sorted({m[2] for m in stage_owned} - EXPECTED_FROM_STAGE_PACKAGES)
    assert not unexpected, f"shared files cite workflow files the design does not carry: {unexpected}"


def test_references_into_stage_files_are_expected_and_exist_upstream() -> None:
    with (ROOT / "upstream" / "INVENTORY.tsv").open(encoding="utf-8") as handle:
        paths = {r["path"] for r in csv.DictReader(handle, delimiter="\t") if r["repo"] == "gsd-core"}
    for key in EXPECTED_FROM_STAGE_PACKAGES:
        assert f"gsd-core/{key.removeprefix('core/')}.md" in paths, key


def test_the_includes_of_the_launcher_resolver_were_removed_by_declared_changes(
    entries: dict[str, dict[str, Any]],
) -> None:
    for name in ("gsd-executor", "gsd-planner", "gsd-plan-checker", "gsd-verifier"):
        target = f"core/agents/{name}.md"
        upstream = (ROOT / "upstream" / entries[target]["source"]).read_text(encoding="utf-8")
        assert "gsd-run-resolver" in upstream, name
        assert "gsd-run-resolver" not in _text(target), name
        assert any(c["code"] == "R2" and "cut" in c for c in entries[target]["change"]), name
        assert "gsd_run" in _text(target), f"{name} keeps its gsd_run calls"


def test_the_pointer_to_the_terminal_ui_reference_was_removed_by_a_declared_change(
    entries: dict[str, dict[str, Any]],
) -> None:
    target = "core/references/gate-prompts.md"
    assert "ui-brand" in (ROOT / "upstream" / entries[target]["source"]).read_text(encoding="utf-8")
    assert "ui-brand" not in _text(target)
    assert [c["code"] for c in entries[target]["change"]] == ["R1"]


def test_the_rule_on_a_synthetic_set(tmp_path: Path) -> None:
    """A reference to a file that is omitted, not carried, is a failure; one that is carried is not."""
    root = tmp_path / "data"
    for rel, body in {
        "core/agents/gsd-a.md": "Read @~/.claude/gsd-core/references/present.md and\n~/.claude/gsd-core/references/absent.md\n",
        "core/references/present.md": "ok\n",
    }.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(body, encoding="utf-8")
    registry = PromptRegistry.from_directory(root)
    refs = _references("core/agents/gsd-a", registry.text("core/agents/gsd-a"))
    missing = [r for r in refs if registry.resolve_virtual(r) is None]
    assert missing == ["~/.claude/gsd-core/references/absent.md"]


# ---------------------------------------------------------------------------------------------
# 3. no launcher snippet
# ---------------------------------------------------------------------------------------------


def test_no_carried_file_contains_the_launcher_snippet(entries: dict[str, dict[str, Any]]) -> None:
    offenders = [
        (target, marker)
        for target in entries
        if target.endswith(".md")
        for marker in LAUNCHER_MARKERS
        if marker in _text(target)
    ]
    assert not offenders, offenders[:20]


def test_the_launcher_was_present_upstream_in_every_file_that_declares_its_removal(
    entries: dict[str, dict[str, Any]],
) -> None:
    """The R2 changes are real: each file with a launcher cut had the snippet upstream."""
    with_r2 = {t for t, e in entries.items() if any(c["code"] == "R2" for c in e.get("change", []))}
    assert len(with_r2) >= 22
    for target in sorted(with_r2):
        upstream = (ROOT / "upstream" / entries[target]["source"]).read_text(encoding="utf-8")
        assert any(m in upstream for m in LAUNCHER_MARKERS), target
    # and every upstream carried file that had a launcher marker has such a change
    for target, entry in entries.items():
        if not target.endswith(".md"):
            continue
        upstream = (ROOT / "upstream" / entry["source"]).read_text(encoding="utf-8")
        if any(m in upstream for m in LAUNCHER_MARKERS):
            assert target in with_r2, target


def test_gsd_run_calls_are_kept(entries: dict[str, dict[str, Any]]) -> None:
    """The launcher is cut, the calls are not: every gsd_run call of upstream is still there."""
    for target, entry in entries.items():
        if not target.endswith(".md"):
            continue
        if any(c["code"] == "S1" and "cut" in c for c in entry.get("change", [])):
            continue  # an orchestration span the plan graph performs was cut with its calls (declared with its node)
        upstream = (ROOT / "upstream" / entry["source"]).read_text(encoding="utf-8")
        before = len(
            re.findall(r"\bgsd_run (?:query|check|intel|graphify|commit|state|phase|verify)\b", upstream)
        )
        after = len(
            re.findall(r"\bgsd_run (?:query|check|intel|graphify|commit|state|phase|verify)\b", _text(target))
        )
        assert after == before, (target, before, after)
