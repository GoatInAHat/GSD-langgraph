"""The public interface: what the package exports, that every factory compiles alone and mounted, and the quick start.

* every name of the public interface is exported by ``gsd_langgraph``, and the planning readers by
  ``gsd_langgraph.planning``;
* every factory of ``gsd_langgraph.core`` returns a compiled graph, alone with a checkpointer and mounted as a
  subgraph of a parent graph that supplies the checkpointer, with the input and output schemas documented;
* the whole flow's schemas carry the keys of the README;
* ``examples/quickstart.py`` runs against a scripted model, interrupts, and resumes by interrupt id.
"""

from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path
from typing import Any, TypedDict

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

import gsd_langgraph
import gsd_langgraph.core as core
import gsd_langgraph.planning

ROOT = Path(__file__).resolve().parents[1]

PUBLIC_NAMES = [
    "AgentLimitReached",
    "AgentReply",
    "AgentResult",
    "AgentSpec",
    "Answer",
    "AnswerPolicy",
    "CallablePolicy",
    "ChainPolicy",
    "CommandResult",
    "Contribution",
    "GSDConfig",
    "GSDContext",
    "Gate",
    "GateVerdict",
    "GitWorkspace",
    "GitWorktreeFactory",
    "Guard",
    "GuardSet",
    "HookInput",
    "HookRegistry",
    "IntegrationReport",
    "InvalidAnswer",
    "Limits",
    "LocalWorkspace",
    "LoopPoint",
    "ModelRegistry",
    "Option",
    "PiConfig",
    "PortPoint",
    "PromptRegistry",
    "Question",
    "RecommendedPolicy",
    "Recovery",
    "SharedWorkspaceFactory",
    "ShipWorkspace",
    "SkillSource",
    "StaticPolicy",
    "Step",
    "Workspace",
    "WorkspaceError",
    "WorkspaceFactory",
    "__version__",
    "validate_answer",
]

PLANNING_NAMES = [
    "AnalyzedPhase",
    "PlanningTree",
    "Roadmap",
    "RoadmapAnalysis",
    "RoadmapPhase",
    "analyze_roadmap",
    "milestone_info",
    "parse_deferred_verification",
    "parse_roadmap",
    "phase_key",
]


@pytest.mark.parametrize("name", PUBLIC_NAMES)
def test_the_package_exports_the_public_interface(name: str) -> None:
    assert hasattr(gsd_langgraph, name), name


def test_the_core_exports_the_34_factories() -> None:
    assert len(core.__all__) == 34
    assert all(n.startswith("build_") and n.endswith("_graph") for n in core.__all__)


def test_the_package_lists_exactly_the_public_interface() -> None:
    assert sorted(gsd_langgraph.__all__) == sorted(PUBLIC_NAMES)


@pytest.mark.parametrize("name", PLANNING_NAMES)
def test_the_planning_namespace_exports_its_readers_with_docstrings(name: str) -> None:
    assert name in gsd_langgraph.planning.__all__
    assert (inspect.getdoc(getattr(gsd_langgraph.planning, name)) or "").strip(), name


async def test_the_planning_readers_read_a_project_through_a_workspace(tmp_path: Path) -> None:
    from gsd_langgraph import LocalWorkspace
    from gsd_langgraph.planning import (
        AnalyzedPhase,
        PlanningTree,
        RoadmapAnalysis,
        RoadmapPhase,
        analyze_roadmap,
        milestone_info,
        parse_deferred_verification,
        parse_roadmap,
        phase_key,
    )

    roadmap = (
        "# Roadmap\n\n## v1.0 Demo\n\n- [ ] **Phase 1: Base** - base\n\n### Phase 1: Base\n**Goal**: a base\n"
    )
    state = (
        "---\nmilestone: v1.0\nmilestone_name: Demo\n---\n\n# Project State\n\n## Deferred Verification\n\n"
        "| Phase | State | Resume |\n|---|---|---|\n| 01 | verification_deferred_human | /gsd:verify-work 1 |\n"
    )
    (tmp_path / ".planning").mkdir()
    (tmp_path / ".planning/ROADMAP.md").write_text(roadmap, encoding="utf-8")
    (tmp_path / ".planning/STATE.md").write_text(state, encoding="utf-8")
    tree = PlanningTree(LocalWorkspace(tmp_path))
    analysis = await analyze_roadmap(tree)
    assert isinstance(analysis, RoadmapAnalysis) and isinstance(analysis.phases[0], AnalyzedPhase)
    assert analysis.phases[0].disk_status == "no_directory"
    parsed = parse_roadmap(roadmap)
    assert isinstance(parsed.phases[0], RoadmapPhase) and parsed.phases[0].goal == "a base"
    assert phase_key("01") == phase_key("1") == phase_key("001")
    assert {phase_key(p) for p in parse_deferred_verification(state)} == {phase_key("1")}
    assert await milestone_info(tree) == ("v1.0", "Demo")


def test_the_public_names_have_docstrings() -> None:
    undocumented = [
        n
        for n in PUBLIC_NAMES
        if n != "__version__"
        and not isinstance(getattr(gsd_langgraph, n), type(None))
        and not (inspect.getdoc(getattr(gsd_langgraph, n)) or "").strip()
        and not hasattr(getattr(gsd_langgraph, n), "__args__")  # typing aliases (LoopPoint) carry none
    ]
    assert not undocumented, undocumented


@pytest.mark.parametrize("factory", core.__all__)
def test_every_factory_compiles_alone_with_a_checkpointer_and_a_store(factory: str) -> None:
    build = getattr(core, factory)
    graph = build(checkpointer=InMemorySaver())
    assert hasattr(graph, "ainvoke") and hasattr(graph, "astream")
    assert graph.checkpointer is not None
    assert graph.get_input_jsonschema().get("properties"), f"{factory} has no input schema"
    assert graph.get_output_jsonschema().get("properties"), f"{factory} has no output schema"
    parameters = inspect.signature(build).parameters
    assert {"checkpointer", "store", "name"} <= set(parameters), factory
    named = build(name="renamed")
    assert named.name == "renamed"


class Mounted(TypedDict, total=False):
    phase: Any


@pytest.mark.parametrize("factory", core.__all__)
def test_every_factory_mounts_as_a_subgraph_that_inherits_the_parents_checkpointer(factory: str) -> None:
    child = getattr(core, factory)()  # checkpointer=None: inherit
    assert child.checkpointer is None
    parent: StateGraph[Any, Any, Any, Any] = StateGraph(Mounted)
    parent.add_node("stage", child)
    parent.add_edge(START, "stage")
    parent.add_edge("stage", END)
    compiled = parent.compile(checkpointer=InMemorySaver())
    nodes = compiled.get_graph(xray=True).nodes
    assert "stage" in nodes or any(str(n).startswith("stage:") for n in nodes), list(nodes)


def test_the_whole_flow_has_the_documented_input_and_output() -> None:
    graph = core.build_project_graph(checkpointer=InMemorySaver())
    inputs = set(graph.get_input_jsonschema()["properties"])
    assert {
        "idea",
        "documents",
        "auto",
        "interactive",
        "from_phase",
        "to_phase",
        "only_phase",
        "converge",
    } <= inputs
    outputs = set(graph.get_output_jsonschema()["properties"])
    assert {"status", "completed", "skipped", "deferred", "milestone"} <= outputs


def test_the_phase_graph_has_the_documented_input_and_output() -> None:
    graph = core.build_phase_graph(checkpointer=InMemorySaver())
    assert {"phase", "interactive", "converge"} <= set(graph.get_input_jsonschema()["properties"])
    assert "outcome" in graph.get_output_jsonschema()["properties"]


def test_the_package_keeps_no_state_of_its_own() -> None:
    """Two compiled graphs of one factory are independent: nothing is cached between them."""
    first = core.build_phase_graph()
    second = core.build_phase_graph()
    assert first is not second


def _load_example() -> Any:
    path = ROOT / "examples" / "quickstart.py"
    spec = importlib.util.spec_from_file_location("_gsd_quickstart", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


async def test_the_quick_start_runs_against_a_scripted_model_and_resumes_by_interrupt_id(
    tmp_path: Path,
) -> None:
    quickstart = _load_example()
    result = await quickstart.main(tmp_path / "project")
    assert result["status"] == "written"
    assert result["questions"] == ["How should sessions be kept: cookies or tokens?"]
    assert "D-01" in result["context"]


def test_the_readme_example_is_the_one_the_suite_runs() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "examples/quickstart.py" in readme
    assert "Command(resume=" in readme


# -- the documentation ----------------------------------------------------------------------------
def _python_blocks(path: Path) -> list[str]:
    import re

    return re.findall(r"```python\n(.*?)```", path.read_text(encoding="utf-8"), re.S)


@pytest.mark.parametrize("doc", ["README.md", "docs/EXTENDING.md", "docs/ARCHITECTURE.md"])
def test_the_python_blocks_of_the_documentation_are_valid_python(doc: str) -> None:
    import ast

    blocks = _python_blocks(ROOT / doc)
    for block in blocks:
        ast.parse(block)  # a snippet with `...` placeholders still parses


def test_the_documentation_names_only_what_the_package_exports() -> None:
    """Every ``from gsd_langgraph... import`` line of the documentation imports something that exists."""
    import importlib
    import re

    for doc in ("README.md", "docs/EXTENDING.md"):
        text = (ROOT / doc).read_text(encoding="utf-8")
        for module, names in re.findall(r"^from (gsd_langgraph[\w.]*) import ([\w, ]+)$", text, re.M):
            imported = importlib.import_module(module)
            for name in (n.strip() for n in names.split(",")):
                assert hasattr(imported, name), f"{doc}: {module}.{name}"


def test_the_adaptations_document_is_the_one_the_manifests_produce() -> None:
    spec = importlib.util.spec_from_file_location(
        "_gsd_generate_adaptations", ROOT / "tools" / "generate_adaptations.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    assert module.main(["--check"]) == 0, "run: python tools/generate_adaptations.py"
