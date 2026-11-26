"""The intel update graph."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from gsd_langgraph.config import GSDConfig
from gsd_langgraph.core.capabilities.intel import build_intel_update_graph
from gsd_langgraph.testing import run_until_interrupt, says, write_file


def graph() -> Any:
    return build_intel_update_graph(checkpointer=InMemorySaver())


async def test_the_updater_gets_the_focus_and_the_project_root_and_the_files_it_wrote_are_reported(
    make: Any, project: Any, h: Any
) -> None:
    config = GSDConfig.from_mapping({"intel": {"enabled": True}})
    ctx = make(
        {"gsd-intel-updater": [write_file(".planning/intel/stack.json", "{}"), says("updated")]},
        config=config,
    )
    out = (await run_until_interrupt(graph(), {"focus": "partial", "files": ["src/app.py"]}, ctx)).output
    assert out["status"] == "updated" and out["files"] == [".planning/intel/stack.json"]
    task = h.tasks(ctx, "gsd-intel-updater")[0]
    assert task.startswith("focus: partial\nproject_root: ") and task.endswith("files: src/app.py")


async def test_a_disabled_capability_does_not_run_the_agent_and_a_failure_is_reported(make: Any) -> None:
    ctx = make({})
    out = (await run_until_interrupt(graph(), {}, ctx)).output
    assert out["status"] == "skipped"
    config = GSDConfig.from_mapping({"intel": {"enabled": True}})
    out = (await run_until_interrupt(graph(), {}, make({"gsd-intel-updater": []}, config=config))).output
    assert out["status"] == "failed"
