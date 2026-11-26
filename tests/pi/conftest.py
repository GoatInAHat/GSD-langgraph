"""Fixtures of the gsd-pi tests: a scripted context over the carried prompts, and row builders."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from gsd_langgraph import LocalWorkspace
from gsd_langgraph.config import PiConfig
from gsd_langgraph.pi.state import Milestone, PiRows, Slice, Task, apply_ops, put, set_meta
from gsd_langgraph.pi.tools import ToolScope
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.testing import make_context


@pytest.fixture
def ws(tmp_path: Path) -> LocalWorkspace:
    """An empty project workspace."""
    root = tmp_path / "project"
    root.mkdir()
    return LocalWorkspace(root)


def pi_context(workspace: Any, script: Mapping[str, Sequence[Any]] | None = None, **overrides: Any) -> Any:
    """A scripted context with the default prompt registry (the carried gsd-pi text)."""
    pi_config = overrides.pop("pi_config", PiConfig())
    ctx = make_context(workspace, script, pi_config=pi_config, **overrides)
    return ctx.evolve(prompts=PromptRegistry.default())


@pytest.fixture
def prompts() -> PromptRegistry:
    """The default registry."""
    return PromptRegistry.default()


def scope_for(ws: Any, rows: PiRows | None = None, config: PiConfig | None = None, **kw: Any) -> ToolScope:
    """A tool scope over ``rows``."""
    return ToolScope(
        workspace=ws,
        prompts=PromptRegistry.default(),
        config=config or PiConfig(),
        base_rows=rows or PiRows(),
        **kw,
    )


def planned_rows(*, tasks: int = 1, task_done: Sequence[bool] = (), slice_done: bool = False) -> PiRows:
    """A milestone M001 with slice S01 and ``tasks`` tasks."""
    ops = [
        put(
            "milestones",
            "M001",
            Milestone(id="M001", title="Hello", vision="say hello", success_criteria=["hi printed"]),
        ),
        set_meta("milestone_order", ["M001"]),
        put(
            "slices",
            "M001/S01",
            Slice(
                milestone_id="M001",
                id="S01",
                title="Greeter",
                demo="prints hi",
                goal="print hi",
                planned=True,
                status="complete" if slice_done else "pending",
            ),
        ),
        set_meta("slice_order/M001", ["S01"]),
        put(
            "artifacts",
            "M001/CONTEXT",
            {
                "milestone_id": "M001",
                "artifact_type": "CONTEXT",
                "path": ".gsd/milestones/M001/M001-CONTEXT.md",
                "content": "# Context",
            },
        ),
    ]
    for i in range(tasks):
        tid = f"T{i + 1:02d}"
        done = task_done[i] if i < len(task_done) else False
        ops.append(
            put(
                "tasks",
                f"M001/S01/{tid}",
                Task(
                    milestone_id="M001",
                    slice_id="S01",
                    id=tid,
                    title=f"task {i + 1}",
                    description="do it",
                    estimate="10m",
                    files=[f"f{i + 1}.txt"],
                    verify=f"test -f f{i + 1}.txt",
                    expected_output=[f"f{i + 1}.txt"],
                    status="complete" if done else "pending",
                ),
            )
        )
    return apply_ops(PiRows(), ops)


@pytest.fixture
def pictx() -> Any:
    """:func:`pi_context` as a fixture."""
    return pi_context


@pytest.fixture
def scope() -> Any:
    """:func:`scope_for` as a fixture."""
    return scope_for


@pytest.fixture
def rows_with() -> Any:
    """:func:`planned_rows` as a fixture."""
    return planned_rows
