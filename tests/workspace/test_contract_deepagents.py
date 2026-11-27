"""The shipped workspace contract over BackendWorkspace on a Deep Agents shell backend (skipped without the extra)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

backends = pytest.importorskip("deepagents.backends")

from gsd_langgraph.testing.contract import (  # noqa: E402
    TestWorkspaceContract,
    TestWorkspaceFactoryContract,
)
from gsd_langgraph.workspace import SharedWorkspaceFactory  # noqa: E402
from gsd_langgraph.workspace.deepagents import BackendWorkspace  # noqa: E402

__all__ = ["TestWorkspaceContract", "TestWorkspaceFactoryContract"]


@pytest.fixture
def workspace(tmp_path: Path) -> Any:
    return BackendWorkspace(
        backends.LocalShellBackend(root_dir=tmp_path, virtual_mode=True), workspace_id="contract"
    )


@pytest.fixture
def workspace_factory() -> SharedWorkspaceFactory:
    return SharedWorkspaceFactory()
