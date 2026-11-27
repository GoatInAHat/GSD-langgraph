"""The shipped workspace contract over LocalWorkspace and SharedWorkspaceFactory."""

from __future__ import annotations

from pathlib import Path

import pytest

from gsd_langgraph.testing import git_init
from gsd_langgraph.testing.contract import (
    TestGitWorkspaceContract,
    TestWorkspaceContract,
    TestWorkspaceFactoryContract,
)
from gsd_langgraph.workspace import LocalWorkspace, SharedWorkspaceFactory

__all__ = ["TestGitWorkspaceContract", "TestWorkspaceContract", "TestWorkspaceFactoryContract"]


@pytest.fixture
def workspace(tmp_path: Path) -> LocalWorkspace:
    return LocalWorkspace(tmp_path / "project")


@pytest.fixture
def git_workspace(tmp_path: Path) -> LocalWorkspace:
    return git_init(tmp_path / "repo")


@pytest.fixture
def workspace_factory() -> SharedWorkspaceFactory:
    return SharedWorkspaceFactory()
