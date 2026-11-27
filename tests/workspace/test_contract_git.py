"""The shipped workspace contract over GitWorktreeFactory, isolating from a LocalWorkspace in a git repository."""

from __future__ import annotations

from pathlib import Path

import pytest

from gsd_langgraph.testing import git_init
from gsd_langgraph.testing.contract import TestWorkspaceContract, TestWorkspaceFactoryContract
from gsd_langgraph.workspace import GitWorktreeFactory, LocalWorkspace

__all__ = ["TestWorkspaceContract", "TestWorkspaceFactoryContract"]


@pytest.fixture
def workspace(tmp_path: Path) -> LocalWorkspace:
    return git_init(tmp_path / "repo")


@pytest.fixture
def workspace_factory() -> GitWorktreeFactory:
    return GitWorktreeFactory()
