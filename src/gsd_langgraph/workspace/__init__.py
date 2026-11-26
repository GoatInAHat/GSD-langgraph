"""Workspaces: where agents read and write files and run commands, and how parallel work is isolated."""

from gsd_langgraph.workspace.git import GitWorktreeFactory
from gsd_langgraph.workspace.local import CommandPolicy, LocalShipWorkspace, LocalWorkspace
from gsd_langgraph.workspace.protocol import (
    CommandResult,
    GitWorkspace,
    IntegrationReport,
    ShipWorkspace,
    Workspace,
    WorkspaceError,
    WorkspaceFactory,
)
from gsd_langgraph.workspace.shared import SharedWorkspaceFactory

__all__ = [
    "CommandPolicy",
    "CommandResult",
    "GitWorkspace",
    "GitWorktreeFactory",
    "IntegrationReport",
    "LocalShipWorkspace",
    "LocalWorkspace",
    "ShipWorkspace",
    "SharedWorkspaceFactory",
    "Workspace",
    "WorkspaceError",
    "WorkspaceFactory",
]


def __getattr__(name: str) -> object:
    if name == "BackendWorkspace":
        from gsd_langgraph.workspace.deepagents import BackendWorkspace

        return BackendWorkspace
    raise AttributeError(name)
