"""Shared fixtures: no network, temporary workspaces, scripted contexts."""

from __future__ import annotations

import socket
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from gsd_langgraph import GSDContext, LocalWorkspace
from gsd_langgraph.testing import make_context


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every test runs without a network: connecting an internet socket raises."""
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def guard(self: socket.socket, address: Any) -> Any:
        if self.family in (socket.AF_INET, socket.AF_INET6):
            raise OSError("network access is disabled in tests")
        return real_connect(self, address)

    def guard_ex(self: socket.socket, address: Any) -> Any:
        if self.family in (socket.AF_INET, socket.AF_INET6):
            raise OSError("network access is disabled in tests")
        return real_connect_ex(self, address)

    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setattr(socket.socket, "connect_ex", guard_ex)
    yield


@pytest.fixture
def workspace(tmp_path: Path) -> LocalWorkspace:
    """An empty local workspace in a temporary directory."""
    return LocalWorkspace(tmp_path / "project")


@pytest.fixture
def make_ctx(workspace: LocalWorkspace) -> Any:
    """Build a scripted context over the test's workspace: ``make_ctx({"gsd-toy": [...]})``."""

    def build(script: Mapping[str, Sequence[Any]] | None = None, **kw: Any) -> GSDContext:
        return make_context(workspace, script, **kw)

    return build
