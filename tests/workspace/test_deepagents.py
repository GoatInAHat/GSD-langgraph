"""BackendWorkspace over Deep Agents backends (skipped when the extra is not installed)."""

from __future__ import annotations

from pathlib import Path

import pytest

backends = pytest.importorskip("deepagents.backends")

from gsd_langgraph.workspace import Workspace, WorkspaceError  # noqa: E402
from gsd_langgraph.workspace.deepagents import BackendWorkspace  # noqa: E402


async def test_files_over_a_filesystem_backend(tmp_path: Path) -> None:
    ws = BackendWorkspace(backends.FilesystemBackend(root_dir=tmp_path, virtual_mode=True), workspace_id="fs")
    assert isinstance(ws, Workspace) and ws.id == "fs"
    await ws.write_text("docs/a.md", "alpha\n")
    await ws.write_text("docs/a.md", "beta\n")
    assert (tmp_path / "docs" / "a.md").read_text() == "beta\n"
    assert await ws.read_text("docs/a.md") == "beta\n"
    assert await ws.exists("docs/a.md") and await ws.exists("docs") and not await ws.exists("docs/b.md")
    assert "docs/a.md" in await ws.glob("**/*.md")
    with pytest.raises(FileNotFoundError):
        await ws.read_text("docs/missing.md")
    with pytest.raises(WorkspaceError):
        await ws.read_text("../escape.md")
    await ws.remove("docs/a.md")
    assert not await ws.exists("docs/a.md")
    result = await ws.run("echo hi")
    assert result.exit_code == 127


async def test_commands_over_a_local_shell_backend(tmp_path: Path) -> None:
    ws = BackendWorkspace(backends.LocalShellBackend(root_dir=tmp_path, virtual_mode=True))
    result = await ws.run("echo hi && echo $GSD_X", env={"GSD_X": "7"})
    assert result.exit_code == 0 and result.stdout.split() == ["hi", "7"]
    failing = await ws.run("exit 4")
    assert failing.exit_code == 4
