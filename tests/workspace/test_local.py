"""LocalWorkspace: confinement, files, commands, timeout, gsd-tools on PATH, git, the shared factory."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from gsd_langgraph.testing import git_init
from gsd_langgraph.tools.shell import cli_argv, run_command, shell_form
from gsd_langgraph.workspace import (
    CommandPolicy,
    GitWorkspace,
    LocalWorkspace,
    SharedWorkspaceFactory,
    Workspace,
    WorkspaceError,
)


async def test_files_and_confinement(workspace: LocalWorkspace, tmp_path: Path) -> None:
    assert isinstance(workspace, Workspace)
    await workspace.write_text("a/b/c.md", "hello")
    assert await workspace.read_text("a/b/c.md") == "hello"
    assert await workspace.read_text(str(workspace.root / "a/b/c.md")) == "hello"
    assert await workspace.exists("a/b") and not await workspace.exists("nope")
    assert await workspace.glob("**/*.md") == ["a/b/c.md"]
    await workspace.remove("a/b/c.md")
    await workspace.remove("a/b/c.md")
    assert not await workspace.exists("a/b/c.md")
    for escape in ("../outside.md", "/etc/passwd", "a/../../x"):
        with pytest.raises(WorkspaceError):
            await workspace.write_text(escape, "x")
    outside = tmp_path / "secret.txt"
    outside.write_text("s")
    (workspace.root / "link").symlink_to(outside)
    with pytest.raises(WorkspaceError):
        await workspace.read_text("link")
    with pytest.raises(FileNotFoundError):
        await workspace.read_text("missing.md")


async def test_commands_run_in_the_root_and_time_out(workspace: LocalWorkspace) -> None:
    result = await workspace.run("pwd && echo err >&2 && exit 3")
    assert result.stdout.strip() == str(workspace.root) and result.stderr.strip() == "err"
    assert result.exit_code == 3 and not result.ok
    slow = await workspace.run("sleep 5", timeout=0.2)
    assert slow.timed_out and not slow.ok
    env = await workspace.run("echo $GSD_X", env={"GSD_X": "42"})
    assert env.stdout.strip() == "42"


async def test_a_command_never_waits_on_the_callers_input(workspace: LocalWorkspace) -> None:
    read_end, write_end = os.pipe()
    saved = os.dup(0)
    os.dup2(read_end, 0)
    try:
        result = await workspace.run("cat; echo read", timeout=3)
    finally:
        os.dup2(saved, 0)
        for fd in (saved, read_end, write_end):
            os.close(fd)
    assert not result.timed_out and result.stdout.strip() == "read"


async def test_gsd_tools_console_script_dir_is_on_path(workspace: LocalWorkspace) -> None:
    result = await workspace.run("echo $PATH")
    assert result.stdout.split(":")[0] == str(Path(sys.executable).parent)


async def test_command_policy(tmp_path: Path) -> None:
    ws = LocalWorkspace(tmp_path / "p", command_policy=CommandPolicy(deny=(r"\brm\s+-rf\b",)))
    refused = await ws.run("rm -rf /tmp/whatever")
    assert refused.exit_code == 126 and "policy" in refused.stderr
    assert (await ws.run("echo ok")).ok


def test_cli_argv_and_shell_form() -> None:
    assert cli_argv("gsd-tools state load --raw") == ["state", "load", "--raw"]
    assert cli_argv('gsd_run query commit "docs: x" --files .planning/STATE.md') == [
        "query",
        "commit",
        "docs: x",
        "--files",
        ".planning/STATE.md",
    ]
    assert cli_argv("node ~/.claude/gsd-core/bin/gsd-tools.cjs roadmap analyze") == ["roadmap", "analyze"]
    assert cli_argv("gsd-tools state load | jq .x") is None
    assert cli_argv("X=$(gsd-tools state load)") is None
    assert cli_argv("git status") is None
    assert (
        shell_form("node $HOME/.claude/gsd-core/bin/gsd-tools.cjs x --raw | jq .")
        == "gsd-tools x --raw | jq ."
    )


async def test_in_process_dispatch_reports_an_absent_cli(workspace: LocalWorkspace) -> None:
    from gsd_langgraph.capabilities import module_available

    if module_available("gsd_langgraph.planning.cli"):
        pytest.skip("the CLI is installed; its own tests cover dispatch")
    result = await run_command(workspace, "gsd-tools state load")
    assert result.exit_code == 127 and "gsd-tools" in result.stderr


async def test_git_methods(tmp_path: Path) -> None:
    ws = git_init(tmp_path / "repo")
    assert isinstance(ws, GitWorkspace)
    head = await ws.head()
    assert len(head) == 40
    assert await ws.commit("nothing", []) is None
    await ws.write_text("notes.md", "x\n")
    assert "notes.md" not in await ws.diff()
    sha = await ws.commit("docs: notes", ["notes.md"])
    assert sha and sha != head
    plain = LocalWorkspace(tmp_path / "not-a-repo")
    with pytest.raises(WorkspaceError):
        await plain.head()


async def test_shared_factory(workspace: LocalWorkspace) -> None:
    factory = SharedWorkspaceFactory()
    assert factory.parallel is False
    assert await factory.isolate(workspace, "01-01") is workspace
    report = await factory.integrate(workspace, ["01-01", "01-02"])
    assert report.ok and report.already_merged == ("01-01", "01-02")
    await factory.discard(workspace, "01-01")
