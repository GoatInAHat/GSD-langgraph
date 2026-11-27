"""Contract tests for a caller's :class:`Workspace`, :class:`GitWorkspace` and :class:`WorkspaceFactory`.

The tests assert only what the protocols of :mod:`gsd_langgraph.workspace.protocol` promise and the
graphs rely on, never a fact of one host.  Each class needs one fixture, which the caller supplies:

``workspace``
    A :class:`Workspace` for one test, writable.  It may hold files already; every test works under
    the directory ``gsd-contract/``.
``git_workspace``
    A :class:`GitWorkspace` for one test whose root is a git repository with at least one commit
    and a clean working tree.
``workspace_factory``
    A :class:`WorkspaceFactory`.  Its tests isolate from ``workspace``, which must therefore be a base
    the factory accepts (a git repository with a commit, for a factory of git worktrees).

Import the classes you implement into a test module (``test_*.py``) and define their fixtures in it
or in a ``conftest.py``::

    from gsd_langgraph.testing.contract import TestWorkspaceContract, TestWorkspaceFactoryContract

``from gsd_langgraph.testing.contract import *`` imports all three classes and so needs all three
fixtures.  The tests are coroutines marked for ``pytest-asyncio``, which must be installed.
"""

from __future__ import annotations

import contextlib
import time

import pytest

from gsd_langgraph.workspace.protocol import GitWorkspace, Workspace, WorkspaceError, WorkspaceFactory

ROOT = "gsd-contract"
"""The directory under which every contract test reads and writes."""


def _at(*parts: str) -> str:
    return "/".join([ROOT, *parts])


async def _record(workspace: Workspace, paths: list[str], message: str) -> None:
    """Commit ``paths`` where the workspace keeps history, as the executors of the graphs do.

    A workspace that has the git methods but no repository under it keeps its work in its files.
    """
    if isinstance(workspace, GitWorkspace):
        with contextlib.suppress(WorkspaceError):
            await workspace.commit(message, paths)


class TestWorkspaceContract:
    """The six core methods of :class:`Workspace`."""

    @pytest.mark.asyncio
    async def test_it_is_a_workspace_with_a_stable_id(self, workspace: Workspace) -> None:
        assert isinstance(workspace, Workspace)
        assert isinstance(workspace.id, str) and workspace.id
        assert workspace.id == workspace.id

    @pytest.mark.asyncio
    async def test_written_text_reads_back_and_parent_directories_are_created(
        self, workspace: Workspace
    ) -> None:
        path = _at("a", "b", "notes.md")
        await workspace.write_text(path, "first — ünïcode\n")
        assert await workspace.read_text(path) == "first — ünïcode\n"
        await workspace.write_text(path, "second\n")
        assert await workspace.read_text(path) == "second\n"

    @pytest.mark.asyncio
    async def test_reading_a_missing_file_raises_file_not_found(self, workspace: Workspace) -> None:
        with pytest.raises(FileNotFoundError):
            await workspace.read_text(_at("missing.md"))

    @pytest.mark.asyncio
    async def test_exists_is_true_for_files_and_their_directories_only(self, workspace: Workspace) -> None:
        await workspace.write_text(_at("dir", "file.txt"), "x")
        assert await workspace.exists(_at("dir", "file.txt"))
        assert await workspace.exists(_at("dir"))
        assert not await workspace.exists(_at("dir", "other.txt"))
        assert not await workspace.exists(_at("absent"))

    @pytest.mark.asyncio
    async def test_glob_lists_root_relative_files_sorted_and_only_double_star_crosses_directories(
        self, workspace: Workspace
    ) -> None:
        for rel in ("b.md", "a.md", "docs/c.md", "docs/deep/d.md", "docs/e.txt"):
            await workspace.write_text(_at(rel), rel)
        assert await workspace.glob(_at("*.md")) == [_at("a.md"), _at("b.md")]
        assert await workspace.glob(_at("**", "*.md")) == [
            _at("a.md"),
            _at("b.md"),
            _at("docs", "c.md"),
            _at("docs", "deep", "d.md"),
        ]
        assert await workspace.glob(_at("docs", "*")) == [_at("docs", "c.md"), _at("docs", "e.txt")]
        assert await workspace.glob(_at("none", "*")) == []
        assert all("/" not in path for path in await workspace.glob("*"))
        found = await workspace.glob("**/*.md")
        assert {_at("a.md"), _at("docs", "deep", "d.md")} <= set(found) and found == sorted(found)

    @pytest.mark.asyncio
    async def test_remove_deletes_a_file_and_an_absent_file_is_not_an_error(
        self, workspace: Workspace
    ) -> None:
        path = _at("gone.txt")
        await workspace.write_text(path, "x")
        await workspace.remove(path)
        assert not await workspace.exists(path)
        assert path not in await workspace.glob(_at("*"))
        await workspace.remove(path)
        await workspace.remove(_at("never", "there.txt"))

    @pytest.mark.asyncio
    async def test_a_path_that_escapes_the_root_raises_workspace_error(self, workspace: Workspace) -> None:
        escape = "../gsd-contract-outside.txt"
        with pytest.raises(WorkspaceError):
            await workspace.write_text(escape, "x")
        with pytest.raises(WorkspaceError):
            await workspace.read_text(escape)
        with pytest.raises(WorkspaceError):
            await workspace.remove(escape)
        with pytest.raises(WorkspaceError):
            await workspace.read_text(_at("..", "..", "gsd-contract-outside.txt"))

    @pytest.mark.asyncio
    async def test_run_reports_exit_code_and_output(self, workspace: Workspace) -> None:
        result = await workspace.run("echo contract-out")
        assert result.exit_code == 0 and result.ok and not result.timed_out
        assert "contract-out" in result.stdout
        failed = await workspace.run("echo contract-err >&2; exit 3")
        assert failed.exit_code == 3 and not failed.ok
        assert "contract-err" in failed.stderr + failed.stdout

    @pytest.mark.asyncio
    async def test_run_works_in_the_root_and_passes_the_environment(self, workspace: Workspace) -> None:
        await workspace.write_text(_at("marker.txt"), "in-the-root")
        seen = await workspace.run(f"cat {_at('marker.txt')}")
        assert seen.ok and "in-the-root" in seen.stdout
        await workspace.run(f"echo made-by-run > {_at('made.txt')}")
        assert (await workspace.read_text(_at("made.txt"))).strip() == "made-by-run"
        env = await workspace.run('echo "value=$GSD_CONTRACT_VALUE"', env={"GSD_CONTRACT_VALUE": "seven"})
        assert "value=seven" in env.stdout

    @pytest.mark.asyncio
    async def test_a_command_past_its_timeout_ends_as_timed_out(self, workspace: Workspace) -> None:
        started = time.monotonic()
        result = await workspace.run("sleep 30", timeout=1)
        assert result.timed_out and not result.ok
        assert time.monotonic() - started < 20


class TestGitWorkspaceContract:
    """``head``, ``diff`` and ``commit`` of :class:`GitWorkspace`."""

    @pytest.mark.asyncio
    async def test_head_is_a_stable_commit_id(self, git_workspace: GitWorkspace) -> None:
        assert isinstance(git_workspace, GitWorkspace)
        head = await git_workspace.head()
        assert isinstance(head, str) and head
        assert await git_workspace.head() == head

    @pytest.mark.asyncio
    async def test_commit_returns_the_new_head_and_none_when_nothing_changed(
        self, git_workspace: GitWorkspace
    ) -> None:
        before = await git_workspace.head()
        await git_workspace.write_text(_at("one.txt"), "one\n")
        sha = await git_workspace.commit("contract: one", [_at("one.txt")])
        assert sha and sha != before and await git_workspace.head() == sha
        assert await git_workspace.commit("contract: nothing", [_at("one.txt")]) is None
        assert await git_workspace.head() == sha

    @pytest.mark.asyncio
    async def test_commit_stages_only_the_paths_given_and_everything_when_none_are(
        self, git_workspace: GitWorkspace
    ) -> None:
        await git_workspace.write_text(_at("a.txt"), "a\n")
        await git_workspace.write_text(_at("b.txt"), "b\n")
        first = await git_workspace.commit("contract: a", [_at("a.txt")])
        assert first is not None
        second = await git_workspace.commit("contract: the rest", [])
        assert second is not None and second != first
        assert await git_workspace.commit("contract: nothing", []) is None

    @pytest.mark.asyncio
    async def test_diff_shows_the_working_tree_against_head_or_a_base_limited_to_paths(
        self, git_workspace: GitWorkspace
    ) -> None:
        await git_workspace.write_text(_at("tracked.txt"), "before\n")
        await git_workspace.write_text(_at("other.txt"), "other\n")
        base = await git_workspace.commit("contract: tracked", [])
        assert base is not None
        await git_workspace.write_text(_at("tracked.txt"), "after\n")
        diff = await git_workspace.diff()
        assert _at("tracked.txt") in diff and "+after" in diff
        assert _at("tracked.txt") not in await git_workspace.diff(paths=[_at("other.txt")])
        await git_workspace.commit("contract: changed", [_at("tracked.txt")])
        assert _at("tracked.txt") not in await git_workspace.diff()
        since = await git_workspace.diff(base)
        assert _at("tracked.txt") in since and "+after" in since


class TestWorkspaceFactoryContract:
    """``isolate``, ``integrate`` and ``discard`` of :class:`WorkspaceFactory`, from ``workspace``."""

    @staticmethod
    async def _isolated(factory: WorkspaceFactory, base: Workspace, key: str) -> Workspace:
        isolated = await factory.isolate(base, key)
        if isolated.id == base.id:
            pytest.skip("the factory shares the base workspace: there is no isolation to check")
        return isolated

    @pytest.mark.asyncio
    async def test_it_is_a_factory_that_says_whether_work_runs_in_parallel(
        self, workspace_factory: WorkspaceFactory
    ) -> None:
        assert isinstance(workspace_factory, WorkspaceFactory)
        assert isinstance(workspace_factory.parallel, bool)

    @pytest.mark.asyncio
    async def test_isolate_is_idempotent_and_returns_the_existing_work(
        self, workspace_factory: WorkspaceFactory, workspace: Workspace
    ) -> None:
        first = await workspace_factory.isolate(workspace, "contract-k1")
        assert isinstance(first, Workspace)
        await first.write_text(_at("k1.txt"), "k1\n")
        await _record(first, [_at("k1.txt")], "contract: k1")
        again = await workspace_factory.isolate(workspace, "contract-k1")
        assert again.id == first.id
        assert await again.read_text(_at("k1.txt")) == "k1\n"

    @pytest.mark.asyncio
    async def test_isolated_work_stays_out_of_the_base_until_it_is_integrated(
        self, workspace_factory: WorkspaceFactory, workspace: Workspace
    ) -> None:
        isolated = await self._isolated(workspace_factory, workspace, "contract-alone")
        await isolated.write_text(_at("alone.txt"), "alone\n")
        await _record(isolated, [_at("alone.txt")], "contract: alone")
        assert not await workspace.exists(_at("alone.txt"))
        report = await workspace_factory.integrate(workspace, ["contract-alone"])
        assert report.ok and await workspace.read_text(_at("alone.txt")) == "alone\n"

    @pytest.mark.asyncio
    async def test_integrate_brings_the_work_in_the_order_given_and_again_is_a_no_op(
        self, workspace_factory: WorkspaceFactory, workspace: Workspace
    ) -> None:
        keys = ["contract-first", "contract-second"]
        for key in keys:
            isolated = await workspace_factory.isolate(workspace, key)
            await isolated.write_text(_at(f"{key}.txt"), f"{key}\n")
            await _record(isolated, [_at(f"{key}.txt")], f"contract: {key}")
        report = await workspace_factory.integrate(workspace, keys)
        assert report.ok and not report.pending
        assert set(report.merged) | set(report.already_merged) == set(keys)
        assert list(report.merged) == [k for k in keys if k in report.merged]
        assert list(report.already_merged) == [k for k in keys if k in report.already_merged]
        for key in keys:
            assert await workspace.read_text(_at(f"{key}.txt")) == f"{key}\n"
        again = await workspace_factory.integrate(workspace, keys)
        assert again.ok and again.merged == () and not again.pending
        for key in keys:
            assert await workspace.read_text(_at(f"{key}.txt")) == f"{key}\n"

    @pytest.mark.asyncio
    async def test_a_key_that_was_never_isolated_integrates_nothing(
        self, workspace_factory: WorkspaceFactory, workspace: Workspace
    ) -> None:
        report = await workspace_factory.integrate(workspace, ["contract-never"])
        assert report.ok and "contract-never" not in report.merged

    @pytest.mark.asyncio
    async def test_the_first_conflict_is_reported_not_resolved_and_the_rest_left_pending(
        self, workspace_factory: WorkspaceFactory, workspace: Workspace
    ) -> None:
        keys = ["contract-c1", "contract-c2", "contract-c3"]
        for key in keys:
            isolated = await self._isolated(workspace_factory, workspace, key)
            name = "shared.txt" if key != "contract-c3" else "own.txt"
            await isolated.write_text(_at(name), f"{key}\n")
            await _record(isolated, [_at(name)], f"contract: {key}")
        report = await workspace_factory.integrate(workspace, keys)
        assert report.merged == ("contract-c1",)
        assert list(report.conflicts) == ["contract-c2"] and not report.ok
        assert "shared.txt" in report.conflicts["contract-c2"]
        assert report.pending == ("contract-c3",)
        assert await workspace.read_text(_at("shared.txt")) == "contract-c1\n"
        assert not await workspace.exists(_at("own.txt"))

    @pytest.mark.asyncio
    async def test_discard_drops_the_work_and_is_idempotent(
        self, workspace_factory: WorkspaceFactory, workspace: Workspace
    ) -> None:
        await workspace_factory.discard(workspace, "contract-never-isolated")
        isolated = await self._isolated(workspace_factory, workspace, "contract-dropped")
        await isolated.write_text(_at("dropped.txt"), "dropped\n")
        await _record(isolated, [_at("dropped.txt")], "contract: dropped")
        await workspace_factory.discard(workspace, "contract-dropped")
        await workspace_factory.discard(workspace, "contract-dropped")
        report = await workspace_factory.integrate(workspace, ["contract-dropped"])
        assert "contract-dropped" not in report.merged and report.ok
        assert not await workspace.exists(_at("dropped.txt"))


__all__ = ["TestGitWorkspaceContract", "TestWorkspaceContract", "TestWorkspaceFactoryContract"]
