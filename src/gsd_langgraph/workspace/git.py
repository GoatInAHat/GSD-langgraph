"""Isolation by git worktree: one worktree and branch per key, merged back in the order given."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence
from pathlib import Path

from gsd_langgraph.workspace.local import LocalWorkspace
from gsd_langgraph.workspace.protocol import IntegrationReport, Workspace, WorkspaceError

_KEY_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _slug(key: str) -> str:
    slug = _KEY_RE.sub("-", key).strip("-.")
    if not slug:
        raise WorkspaceError(f"workspace key has no usable characters: {key!r}")
    return slug


class GitWorktreeFactory:
    """Each key gets ``git worktree add`` on a branch ``<branch_prefix><key>``.

    * ``isolate`` creates the worktree from ``base_branch`` (or the base's ``HEAD``) on first use
      and returns the same worktree for a key it has seen, with its commits, so a child re-run
      after a crash finds its own work.
    * ``integrate`` merges the keys' branches into the base in the order given with
      ``git merge --no-ff``; a branch that is already an ancestor of the base's ``HEAD`` counts as
      already merged.  The first conflict is aborted (``git merge --abort``), reported, and the
      remaining keys are left pending: conflicts are reported, never resolved.  Merged worktrees
      are removed; their branches are kept so that a second ``integrate`` is a no-op.
    * ``discard`` removes the worktree and deletes the branch.

    A caller who owns history subclasses this and overrides :meth:`integrate` (squash, rebase,
    re-commit with its own messages).  The base must be a :class:`LocalWorkspace` inside a git
    repository.  Worktrees live under ``worktrees_dir`` (default: a sibling directory of the base
    root named ``<root>.worktrees``), outside the base's tree.
    """

    parallel: bool = True

    def __init__(
        self,
        base_branch: str | None = None,
        *,
        worktrees_dir: str | Path | None = None,
        branch_prefix: str = "gsd/",
    ) -> None:
        self.base_branch = base_branch
        self.worktrees_dir = Path(worktrees_dir) if worktrees_dir is not None else None
        self.branch_prefix = branch_prefix
        self._locks: dict[int, asyncio.Lock] = {}

    def __repr__(self) -> str:
        return f"GitWorktreeFactory(base_branch={self.base_branch!r})"

    # -- helpers ----------------------------------------------------------------------------
    def _lock(self) -> asyncio.Lock:
        # Git serialises worktree bookkeeping through .git/worktrees; one lock per event loop
        # keeps concurrent isolate/integrate calls of one factory from racing on it.
        loop_id = id(asyncio.get_running_loop())
        lock = self._locks.get(loop_id)
        if lock is None:
            lock = self._locks[loop_id] = asyncio.Lock()
        return lock

    @staticmethod
    def _local(base: Workspace) -> LocalWorkspace:
        if not isinstance(base, LocalWorkspace):
            raise WorkspaceError("GitWorktreeFactory needs a LocalWorkspace inside a git repository")
        return base

    def branch(self, key: str) -> str:
        """The branch name used for ``key``."""
        return f"{self.branch_prefix}{_slug(key)}"

    def path(self, base: Workspace, key: str) -> Path:
        """The worktree directory used for ``key``."""
        local = self._local(base)
        root = self.worktrees_dir or local.root.parent / f"{local.root.name}.worktrees"
        return root / _slug(key)

    async def _branch_exists(self, base: LocalWorkspace, branch: str) -> bool:
        result = await base.git("rev-parse", "--verify", "--quiet", f"refs/heads/{branch}", check=False)
        return result.exit_code == 0

    async def _registered(self, base: LocalWorkspace, path: Path) -> bool:
        listing = (await base.git("worktree", "list", "--porcelain")).stdout
        wanted = str(path.resolve())
        return any(
            line.startswith("worktree ") and str(Path(line[9:]).resolve()) == wanted
            for line in listing.splitlines()
        )

    def _workspace(self, base: LocalWorkspace, path: Path) -> LocalWorkspace:
        return type(base)(
            path,
            shell=base.shell,
            env=base.env,
            command_policy=base.command_policy,
            default_timeout=base.default_timeout,
        )

    # -- the factory contract ---------------------------------------------------------------
    async def isolate(self, base: Workspace, key: str) -> Workspace:
        local = self._local(base)
        path = self.path(base, key)
        branch = self.branch(key)
        async with self._lock():
            if path.exists() and await self._registered(local, path):
                return self._workspace(local, path)
            await local.git("worktree", "prune", check=False)
            path.parent.mkdir(parents=True, exist_ok=True)
            if await self._branch_exists(local, branch):
                await local.git("worktree", "add", str(path), branch)
            else:
                start = self.base_branch or await local.head()
                await local.git("worktree", "add", "-b", branch, str(path), start)
        return self._workspace(local, path)

    async def integrate(self, base: Workspace, keys: Sequence[str]) -> IntegrationReport:
        local = self._local(base)
        merged: list[str] = []
        already: list[str] = []
        skipped: list[str] = []
        conflicts: dict[str, str] = {}
        pending: list[str] = []
        async with self._lock():
            for index, key in enumerate(keys):
                branch = self.branch(key)
                if not await self._branch_exists(local, branch):
                    skipped.append(key)
                    continue
                ancestor = await local.git("merge-base", "--is-ancestor", branch, "HEAD", check=False)
                if ancestor.exit_code == 0:
                    already.append(key)
                    await self._remove_worktree(local, key)
                    continue
                result = await local.git(
                    "merge", "--no-ff", "--no-edit", "-m", f"Merge {branch}", branch, check=False
                )
                if not result.ok:
                    files = (
                        await local.git("diff", "--name-only", "--diff-filter=U", check=False)
                    ).stdout.split()
                    await local.git("merge", "--abort", check=False)
                    detail = (result.stdout + result.stderr).strip()
                    conflicts[key] = (f"conflicting files: {', '.join(files)}\n" if files else "") + detail
                    pending.extend(keys[index + 1 :])
                    break
                merged.append(key)
                await self._remove_worktree(local, key)
        return IntegrationReport(
            merged=tuple(merged),
            already_merged=tuple(already),
            conflicts=conflicts,
            skipped=tuple(skipped),
            pending=tuple(pending),
        )

    async def discard(self, base: Workspace, key: str) -> None:
        local = self._local(base)
        async with self._lock():
            await self._remove_worktree(local, key)
            branch = self.branch(key)
            if await self._branch_exists(local, branch):
                await local.git("branch", "-D", branch, check=False)

    async def _remove_worktree(self, base: LocalWorkspace, key: str) -> None:
        path = self.path(base, key)
        if path.exists() and await self._registered(base, path):
            await base.git("worktree", "remove", "--force", str(path), check=False)
        await base.git("worktree", "prune", check=False)
