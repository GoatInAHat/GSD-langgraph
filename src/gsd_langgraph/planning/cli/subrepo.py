"""A workspace rooted in a sub-directory of another: the checkout of a sub-repository.

``commit-to-subrepo`` and ``pr-subrepo`` commit in the git repository that lives under a directory
of the project (``planning.sub_repos``).  :func:`sub_workspace` gives that directory as a workspace.
For a :class:`~gsd_langgraph.workspace.local.LocalWorkspace` it is a local workspace on the
sub-directory; for any other workspace it is a :class:`PrefixedWorkspace`, which forwards every
operation to the base with the directory as prefix and implements the git methods with the base's
shell.
"""

from __future__ import annotations

import shlex
from collections.abc import Mapping, Sequence

from gsd_langgraph.workspace.local import LocalWorkspace
from gsd_langgraph.workspace.protocol import CommandResult, Workspace, WorkspaceError


class PrefixedWorkspace:
    """The sub-directory ``prefix`` of ``base``, as a :class:`Workspace` with the git methods."""

    def __init__(self, base: Workspace, prefix: str) -> None:
        cleaned = prefix.replace("\\", "/").strip("/")
        if not cleaned or cleaned.startswith("..") or "/../" in f"/{cleaned}/":
            raise WorkspaceError(f"path escapes the workspace root: {prefix}")
        self.base = base
        self.prefix = cleaned

    @property
    def id(self) -> str:
        """``<base id>/<prefix>``."""
        return f"{self.base.id}/{self.prefix}"

    def _p(self, path: str) -> str:
        return f"{self.prefix}/{path.lstrip('/')}" if path not in ("", ".") else self.prefix

    async def read_text(self, path: str) -> str:
        return await self.base.read_text(self._p(path))

    async def write_text(self, path: str, content: str) -> None:
        await self.base.write_text(self._p(path), content)

    async def exists(self, path: str) -> bool:
        return await self.base.exists(self._p(path))

    async def glob(self, pattern: str) -> list[str]:
        start = len(self.prefix) + 1
        return [p[start:] for p in await self.base.glob(self._p(pattern)) if p.startswith(self.prefix + "/")]

    async def remove(self, path: str) -> None:
        await self.base.remove(self._p(path))

    async def run(
        self, command: str, *, timeout: float | None = None, env: Mapping[str, str] | None = None
    ) -> CommandResult:
        return await self.base.run(f"cd {shlex.quote(self.prefix)} && {command}", timeout=timeout, env=env)

    async def _git(self, *args: str, check: bool = True) -> CommandResult:
        result = await self.run("git " + " ".join(shlex.quote(a) for a in args))
        if check and not result.ok:
            raise WorkspaceError(
                f"git {' '.join(args)} failed: {result.stderr.strip() or result.stdout.strip()}"
            )
        return result

    async def head(self) -> str:
        """The commit id of ``HEAD``."""
        return (await self._git("rev-parse", "HEAD")).stdout.strip()

    async def diff(self, base: str | None = None, paths: Sequence[str] = ()) -> str:
        """``git diff`` against ``base`` (default ``HEAD``)."""
        args = ["diff", base or "HEAD"]
        if paths:
            args += ["--", *paths]
        return (await self._git(*args)).stdout

    async def commit(self, message: str, paths: Sequence[str]) -> str | None:
        """Stage ``paths`` (everything when empty) and commit; ``None`` when there is nothing to commit."""
        if paths:
            await self._git("add", "--", *paths)
        else:
            await self._git("add", "-A")
        if (await self._git("diff", "--cached", "--quiet", check=False)).exit_code == 0:
            return None
        await self._git("commit", "-m", message)
        return await self.head()


def sub_workspace(workspace: Workspace, prefix: str) -> Workspace:
    """The directory ``prefix`` of ``workspace`` as a workspace of its own."""
    if isinstance(workspace, LocalWorkspace):
        return type(workspace)(
            workspace.resolve(prefix),
            shell=workspace.shell,
            env=workspace.env,
            command_policy=workspace.command_policy,
            default_timeout=workspace.default_timeout,
        )
    return PrefixedWorkspace(workspace, prefix)
