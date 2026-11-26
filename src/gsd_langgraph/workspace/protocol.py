"""The workspace protocol: where agents read and write files and run commands.

Every method is a coroutine, so that a remote sandbox can implement file operations without
blocking the event loop and a long command in one ``Send`` branch does not hold up the others.
A workspace need implement only the six core methods of :class:`Workspace`; the file tools build
``Edit`` and ``Grep`` on ``read_text``, ``write_text`` and ``glob``.  Optional capabilities are
discovered with ``isinstance`` on the runtime-checkable sub-protocols :class:`GitWorkspace` and
:class:`ShipWorkspace`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


class WorkspaceError(Exception):
    """A workspace refused an operation (a path outside the root, a failed git command, ...)."""


@dataclass(frozen=True)
class CommandResult:
    """The outcome of :meth:`Workspace.run`."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        """True when the command exited 0 and did not time out."""
        return self.exit_code == 0 and not self.timed_out


@runtime_checkable
class Workspace(Protocol):
    """A project root that agents and graph code read, write and run commands in.

    Paths are relative to the root and use ``/``; a path that escapes the root is an error.
    """

    @property
    def id(self) -> str:
        """A stable key for this workspace, recorded in state (never the object itself)."""
        ...

    async def read_text(self, path: str) -> str:
        """Return the text of ``path``; raise ``FileNotFoundError`` when it does not exist."""
        ...

    async def write_text(self, path: str, content: str) -> None:
        """Write ``content`` to ``path``, creating parent directories."""
        ...

    async def exists(self, path: str) -> bool:
        """True when ``path`` is an existing file or directory."""
        ...

    async def glob(self, pattern: str) -> list[str]:
        """Root-relative paths of the files matching ``pattern`` (``**`` crosses directories), sorted."""
        ...

    async def remove(self, path: str) -> None:
        """Remove the file ``path``; absent is not an error."""
        ...

    async def run(
        self, command: str, *, timeout: float | None = None, env: Mapping[str, str] | None = None
    ) -> CommandResult:
        """Run a shell command with the root as working directory.

        The shell tools serve ``gsd-tools`` in process wherever they can (:mod:`gsd_langgraph.tools.shell`);
        a ``gsd-tools`` call whose arguments need the shell's expansion reaches this method and needs a
        ``gsd-tools`` command on the workspace's ``PATH`` (the package's console script).
        """
        ...


@runtime_checkable
class GitWorkspace(Workspace, Protocol):
    """A workspace whose root is inside a git repository."""

    async def head(self) -> str:
        """The commit id of ``HEAD``."""
        ...

    async def diff(self, base: str | None = None, paths: Sequence[str] = ()) -> str:
        """The diff of the working tree against ``base`` (``HEAD`` when ``None``), limited to ``paths``."""
        ...

    async def commit(self, message: str, paths: Sequence[str]) -> str | None:
        """Stage ``paths`` (all changes when empty) and commit; ``None`` when there is nothing to commit."""
        ...


@runtime_checkable
class ShipWorkspace(GitWorkspace, Protocol):
    """A git workspace that can publish a branch and open a pull request."""

    async def push(self, branch: str) -> None:
        """Push ``branch`` to its remote."""
        ...

    async def open_pull_request(self, title: str, body: str, base: str, head: str, draft: bool) -> str:
        """Open a pull request and return its URL."""
        ...


@dataclass(frozen=True)
class IntegrationReport:
    """What :meth:`WorkspaceFactory.integrate` did with each key, in the order given."""

    merged: tuple[str, ...] = ()
    already_merged: tuple[str, ...] = ()
    conflicts: Mapping[str, str] = field(default_factory=dict)
    """Key -> description of the conflict (the files and git's message).  Not resolved."""
    skipped: tuple[str, ...] = ()
    """Keys that were never isolated (nothing to integrate)."""
    pending: tuple[str, ...] = ()
    """Keys after the first conflict, left unintegrated so that the order is kept."""

    @property
    def ok(self) -> bool:
        """True when no key ended in a conflict."""
        return not self.conflicts


@runtime_checkable
class WorkspaceFactory(Protocol):
    """Isolation of parallel work (a plan of a wave, a task of a slice) by key.

    The contract, which the graphs rely on:

    * ``isolate(base, key)`` is idempotent: for a key it has already isolated it returns the
      existing isolation unchanged, so a child re-run after a crash finds its own work.
    * ``integrate(base, keys)`` integrates in the order given and is idempotent: integrating an
      already integrated key is a no-op.  Conflicts are reported, never resolved.
    * ``discard(base, key)`` is idempotent: discarding an absent key is a no-op.

    A ``Send`` argument is checkpointed, so a fan-out sends only the key (a string), never a
    workspace object; the child calls ``isolate`` itself.  ``parallel`` False means the work of a
    wave runs one item at a time (upstream's isolation "none").
    """

    @property
    def parallel(self) -> bool:
        """Whether isolated work may run concurrently."""
        ...

    async def isolate(self, base: Workspace, key: str) -> Workspace:
        """Return the isolated workspace for ``key``, creating it on first use."""
        ...

    async def integrate(self, base: Workspace, keys: Sequence[str]) -> IntegrationReport:
        """Bring the work of ``keys`` into ``base``, in the order given."""
        ...

    async def discard(self, base: Workspace, key: str) -> None:
        """Drop the isolation of ``key`` without integrating it."""
        ...
