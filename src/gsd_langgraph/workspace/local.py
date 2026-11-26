"""A workspace on the local file system, with commands run in a local shell."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import shlex
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from gsd_langgraph.workspace.protocol import CommandResult, WorkspaceError

_SKIP_DIRS = frozenset({".git"})


@dataclass(frozen=True)
class CommandPolicy:
    """A generic safety option: allow and deny regular expressions over whole commands.

    A command matching any ``deny`` pattern is refused; when ``allow`` is non-empty, a command
    must also match one of its patterns.  The package itself never sets a policy.
    """

    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()

    def permits(self, command: str) -> bool:
        """True when ``command`` may run under this policy."""
        if any(re.search(p, command) for p in self.deny):
            return False
        return not self.allow or any(re.search(p, command) for p in self.allow)


def _tools_bin_dir() -> str:
    """The directory holding this interpreter's console scripts, where ``gsd-tools`` is installed."""
    return str(Path(sys.executable).parent)


class LocalWorkspace:
    """A project root on the local disk.

    Paths are confined to ``root`` (symlinks that leave it are refused).  Commands run with
    ``asyncio.create_subprocess_exec(shell, "-c", command)`` in the root with no input (a command
    that prompts reads end of file instead of waiting), end at their timeout, and see the package's ``gsd-tools`` console script on ``PATH``.  The git methods of
    :class:`~gsd_langgraph.workspace.protocol.GitWorkspace` are implemented with the ``git``
    binary and raise :class:`WorkspaceError` when the root is not inside a repository.
    """

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        shell: str = "/bin/bash",
        env: Mapping[str, str] | None = None,
        command_policy: CommandPolicy | None = None,
        default_timeout: float | None = None,
    ) -> None:
        resolved = Path(root).expanduser().resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        self.root: Path = resolved
        self.shell = shell
        self.env: Mapping[str, str] | None = dict(env) if env is not None else None
        self.command_policy = command_policy
        self.default_timeout = default_timeout
        self._resolved = resolved

    def __repr__(self) -> str:
        return f"{type(self).__name__}({str(self._resolved)!r})"

    # -- identity -------------------------------------------------------------------------
    @property
    def id(self) -> str:
        """``local:<absolute root>``."""
        return f"local:{self._resolved}"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, LocalWorkspace) and other._resolved == self._resolved

    def __hash__(self) -> int:
        return hash(self._resolved)

    # -- paths ----------------------------------------------------------------------------
    def resolve(self, path: str) -> Path:
        """The absolute path of ``path`` inside the root; :class:`WorkspaceError` if it escapes."""
        raw = Path(path).expanduser()
        candidate = raw if raw.is_absolute() else self._resolved / raw
        resolved = candidate.resolve()
        if resolved != self._resolved and not resolved.is_relative_to(self._resolved):
            raise WorkspaceError(f"path escapes the workspace root: {path}")
        return resolved

    def relative(self, path: Path) -> str:
        """The root-relative form of an absolute path inside the root."""
        return path.resolve().relative_to(self._resolved).as_posix()

    # -- files ----------------------------------------------------------------------------
    async def read_text(self, path: str) -> str:
        target = self.resolve(path)
        if target.is_dir():
            raise IsADirectoryError(path)
        return target.read_text(encoding="utf-8")

    async def write_text(self, path: str, content: str) -> None:
        target = self.resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    async def exists(self, path: str) -> bool:
        try:
            return self.resolve(path).exists()
        except WorkspaceError:
            return False

    async def glob(self, pattern: str) -> list[str]:
        pattern = pattern.lstrip("/") or "*"
        out: set[str] = set()
        for match in self._resolved.glob(pattern):
            if not match.is_file():
                continue
            rel = match.relative_to(self._resolved)
            if _SKIP_DIRS.intersection(rel.parts):
                continue
            out.add(rel.as_posix())
        return sorted(out)

    async def remove(self, path: str) -> None:
        target = self.resolve(path)
        if target.is_file() or target.is_symlink():
            target.unlink()

    # -- commands -------------------------------------------------------------------------
    def _environment(self, extra: Mapping[str, str] | None) -> dict[str, str]:
        base = dict(os.environ)
        if self.env:
            base.update(self.env)
        if extra:
            base.update(extra)
        tools = _tools_bin_dir()
        path = base.get("PATH", "")
        if tools not in path.split(os.pathsep):
            base["PATH"] = tools + (os.pathsep + path if path else "")
        return base

    async def run(
        self, command: str, *, timeout: float | None = None, env: Mapping[str, str] | None = None
    ) -> CommandResult:
        if self.command_policy is not None and not self.command_policy.permits(command):
            return CommandResult(126, "", f"command refused by the workspace command policy: {command}")
        proc = await asyncio.create_subprocess_exec(
            self.shell,
            "-c",
            command,
            cwd=str(self._resolved),
            env=self._environment(env),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        limit = timeout if timeout is not None else self.default_timeout
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=limit)
        except TimeoutError:
            _kill_group(proc)
            out, err = await proc.communicate()
            return CommandResult(
                proc.returncode if proc.returncode is not None else -9,
                out.decode(errors="replace"),
                err.decode(errors="replace"),
                timed_out=True,
            )
        except asyncio.CancelledError:
            _kill_group(proc)
            raise
        return CommandResult(proc.returncode or 0, out.decode(errors="replace"), err.decode(errors="replace"))

    # -- git ------------------------------------------------------------------------------
    async def git(self, *args: str, check: bool = True) -> CommandResult:
        """Run ``git <args>`` in the root; raise :class:`WorkspaceError` on failure when ``check``."""
        result = await self.run("git " + " ".join(shlex.quote(a) for a in args))
        if check and not result.ok:
            raise WorkspaceError(
                f"git {' '.join(args)} failed: {result.stderr.strip() or result.stdout.strip()}"
            )
        return result

    async def head(self) -> str:
        return (await self.git("rev-parse", "HEAD")).stdout.strip()

    async def diff(self, base: str | None = None, paths: Sequence[str] = ()) -> str:
        args = ["diff", base or "HEAD"]
        if paths:
            args += ["--", *paths]
        return (await self.git(*args)).stdout

    async def commit(self, message: str, paths: Sequence[str]) -> str | None:
        if paths:
            await self.git("add", "--", *paths)
        else:
            await self.git("add", "-A")
        staged = await self.git("diff", "--cached", "--quiet", check=False)
        if staged.exit_code == 0:
            return None
        await self.git("commit", "-m", message)
        return await self.head()


def _kill_group(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    try:
        os.killpg(proc.pid, 9)
    except (ProcessLookupError, PermissionError):
        with contextlib.suppress(ProcessLookupError):
            proc.kill()


class LocalShipWorkspace(LocalWorkspace):
    """A :class:`LocalWorkspace` that pushes with ``git push`` and opens pull requests with ``gh``."""

    remote: str = "origin"

    async def push(self, branch: str) -> None:
        """Push ``branch`` to ``origin`` and set its upstream."""
        await self.git("push", "-u", self.remote, branch)

    async def open_pull_request(self, title: str, body: str, base: str, head: str, draft: bool) -> str:
        """Open a pull request with the GitHub CLI and return its URL."""
        args = ["gh", "pr", "create", "--title", title, "--body", body, "--base", base, "--head", head]
        if draft:
            args.append("--draft")
        result = await self.run(" ".join(shlex.quote(a) for a in args))
        if not result.ok:
            raise WorkspaceError(f"gh pr create failed: {result.stderr.strip()}")
        return result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
