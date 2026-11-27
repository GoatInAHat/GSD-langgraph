"""Adapter from a Deep Agents backend to :class:`~gsd_langgraph.workspace.protocol.Workspace`.

Install the optional extra ``deepagents`` to use it.  Any backend that implements Deep Agents'
``BackendProtocol`` provides the file operations; one that also implements
``SandboxBackendProtocol`` (``aexecute``) runs commands, so a remote sandbox plugs in without new
code.  A command run in a remote sandbox that pipes ``gsd-tools`` output through shell
operators needs the package installed in the sandbox, so that the console script is on its
``PATH``; without it such a command exits 127 there.
"""

from __future__ import annotations

import asyncio
import math
import re
import time
from collections.abc import Mapping
from typing import Any

from gsd_langgraph.workspace.protocol import CommandResult, WorkspaceError


def _virtual(path: str) -> str:
    rel = path.replace("\\", "/").lstrip("/")
    parts = [p for p in rel.split("/") if p not in ("", ".")]
    if ".." in parts:
        raise WorkspaceError(f"path escapes the workspace root: {path}")
    return "/" + "/".join(parts)


_TIMEOUT_GRACE = 5.0


def _segment(part: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(part):
        c = part[i]
        if c == "*":
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        elif c == "[" and (end := part.find("]", i + 2)) != -1:
            body = part[i + 1 : end]
            body = "^" + body[1:] if body.startswith("!") else body
            out.append(f"[{body.replace(chr(92), chr(92) * 2)}]")
            i = end
        else:
            out.append(re.escape(c))
        i += 1
    return "".join(out)


def _glob_pattern(pattern: str) -> re.Pattern[str]:
    """The root-relative paths ``pattern`` matches, as the protocol reads it: only ``**`` crosses ``/``."""
    parts = [p for p in pattern.strip("/").split("/") if p] or ["*"]
    out = ""
    for i, part in enumerate(parts):
        last = i == len(parts) - 1
        if part == "**":
            out += "(?:[^/]+/)*[^/]+" if last else "(?:[^/]+/)*"
        else:
            out += _segment(part) + ("" if last else "/")
    return re.compile(out + r"\Z")


class BackendWorkspace:
    """A workspace over any Deep Agents backend.

    Paths are mapped to the backend's virtual absolute form (``a/b`` becomes ``/a/b``).
    ``glob`` keeps the protocol's reading of a pattern (only ``**`` crosses directories) whatever
    the backend's own glob matches.  ``run`` needs a sandbox backend (one with ``aexecute``); with
    another backend it answers exit code 127 and says why.  Environment variables are passed by
    prefixing the command with ``export`` statements, since the backend protocol has no environment
    argument.  A command with a timeout that fails once the timeout has passed, or whose backend
    does not answer within it, is reported as timed out.
    """

    def __init__(self, backend: Any, *, workspace_id: str | None = None) -> None:
        self.backend = backend
        self._id = workspace_id or f"backend:{type(backend).__name__}:{id(backend):x}"

    @property
    def id(self) -> str:
        """The id given at construction, or one derived from the backend object."""
        return self._id

    async def read_text(self, path: str) -> str:
        responses = await self.backend.adownload_files([_virtual(path)])
        response = responses[0]
        error = response.get("error") if isinstance(response, dict) else getattr(response, "error", None)
        content = (
            response.get("content") if isinstance(response, dict) else getattr(response, "content", None)
        )
        if error or content is None:
            if error in ("file_not_found", None):
                raise FileNotFoundError(path)
            if error == "is_directory":
                raise IsADirectoryError(path)
            raise WorkspaceError(f"cannot read {path}: {error}")
        data: bytes = content
        return data.decode("utf-8")

    async def write_text(self, path: str, content: str) -> None:
        responses = await self.backend.aupload_files([(_virtual(path), content.encode("utf-8"))])
        response = responses[0]
        error = response.get("error") if isinstance(response, dict) else getattr(response, "error", None)
        if error:
            raise WorkspaceError(f"cannot write {path}: {error}")

    async def exists(self, path: str) -> bool:
        target = _virtual(path)
        if target == "/":
            return True
        parent, _, name = target.rpartition("/")
        listing = await self.backend.als(parent or "/")
        entries = listing.get("entries") if isinstance(listing, dict) else getattr(listing, "entries", None)
        for entry in entries or []:
            entry_path = entry.get("path") if isinstance(entry, dict) else getattr(entry, "path", "")
            if str(entry_path).rstrip("/").rpartition("/")[2] == name:
                return True
        return False

    async def glob(self, pattern: str) -> list[str]:
        result = await self.backend.aglob(pattern.lstrip("/"), "/")
        matches = result.get("matches") if isinstance(result, dict) else getattr(result, "matches", None)
        wanted = _glob_pattern(pattern)
        out: set[str] = set()
        for info in matches or []:
            if info.get("is_dir") if isinstance(info, dict) else getattr(info, "is_dir", False):
                continue
            raw = info.get("path") if isinstance(info, dict) else getattr(info, "path", "")
            rel = str(raw).lstrip("/")
            if rel and wanted.match(rel):
                out.add(rel)
        return sorted(out)

    async def remove(self, path: str) -> None:
        if not await self.exists(path):
            return
        result = await self.backend.adelete(_virtual(path))
        error = result.get("error") if isinstance(result, dict) else getattr(result, "error", None)
        if error and error != "file_not_found":
            raise WorkspaceError(f"cannot remove {path}: {error}")

    async def run(
        self, command: str, *, timeout: float | None = None, env: Mapping[str, str] | None = None
    ) -> CommandResult:
        execute = getattr(self.backend, "aexecute", None)
        if execute is None:
            return CommandResult(127, "", "this workspace's backend cannot execute commands")
        if env:
            import shlex

            prefix = " ".join(f"export {k}={shlex.quote(v)};" for k, v in env.items())
            command = f"{prefix} {command}"
        seconds = None if timeout is None else max(1, math.ceil(timeout))
        started = time.monotonic()
        if seconds is None:
            response = await execute(command)
        else:
            try:
                response = await asyncio.wait_for(
                    execute(command, timeout=seconds), timeout=seconds + _TIMEOUT_GRACE
                )
            except TimeoutError:
                return CommandResult(-1, "", f"the command did not end within {timeout} s", timed_out=True)
        elapsed = time.monotonic() - started
        output = response.get("output") if isinstance(response, dict) else getattr(response, "output", "")
        code = (
            response.get("exit_code") if isinstance(response, dict) else getattr(response, "exit_code", None)
        )
        timed_out = code is None or (timeout is not None and code != 0 and elapsed >= timeout)
        return CommandResult(code if code is not None else -1, str(output or ""), "", timed_out=timed_out)
