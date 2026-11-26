"""Write guard: refuse a whole-file ``Write`` that catastrophically shrinks a curated planning file.

Port of ``gsd-core/hooks/gsd-write-guard.js`` (``hooks.json``: PreToolUse, matcher ``Write``; on by
default; blocking).  Upstream's reasoning, which the port keeps: a planner once read a 16-line window
of ``ROADMAP.md`` and wrote it over the 292-line file; instructions to a model lower the probability of
that but cannot prevent it, and an advisory was read, classified as non-binding and reasoned past.  So
the guard compares the pending payload with the file on disk and refuses, before the write, one that
carries fewer than 40% of the lines of a curated file of 40 lines or more.

The trigger is deliberately narrow: ``Write`` only (``Edit`` is scoped by construction), an existing
target, and a curated ``.planning/`` artifact (the project roadmap, ``STATE.md`` and milestone
roadmaps, also under ``workstreams/<ws>/`` and ``<project>/``), matched case-insensitively after the
path is resolved through symlinks.  Two escape hatches, as upstream's: the environment variable
``GSD_ALLOW_PLANNING_SHRINK`` (for a person running interactively) and the single-use sentinel file
``.planning/.gsd-allow-shrink`` (for workflow steps), which names exactly one file, is at most 15
minutes old, is consulted only at the block point and is consumed by the write it allows.

Posture: fail open on an internal error (the framework's ``fail_open``), with upstream's one
exception kept: a curated target that cannot be read for any reason but its absence is refused,
because a guard that waves a curated write through on a transient read error is a race away from the
incident it exists for.  Upstream's stated limits stand: the check is stateless per write, and the
sentinel is a plain file, so this stops accidental collapse and not a determined agent.
"""

from __future__ import annotations

import contextlib
import errno
import math
import os
import posixpath
import re
import shlex
import time
from typing import TYPE_CHECKING

from gsd_langgraph.guards._common import (
    canonical,
    fill,
    message,
    request_call,
    string,
    to_workspace_path,
    workspace_root,
)
from gsd_langgraph.guards.middleware import Guard, GuardDecision, ToolGuard, tool_names

if TYPE_CHECKING:
    from langchain.agents.middleware import ToolCallRequest

SHRINK_RATIO = 0.4
"""Block when the pending payload has fewer than this fraction of the on-disk line count."""

FLOOR_LINES = 40
"""Files with fewer lines than this are exempt: a stub is legitimately rewritten far below any ratio."""

OVERRIDE_ENV_VAR = "GSD_ALLOW_PLANNING_SHRINK"
SENTINEL_NAME = ".gsd-allow-shrink"
SENTINEL_TTL_SECONDS = 15 * 60

CURATED_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"(?:^|/)\.planning/ROADMAP\.md$",
        r"(?:^|/)\.planning/STATE\.md$",
        r"(?:^|/)\.planning/milestones/[^/]+-ROADMAP\.md$",
        r"(?:^|/)\.planning/(?:[^/]+/)?workstreams/[^/]+/ROADMAP\.md$",
        r"(?:^|/)\.planning/(?:[^/]+/)?workstreams/[^/]+/STATE\.md$",
        r"(?:^|/)\.planning/(?:[^/]+/)?workstreams/[^/]+/milestones/[^/]+-ROADMAP\.md$",
        r"(?:^|/)\.planning/[^/]+/ROADMAP\.md$",
        r"(?:^|/)\.planning/[^/]+/STATE\.md$",
        r"(?:^|/)\.planning/[^/]+/milestones/[^/]+-ROADMAP\.md$",
    )
)
"""Curated artifacts, a closed set on purpose (upstream: free-prose docs are rewritten wholesale, and a guard
that fires on those trains override-fatigue).  Source: ``gsd-write-guard.js`` lines 129-139."""


def count_lines(text: str) -> int:
    """Logical lines, ignoring one trailing newline, so ``"a\\nb\\n"`` and ``"a\\nb"`` both count 2."""
    if not text:
        return 0
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return len(lines)


def override_is_set() -> bool:
    """Whether the environment variable escape hatch is set (not empty, ``0`` or ``false``)."""
    value = os.environ.get(OVERRIDE_ENV_VAR)
    return value is not None and value not in ("", "0") and value.lower() != "false"


def error_code(error: BaseException) -> str:
    """The POSIX name of an I/O error (``EACCES``), ``UNKNOWN`` when it has none (upstream's ``err.code``)."""
    if isinstance(error, FileNotFoundError):
        return "ENOENT"
    if isinstance(error, PermissionError):
        return "EACCES"
    if isinstance(error, IsADirectoryError):
        return "EISDIR"
    number = getattr(error, "errno", None)
    return errno.errorcode.get(number, "UNKNOWN") if isinstance(number, int) else "UNKNOWN"


def js_round(value: float) -> int:
    """``Math.round``: halves go up."""
    return math.floor(value + 0.5)


class WriteGuard(ToolGuard):
    """Refuses a ``Write`` that would shrink a curated planning file below 40% of its lines."""

    matcher = tool_names("Write", "write")
    fail_open = True

    async def before(self, request: ToolCallRequest) -> GuardDecision | None:
        call = request_call(request)
        if call.tool != "Write" or override_is_set():
            return None
        raw_path = string(call.args.get("file_path"))
        content = call.args.get("content")
        if not raw_path or not isinstance(content, str):
            return None
        workspace = self.context.workspace
        location = canonical(workspace, raw_path)
        if not any(p.search(location) for p in CURATED_PATTERNS):
            return None
        basename = posixpath.basename(location)
        try:
            on_disk = await workspace.read_text(to_workspace_path(workspace, location))
        except FileNotFoundError:
            return None  # new file: nothing to clobber
        except Exception as error:
            code = error_code(error)
            text = fill(
                message(self.context, "write_guard.read_error"),
                {
                    "${filePath}": location,
                    "${err && err.code ? err.code : 'unknown read error'}": (
                        code if code != "UNKNOWN" else "unknown read error"
                    ),
                    "${path.basename(filePath)}": basename,
                },
            )
            return GuardDecision("block", text)
        old_lines, new_lines = count_lines(on_disk), count_lines(content)
        if old_lines < FLOOR_LINES or new_lines >= old_lines * SHRINK_RATIO:
            return None
        if await self._consume_sentinel(location):
            return None
        text = fill(
            message(self.context, "write_guard.block"),
            {
                "${filePath}": location,
                "${oldLines}": old_lines,
                "${newLines}": new_lines,
                "${pct}": js_round(new_lines / old_lines * 100),
                "${path.basename(filePath)}": basename,
            },
        )
        return GuardDecision("block", text)

    async def _mtime(self, location: str) -> float | None:
        workspace = self.context.workspace
        resolver = getattr(workspace, "resolve", None)
        if callable(resolver):
            try:
                return float(resolver(location).stat().st_mtime)
            except OSError:
                return None
        quoted = shlex.quote(location)
        for command in (f"stat -c %Y {quoted}", f"stat -f %m {quoted}"):
            try:
                result = await workspace.run(command, timeout=5)
            except Exception:
                return None
            if result.ok and result.stdout.strip().isdigit():
                return float(result.stdout.strip())
        return None

    async def _consume_sentinel(self, location: str) -> bool:
        """True when a fresh single-use sentinel names exactly ``location``; the sentinel is then spent.

        Any error in this machinery means "not exempt": the hatch may never fail a guard open.
        """
        try:
            match = re.match(r"^(.*/\.planning)/", location, re.IGNORECASE)
            if not match:
                return False
            workspace = self.context.workspace
            planning_dir = location[: len(match.group(1))]
            sentinel = f"{planning_dir}/{SENTINEL_NAME}"
            sentinel_path = to_workspace_path(workspace, sentinel)
            if not await workspace.exists(sentinel_path):
                return False
            mtime = await self._mtime(sentinel)
            if mtime is None:
                return False
            if time.time() - mtime > SENTINEL_TTL_SECONDS:
                # best effort: a stale token is a leftover, not an authorization
                with contextlib.suppress(Exception):
                    await workspace.remove(sentinel_path)
                return False
            token = (await workspace.read_text(sentinel_path)).split("\n")[0].strip()
            if not token:
                return False
            project_root = posixpath.dirname(planning_dir) or workspace_root(workspace)
            named = canonical(workspace, posixpath.normpath(posixpath.join(project_root, token)))
            if named.lower() != location.lower():
                return False  # armed for a different file: leave it for that write
            await workspace.remove(sentinel_path)
            return True
        except Exception:
            return False


GUARD = Guard(name="write_guard", build=WriteGuard, upstream="hooks/gsd-write-guard.js", default_on=True)
"""``hooks.json``: PreToolUse ``Write``; on."""
