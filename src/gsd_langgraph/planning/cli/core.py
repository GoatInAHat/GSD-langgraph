"""The context of one ``gsd-tools`` invocation: output, errors, files, config and git.

:class:`Ctx` carries the workspace the verb works in, the global flags (``--raw``, ``--pick``,
``--default``), the output buffers and the helpers every verb needs.  Verbs are coroutines that
take a :class:`Ctx` and the argv after the global flags; they write with :meth:`Ctx.output` and fail
with :meth:`Ctx.error` (upstream's ``output`` and ``error`` of ``io.cts``).
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, NoReturn

from gsd_langgraph.config import GSDConfig
from gsd_langgraph.planning.tree import PlanningTree
from gsd_langgraph.workspace.protocol import CommandResult, GitWorkspace, Workspace, WorkspaceError

_UNSET: Any = object()

# Upstream's ERROR_REASON (io.cts): the typed codes of --json-errors output.
CONFIG_KEY_NOT_FOUND = "config_key_not_found"
CONFIG_NO_FILE = "config_no_file"
CONFIG_PARSE_FAILED = "config_parse_failed"
CONFIG_INVALID_KEY = "config_invalid_key"
SDK_FAIL_FAST = "sdk_fail_fast"
SDK_UNKNOWN_COMMAND = "sdk_unknown_command"
SDK_MISSING_ARG = "sdk_missing_arg"
PHASE_NOT_FOUND = "phase_not_found"
PHASE_ID_COLLISION = "phase_id_collision"
AMBIGUOUS_PHASE_OWNER = "ambiguous_phase_owner"
PHASE_NAMING_NOT_CUSTOM = "phase_naming_not_custom"
PHASE_VERIFICATION_INCOMPLETE = "phase_verification_incomplete"
PHASE_PLAN_COVERAGE_INCOMPLETE = "phase_plan_coverage_incomplete"
SUMMARY_NO_PLANNING = "summary_no_planning"
GRAPHIFY_NO_GRAPH = "graphify_no_graph"
GRAPHIFY_INVALID_QUERY = "graphify_invalid_query"
HOOKS_OPT_OUT = "hooks_opt_out"
COMMIT_NOT_GIT_REPO = "not_git_repo"
COMMIT_OUTSIDE_WORKTREE = "outside_worktree"
PICK_FIELD_ABSENT = "pick_field_absent"
PICK_OUTPUT_NOT_JSON = "pick_output_not_json"
SUMMARY_EXTRACT_UNPARSEABLE = "summary_extract_unparseable"
VERIFICATION_STATUS_INVALID = "verification_status_invalid"
USAGE = "usage"
UNKNOWN = "unknown"

# The exit codes of upstream's exit-code registry, and the outcome each error reason projects to under contract v2.
EXIT_CODES = {"HOOK_DENY": 2, "USAGE": 64, "NO_INPUT": 66, "UNAVAILABLE": 69, "INTERNAL": 70, "DEGRADED": 80}
_REASON_OUTCOME = {
    CONFIG_INVALID_KEY: "USAGE",
    SDK_UNKNOWN_COMMAND: "USAGE",
    SDK_MISSING_ARG: "USAGE",
    GRAPHIFY_INVALID_QUERY: "USAGE",
    USAGE: "USAGE",
    PHASE_ID_COLLISION: "USAGE",
    AMBIGUOUS_PHASE_OWNER: "USAGE",
    PHASE_NAMING_NOT_CUSTOM: "USAGE",
    CONFIG_KEY_NOT_FOUND: "NO_INPUT",
    SUMMARY_NO_PLANNING: "NO_INPUT",
    CONFIG_NO_FILE: "UNAVAILABLE",
    CONFIG_PARSE_FAILED: "UNAVAILABLE",
    PHASE_NOT_FOUND: "UNAVAILABLE",
    PHASE_VERIFICATION_INCOMPLETE: "UNAVAILABLE",
    PHASE_PLAN_COVERAGE_INCOMPLETE: "UNAVAILABLE",
    GRAPHIFY_NO_GRAPH: "UNAVAILABLE",
    COMMIT_NOT_GIT_REPO: "UNAVAILABLE",
    PICK_FIELD_ABSENT: "UNAVAILABLE",
    PICK_OUTPUT_NOT_JSON: "UNAVAILABLE",
    SUMMARY_EXTRACT_UNPARSEABLE: "UNAVAILABLE",
    VERIFICATION_STATUS_INVALID: "UNAVAILABLE",
    SDK_FAIL_FAST: "INTERNAL",
}


class CliExit(Exception):
    """A verb ended: ``code`` is the process exit code (stdout and stderr were written before)."""

    def __init__(self, code: int = 1) -> None:
        super().__init__(f"exit {code}")
        self.code = code


@dataclass
class Ctx:
    """One invocation of a verb: the workspace, the global flags and the output buffers."""

    workspace: Workspace
    raw: bool = False
    pick: str | None = None
    default: str | None = None
    env: Mapping[str, str] = field(default_factory=dict)
    json_errors: bool = False
    contract: str = "v1"
    home: Path | None = None
    workstream: str | None = None
    stdout: list[str] = field(default_factory=list)
    stderr: list[str] = field(default_factory=list)
    stdin: Callable[[], str] | None = None
    """Reads the invocation's standard input (the console script's); ``None`` in process, where there is none."""
    _pending_degraded: bool = False

    # -- the workspace ---------------------------------------------------------------------
    @property
    def planning(self) -> str:
        """The planning directory: ``.planning``, or the active workstream's directory under it."""
        return f".planning/workstreams/{self.workstream}" if self.workstream else ".planning"

    @property
    def tree(self) -> PlanningTree:
        """The planning tree of the workspace."""
        return PlanningTree(self.workspace, self.planning)

    def planning_path(self, *parts: str) -> str:
        """A workspace-relative path under the planning directory."""
        return posix_join(self.planning, *parts)

    def rel(self, path: str) -> str:
        """``path`` as a workspace-relative POSIX path (an absolute path inside the root is made relative)."""
        text = path.replace("\\", "/")
        if text.startswith("./"):
            text = text[2:]
        if os.path.isabs(path):
            relative = getattr(self.workspace, "relative", None)
            if relative is not None:
                try:
                    return str(relative(Path(path)))
                except (ValueError, WorkspaceError):
                    return text
        return text

    async def read(self, path: str) -> str | None:
        """The text of ``path`` (workspace-relative or absolute inside the root), or ``None`` when absent.

        ``/dev/stdin`` is the invocation's standard input, as a file read of it is in node.
        """
        if path == "/dev/stdin":
            return self.stdin() if self.stdin is not None else ""
        try:
            return await self.workspace.read_text(self.rel(path))
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
            return None

    async def write(self, path: str, content: str) -> None:
        """Write ``content`` to ``path``."""
        await self.workspace.write_text(self.rel(path), content)

    async def exists(self, path: str) -> bool:
        """True when ``path`` exists."""
        return await self.workspace.exists(self.rel(path))

    async def is_dir(self, path: str) -> bool:
        """True when ``path`` holds at least one file."""
        rel = self.rel(path).rstrip("/")
        return bool(await self.workspace.glob(f"{rel}/**/*"))

    async def run(self, command: str, *, timeout: float | None = None) -> CommandResult:
        """Run a shell command in the workspace root."""
        return await self.workspace.run(command, timeout=timeout, env=dict(self.env) or None)

    # -- output ----------------------------------------------------------------------------
    def now(self) -> datetime:
        """The current time; ``GSD_NOW_MS`` pins it (upstream's clock seam)."""
        pinned = self.env.get("GSD_NOW_MS")
        if pinned and pinned.isdigit():
            return datetime.fromtimestamp(int(pinned) / 1000, tz=UTC)
        return datetime.now(UTC)

    def local_today(self) -> str:
        """Today's calendar date, ``YYYY-MM-DD`` (local time, or the pinned clock's date)."""
        pinned = self.env.get("GSD_NOW_MS")
        if pinned and pinned.isdigit():
            return self.now().strftime("%Y-%m-%d")
        return datetime.now().strftime("%Y-%m-%d")

    def output(self, result: Any, raw_value: Any = _UNSET) -> None:
        """Write a verb's result: ``raw_value`` as text under ``--raw``, else the JSON of ``result``."""
        payload_error = isinstance(result, dict) and result.get("error") is not None
        self._pending_degraded = payload_error
        if self.raw and raw_value is not _UNSET:
            data = _text(raw_value)
        else:
            data = json.dumps(result, indent=2, ensure_ascii=False)
        self.stdout.append(data)

    def write_stdout(self, text: str) -> None:
        """Append ``text`` to stdout verbatim."""
        self.stdout.append(text)

    def warn(self, text: str) -> None:
        """Write ``text`` to stderr."""
        self.stderr.append(text)

    def decline_no_op(
        self, flag_key: str, reason: str, disclosure: str, computed: Mapping[str, Any] | None = None
    ) -> None:
        """Upstream's ``declineNoOp``: a ``[gsd-tools] WARNING:`` on stderr and ``{flag: false, ..., reason}``."""
        self.warn(f"[gsd-tools] WARNING: {disclosure}\n")
        self.output({flag_key: False, **(computed or {}), "reason": reason}, "false")

    def error(self, message: str, reason: str = UNKNOWN, **extra: Any) -> NoReturn:
        """Write ``Error: message`` (or the JSON error object) to stderr and end the verb."""
        if self.json_errors:
            self.stderr.append(
                json.dumps({"ok": False, "reason": reason, "message": message, **extra}) + "\n"
            )
        else:
            self.stderr.append(f"Error: {message}\n")
        code = 1
        if self.contract == "v2":
            code = EXIT_CODES.get(_REASON_OUTCOME.get(reason, "FAIL"), 1)
        raise CliExit(code)

    def fail(self, message: str, code: int = 1) -> NoReturn:
        """End the verb with ``message`` on stderr and exit ``code`` (upstream's ``ExitError``)."""
        self.stderr.append(message if message.endswith("\n") else message + "\n")
        raise CliExit(code)

    # -- config ----------------------------------------------------------------------------
    async def config_json(self) -> dict[str, Any] | None:
        """The parsed ``.planning/config.json``, ``None`` when there is none; a parse failure is a typed error."""
        text = await self.read(self.planning_path("config.json"))
        if text is None:
            return None
        try:
            data = json.loads(text)
        except ValueError as exc:
            self.error(f"Failed to read config.json: {exc}", CONFIG_PARSE_FAILED)
        if not isinstance(data, dict):
            self.error("Failed to read config.json: not a JSON object", CONFIG_PARSE_FAILED)
        return data

    async def config(self) -> GSDConfig:
        """The effective configuration (file over upstream's defaults)."""
        data = await self.config_json()
        return GSDConfig.from_mapping(data or {})

    async def write_config(self, data: Mapping[str, Any]) -> None:
        """Write ``config.json`` as upstream does (``JSON.stringify(config, null, 2)``)."""
        await self.write(self.planning_path("config.json"), json.dumps(data, indent=2, ensure_ascii=False))

    # -- git -------------------------------------------------------------------------------
    @property
    def git_workspace(self) -> GitWorkspace | None:
        """The workspace as a :class:`GitWorkspace` when it is one."""
        return self.workspace if isinstance(self.workspace, GitWorkspace) else None

    async def git(self, *args: str, timeout: float | None = 30.0, cwd: str | None = None) -> CommandResult:
        """Run ``git <args>`` in the workspace root (or in the sub-directory ``cwd``)."""
        import shlex

        command = "git " + " ".join(shlex.quote(a) for a in args)
        if cwd:
            command = f"cd {shlex.quote(cwd)} && {command}"
        return await self.run(command, timeout=timeout)

    async def git_short_head(self, cwd: str | None = None) -> str | None:
        """``git rev-parse --short HEAD``, or ``None`` when it fails."""
        result = await self.git("rev-parse", "--short", "HEAD", cwd=cwd)
        return result.stdout.strip() if result.exit_code == 0 and result.stdout.strip() else None


def _text(value: Any) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    if value is None:
        return "null"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def parse_config_value(text: str) -> Any:
    """A config value given on the command line: ``true``, ``false``, ``null``, a number, JSON, or a string."""
    if text == "true":
        return True
    if text == "false":
        return False
    if text == "null":
        return None
    if re.fullmatch(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", text):
        number = float(text)
        return int(number) if number.is_integer() else number
    if text.startswith(("[", "{")):
        try:
            return json.loads(text)
        except ValueError:
            return text
    return text


def json_compact(value: Any) -> str:
    """``JSON.stringify(value)`` (no spaces)."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def posix_join(*parts: str) -> str:
    """Join workspace-relative path parts with ``/``."""
    return str(PurePosixPath(*[p for p in parts if p]))


def as_list(value: Any) -> Sequence[Any]:
    """``value`` as a list (a scalar becomes a one-element list, ``None`` an empty one)."""
    if value is None:
        return []
    return value if isinstance(value, list | tuple) else [value]
