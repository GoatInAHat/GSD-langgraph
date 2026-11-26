"""Verb registry and dispatch: the port of upstream's ``HOST_COMMAND_ROUTERS`` and ``main()``.

A verb module registers its top-level commands with :func:`verb`; a command that has subcommands
registers a family with :func:`family`.  :func:`run` parses the global flags the way upstream's
``main()`` does (``--json-errors``, ``--exit-contract``, ``--cwd``, ``--project-dir``, ``--ws``,
``--raw``, ``--pick``, ``--default``, the ``query`` prefix, the dotted form ``state.update``), runs
the verb in a :class:`~gsd_langgraph.planning.cli.core.Ctx` and returns a
:class:`~gsd_langgraph.workspace.protocol.CommandResult`.
"""

from __future__ import annotations

import importlib
import json
import re
import shlex
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from gsd_langgraph.planning.cli import core
from gsd_langgraph.planning.cli.args import ArgSpec, InvalidArgs, diagnostic_token, parse_named
from gsd_langgraph.planning.cli.core import Ctx
from gsd_langgraph.planning.cli.surface import (
    HELP_TOKENS,
    REJECTED_TOKENS,
    spec_for,
)
from gsd_langgraph.workspace.protocol import CommandResult, Workspace, WorkspaceError

Handler = Callable[[Ctx, list[str]], Awaitable[None]]

_VERBS: dict[str, Handler] = {}
_MODULES = (
    "gsd_langgraph.planning.cli.v_basic",
    "gsd_langgraph.planning.cli.v_config",
    "gsd_langgraph.planning.cli.v_git",
    "gsd_langgraph.planning.cli.v_state",
    "gsd_langgraph.planning.cli.v_phase",
    "gsd_langgraph.planning.cli.v_roadmap",
    "gsd_langgraph.planning.cli.v_verify",
    "gsd_langgraph.planning.cli.v_milestone",
    "gsd_langgraph.planning.cli.v_init",
    "gsd_langgraph.planning.cli.v_external",
    "gsd_langgraph.planning.cli.v_graph",
)

TOP_LEVEL_USAGE = (
    "Usage: gsd-tools <command> [args] [--raw] [--pick <field>] [--cwd <path>] [--project-dir <path>] "
    "[--ws <name>] [--json-errors] [--exit-contract=<v>]\n"
    "Commands: {commands}\n\n"
    "Global flags:\n"
    "  --raw              Emit raw output without post-processing\n"
    "  --pick <field>     Extract a single field from JSON output (dot/bracket notation)\n"
    "  --cwd <path>       Override working directory for project-root resolution\n"
    "  --project-dir <path>  Explicit project root; skips the ancestor walk-up entirely (must already contain .planning/)\n"
    "  --ws <name>        Override active workstream (or set GSD_WORKSTREAM)\n"
    "  --json-errors      Emit structured JSON error objects on stderr (or set GSD_JSON_ERRORS=1)\n"
    "  --exit-contract=<v>  Exit-code contract version: v1 (default) or v2 (or set GSD_EXIT_CONTRACT)\n\n"
    "For command-specific argument requirements, invoke the command without args "
    "(e.g. `gsd-tools phase add`) — the resulting error lists what is required."
)


def verb(*names: str) -> Callable[[Handler], Handler]:
    """Register a handler for one or more top-level commands."""

    def register(fn: Handler) -> Handler:
        for name in names:
            _VERBS[name] = fn
        return fn

    return register


def family(
    name: str,
    handlers: Mapping[str, Handler],
    *,
    default: str | None = None,
    unknown: Callable[[str, list[str]], str] | None = None,
) -> Handler:
    """Register a command whose second token selects the handler (upstream's ``routeHubCommandFamily``)."""

    async def route(ctx: Ctx, args: list[str]) -> None:
        sub = args[1] if len(args) > 1 else None
        if sub is None and default is not None:
            sub = default
            args = [args[0], default, *args[1:]]
        if sub is None or sub not in handlers:
            available = list(handlers)
            message = (
                unknown(sub or "", available)
                if unknown is not None
                else f'Unknown {name} subcommand: "{sub or ""}". Available: {", ".join(available)}'
            )
            ctx.error(message, core.SDK_UNKNOWN_COMMAND)
        await handlers[sub](ctx, args)

    _VERBS[name] = route
    return route


def _load() -> None:
    if _VERBS:
        return
    for module in _MODULES:
        importlib.import_module(module)


def command_names() -> list[str]:
    """Every registered top-level command."""
    _load()
    return sorted(_VERBS)


def parse(ctx: Ctx, args: list[str], verb_name: str) -> dict[str, Any]:
    """Parse ``args`` against the declared spec of ``verb_name``; a mismatch is a usage error."""
    return parse_spec(ctx, args, spec_for(verb_name))


def parse_spec(ctx: Ctx, args: list[str], spec: ArgSpec) -> dict[str, Any]:
    """Parse ``args`` against ``spec``; a mismatch is a usage error."""
    try:
        return parse_named(args, spec)
    except InvalidArgs as exc:
        ctx.error(exc.message, exc.reason)


def extract_field(obj: Any, field_path: str) -> tuple[bool, Any]:
    """``--pick``: a value of ``obj`` by dot and bracket notation (``a.b``, ``arr[-1]``); ``(found, value)``."""
    current = obj
    for part in field_path.split("."):
        bracket = re.match(r"^(.+?)\[(-?\d+)]$", part)
        if bracket:
            key, index = bracket.group(1), int(bracket.group(2))
            if not isinstance(current, dict) or not isinstance(current.get(key), list):
                return False, None
            items = current[key]
            resolved = len(items) + index if index < 0 else index
            if resolved < 0 or resolved >= len(items):
                return False, None
            current = items[resolved]
        else:
            if not isinstance(current, dict) or part not in current:
                return False, None
            current = current[part]
    return True, current


def _pop_flag(args: list[str], name: str, ctx_error: Callable[[str], Any], *, eq: bool = False) -> str | None:
    """Remove ``--name <value>`` (and ``--name=value`` when ``eq``) from ``args`` and return its value."""
    token = f"--{name}"
    if eq:
        for index, arg in enumerate(args):
            if arg.startswith(token + "="):
                value = arg[len(token) + 1 :].strip()
                if not value:
                    ctx_error(f"Missing value for {token}")
                del args[index]
                return value
    if token in args:
        index = args.index(token)
        following = args[index + 1] if index + 1 < len(args) else None
        if not following or following.startswith("--"):
            ctx_error(f"Missing value for {token}")
            return None
        del args[index : index + 2]
        return following
    return None


async def run(
    argv: Sequence[str],
    workspace: Workspace,
    *,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
    stdin: Callable[[], str] | None = None,
) -> CommandResult:
    """Run one ``gsd-tools`` invocation against ``workspace`` and return its exit code, stdout and stderr."""
    _load()
    args = list(argv)
    ctx = Ctx(workspace=workspace, env=dict(env or {}), home=home, stdin=stdin)
    try:
        await _run(ctx, args)
        code = 0
    except core.CliExit as exit_:
        code = exit_.code
    except (WorkspaceError, OSError) as failure:
        ctx.stderr.append(f"Error: {failure}\n")
        code = 1
    stdout = "".join(ctx.stdout)
    if code == 0 and ctx.contract == "v2" and ctx._pending_degraded:
        code = core.EXIT_CODES["DEGRADED"]
    return CommandResult(code, stdout, "".join(ctx.stderr))


async def _run(ctx: Ctx, args: list[str]) -> None:
    def usage_error(message: str) -> Any:
        ctx.error(message, core.USAGE)

    if "--json-errors" in args:
        ctx.json_errors = True
        args.remove("--json-errors")
    elif ctx.env.get("GSD_JSON_ERRORS") == "1":
        ctx.json_errors = True
    contract = ctx.env.get("GSD_EXIT_CONTRACT", "v1")
    for index in range(len(args) - 1, -1, -1):
        if args[index].startswith("--exit-contract="):
            contract = args[index].split("=", 1)[1]
            del args[index]
    if contract not in ("v1", "v2"):
        ctx.error(f"Invalid exit contract {diagnostic_token(contract)}: expected v1 or v2", core.USAGE)
    ctx.contract = contract

    leading = args[1:] if args and args[0] == "query" else args
    if leading and leading[0] == "run-with-timeout":
        await _run_with_timeout(ctx, leading[1:])
        return

    cwd = _pop_flag(args, "cwd", usage_error, eq=True)
    project_dir = _pop_flag(args, "project-dir", usage_error, eq=True)
    for value, label in ((cwd, "--cwd"), (project_dir, "--project-dir")):
        if value is None:
            continue
        ctx.workspace = await _narrow(
            ctx, ctx.workspace, value, label, needs_planning=label == "--project-dir"
        )
    workstream = _pop_flag(args, "ws", usage_error) or ctx.env.get("GSD_WORKSTREAM") or None
    ctx.workstream = workstream.strip() if workstream and workstream.strip() else None
    if ctx.workstream and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", ctx.workstream):
        ctx.error(f"Invalid workstream name: {diagnostic_token(ctx.workstream)}", core.USAGE)

    if "--raw" in args:
        ctx.raw = True
        args.remove("--raw")
    ctx.pick = _pop_flag(args, "pick", usage_error)
    if "--default" in args:
        index = args.index("--default")
        ctx.default = args[index + 1] if index + 1 < len(args) else ""
        del args[index : index + 2]

    command = args[0] if args else None
    if command == "query":
        args.pop(0)
        command = args[0] if args else None
    original = command
    if isinstance(command, str) and "." in command:
        head, _, rest = command.partition(".")
        if head and rest:
            command = head
            args = [head, rest, *args[1:]]
    if not command:
        ctx.error(_usage(), core.UNKNOWN)
    if any(a in HELP_TOKENS for a in args):
        ctx.write_stdout(_usage() + "\n")
        return
    for arg in args:
        if arg in REJECTED_TOKENS:
            ctx.error(
                f"Unknown flag: {arg}\ngsd-tools does not accept version flags. "
                'Run "gsd-tools" with no arguments for usage.',
                core.USAGE,
            )

    if ctx.pick:
        await _run_picked(ctx, command, args, original)
    else:
        await _dispatch(ctx, command, args, original)


def _usage() -> str:
    return TOP_LEVEL_USAGE.replace("{commands}", ", ".join(command_names()))


async def _narrow(
    ctx: Ctx, workspace: Workspace, value: str, label: str, *, needs_planning: bool
) -> Workspace:
    from gsd_langgraph.planning.cli.subrepo import sub_workspace

    target = Path(value)
    resolve = getattr(workspace, "resolve", None)
    root = resolve(".") if resolve is not None else None
    if target.is_absolute() and root is not None:
        try:
            rel = target.resolve().relative_to(Path(root).resolve())
        except ValueError:
            ctx.error(f"Invalid {label}: {value} (outside the workspace root)", core.USAGE)
        narrowed = sub_workspace(workspace, rel.as_posix()) if rel.as_posix() != "." else workspace
    elif value in (".", "./", ""):
        narrowed = workspace
    else:
        narrowed = sub_workspace(workspace, value)
    if needs_planning and not await narrowed.glob(".planning/**/*"):
        ctx.error(
            f"Invalid {label}: {value} (no .planning/ directory found — {label} must name the project root "
            "itself, not an ancestor to walk up from)",
            core.USAGE,
        )
    return narrowed


async def _run_picked(ctx: Ctx, command: str, args: list[str], original: str | None) -> None:
    saved_raw = ctx.raw
    await _dispatch(ctx, command, args, original)
    text = "".join(ctx.stdout)
    ctx.stdout.clear()
    try:
        obj = json.loads(text)
    except ValueError:
        ctx.raw = saved_raw
        ctx.error(
            f"--pick {diagnostic_token(ctx.pick or '')}: command output was not JSON",
            core.PICK_OUTPUT_NOT_JSON,
        )
    found, value = extract_field(obj, ctx.pick or "")
    if not found:
        if isinstance(obj, dict):
            keys = ", ".join(diagnostic_token(str(k))[1:-1] for k in obj) or "(none)"
            root = f"available top-level keys: {keys}"
        else:
            kind = "array" if isinstance(obj, list) else "null" if obj is None else type(obj).__name__
            root = f"the command's output is a JSON {kind}, not an object with that field"
        ctx.error(
            f"--pick {diagnostic_token(ctx.pick or '')}: field not found; {root}", core.PICK_FIELD_ABSENT
        )
    ctx.stdout.append("" if value is None else _pick_text(value))


def _pick_text(value: Any) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, dict | list):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


async def _dispatch(ctx: Ctx, command: str, args: list[str], original: str | None) -> None:
    if command in ("__proto__", "constructor", "prototype") or command not in _VERBS:
        suggestion = ""
        if original and original != command and "." in original:
            head, _, rest = original.partition(".")
            suggestion = f' — did you mean: "{head} {rest}"?'
        ctx.error(f"Unknown command: {command}{suggestion}", core.SDK_UNKNOWN_COMMAND)
    try:
        await _VERBS[command](ctx, args)
    except core.CliExit:
        raise
    except InvalidArgs as exc:
        ctx.error(exc.message, exc.reason)


async def _run_with_timeout(ctx: Ctx, argv: list[str]) -> None:
    """``run-with-timeout <seconds> [--] <command> [args...]``: a wall-clock cap with GNU ``timeout`` exit codes."""
    usage = "Usage: gsd_run run-with-timeout <seconds> [--] <command> [args...]"

    def bad(message: str) -> Any:
        ctx.fail(f"run-with-timeout: {message}\n{usage}", 2)

    if not argv:
        bad("missing <seconds>")
    text = argv[0].strip()
    text = text[:-1] if text.endswith("s") else text
    try:
        seconds = float(text)
    except ValueError:
        seconds = -1.0
    if text == "" or seconds < 0 or seconds != seconds:
        bad(f"invalid <seconds>: {argv[0]}")
    rest = argv[1:]
    if rest and rest[0] == "--":
        rest = rest[1:]
    if not rest:
        bad("missing <command>")
    command = " ".join(shlex.quote(a) for a in rest)
    result = await ctx.workspace.run(command, timeout=seconds or None, env=dict(ctx.env) or None)
    if result.stdout:
        ctx.write_stdout(result.stdout)
    if result.stderr:
        ctx.warn(result.stderr)
    if result.timed_out:
        raise core.CliExit(124)
    if result.exit_code != 0:
        raise core.CliExit(result.exit_code)
