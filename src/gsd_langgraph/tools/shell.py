"""The shell tools ``Bash`` (gsd-core) and ``bash`` (gsd-pi), with in-process ``gsd-tools`` dispatch.

Commands run through ``Workspace.run``.  ``gsd-tools`` (also called as ``gsd_run`` or
``node …/gsd-tools.cjs``) is served in process by ``gsd_langgraph.planning.cli.run_in_process(argv,
workspace)`` against the agent's workspace (the port's reimplementation of upstream's CLI; design
decision D4), so that it works in any workspace, a container or a remote sandbox included:

* a command that is one call with no shell operators runs wholly in process;
* in a command with operators, every call whose arguments the shell would not expand (no ``$``, no
  backquote) and whose input is not piped runs in process first, and its place in the command is
  taken by a subshell that replays its output, error output and exit status
  (``(printf %s …; printf %s … >&2; exit N)``), so ``VAR=$(gsd_run query …) || echo fallback`` and
  ``gsd_run … 2>/dev/null || true`` behave as they did;
* what remains (a call with shell expansions in its arguments, or with piped input) runs in the
  workspace's shell.  There the command is prefixed with shell functions: ``gsd_run`` calls
  ``gsd-tools``, and when the workspace has no ``gsd-tools`` command a ``gsd-tools`` function reports
  that it is missing.  A workspace that should run such calls installs the package (its
  ``gsd-tools`` console script) on its ``PATH``; :class:`~gsd_langgraph.workspace.local.LocalWorkspace`
  puts this interpreter's console scripts there.
"""

from __future__ import annotations

import importlib
import re
import shlex
from collections.abc import Sequence
from typing import Any

from langchain_core.tools import BaseTool

from gsd_langgraph.tools.env import ToolEnv, make_tool
from gsd_langgraph.workspace.protocol import CommandResult, Workspace

CLI_MODULE = "gsd_langgraph.planning.cli"
_NODE_CLI_RE = re.compile(r"\bnode\s+(?:\"[^\"]*gsd-tools\.cjs\"|'[^']*gsd-tools\.cjs'|\S*gsd-tools\.cjs)")
_OPERATOR_CHARS = set("|&;<>()`$\n")
MAX_OUTPUT_CHARS = 30_000

BASH_DESCRIPTION = (
    "Executes a bash command in the project root and returns its output (stdout, then stderr) and exit "
    "code. timeout is in milliseconds (default 120000, at most 600000). gsd-tools commands are served by "
    "the package's own implementation."
)
PI_BASH_DESCRIPTION = (
    "Execute a bash command. Returns stdout/stderr, truncated to 2000 lines or 50KB. Full output saved to "
    "temp file when truncated."
)


def cli_argv(command: str) -> list[str] | None:
    """The argv of an in-process ``gsd-tools`` call, or ``None`` when the command is not one or uses operators."""
    stripped = command.strip()
    if not stripped:
        return None
    try:
        lexer = shlex.shlex(stripped, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return None
    if any(t and set(t) <= set("|&;<>()") for t in tokens):
        return None
    if any(c in stripped for c in "`$\n"):
        return None
    if not tokens:
        return None
    head = tokens[0]
    if head in ("gsd-tools", "gsd_run"):
        return tokens[1:]
    if head == "node" and len(tokens) > 1 and tokens[1].endswith("gsd-tools.cjs"):
        return tokens[2:]
    return None


def shell_form(command: str) -> str:
    """``command`` with ``node …/gsd-tools.cjs`` replaced by the ``gsd-tools`` console script."""
    return _NODE_CLI_RE.sub("gsd-tools", command)


_CALL_RE = re.compile(
    r"(?<![\w/.$-])(gsd_run|gsd-tools|node\s+(?:\"[^\"]*gsd-tools\.cjs\"|'[^']*gsd-tools\.cjs'|\S*gsd-tools\.cjs))(?=[\s)]|$)"
)
MISSING_CLI = "gsd-tools is not available in this workspace"
_PRELUDE = (
    'command -v gsd_run >/dev/null 2>&1 || gsd_run() { gsd-tools "$@"; }; '
    "command -v gsd-tools >/dev/null 2>&1 || gsd-tools() { echo '" + MISSING_CLI + "' >&2; return 127; }; "
)


def _args_end(command: str, start: int) -> int:
    """The end of the arguments of a call that starts at ``start``: the first unquoted operator or redirection."""
    i, quote = start, ""
    while i < len(command):
        c = command[i]
        if quote:
            if c == "\\" and quote == '"':
                i += 2
                continue
            if c == quote:
                quote = ""
        elif c in "'\"":
            quote = c
        elif c == "\\":
            i += 2
            continue
        elif c in "|&;()<>\n" or (
            c.isdigit() and command[i + 1 : i + 2] == ">" and command[i - 1 : i].isspace()
        ):
            return i
        i += 1
    return i


def _preceded_by_pipe(command: str, start: int) -> bool:
    before = command[:start].rstrip()
    return before.endswith("|") and not before.endswith("||")


def _quote_state(command: str, end: int) -> str:
    """The quote open at ``end``: ``"'"``, ``'"'`` or ``""``."""
    quote, i = "", 0
    while i < end:
        c = command[i]
        if c == "\\" and quote != "'":
            i += 2
            continue
        if quote:
            if c == quote:
                quote = ""
        elif c in "'\"":
            quote = c
        i += 1
    return quote


_COMMAND_KEYWORDS = frozenset({"then", "do", "else", "elif", "if", "while", "until", "!", "time"})
_ASSIGNMENT = re.compile(r"(?:^|\s)[A-Za-z_]\w*=\S*$")


def _starts_command(before: str) -> bool:
    """Whether the text ``before`` a word leaves that word as the first word of a simple command."""
    text = before.rstrip()
    while True:
        if not text or text.endswith((";", "&", "|", "(", "{", "\n", "`")):
            return True
        assignment = _ASSIGNMENT.search(text)
        if assignment is None:
            break
        text = text[: assignment.start()].rstrip()
    return text.rsplit(None, 1)[-1] in _COMMAND_KEYWORDS


def _is_command_position(command: str, start: int) -> bool:
    """Whether a call at ``start`` is a command the shell runs: the first word of a simple command.

    A word inside quoted text, or in argument position (``which gsd-tools``, ``echo gsd_run``), is
    not a call.
    """
    quote = _quote_state(command, start)
    if quote == "'":
        return False
    if quote == '"':
        return command[:start].rstrip().endswith("$(")
    return _starts_command(command[:start])


def _replay(result: CommandResult) -> str:
    """A subshell that prints ``result``'s output and error output and exits with its status."""
    parts = []
    if result.stdout:
        parts.append(f"printf %s {shlex.quote(result.stdout)}")
    if result.stderr:
        parts.append(f"printf %s {shlex.quote(result.stderr)} >&2")
    parts.append(f"exit {result.exit_code}")
    # The leading space keeps ``$(`` followed by the subshell from reading as arithmetic ``$((``.
    return " (" + "; ".join(parts) + ")"


async def _in_process(argv: list[str], workspace: Workspace, env: dict[str, str] | None) -> CommandResult:
    try:
        cli = importlib.import_module(CLI_MODULE)
    except ModuleNotFoundError as error:
        if error.name and CLI_MODULE.startswith(error.name):
            return CommandResult(127, "", "gsd-tools is not available in this installation")
        raise
    result: CommandResult = await cli.run_in_process(argv, workspace, env=env)
    return result


async def expand_calls(command: str, workspace: Workspace, env: dict[str, str] | None = None) -> str:
    """``command`` with every ``gsd-tools`` call that can run in process replaced by the replay of its result.

    A call whose input is piped or redirected (``| gsd_run``, ``gsd_run ... < file``, a here-document)
    reads its standard input, which only the workspace's shell has; it is left to the shell.
    """
    out: list[str] = []
    pos = 0
    for match in _CALL_RE.finditer(command):
        if match.start() < pos:
            continue
        end = _args_end(command, match.end())
        args = command[match.end() : end]
        if (
            not args.strip()
            or "$" in args
            or "`" in args
            or _preceded_by_pipe(command, match.start())
            or command[end : end + 1] == "<"
            or not _is_command_position(command, match.start())
        ):
            continue
        argv = cli_argv("gsd-tools " + args)
        if argv is None:
            continue
        result = await _in_process(argv, workspace, env)
        out.append(command[pos : match.start()])
        out.append(_replay(result) + (" " if command[end : end + 1] not in ("", " ") else ""))
        pos = end
    out.append(command[pos:])
    return "".join(out)


async def run_command(
    workspace: Workspace,
    command: str,
    *,
    timeout: float | None = None,
    env: dict[str, str] | None = None,
) -> CommandResult:
    """Run ``command`` as the shell tools do (module docstring): ``gsd-tools`` in process wherever it can run there."""
    argv = cli_argv(command)
    if argv is not None:
        return await _in_process(argv, workspace, env)
    expanded = shell_form(await expand_calls(command, workspace, env))
    if _CALL_RE.search(expanded):
        expanded = _PRELUDE + expanded
    return await workspace.run(expanded, timeout=timeout, env=env)


def format_result(result: CommandResult, *, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Output, then stderr, then the exit code when it is not 0 (and a timeout note)."""
    parts = []
    if result.stdout:
        parts.append(result.stdout.rstrip("\n"))
    if result.stderr:
        parts.append(result.stderr.rstrip("\n"))
    text = "\n".join(parts)
    if len(text) > limit:
        text = text[:limit] + f"\n... [output truncated: {len(text) - limit} more characters]"
    if result.timed_out:
        text += "\nCommand timed out"
    if result.exit_code != 0:
        text += f"\nExit code {result.exit_code}"
    return text.strip("\n") or "(no output)"


def _bash_tool(env: ToolEnv) -> BaseTool:
    async def bash(command: str, timeout: float | None = None, **_: Any) -> str:
        seconds = min(float(timeout), 600_000.0) / 1000.0 if timeout else 120.0
        return format_result(await run_command(env.workspace, command, timeout=seconds))

    schema = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The command to execute"},
            "timeout": {"type": "number", "description": "Optional timeout in milliseconds (max 600000)"},
            "description": {
                "type": "string",
                "description": "Clear, concise description of what this command does",
            },
            "run_in_background": {
                "type": "boolean",
                "description": "Accepted for compatibility; commands always run in the foreground",
            },
        },
        "required": ["command"],
    }
    return make_tool("Bash", BASH_DESCRIPTION, schema, bash)


def _pi_bash_tool(env: ToolEnv) -> BaseTool:
    async def bash(command: str, timeout_ms: float | None = None, **_: Any) -> str:
        seconds = float(timeout_ms) / 1000.0 if timeout_ms else None
        result = await run_command(
            env.workspace, command, timeout=seconds or env.context.limits.command_timeout
        )
        lines = format_result(result, limit=10 * MAX_OUTPUT_CHARS).split("\n")
        if len(lines) > 2000:
            lines = lines[-2000:]
        return "\n".join(lines)

    schema = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Bash command to execute"},
            "timeout_ms": {
                "type": "number",
                "description": (
                    "Timeout in milliseconds (optional, no default timeout). 30000 = 30 seconds. Unit is "
                    "milliseconds, NOT seconds."
                ),
            },
        },
        "required": ["command"],
    }
    return make_tool("bash", PI_BASH_DESCRIPTION, schema, bash)


SHELL_TOOLS = {"Bash": _bash_tool, "bash": _pi_bash_tool}

__all__: Sequence[str] = (
    "MISSING_CLI",
    "SHELL_TOOLS",
    "cli_argv",
    "expand_calls",
    "format_result",
    "run_command",
    "shell_form",
)
