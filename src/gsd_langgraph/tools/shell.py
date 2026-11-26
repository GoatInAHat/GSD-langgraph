"""The shell tools ``Bash`` (gsd-core) and ``bash`` (gsd-pi), with in-process ``gsd-tools`` dispatch.

Commands run through ``Workspace.run``.  A command whose first word is ``gsd-tools``,
``gsd_run`` or ``node …/gsd-tools.cjs`` and that has no shell operators is executed in process by
``gsd_langgraph.planning.cli.run_in_process(argv, workspace)`` against the agent's workspace (the
port's reimplementation of upstream's CLI; design decision D4).  With operators the command runs
in the workspace's shell, where :class:`~gsd_langgraph.workspace.local.LocalWorkspace` has the
``gsd-tools`` and ``gsd_run`` console scripts on ``PATH``; ``node …/gsd-tools.cjs`` is rewritten to
``gsd-tools`` there, since the Node CLI is not installed.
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


async def run_command(
    workspace: Workspace,
    command: str,
    *,
    timeout: float | None = None,
    env: dict[str, str] | None = None,
) -> CommandResult:
    """Run ``command`` as the shell tools do: in-process ``gsd-tools`` when possible, else in the workspace."""
    argv = cli_argv(command)
    if argv is not None:
        try:
            cli = importlib.import_module(CLI_MODULE)
        except ModuleNotFoundError as error:
            if error.name and CLI_MODULE.startswith(error.name):
                return CommandResult(127, "", "gsd-tools is not available in this installation")
            raise
        result: CommandResult = await cli.run_in_process(argv, workspace, env=env)
        return result
    return await workspace.run(shell_form(command), timeout=timeout, env=env)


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

__all__: Sequence[str] = ("SHELL_TOOLS", "cli_argv", "format_result", "run_command", "shell_form")
