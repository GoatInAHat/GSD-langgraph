"""The ``gsd-tools`` command line, reimplemented in Python.

GSD's prompts call a deterministic helper, ``gsd-tools`` (also ``gsd_run``), for the planning-file
work that needs no model: reading and updating ``STATE.md`` and ``ROADMAP.md``, indexing a phase's
plans, verifying a summary, committing planning documents.  This package serves the same command
line, with upstream's arguments, ``--raw`` and ``--pick`` handling, exit codes and JSON output
shapes, on top of the planning-file library of :mod:`gsd_langgraph.planning`.

There are two entry points:

* :func:`main`, the ``gsd-tools`` and ``gsd_run`` console scripts: runs in the current directory
  (the nearest ancestor holding ``.planning/``), prints to stdout and stderr, returns the exit code.
* :func:`run_in_process`, which the ``Bash`` tool of the agents calls for a ``gsd-tools`` command
  without shell operators: runs against any :class:`~gsd_langgraph.workspace.protocol.Workspace`
  (a local directory, a git worktree, a container, a remote sandbox) and returns a
  :class:`~gsd_langgraph.workspace.protocol.CommandResult`.

``planning/cli/VERBS.toml`` decides every verb that upstream's texts call: implemented here,
orchestration-only (the graphs do it in code), or an external tool the package does not run.
"""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from gsd_langgraph.planning.cli.dispatch import command_names, run
from gsd_langgraph.workspace.protocol import CommandResult, Workspace

__all__ = ["command_names", "main", "run_in_process"]


async def run_in_process(
    argv: Sequence[str],
    workspace: Workspace,
    *,
    env: Mapping[str, str] | None = None,
) -> CommandResult:
    """Run ``gsd-tools <argv>`` against ``workspace`` and return its exit code, stdout and stderr.

    ``argv`` is the command line after ``gsd-tools``.  The global flags upstream accepts
    (``--raw``, ``--pick``, ``--default``, ``--cwd``, ``--project-dir``, ``--ws``, ``--json-errors``,
    ``--exit-contract=v1|v2``) are handled here.  Planning files are read and written through the
    workspace; git operations go through its git methods when it has them and through its shell
    otherwise.
    """
    home = Path(env["GSD_HOME"]) if env and env.get("GSD_HOME") else None
    return await run(list(argv), workspace, env=env, home=home)


def _project_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / ".planning").is_dir():
            return candidate
    return start


def main(argv: Sequence[str] | None = None) -> int:
    """The ``gsd-tools`` console script: run in the nearest directory with a ``.planning/`` and return the exit code."""
    from gsd_langgraph.workspace.local import LocalWorkspace

    args = list(sys.argv[1:] if argv is None else argv)
    start = Path.cwd()
    root = start if os.environ.get("GSD_NO_ROOT_WALK") else _project_root(start)
    workspace = LocalWorkspace(root)
    env = dict(os.environ)
    home = Path(env["GSD_HOME"]) if env.get("GSD_HOME") else Path.home()
    result = asyncio.run(run(args, workspace, env=env, home=home, stdin=sys.stdin.read))
    if result.stdout:
        sys.stdout.write(result.stdout)
        sys.stdout.flush()
    if result.stderr:
        sys.stderr.write(result.stderr)
        sys.stderr.flush()
    return result.exit_code
