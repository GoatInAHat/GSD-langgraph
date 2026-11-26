"""Workflow guard: advise on edits outside a GSD workflow, and refuse ``git add -f`` on an agent branch.

Port of ``gsd-core/hooks/gsd-workflow-guard.js`` (registered by upstream's installer for
``Bash|Edit|Write|MultiEdit``; **off unless ``hooks.workflow_guard`` is true**).  It has two legs with
different postures.

* The edit leg is a soft guard.  A ``Write``, ``Edit`` or ``MultiEdit`` of a file outside ``.planning/``
  (and outside ``.gitignore``, ``.env*``, ``CLAUDE.md``, ``AGENTS.md``, ``GEMINI.md`` and
  ``settings.json``) adds an advisory that the edit will not be tracked in ``STATE.md`` or produce a
  ``SUMMARY.md``.  It advises and does not block; a broken advisory fails open, since it must never
  wedge every tool call.
* The Bash leg has the one hard block: ``git add -f`` or ``--force`` while the branch is an agent
  branch (``agent-*`` or ``worktree-agent-*``), whose code is ``WORKTREE_AGENT_FORCE_ADD_FORBIDDEN``.
  It **fails closed**: when the guard is enabled and an internal error occurs on a Bash call, the call is
  refused if the current branch is determinably an agent branch (upstream #3504).  The error may live in
  the detector itself, so the re-check does not re-detect the force-add; anything it cannot establish
  (not Bash, disabled, branch unknown) fails open.  A probe that times out reads as "branch unknown".

The classifier is the shared token walk of :mod:`gsd_langgraph.guards.git_cmd`, so the block knows
exactly the git global options that classifier knows (``-c``, ``--no-optional-locks``,
``--literal-pathspecs``, ``-C`` ...).  The branch is read through the workspace with
``git branch --show-current`` (bounded at 5 seconds, upstream's blocking-guard probe budget).
"""

from __future__ import annotations

import posixpath
import re
import shlex
from typing import TYPE_CHECKING

from gsd_langgraph.guards._common import fill, message, request_call, string
from gsd_langgraph.guards.git_cmd import skip_to_subcommand, tokenize
from gsd_langgraph.guards.middleware import Guard, GuardDecision, ToolGuard, tool_names

if TYPE_CHECKING:
    from langchain.agents.middleware import ToolCallRequest

PROBE_TIMEOUT_SECONDS = 5.0
"""The probe budget of a blocking guard (``BLOCKING_GUARD_PROBE_TIMEOUT_MS``)."""

ALLOWED_EDIT_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p)
    for p in (r"\.gitignore$", r"\.env", r"CLAUDE\.md$", r"AGENTS\.md$", r"GEMINI\.md$", r"settings\.json$")
)
"""Config and docs files that need no GSD tracking (case-sensitive, as upstream's)."""

_SEPARATORS = frozenset({"&&", "||", ";", "|"})
_AGENT_BRANCH = re.compile(r"^(worktree-)?agent-")
_FORCE_CLUSTER = re.compile(r"^-[A-Za-z]*f[A-Za-z]*$")
CODE_FORCE_ADD = "WORKTREE_AGENT_FORCE_ADD_FORBIDDEN"


def is_agent_branch(branch: str) -> bool:
    """True for ``agent-*`` and ``worktree-agent-*``."""
    return bool(_AGENT_BRANCH.match(branch))


def force_git_add_cwds(command: str, default_cwd: str = ".") -> list[str]:
    """The directory of every ``git add -f`` / ``--force`` segment of ``command`` (``-C <dir>`` resolved).

    Segments are split at ``&&``, ``||``, ``;`` and ``|``; each is walked with the shared classifier, so
    every git global option it knows is skipped before the subcommand is tested.  Options after ``--``
    are paths and are not read.
    """
    tokens = tokenize(command or "")
    segments: list[list[str]] = []
    start = 0
    for i in range(len(tokens) + 1):
        if i == len(tokens) or tokens[i] in _SEPARATORS:
            if i > start:
                segments.append(tokens[start:i])
            start = i + 1
    cwds: list[str] = []
    for seg in segments:
        sub = skip_to_subcommand(seg)
        if sub == -1 or sub >= len(seg) or seg[sub] != "add":
            continue
        git_cwd = default_cwd
        k = 0
        while k < sub:
            if seg[k] == "-C" and k + 1 < sub:
                git_cwd = posixpath.normpath(posixpath.join(git_cwd, seg[k + 1]))
                k += 2
                continue
            k += 1
        for k in range(sub + 1, len(seg)):
            if seg[k] == "--":
                break
            if seg[k] in ("--force", "-f") or _FORCE_CLUSTER.match(seg[k]):
                cwds.append(git_cwd)
                break
    return cwds


class WorkflowGuard(ToolGuard):
    """Advisory on direct edits outside a workflow; hard, fail-closed block of ``git add -f`` on agent branches."""

    matcher = tool_names("Bash", "Edit", "Write", "MultiEdit", "bash", "edit", "write")
    fail_open = True

    def enabled(self) -> bool:
        """Whether ``hooks.workflow_guard`` is true in the project config."""
        return bool(self.context.config.hooks.workflow_guard)

    async def current_branch(self, cwd: str = ".") -> str:
        """The current branch in ``cwd`` (relative to the workspace root), ``''`` when it cannot be established."""
        command = (
            "git branch --show-current"
            if cwd in (".", "")
            else f"git -C {shlex.quote(cwd)} branch --show-current"
        )
        try:
            result = await self.context.workspace.run(command, timeout=PROBE_TIMEOUT_SECONDS)
        except Exception:
            return ""
        return result.stdout.strip() if result.ok else ""

    async def inject_fault(self) -> None:
        """A seam for tests of the fail-closed posture: raise here to simulate an internal error.  Does nothing."""

    def _block(self, origin: str) -> GuardDecision:
        key = (
            "workflow_guard.block_fail_closed"
            if origin == "fail-closed"
            else "workflow_guard.block_force_add"
        )
        return GuardDecision("block", message(self.context, key))

    async def before(self, request: ToolCallRequest) -> GuardDecision | None:
        call = request_call(request)
        try:
            await self.inject_fault()
            if call.tool == "Bash":
                if not self.enabled():
                    return None
                for cwd in force_git_add_cwds(string(call.args.get("command")), "."):
                    if is_agent_branch(await self.current_branch(cwd)):
                        return self._block("force-add-detected")
                return None
            if call.tool not in ("Write", "Edit", "MultiEdit"):
                return None
            if call.args.get("is_subagent"):
                return None
            file_path = string(call.args.get("file_path")) or string(call.args.get("path"))
            if ".planning/" in file_path or ".planning\\" in file_path:
                return None
            if any(p.search(file_path) for p in ALLOWED_EDIT_PATTERNS):
                return None
            if not self.enabled():
                return None
            text = fill(
                message(self.context, "workflow_guard.advisory"),
                {"${path.basename(filePath)}": posixpath.basename(file_path)},
            )
            return GuardDecision("advise", text)
        except Exception:
            # Split posture on an internal error: the one hard block fails closed, the advisory leg open.
            if call.tool == "Bash" and await self._fail_closed_context():
                return self._block("fail-closed")
            return None

    async def _fail_closed_context(self) -> bool:
        """Does the blocking context hold: the guard is enabled and the branch is determinably an agent branch?"""
        try:
            if not self.enabled():
                return False
            return is_agent_branch(await self.current_branch("."))
        except Exception:
            return False


GUARD = Guard(
    name="workflow_guard",
    build=WorkflowGuard,
    upstream="hooks/gsd-workflow-guard.js",
    default_on=False,
    config_key="hooks.workflow_guard",
)
"""Off unless ``hooks.workflow_guard`` is true."""
