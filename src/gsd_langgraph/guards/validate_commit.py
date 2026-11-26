"""Commit validator: enforce Conventional Commits on ``git commit`` commands.

Port of ``gsd-core/hooks/gsd-validate-commit.sh`` (PreToolUse, matcher ``Bash``; **off unless
``hooks.community`` is true**; blocking).  A ``git commit`` whose ``-m`` message does not read
``<type>(<scope>): <subject>`` with a known type, or whose subject is longer than 72 characters, is
refused with upstream's text.  The types are ``feat fix docs style refactor perf test build ci chore``
and the entries of ``hooks.commit_types`` that are safe tokens (``[a-z][a-z0-9-]*``).  Every command that
is not a ``git commit`` passes, and so does a commit whose message the validator cannot see (``-F``,
an editor).

The message is the first ``-m "..."`` or ``-m '...'`` of the command.  The subject is its first line,
except for the command-substituted heredoc (``-m "$(cat <<'EOF' ... EOF)"``), whose first line is the
opener and whose subject is the heredoc body's first line.  Upstream's long defence of that resolution is
kept as written: the heredoc is resolved only when the captured text is provably the subject git
receives, and every refusal to resolve falls back to the first captured line, which fails the format
gate.  The refusals (each one an enforcement bypass found in review upstream): anything glued to the
closing quote; any earlier ``-m``, bundled short option ending in ``m``, ``--message`` abbreviation,
``--`` or command separator before the message; an option name containing a shell expansion
(``$``, backtick, ``?``, ``*``, ``[``); more than one ``--cleanup`` directive or any mode but
``whitespace``; ``--squash`` and ``--fixup`` (git composes the subject itself).  The windows scanned are
the command minus the message, joined as bash joins them (line continuations removed) and with quoting
removed (quotes, backslashes and ``$``).

Posture: fail open, as upstream's (a validator that cannot run says so and passes): an unreadable
config or a failing classifier disables it for the call.  An authoring guard and not a security control.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from gsd_langgraph.guards._common import fill, message, request_call, string
from gsd_langgraph.guards.git_cmd import is_git_subcommand, resolve_commit_subject
from gsd_langgraph.guards.middleware import Guard, GuardDecision, ToolGuard, tool_names

if TYPE_CHECKING:
    from langchain.agents.middleware import ToolCallRequest

BUILTIN_COMMIT_TYPES: tuple[str, ...] = (
    "feat",
    "fix",
    "docs",
    "style",
    "refactor",
    "perf",
    "test",
    "build",
    "ci",
    "chore",
)
"""The 10 built-in Conventional Commits types (the single declaration, as upstream's)."""

MAX_SUBJECT_LENGTH = 72

_SPACE = r"[ \t\n\r\f\v]"
_DQ_MESSAGE = re.compile(rf'-m{_SPACE}+"([^"]+)"')
_SQ_MESSAGE = re.compile(rf"-m{_SPACE}+'([^']+)'")
_GLUE = re.compile(r"[^ \t\n\r\f\v;&|()<>]")
_SUBST_NAME = re.compile(rf"(?:^|{_SPACE})-[^ \t\n\r\f\v=]*[$`?*\[]")
_FIRST_MESSAGE = re.compile(rf"(?:^|{_SPACE})(?:-[a-zA-Z]*m|--m[a-z]*(?:[={_SPACE[1:-1]}]|\Z))")
_END_OF_OPTIONS = re.compile(rf"(?:^|{_SPACE})--(?:{_SPACE}|\Z)")
_CLEANUP_HIT = re.compile(rf"(?:--cl[a-z]*|commit\.cleanup)[={_SPACE[1:-1]}]+[^ \t\n\r\f\v]+")
_CLEANUP_MODE = re.compile(rf"(?:--cl[a-z]*|commit\.cleanup)[={_SPACE[1:-1]}]+([^ \t\n\r\f\v]+)")
_GIT_SUBJECT = re.compile(rf"(?:^|{_SPACE})--(?:squash|fixup|sq[a-z]*|fix[a-z]*)[={_SPACE[1:-1]}]")
_CONVENTIONAL = re.compile(rf"([a-z][a-z0-9-]*)(\(.+\))?:{_SPACE}.+")
_SAFE_TYPE = re.compile(r"[a-z][a-z0-9-]*\Z")


def commit_types(configured: object) -> list[str]:
    """The accepted types: the built-ins, then the safe, new entries of ``hooks.commit_types`` in order."""
    seen = set(BUILTIN_COMMIT_TYPES)
    out = list(BUILTIN_COMMIT_TYPES)
    for entry in configured if isinstance(configured, list) else []:
        if not isinstance(entry, str) or not _SAFE_TYPE.match(entry) or entry in seen:
            continue
        seen.add(entry)
        out.append(entry)
    return out


def first_line(text: str) -> str:
    """Everything before the first newline."""
    return text.partition("\n")[0]


def _join_continuations(window: str) -> str:
    """Join a window the way bash does: ``\\``-newline removed unless the backslash is itself escaped."""
    return window.replace("\\\\", "\x01").replace("\\\n", "").replace("\x01", "\\\\")


def _dequote(window: str) -> str:
    """The window with quotes, backslashes and ``$`` removed (the deterministic quote removals bash does)."""
    return window.replace('"', "").replace("'", "").replace("\\", "").replace("$", "")


def extract_message(command: str) -> tuple[str, str, str]:
    """``(message, quote, matched span)`` of the first ``-m`` message, double-quoted arm first; ``('', '', '')`` if none."""
    found = _DQ_MESSAGE.search(command)
    if found:
        return found.group(1), "dq", found.group(0)
    found = _SQ_MESSAGE.search(command)
    if found:
        return found.group(1), "sq", found.group(0)
    return "", "", ""


def may_resolve_heredoc(command: str, matched: str) -> bool:
    """Whether the captured double-quoted message is provably the subject git receives (see the module docstring)."""
    start = command.find(matched)
    prefix = command[:start]
    suffix = command[start + len(matched) :]
    prefix, suffix = _join_continuations(prefix), _join_continuations(suffix)
    prefix_deq, suffix_deq = _dequote(prefix), _dequote(suffix)
    if _GLUE.match(suffix):
        return False
    if _SUBST_NAME.search(prefix) or _SUBST_NAME.search(suffix):
        return False
    if (
        _FIRST_MESSAGE.search(prefix_deq)
        or _END_OF_OPTIONS.search(prefix)
        or re.search(r"[;&|]", prefix)
        or "\n" in prefix
    ):
        return False
    window = f"{prefix_deq} {suffix_deq}"
    hits = sum(len(_CLEANUP_HIT.findall(line)) for line in window.split("\n"))
    if hits > 1:
        return False
    mode = _CLEANUP_MODE.search(window)
    if hits <= 1 and mode and mode.group(1) != "whitespace":
        return False
    return not _GIT_SUBJECT.search(window)


def subject_of(command: str) -> str | None:
    """The subject the validator measures for a ``git commit`` command, or ``None`` when it has no ``-m`` message."""
    msg, quote, matched = extract_message(command)
    if not msg:
        return None
    if quote == "dq" and may_resolve_heredoc(command, matched):
        try:
            return resolve_commit_subject(msg)
        except Exception:
            return first_line(msg)
    return first_line(msg)


class ValidateCommitGuard(ToolGuard):
    """Refuses a ``git commit`` whose message is not Conventional Commits or whose subject is over 72 characters."""

    matcher = tool_names("Bash", "bash")
    fail_open = True

    async def before(self, request: ToolCallRequest) -> GuardDecision | None:
        call = request_call(request)
        if call.tool != "Bash" or not self.context.config.hooks.community:
            return None
        command = string(call.args.get("command"))
        if not command or not is_git_subcommand(command, "commit"):
            return None
        subject = subject_of(command)
        if subject is None:
            return None
        types = commit_types(self.context.config.hooks.commit_types)
        found = _CONVENTIONAL.match(subject)
        if not found or found.group(1) not in types:
            text = fill(
                message(self.context, "validate_commit.violation"), {"$COMMIT_TYPE_LIST": ", ".join(types)}
            )
            return GuardDecision("block", text)
        if len(subject) > MAX_SUBJECT_LENGTH:
            return GuardDecision("block", message(self.context, "validate_commit.too_long"))
        return None


GUARD = Guard(
    name="validate_commit",
    build=ValidateCommitGuard,
    upstream="hooks/gsd-validate-commit.sh",
    default_on=False,
    config_key="hooks.community",
)
"""Off unless ``hooks.community`` is true."""
