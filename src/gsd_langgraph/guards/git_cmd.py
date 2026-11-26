"""Token-walk classifier of git commands (port of the parts of ``hooks/lib/git-cmd.js`` that the guards use).

Determines whether a shell command string invokes a given git subcommand, in the four forms that a
naive ``^git\\s+commit`` pattern misses: bare, ``-C path``, an environment-variable prefix and a
full path to the executable.  The workflow guard uses :func:`tokenize` and :func:`skip_to_subcommand`
to find ``git add -f``; the commit validator uses :func:`is_git_subcommand` and
:func:`resolve_commit_subject`.  :func:`tokenize` is the whitespace tokenizer of upstream's shared
``token-scanner`` (quotes group a token; no escapes, no expansion).
"""

from __future__ import annotations

import posixpath
import re

ARGUMENT_TAKING_FLAGS = frozenset(
    {
        "-C",
        "-c",
        "--git-dir",
        "--work-tree",
        "--namespace",
        "--super-prefix",
        "--exec-path",
        "--html-path",
        "--man-path",
        "--info-path",
        "--list-cmds",
        "--config-env",
        "--attr-source",
    }
)
"""Git global options that take a following argument (consumed as an option and its argument)."""

BOOLEAN_FLAGS = frozenset(
    {
        "-p",
        "--paginate",
        "--no-pager",
        "--no-replace-objects",
        "--bare",
        "--literal-pathspecs",
        "--glob-pathspecs",
        "--noglob-pathspecs",
        "--icase-pathspecs",
        "--no-optional-locks",
        "-P",
        "--no-lazy-fetch",
        "--no-advice",
        "--version",
        "--help",
    }
)
"""Git global flags that consume no argument."""

_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
_GLUED_CONFIG = re.compile(r"-c\S*=")


def tokenize(command: str) -> list[str]:
    """Split a shell-like command on whitespace; single- and double-quoted spans are one token's text, without escapes."""
    tokens: list[str] = []
    i, n = 0, len(command)
    while i < n:
        while i < n and command[i].isspace():
            i += 1
        if i >= n:
            break
        token = ""
        while i < n and not command[i].isspace():
            ch = command[i]
            if ch in ("'", '"'):
                i += 1
                while i < n and command[i] != ch:
                    token += command[i]
                    i += 1
                if i < n:
                    i += 1
            else:
                token += ch
                i += 1
        if token:
            tokens.append(token)
    return tokens


def skip_to_subcommand(tokens: list[str]) -> int:
    """The index of the subcommand token after environment assignments and global options, or ``-1`` when not git."""
    i = 0
    while i < len(tokens) and _ASSIGNMENT.match(tokens[i]):
        i += 1
    if i >= len(tokens):
        return -1
    git_token = tokens[i]
    i += 1
    if posixpath.basename(git_token) != "git":
        return -1
    while i < len(tokens):
        t = tokens[i]
        eq = t.find("=")
        flag_name = t[:eq] if eq != -1 else t
        if flag_name in ARGUMENT_TAKING_FLAGS:
            i += 1 if eq != -1 else 2
            continue
        if _GLUED_CONFIG.match(t):
            i += 1
            continue
        if t in BOOLEAN_FLAGS:
            i += 1
            continue
        break
    return i


def is_git_subcommand(command: str, sub: str) -> bool:
    """True when ``command`` invokes the git subcommand ``sub``."""
    if not command or not sub:
        return False
    tokens = tokenize(command)
    index = skip_to_subcommand(tokens)
    if index == -1 or index >= len(tokens):
        return False
    return tokens[index] == sub


_OPENER = re.compile(
    r"""\$\([ \t]*(?:/(?:usr/)?bin/)?cat[ \t]*<<(-?)[ \t]*"""
    r"""(?:'([^']+)'|"([^"]+)"|\\([^\s'"();|&<>\\]+)|([^\s'"();|&<>\\]+))[ \t]*\Z"""
)
_BLANK = re.compile(r"[ \t]*\Z")
_CLOSE_PAREN = re.compile(r"[ \t]*\)[ \t]*\Z")


def resolve_commit_subject(message_arg: str | None) -> str:
    """The subject of a ``-m`` argument: its first line, or the heredoc body's first line in ``$(cat <<'EOF' ...)``.

    A pure string function that never decides which argument is the message (the caller does).  It
    recognises only the command-substituted heredoc whose delimiter suppresses expansion (``<<'D'``,
    ``<<"D"``, ``<<\\D``) and refuses, by returning the opener line, which fails the format gate,
    every shape in which the text captured is not provably what git receives: a bare ``<<D`` (bash
    expands it), a body without its terminator (the capture was truncated), text after the terminator
    other than the closing parenthesis, and a body whose first non-blank line runs to the end of a
    truncated capture.  Leading blank lines are skipped and trailing blanks stripped because git's
    default ``cleanup=whitespace`` does both; blank is ASCII space and tab, never Unicode whitespace.
    """
    lines = re.split(r"\r?\n", "" if message_arg is None else str(message_arg))
    opener = _OPENER.match(lines[0])
    if not opener:
        return lines[0]
    if opener.group(5):
        return lines[0]
    strip_tabs = opener.group(1) == "-"
    delimiter = opener.group(2) or opener.group(3) or opener.group(4)
    body = [re.sub(r"^\t+", "", line) if strip_tabs else line for line in lines[1:]]
    end = body.index(delimiter) if delimiter in body else -1
    if end != -1:
        tail = body[end + 1 :]
        if len(tail) != 1 or not _CLOSE_PAREN.match(tail[0]):
            return lines[0]
    scan = body if end == -1 else body[:end]
    idx = next((k for k, line in enumerate(scan) if not _BLANK.match(line)), -1)
    if idx == -1:
        return lines[0] if end == -1 else ""
    if end == -1 and idx >= len(body) - 1:
        return lines[0]
    return re.sub(r"[ \t]+$", "", scan[idx])
