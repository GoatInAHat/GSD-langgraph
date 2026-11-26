"""Secret read guard: refuse reads of ``.env``, ``.env.<suffix>`` and ``.secrets`` by Read, Grep and Bash.

Port of ``gsd-core/hooks/gsd-secret-read-guard.js`` (``hooks.json``: PreToolUse, matcher ``Read|Grep|Bash``;
on by default; blocking).  The three tools are the ones that can put file contents into the conversation: Read
(``file_path``), Grep (an explicit path, or a glob that selects the secret namespace, judged per brace
alternative) and Bash (a command whose operands or input redirects name a secret file, however nested).  Upstream
replaced three permission rules with a hook denial because a permission rule arms a host-side approval prompt on
every ``cd DIR && cat relative-path`` compound; the reason does not carry over, but the behaviour does, and it
applies whatever the host's permission mode.  The analysis itself is in :mod:`gsd_langgraph.guards.secret_scan`.

Codes (the refusal text differs by code): ``secret-read``, ``glob-too-complex`` (more than 64 brace
alternatives), ``command-too-large`` (over 1 MiB, denied rather than scanned partially) and
``debugger-cli-spawn`` (a Bash command that launches ``claude --agent gsd-debugger``, which would run the
debugger detached and return no structured result; checked here because this is the one guard that already parses
every Bash command).

Project exemptions: ``hooks.secret_read_exempt`` lists repo-relative files that stay readable.  An entry takes
effect only for a file that is a regular file in the working tree (a symlink never counts) **and** a regular blob
(mode 100644 or 100755) in the commit that HEAD names, so that an agent which can write the config cannot unlock a
secret that was never committed.  Read and Grep honour an absolute or root-relative path; Bash honours the absolute
path only, and only when every command on the line is a plain reader.  Two adaptations: upstream reads the config
file from disk, the port reads it from the project config in the context; and upstream reads ``.git`` directly, the
port asks ``git ls-tree HEAD`` through the workspace.  Both checks are made before the scan and cost nothing when no
entries are listed; any failure means not exempt.

Posture: fail open on an internal error, as upstream's (a parser bug in a guard that runs on every Bash call
must not brick a session).
"""

from __future__ import annotations

import os
import posixpath
import re
import shlex
import stat
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from gsd_langgraph.guards._common import fill, message, request_call, string, workspace_root
from gsd_langgraph.guards.middleware import Guard, GuardDecision, ToolGuard, tool_names
from gsd_langgraph.guards.secret_scan import (
    MAX_COMMAND_LENGTH,
    MAX_GLOB_ALTERNATIVES,
    SecretScan,
    classify_grep_glob,
    find_debugger_cli_spawn,
)

if TYPE_CHECKING:
    from langchain.agents.middleware import ToolCallRequest

    from gsd_langgraph.workspace.protocol import Workspace

REGULAR_BLOB_MODES = frozenset({"100644", "100755"})
GIT_PROBE_TIMEOUT_SECONDS = 5.0


def normalize_exempt_entry(entry: object) -> str | None:
    """One config entry as a POSIX repo-relative file path, or ``None``.

    ``\\`` becomes ``/``; nothing is trimmed (whitespace is part of a name).  Rejected: non-strings, absolute and UNC
    paths, drive prefixes, NUL, any ``..`` segment, a directory (trailing ``/``) and ``.``.
    """
    if not isinstance(entry, str):
        return None
    s = entry.replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    if s in ("", "."):
        return None
    if s.startswith("/") or s.endswith("/"):
        return None
    if re.match(r"[A-Za-z]:", s) or "\0" in s or ".." in s.split("/"):
        return None
    return s


def exempt_entries(configured: object) -> list[str]:
    """The normalised, de-duplicated ``hooks.secret_read_exempt`` entries; anything malformed yields ``[]``."""
    out: list[str] = []
    for raw in configured if isinstance(configured, list) else []:
        entry = normalize_exempt_entry(raw)
        if entry is not None and entry not in out:
            out.append(entry)
    return out


def make_exemption_checker(
    root: str, entries: Sequence[str], allow_relative: bool, verdicts: dict[str, bool]
) -> Callable[[str], bool]:
    """The per-invocation predicate: a token is exempt when it resolves to a listed entry whose verdict is true.

    A token with a ``..`` segment is refused before resolving (resolving would collapse ``<symlinkdir>/../x``
    lexically while the OS reads through the link); a relative token is honoured only when ``allow_relative``.
    """
    targets = [(entry, posixpath.normpath(posixpath.join(root, entry))) for entry in entries if entry]

    def is_exempt(token: str) -> bool:
        if not isinstance(token, str) or token == "" or not targets:
            return False
        if not allow_relative and not token.startswith("/"):
            return False
        if ".." in re.split(r"[\\/]", token):
            return False
        resolved = posixpath.normpath(posixpath.join(root, token))
        for entry, target in targets:
            if resolved == target:
                return verdicts.get(entry, False)
        return False

    return is_exempt


async def _is_regular_file(workspace: Workspace, entry: str) -> bool:
    """A regular file in the working tree, not a symlink, with no symlinked parent directory."""
    resolver = getattr(workspace, "resolve", None)
    root = getattr(workspace, "root", None)
    if callable(resolver) and root is not None:
        path = os.path.join(str(root), entry)
        try:
            if not stat.S_ISREG(os.lstat(path).st_mode):
                return False
            return os.path.realpath(path) == os.path.join(os.path.realpath(str(root)), entry)
        except OSError:
            return False
    quoted = shlex.quote(entry)
    result = await workspace.run(f"test -f {quoted} && test ! -L {quoted}", timeout=GIT_PROBE_TIMEOUT_SECONDS)
    return result.ok


async def _is_committed_blob(workspace: Workspace, entry: str) -> bool:
    """True when HEAD holds ``entry`` as a regular blob."""
    result = await workspace.run(
        f"git ls-tree HEAD -- {shlex.quote(entry)}", timeout=GIT_PROBE_TIMEOUT_SECONDS
    )
    if not result.ok:
        return False
    for line in result.stdout.splitlines():
        meta, _, name = line.partition("\t")
        fields = meta.split()
        if name == entry and len(fields) >= 2 and fields[1] == "blob" and fields[0] in REGULAR_BLOB_MODES:
            return True
    return False


async def exemption_verdicts(workspace: Workspace, entries: Sequence[str]) -> dict[str, bool]:
    """Entry to verdict: regular file in the working tree and regular blob in HEAD.  Any failure is ``False``."""
    verdicts: dict[str, bool] = {}
    for entry in entries:
        try:
            verdicts[entry] = await _is_regular_file(workspace, entry) and await _is_committed_blob(
                workspace, entry
            )
        except Exception:
            verdicts[entry] = False
    return verdicts


class SecretReadGuard(ToolGuard):
    """Refuses Read, Grep and Bash calls that would read a secret file (and a Bash launch of the debugger as a CLI)."""

    matcher = tool_names("Read", "Grep", "Bash", "read", "grep", "bash")
    fail_open = True

    def reason(self, code: str, tool: str, target: str, exempt_configured: bool) -> str:
        """Upstream's refusal text for ``code``."""
        if code == "command-too-large":
            return fill(
                message(self.context, "secret_read.command_too_large"),
                {"${MAX_COMMAND_LENGTH}": MAX_COMMAND_LENGTH},
            )
        if code == "glob-too-complex":
            return fill(
                message(self.context, "secret_read.glob_too_complex"),
                {"${target}": target, "${MAX_GLOB_ALTERNATIVES}": MAX_GLOB_ALTERNATIVES},
            )
        if code == "debugger-cli-spawn":
            return fill(message(self.context, "secret_read.debugger_cli_spawn"), {"${target}": target})
        text = fill(
            message(self.context, "secret_read.block"),
            {
                "${tool}": tool,
                "${target}": target,
                "${PATTERN_TEXT}": message(self.context, "secret_read.pattern_text"),
            },
        )
        if tool == "Bash" and exempt_configured:
            text += message(self.context, "secret_read.block_exempt_suffix")
        return text

    async def before(self, request: ToolCallRequest) -> GuardDecision | None:
        call = request_call(request)
        tool = call.tool
        if tool not in ("Read", "Grep", "Bash"):
            return None
        args = call.args
        entries = exempt_entries(self.context.config.hooks.secret_read_exempt)
        configured = bool(entries)
        workspace = self.context.workspace
        exempt = None
        if configured:
            verdicts = await exemption_verdicts(workspace, entries)
            exempt = make_exemption_checker(
                workspace_root(workspace), entries, tool in ("Read", "Grep"), verdicts
            )

        def block(code: str, target: str) -> GuardDecision:
            return GuardDecision("block", self.reason(code, tool, target, configured))

        if tool == "Read":
            file_path = string(args.get("file_path"))
            if SecretScan(exempt).names_secret(file_path):
                return block("secret-read", file_path)
            return None

        if tool == "Grep":
            scan = SecretScan(exempt)
            raw_path = args.get("path")
            grep_path = raw_path if isinstance(raw_path, str) else string(args.get("file_path"))
            if scan.names_secret(grep_path):
                return block("secret-read", grep_path)
            glob = string(args.get("glob"))
            if glob != "":
                verdict = classify_grep_glob(glob)
                if verdict:
                    return block(verdict, glob)
            return None

        command = string(args.get("command"))
        if command == "":
            return None
        if len(command) > MAX_COMMAND_LENGTH:
            return block("command-too-large", "")
        scan = SecretScan(exempt, bash_line=command)
        hit = scan.find_any_reading(command)
        if hit is not None:
            return block("secret-read", hit)
        spawn = find_debugger_cli_spawn(command)
        if spawn is not None:
            return block("debugger-cli-spawn", spawn)
        return None


GUARD = Guard(
    name="secret_read", build=SecretReadGuard, upstream="hooks/gsd-secret-read-guard.js", default_on=True
)
"""``hooks.json``: PreToolUse ``Read|Grep|Bash``; on."""
