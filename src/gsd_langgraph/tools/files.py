"""File tools under upstream's names and argument schemas, bound to a workspace.

gsd-core's agents use Claude Code's tools (``Read``, ``Write``, ``Edit``, ``Glob``, ``Grep``);
gsd-pi's units use pi's (``read``, ``write``, ``edit``, ``find``, ``grep``, ``ls``; schemas and
descriptions from ``packages/pi-coding-agent/src/core/tools/*.ts``).  All are implemented over
the six core methods of the workspace protocol, so a remote workspace needs nothing more.

``Read`` and ``read`` also serve the upstream installer paths of the carried texts
(``~/.claude/gsd-core/references/x.md``, ``gsd-core/templates/...``, ``~/.gsd/agent/...``; see
:meth:`gsd_langgraph.prompts.registry.PromptRegistry.resolve_virtual`), read-only, in their compact
variant when compact content is on, and the files of the caller's skills.  A path that exists in
the workspace wins over a virtual path, as a project-local install would.  Writes outside the
workspace root are refused.
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any

from langchain_core.tools import BaseTool, ToolException

from gsd_langgraph.tools.env import ToolEnv, make_tool
from gsd_langgraph.workspace.protocol import Workspace, WorkspaceError

MAX_READ_LINES = 2000
MAX_LINE_CHARS = 2000
PI_MAX_LINES = 2000
PI_MAX_BYTES = 50 * 1024
PI_FIND_LIMIT = 1000
PI_GREP_LIMIT = 100
PI_LS_LIMIT = 500


def workspace_path(workspace: Workspace, path: str) -> str:
    """The workspace-relative form of a path an agent gave (absolute paths inside a local root included)."""
    root = getattr(workspace, "root", None)
    raw = path.strip()
    if raw.startswith(("~", "$", "@")):
        raise WorkspaceError(f"path is outside the workspace: {path}")
    if raw.startswith("/") and root is not None:
        try:
            return PurePosixPath(raw).relative_to(PurePosixPath(str(root))).as_posix() or "."
        except ValueError:
            raise WorkspaceError(f"path escapes the workspace root: {path}") from None
    if raw.startswith("./"):
        raw = raw[2:]
    return raw.lstrip("/") or "."


def _is_virtual_form(path: str) -> bool:
    p = path.strip().lstrip("@")
    return p.startswith(("~", "$HOME", "${HOME}", "gsd-core/")) or "/.claude/" in p or "/.gsd/agent/" in p


async def read_any(env: ToolEnv, path: str) -> str:
    """The text an agent reads at ``path``: workspace file, else carried virtual file, else caller skill file."""
    try:
        rel: str | None = workspace_path(env.workspace, path)
    except WorkspaceError:
        rel = None
    if rel is not None and await env.workspace.exists(rel):
        try:
            return await env.workspace.read_text(rel)
        except IsADirectoryError:
            raise ToolException(f"EISDIR: illegal operation on a directory, read '{path}'") from None
    key = env.prompts.resolve_virtual(path)
    if key is not None:
        return env.prompts.text(key, compact=env.compact)
    skill_text = env.skills.caller_file(path.strip())
    if skill_text is not None:
        return skill_text
    if rel is None and not _is_virtual_form(path):
        raise ToolException(f"Path is outside the project: {path}")
    raise ToolException(f"File does not exist: {path}")


def _numbered(text: str, offset: int, limit: int) -> str:
    lines = text.splitlines()
    start = max(offset - 1, 0)
    chunk = lines[start : start + limit]
    out = []
    for number, line in enumerate(chunk, start=start + 1):
        if len(line) > MAX_LINE_CHARS:
            line = line[:MAX_LINE_CHARS] + "... (line truncated)"
        out.append(f"{number:>6}\t{line}")
    if not out:
        return "<system-reminder>The file exists but its contents are empty or the offset is past its end.</system-reminder>"
    return "\n".join(out)


# -- gsd-core (Claude Code) file tools ------------------------------------------------------------
READ_DESCRIPTION = (
    "Reads a file from the local filesystem. The file_path parameter may be absolute or relative to the "
    "project root. By default it reads up to 2000 lines from the beginning of the file; offset and limit "
    "select a range. Results are returned in cat -n format, with line numbers starting at 1. Installed GSD "
    "reference paths (for example ~/.claude/gsd-core/references/...) are served read-only."
)
WRITE_DESCRIPTION = (
    "Writes a file to the project, overwriting it if it exists. The file_path parameter may be absolute or "
    "relative to the project root; paths outside the project are refused."
)
EDIT_DESCRIPTION = (
    "Performs exact string replacement in a file. old_string must occur exactly once unless replace_all is "
    "true; new_string must differ from old_string."
)
GLOB_DESCRIPTION = 'Fast file pattern matching (for example "**/*.md"). Returns matching file paths, sorted.'
GREP_DESCRIPTION = (
    'Searches file contents with a regular expression. output_mode is "files_with_matches" (default), '
    '"content" or "count"; glob filters the files searched.'
)


def _read_tool(env: ToolEnv) -> BaseTool:
    async def read(file_path: str, offset: int | None = None, limit: int | None = None, **_: Any) -> str:
        text = await read_any(env, file_path)
        return _numbered(text, int(offset or 1), int(limit or MAX_READ_LINES))

    schema = {
        "type": "object",
        "properties": {
            "file_path": {"type": "string", "description": "The path of the file to read"},
            "offset": {"type": "integer", "description": "The line number to start reading from"},
            "limit": {"type": "integer", "description": "The number of lines to read"},
        },
        "required": ["file_path"],
    }
    return make_tool("Read", READ_DESCRIPTION, schema, read)


def _write_tool(env: ToolEnv) -> BaseTool:
    async def write(file_path: str, content: str, **_: Any) -> str:
        try:
            rel = workspace_path(env.workspace, file_path)
            existed = await env.workspace.exists(rel)
            await env.workspace.write_text(rel, content)
        except WorkspaceError as error:
            raise ToolException(str(error)) from None
        verb = "updated" if existed else "created"
        return f"File {verb} successfully at: {file_path}"

    schema = {
        "type": "object",
        "properties": {
            "file_path": {"type": "string", "description": "The path of the file to write"},
            "content": {"type": "string", "description": "The content to write to the file"},
        },
        "required": ["file_path", "content"],
    }
    return make_tool("Write", WRITE_DESCRIPTION, schema, write)


async def _replace(env: ToolEnv, path: str, pairs: list[tuple[str, str]], replace_all: bool) -> int:
    try:
        rel = workspace_path(env.workspace, path)
        text = await env.workspace.read_text(rel)
    except FileNotFoundError:
        raise ToolException(f"File does not exist: {path}") from None
    except WorkspaceError as error:
        raise ToolException(str(error)) from None
    original = text
    total = 0
    for old, new in pairs:
        if old == new:
            raise ToolException("No changes to make: old_string and new_string are exactly the same.")
        count = original.count(old) if old else 0
        if count == 0:
            raise ToolException(f"String to replace not found in file.\nString: {old}")
        if count > 1 and not replace_all:
            raise ToolException(
                f"Found {count} matches of the string to replace, but replace_all is false. To replace all "
                f"occurrences, set replace_all to true. To replace only one occurrence, provide more context "
                f"to uniquely identify the instance.\nString: {old}"
            )
        text = text.replace(old, new) if replace_all else text.replace(old, new, 1)
        total += count if replace_all else 1
    await env.workspace.write_text(rel, text)
    return total


def _edit_tool(env: ToolEnv) -> BaseTool:
    async def edit(
        file_path: str, old_string: str, new_string: str, replace_all: bool = False, **_: Any
    ) -> str:
        await _replace(env, file_path, [(old_string, new_string)], bool(replace_all))
        return f"The file {file_path} has been updated successfully."

    schema = {
        "type": "object",
        "properties": {
            "file_path": {"type": "string", "description": "The path of the file to modify"},
            "old_string": {"type": "string", "description": "The text to replace"},
            "new_string": {"type": "string", "description": "The text to replace it with"},
            "replace_all": {"type": "boolean", "description": "Replace all occurrences (default false)"},
        },
        "required": ["file_path", "old_string", "new_string"],
    }
    return make_tool("Edit", EDIT_DESCRIPTION, schema, edit)


async def _glob(env: ToolEnv, pattern: str, path: str | None) -> list[str]:
    base = workspace_path(env.workspace, path) if path else "."
    base = "" if base in (".", "") else base.rstrip("/") + "/"
    pat = pattern.lstrip("/")
    full = f"{base}{pat}"
    found = await env.workspace.glob(full)
    if not found and "/" not in pat:
        found = await env.workspace.glob(f"{base}**/{pat}")
    return found


def _glob_tool(env: ToolEnv) -> BaseTool:
    async def glob(pattern: str, path: str | None = None, **_: Any) -> str:
        found = await _glob(env, pattern, path)
        return "\n".join(found) if found else "No files found"

    schema = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "The glob pattern to match files against"},
            "path": {"type": "string", "description": "The directory to search in (default: project root)"},
        },
        "required": ["pattern"],
    }
    return make_tool("Glob", GLOB_DESCRIPTION, schema, glob)


async def grep_files(
    env: ToolEnv,
    pattern: str,
    *,
    path: str | None = None,
    glob: str | None = None,
    ignore_case: bool = False,
    literal: bool = False,
    multiline: bool = False,
) -> list[tuple[str, list[tuple[int, str]]]]:
    """Matches of ``pattern`` per file, over the workspace protocol: ``[(path, [(line_no, line), ...])]``."""
    flags = re.IGNORECASE if ignore_case else 0
    if multiline:
        flags |= re.DOTALL | re.MULTILINE
    try:
        regex = re.compile(re.escape(pattern) if literal else pattern, flags)
    except re.error as error:
        raise ToolException(f"Invalid regular expression: {error}") from None
    target = workspace_path(env.workspace, path) if path else "."
    if (
        target not in (".", "")
        and await env.workspace.exists(target)
        and not await env.workspace.glob(f"{target}/**/*")
    ):
        candidates = [target]
    else:
        base = "" if target in (".", "") else target.rstrip("/") + "/"
        candidates = await env.workspace.glob(f"{base}**/*")
    if glob:
        candidates = [
            c for c in candidates if fnmatch.fnmatch(c, glob) or fnmatch.fnmatch(c.rsplit("/", 1)[-1], glob)
        ]
    results: list[tuple[str, list[tuple[int, str]]]] = []
    for candidate in candidates:
        try:
            text = await env.workspace.read_text(candidate)
        except (OSError, UnicodeDecodeError, WorkspaceError):
            continue
        lines = text.splitlines()
        if multiline:
            hits = sorted({text.count("\n", 0, m.start()) + 1 for m in regex.finditer(text)})
            matches = [(n, lines[n - 1] if n - 1 < len(lines) else "") for n in hits]
        else:
            matches = [(i, line) for i, line in enumerate(lines, start=1) if regex.search(line)]
        if matches:
            results.append((candidate, matches))
    return results


def _grep_tool(env: ToolEnv) -> BaseTool:
    async def grep(pattern: str, **kw: Any) -> str:
        mode = kw.get("output_mode") or "files_with_matches"
        results = await grep_files(
            env,
            pattern,
            path=kw.get("path"),
            glob=kw.get("glob"),
            ignore_case=bool(kw.get("-i")),
            multiline=bool(kw.get("multiline")),
        )
        head = kw.get("head_limit")
        if mode == "count":
            lines = [f"{p}:{len(m)}" for p, m in results]
        elif mode == "content":
            before = int(kw.get("-B") or kw.get("-C") or 0)
            after = int(kw.get("-A") or kw.get("-C") or 0)
            show_numbers = kw.get("-n", True) is not False
            lines = []
            for p, matches in results:
                if before or after:
                    text_lines = (await env.workspace.read_text(p)).splitlines()
                    wanted: set[int] = set()
                    for n, _ in matches:
                        wanted.update(range(max(1, n - before), min(len(text_lines), n + after) + 1))
                    picked = [(n, text_lines[n - 1]) for n in sorted(wanted)]
                else:
                    picked = matches
                for n, line in picked:
                    lines.append(f"{p}:{n}:{line}" if show_numbers else f"{p}:{line}")
        else:
            lines = [p for p, _ in results]
        if head:
            lines = lines[: int(head)]
        return "\n".join(lines) if lines else "No matches found"

    schema = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "The regular expression to search for"},
            "path": {
                "type": "string",
                "description": "File or directory to search in (default: project root)",
            },
            "glob": {"type": "string", "description": 'Glob pattern to filter files (e.g. "*.js")'},
            "output_mode": {"type": "string", "enum": ["content", "files_with_matches", "count"]},
            "-i": {"type": "boolean", "description": "Case insensitive search"},
            "-n": {"type": "boolean", "description": "Show line numbers (content mode)"},
            "-A": {"type": "integer", "description": "Lines to show after each match (content mode)"},
            "-B": {"type": "integer", "description": "Lines to show before each match (content mode)"},
            "-C": {
                "type": "integer",
                "description": "Lines to show before and after each match (content mode)",
            },
            "head_limit": {"type": "integer", "description": "Limit output to the first N entries"},
            "multiline": {"type": "boolean", "description": "Let patterns span lines"},
        },
        "required": ["pattern"],
    }
    return make_tool("Grep", GREP_DESCRIPTION, schema, grep)


# -- gsd-pi (pi coding agent) file tools ----------------------------------------------------------
PI_READ_DESCRIPTION = (
    f"Read file contents. Supports text and images (jpg, png, gif, webp); images sent as attachments. "
    f"Text truncated to {PI_MAX_LINES} lines or {PI_MAX_BYTES // 1024}KB."
)
PI_WRITE_DESCRIPTION = "Write content to a file. Creates parent directories if needed."
PI_EDIT_DESCRIPTION = (
    "Edit a file using exact text replacement. Each edits[].oldText must match uniquely in the file."
)
PI_FIND_DESCRIPTION = (
    f"Find files by glob pattern. Returns relative paths. Respects .gitignore. Truncated to {PI_FIND_LIMIT} "
    f"results or {PI_MAX_BYTES // 1024}KB."
)
PI_GREP_DESCRIPTION = (
    f"Search file contents for a pattern. Returns matching lines with paths and line numbers. Respects "
    f".gitignore. Truncated to {PI_GREP_LIMIT} matches or {PI_MAX_BYTES // 1024}KB; long lines to 500 chars."
)
PI_LS_DESCRIPTION = (
    f"List directory contents. Sorted alphabetically with '/' suffix for directories. Includes dotfiles. "
    f"Truncated to {PI_LS_LIMIT} entries or {PI_MAX_BYTES // 1024}KB."
)


def _truncate(text: str, max_lines: int = PI_MAX_LINES, max_bytes: int = PI_MAX_BYTES) -> str:
    lines = text.split("\n")
    note = ""
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        note = f"\n\n[Truncated to {max_lines} lines]"
    out = "\n".join(lines)
    if len(out.encode()) > max_bytes:
        out = out.encode()[:max_bytes].decode(errors="ignore")
        note = f"\n\n[Truncated to {max_bytes // 1024}KB]"
    return out + note


def _pi_read(env: ToolEnv) -> BaseTool:
    async def read(path: str, offset: int | None = None, limit: int | None = None, **_: Any) -> str:
        text = await read_any(env, path)
        if offset or limit:
            lines = text.split("\n")
            start = max(int(offset or 1) - 1, 0)
            end = start + int(limit) if limit else len(lines)
            text = "\n".join(lines[start:end])
        return _truncate(text)

    schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file to read (relative or absolute)"},
            "offset": {"type": "number", "description": "Line number to start reading from (1-indexed)"},
            "limit": {"type": "number", "description": "Maximum number of lines to read"},
        },
        "required": ["path"],
    }
    return make_tool("read", PI_READ_DESCRIPTION, schema, read)


def _pi_write(env: ToolEnv) -> BaseTool:
    async def write(path: str, content: str, **_: Any) -> str:
        try:
            await env.workspace.write_text(workspace_path(env.workspace, path), content)
        except WorkspaceError as error:
            raise ToolException(str(error)) from None
        return f"Successfully wrote {len(content.encode())} bytes to {path}"

    schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file to write (relative or absolute)"},
            "content": {"type": "string", "description": "Content to write to the file"},
        },
        "required": ["path", "content"],
    }
    return make_tool("write", PI_WRITE_DESCRIPTION, schema, write)


def _pi_edit(env: ToolEnv) -> BaseTool:
    async def edit(path: str, edits: list[Mapping[str, str]], **_: Any) -> str:
        if not edits:
            raise ToolException("edits must contain at least one replacement")
        pairs = [(str(e.get("oldText", "")), str(e.get("newText", ""))) for e in edits]
        rel = workspace_path(env.workspace, path)
        original = await env.workspace.read_text(rel)
        for old, _new in pairs:
            if original.count(old) != 1:
                found = original.count(old)
                raise ToolException(
                    f"Could not find the exact text in {path}"
                    if found == 0
                    else f"Found {found} occurrences of the text in {path}; each oldText must be unique"
                )
        text = original
        for old, new in pairs:
            text = text.replace(old, new, 1)
        await env.workspace.write_text(rel, text)
        return f"Successfully replaced {len(pairs)} block(s) in {path}."

    schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file to edit (relative or absolute)"},
            "edits": {
                "type": "array",
                "description": (
                    "One or more targeted replacements, each matched against the original file (not "
                    "incrementally). Merge changes that touch the same or nearby lines into a single edit "
                    "rather than emitting overlapping or nested edits."
                ),
                "items": {
                    "type": "object",
                    "properties": {
                        "oldText": {
                            "type": "string",
                            "description": (
                                "Exact text for one targeted replacement. Must be unique in the original file "
                                "and not overlap any other edits[].oldText in the same call."
                            ),
                        },
                        "newText": {
                            "type": "string",
                            "description": "Replacement text for this targeted edit.",
                        },
                    },
                    "required": ["oldText", "newText"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["path", "edits"],
        "additionalProperties": False,
    }
    return make_tool("edit", PI_EDIT_DESCRIPTION, schema, edit)


def _pi_find(env: ToolEnv) -> BaseTool:
    async def find(pattern: str, path: str | None = None, limit: int | None = None, **_: Any) -> str:
        found = await _glob(env, pattern, path)
        found = found[: int(limit or PI_FIND_LIMIT)]
        return _truncate("\n".join(found)) if found else "No files found matching pattern"

    schema = {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Glob pattern to match files, e.g. '*.ts', '**/*.json', or 'src/**/*.spec.ts'",
            },
            "path": {"type": "string", "description": "Directory to search in (default: current directory)"},
            "limit": {"type": "number", "description": "Maximum number of results (default: 1000)"},
        },
        "required": ["pattern"],
    }
    return make_tool("find", PI_FIND_DESCRIPTION, schema, find)


def _pi_grep(env: ToolEnv) -> BaseTool:
    async def grep(pattern: str, **kw: Any) -> str:
        results = await grep_files(
            env,
            pattern,
            path=kw.get("path"),
            glob=kw.get("glob"),
            ignore_case=bool(kw.get("ignoreCase")),
            literal=bool(kw.get("literal")),
        )
        context = int(kw.get("context") or 0)
        limit = int(kw.get("limit") or PI_GREP_LIMIT)
        lines: list[str] = []
        for p, matches in results:
            text_lines = (await env.workspace.read_text(p)).splitlines() if context else []
            for n, line in matches:
                if context:
                    for k in range(max(1, n - context), min(len(text_lines), n + context) + 1):
                        sep = ":" if k == n else "-"
                        lines.append(f"{p}{sep}{k}{sep} {text_lines[k - 1][:500]}")
                else:
                    lines.append(f"{p}:{n}: {line[:500]}")
                if len(lines) >= limit:
                    break
            if len(lines) >= limit:
                break
        return _truncate("\n".join(lines[:limit])) if lines else "No matches found"

    schema = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Search pattern (regex or literal string)"},
            "path": {
                "type": "string",
                "description": "Directory or file to search (default: current directory)",
            },
            "glob": {
                "type": "string",
                "description": "Filter files by glob pattern, e.g. '*.ts' or '**/*.spec.ts'",
            },
            "ignoreCase": {"type": "boolean", "description": "Case-insensitive search (default: false)"},
            "literal": {
                "type": "boolean",
                "description": "Treat pattern as literal string instead of regex (default: false)",
            },
            "context": {
                "type": "number",
                "description": "Number of lines to show before and after each match (default: 0)",
            },
            "limit": {"type": "number", "description": "Maximum number of matches to return (default: 100)"},
        },
        "required": ["pattern"],
    }
    return make_tool("grep", PI_GREP_DESCRIPTION, schema, grep)


def _pi_ls(env: ToolEnv) -> BaseTool:
    async def ls(path: str | None = None, limit: int | None = None, **_: Any) -> str:
        base = workspace_path(env.workspace, path) if path else "."
        prefix = "" if base in (".", "") else base.rstrip("/") + "/"
        entries: set[str] = set()
        for f in await env.workspace.glob(f"{prefix}**/*"):
            rest = f[len(prefix) :]
            head, sep, _tail = rest.partition("/")
            entries.add(head + ("/" if sep else ""))
        for f in await env.workspace.glob(f"{prefix}.*"):
            entries.add(f[len(prefix) :])
        listing = sorted(entries)[: int(limit or PI_LS_LIMIT)]
        return "\n".join(listing) if listing else "(empty directory)"

    schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Directory to list (default: current directory)"},
            "limit": {"type": "number", "description": "Maximum number of entries to return (default: 500)"},
        },
    }
    return make_tool("ls", PI_LS_DESCRIPTION, schema, ls)


CORE_FILE_TOOLS = {
    "Read": _read_tool,
    "Write": _write_tool,
    "Edit": _edit_tool,
    "Glob": _glob_tool,
    "Grep": _grep_tool,
}
PI_FILE_TOOLS = {
    "read": _pi_read,
    "write": _pi_write,
    "edit": _pi_edit,
    "find": _pi_find,
    "grep": _pi_grep,
    "ls": _pi_ls,
}
