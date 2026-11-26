"""What the ported guards share: the tool call as a typed payload, paths in a workspace, messages.

Upstream's hooks read a JSON payload from stdin (``tool_name``, ``tool_input``, ``cwd``) and each
one carries a copy of ``normalizeKimiPayload``, which maps a second runtime's tool vocabulary onto
Claude Code's (``WriteFile`` to ``Write``, ``path`` to ``file_path``).  The port has the same need
for the gsd-pi edition, whose file tools are named ``read``, ``write``, ``edit``, ``bash`` and take
``path`` (and ``edits`` with ``oldText``/``newText``); :func:`normalize_call` is that one mapping,
with upstream's rule that the vocabulary's own ``path`` is authoritative and wins over a stray
``file_path``.  Every field is read typed: a value of the wrong type degrades to ``''`` instead of
raising (upstream's #2547 class of crash-to-allow).

Messages are data: :func:`messages` loads ``core/guards.toml`` from the prompt registry and
:func:`fill` substitutes the placeholders that upstream's template literals carry, so that the
text stays upstream's byte for byte (see ``prompts/guards.toml`` for the source of each).
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from langchain.agents.middleware import ToolCallRequest

    from gsd_langgraph.guards.middleware import GuardContext
    from gsd_langgraph.prompts.registry import PromptRegistry
    from gsd_langgraph.workspace.protocol import Workspace

PI_TOOL_NAMES: Mapping[str, str] = {
    "write": "Write",
    "edit": "Edit",
    "read": "Read",
    "bash": "Bash",
    "grep": "Grep",
}
"""gsd-pi's tool names and the Claude Code names the guards are written against (upstream's ``KIMI_TOOL_NAMES``)."""

GUARD_DATA_KEY = "core/guards"
"""The registry key of the carried messages and patterns."""


@dataclass(frozen=True)
class Call:
    """A tool call in the guards' vocabulary: ``tool`` is ``Write``, ``Edit``, ``Read``, ``Grep``, ``Bash`` ..."""

    tool: str
    args: Mapping[str, Any] = field(default_factory=dict)
    id: str = ""


def string(value: Any) -> str:
    """``value`` when it is a string, else ``''`` (upstream's typed read)."""
    return value if isinstance(value, str) else ""


def _edit_text(value: Any) -> str:
    try:
        return "" if value is None else str(value)
    except Exception:
        return ""


def normalize_call(call: Mapping[str, Any]) -> Call:
    """The tool call of a request as a :class:`Call`, with gsd-pi's vocabulary mapped to Claude Code's.

    ``path`` is authoritative: it overwrites ``file_path`` outright (a model-supplied ``file_path`` next to
    it could otherwise shadow the field the tool executes on).  A pi ``edits`` list is flattened into
    ``old_string`` and ``new_string`` joined by newlines, so the prompt guard scans what is written.
    """
    raw = call.get("name")
    name = raw.rsplit(":", 1)[-1] if isinstance(raw, str) else ""
    args = call.get("args")
    args = dict(args) if isinstance(args, Mapping) else {}
    mapped = PI_TOOL_NAMES.get(name)
    if mapped is not None:
        name = mapped
        if isinstance(args.get("path"), str):
            args["file_path"] = args["path"]
        edits = args.get("edits")
        items = edits if isinstance(edits, list) else ([edits] if isinstance(edits, Mapping) else [])
        if items:
            args["old_string"] = "\n".join(
                _edit_text(e.get("oldText") if isinstance(e, Mapping) else None) for e in items
            )
            args["new_string"] = "\n".join(
                _edit_text(e.get("newText") if isinstance(e, Mapping) else None) for e in items
            )
    return Call(tool=name, args=args, id=str(call.get("id") or ""))


def request_call(request: ToolCallRequest) -> Call:
    """:func:`normalize_call` of ``request.tool_call``."""
    return normalize_call(request.tool_call)


# -- paths -------------------------------------------------------------------------------------


def workspace_root(workspace: Workspace) -> str:
    """The absolute root of a local workspace, or ``/`` for one that has none (a remote sandbox)."""
    root = getattr(workspace, "root", None)
    return posixpath.normpath(str(root)) if root is not None else "/"


def absolute(workspace: Workspace, raw: str) -> str:
    """``raw`` as a normalised absolute POSIX path, a relative one taken from the workspace root (upstream's ``path.resolve(cwd, p)``)."""
    return posixpath.normpath(posixpath.join(workspace_root(workspace), raw))


def canonical(workspace: Workspace, raw: str) -> str:
    """The location of ``raw`` with symlinks resolved when the workspace can (upstream's ``realpath`` before a match).

    A workspace with a ``resolve`` method (the local one) answers with its resolved absolute path.  Any other
    workspace, and a path that escapes the root, keeps the lexical absolute path, as upstream keeps the lexical
    path when ``realpath`` fails.
    """
    resolver = getattr(workspace, "resolve", None)
    if callable(resolver):
        try:
            return str(resolver(raw)).replace("\\", "/")
        except Exception:
            pass
    return absolute(workspace, raw)


def to_workspace_path(workspace: Workspace, location: str) -> str:
    """The form of an absolute ``location`` that the workspace methods accept (root-relative for a local root)."""
    root = workspace_root(workspace)
    if root != "/" and (location == root or location.startswith(root.rstrip("/") + "/")):
        return posixpath.relpath(location, root)
    return location


# -- messages ----------------------------------------------------------------------------------


def messages(prompts: PromptRegistry) -> Mapping[str, Mapping[str, str]]:
    """The carried messages and patterns: key to ``{"text": ..., "source": ...}``.

    A registry that does not hold ``core/guards`` (a caller's own, built from a directory) falls back to the package's,
    so that a guard never fails open for want of its text.
    """
    from gsd_langgraph.prompts.registry import PromptNotFound, PromptRegistry

    try:
        data: Mapping[str, Mapping[str, str]] = prompts.data(GUARD_DATA_KEY)
    except PromptNotFound:
        data = PromptRegistry.default().data(GUARD_DATA_KEY)
    return data


def message(context: GuardContext, key: str) -> str:
    """The text of one carried message, as written in upstream's source (placeholders still in it)."""
    return messages(context.prompts)[key]["text"]


def fill(text: str, values: Mapping[str, object]) -> str:
    """``text`` with each placeholder (an upstream ``${...}`` expression, or a shell ``$NAME``) replaced.

    ``values`` maps the placeholder exactly as it occurs in the carried text to its value; placeholders are
    replaced in one pass, so a substituted value is never searched again.
    """
    if not values:
        return text
    pattern = re.compile("|".join(re.escape(k) for k in sorted(values, key=len, reverse=True)))
    return pattern.sub(lambda m: str(values[m.group(0)]), text)


UNICODE_ESCAPES: Mapping[str, str] = {"\\u26a0\\ufe0f": "⚠️"}
"""JavaScript escape sequences that upstream's template literals carry and that are text in the model's view."""
