"""Read-before-edit advisory: remind the model to Read a file before it modifies it.

Port of ``gsd-core/hooks/gsd-read-guard.js`` (``hooks.json``: PreToolUse, matcher ``Write|Edit``; on by
default; advisory).  Upstream wrote it for models that do not follow the read-before-edit pattern on
their own: a runtime rejects an edit of an unread file, the model retries without reading, and the loop
burns the usage allowance.  The advisory is added when the target already exists on disk.

Adaptation: upstream skips the advisory when the host is Claude Code (which enforces read-before-edit
itself), detected from the hook payload and environment.  There is no such host here, so the skip is
not ported; the advisory always applies to an existing target.  Posture: advisory, fail open.
"""

from __future__ import annotations

import posixpath
from typing import TYPE_CHECKING

from gsd_langgraph.guards._common import canonical, fill, message, request_call, string, to_workspace_path
from gsd_langgraph.guards.middleware import Guard, GuardDecision, ToolGuard, tool_names

if TYPE_CHECKING:
    from langchain.agents.middleware import ToolCallRequest


class ReadBeforeEditGuard(ToolGuard):
    """Adds the read-first reminder to a ``Write`` or ``Edit`` of an existing file."""

    matcher = tool_names("Write", "Edit", "write", "edit")
    fail_open = True

    async def before(self, request: ToolCallRequest) -> GuardDecision | None:
        call = request_call(request)
        if call.tool not in ("Write", "Edit"):
            return None
        file_path = string(call.args.get("file_path"))
        if not file_path:
            return None
        workspace = self.context.workspace
        location = canonical(workspace, file_path)
        if not await workspace.exists(to_workspace_path(workspace, location)):
            return None  # a new file needs no prior Read
        name = posixpath.basename(file_path.rstrip("/\\"))
        text = fill(message(self.context, "read_before_edit.advisory"), {"${fileName}": name})
        return GuardDecision("advise", text)


GUARD = Guard(
    name="read_before_edit", build=ReadBeforeEditGuard, upstream="hooks/gsd-read-guard.js", default_on=True
)
"""``hooks.json``: PreToolUse ``Write|Edit``; on."""
