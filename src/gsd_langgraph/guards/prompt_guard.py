"""Prompt-injection guard: scan content written into ``.planning/`` for injection patterns.

Port of ``gsd-core/hooks/gsd-prompt-guard.js`` (``hooks.json``: PreToolUse, matcher ``Write|Edit``; on by
default; advisory).  Content written to ``.planning/`` becomes part of agent context, so a planted
instruction there reaches later agents; the guard surfaces suspicious content so that the orchestrator
can inspect it.  It is advisory on purpose: blocking would stop legitimate workflow operations and create
false-positive deadlocks (documentation about prompt injection trips the patterns).

The patterns are the shared list of :mod:`gsd_langgraph.guards.injection_patterns`, plus invisible
Unicode.  The content scanned is the first of ``content`` and ``new_string`` that is a non-empty string.
Posture: advisory, fail open.
"""

from __future__ import annotations

import posixpath
from typing import TYPE_CHECKING, Any

from gsd_langgraph.guards._common import UNICODE_ESCAPES, fill, message, messages, request_call, string
from gsd_langgraph.guards.injection_patterns import INVISIBLE_UNICODE, injection_patterns
from gsd_langgraph.guards.middleware import Guard, GuardDecision, ToolGuard, tool_names

if TYPE_CHECKING:
    from langchain.agents.middleware import ToolCallRequest


def written_content(args: Any) -> str:
    """The content being written: the first of ``content`` and ``new_string`` that is, or coerces to, a non-empty string."""
    for key in ("content", "new_string"):
        candidate = args.get(key)
        if isinstance(candidate, str) and candidate:
            return candidate
        if candidate is not None and not isinstance(candidate, str):
            try:
                text = str(candidate)
            except Exception:
                continue
            if text:
                return text
    return ""


class PromptGuard(ToolGuard):
    """Adds a prompt-injection warning to a write into ``.planning/`` whose content matches a pattern."""

    matcher = tool_names("Write", "Edit", "write", "edit")
    fail_open = True

    async def before(self, request: ToolCallRequest) -> GuardDecision | None:
        call = request_call(request)
        if call.tool not in ("Write", "Edit"):
            return None
        file_path = string(call.args.get("file_path"))
        if ".planning/" not in file_path and ".planning\\" not in file_path:
            return None
        content = written_content(call.args)
        if not content:
            return None
        data = messages(self.context.prompts)
        labels = [p.describe() for p in injection_patterns(data) if p.search(content)]
        if INVISIBLE_UNICODE.search(content):
            labels.append(message(self.context, "prompt_guard.invisible_unicode_label"))
        if not labels:
            return None
        text = fill(
            message(self.context, "prompt_guard.advisory"),
            {
                "${path.basename(filePath)}": posixpath.basename(file_path),
                "${findings.length}": len(labels),
                "${findings.map(renderFinding).join(', ')}": ", ".join(labels),
                **UNICODE_ESCAPES,
            },
        )
        return GuardDecision("advise", text)


GUARD = Guard(name="prompt_guard", build=PromptGuard, upstream="hooks/gsd-prompt-guard.js", default_on=True)
"""``hooks.json``: PreToolUse ``Write|Edit``; on."""
