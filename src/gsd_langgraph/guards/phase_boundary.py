"""Phase-boundary reminder: note a write into ``.planning/`` and ask whether ``STATE.md`` needs updating.

Port of ``gsd-core/hooks/gsd-phase-boundary.sh`` (PostToolUse, matcher ``Write|Edit``; **off unless
``hooks.community`` is true**; advisory).  When a file under ``.planning/`` was modified outside the
normal workflow, the result of the tool carries a reminder.  Upstream's hook reads ``tool_input.path``
first and ``tool_input.file_path`` second, because on one runtime ``path`` is authoritative and
``file_path`` is model-controlled; the order is kept.  A call that failed (an error result) is not
reminded about.  Posture: advisory, fail open.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.messages import ToolMessage

from gsd_langgraph.guards._common import message, request_call, string
from gsd_langgraph.guards.middleware import Guard, GuardDecision, ToolGuard, tool_names

if TYPE_CHECKING:
    from langchain.agents.middleware import ToolCallRequest


class PhaseBoundaryGuard(ToolGuard):
    """Appends the ``.planning/`` modification reminder to the result of a ``Write`` or ``Edit`` there."""

    matcher = tool_names("Write", "Edit", "write", "edit")
    fail_open = True

    async def after(self, request: ToolCallRequest, result: ToolMessage) -> GuardDecision | None:
        if result.status == "error":
            return None
        call = request_call(request)
        if call.tool not in ("Write", "Edit"):
            return None
        file = string(call.args.get("path")) or string(call.args.get("file_path"))
        if ".planning/" not in file:
            return None
        text = (
            message(self.context, "phase_boundary.header")
            + file
            + "\n"
            + message(self.context, "phase_boundary.question")
        )
        return GuardDecision("advise", text)


GUARD = Guard(
    name="phase_boundary",
    build=PhaseBoundaryGuard,
    upstream="hooks/gsd-phase-boundary.sh",
    default_on=False,
    config_key="hooks.community",
)
"""Off unless ``hooks.community`` is true."""
