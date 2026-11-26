"""The retry prompt of a unit sent back with a failure context, the blocker route and the zero tool-call guard."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from gsd_langgraph.config import PiConfig
from gsd_langgraph.pi.auto import MAX_ZERO_TOOL_RETRIES, post_unit
from gsd_langgraph.pi.derive import derive_position
from gsd_langgraph.pi.dispatch import Dispatch, DispatchContext, dispatch
from gsd_langgraph.pi.state import UnitRequest, apply_ops, patch, set_meta
from gsd_langgraph.pi.units import MAX_RECOVERY_CHARS, retry_prompt
from gsd_langgraph.prompts.registry import PromptRegistry

TASK = UnitRequest(
    unit_type="execute-task", unit_id="M001/S01/T01", milestone="M001", slice="S01", task="T01"
)
HEADER = (
    "**VERIFICATION FAILED — AUTO-FIX ATTEMPT 2**\n\nThe verification gate ran after your previous attempt and "
    "found failures. Fix these issues before completing the task."
)
DEFECTIVE = (
    " If the failing check itself is defective (a nonexistent path or target, or an incorrect Verify command),"
    " and cannot be fixed within this task, do not record it only as a deviation or change code to satisfy the"
    " defective check. This unit cannot edit Verify: call `gsd_task_complete` with `blockerDiscovered: true` and"
    " name the defective Verify command so the blocker can be surfaced for replanning instead of retried."
)


def _with_retry(unit: UnitRequest, context: str, attempt: int = 2) -> UnitRequest:
    return unit.model_copy(update={"params": {"retry": {"failureContext": context, "attempt": attempt}}})


def test_the_retry_prompt_is_upstreams(prompts: PromptRegistry) -> None:
    """``runUnitPhase`` (auto/unit-phase.ts:288-301): header, guidance for execute-task, context, separator, prompt."""
    assert retry_prompt(prompts, TASK, "PROMPT") == "PROMPT"
    out = retry_prompt(prompts, _with_retry(TASK, "## Verification Failures\n\nx"), "PROMPT")
    assert out == f"{HEADER}{DEFECTIVE}\n\n## Verification Failures\n\nx\n\n---\n\nPROMPT"
    plan = UnitRequest(unit_type="plan-slice", unit_id="M001/S01", milestone="M001", slice="S01")
    assert retry_prompt(prompts, _with_retry(plan, "findings"), "P") == f"{HEADER}\n\nfindings\n\n---\n\nP"


def test_the_failure_context_is_capped(prompts: PromptRegistry) -> None:
    """A failure context longer than MAX_RECOVERY_CHARS is cut and ends with upstream's note."""
    out = retry_prompt(prompts, _with_retry(TASK, "y" * (MAX_RECOVERY_CHARS + 10)), "P")
    assert "y" * MAX_RECOVERY_CHARS + "\n\n[...failure context truncated]\n\n---\n\nP" in out
    assert "y" * (MAX_RECOVERY_CHARS + 1) not in out


def _runtime(ws: Any) -> Any:
    events: list[Any] = []

    async def gsd_pi_config() -> PiConfig:
        return PiConfig()

    context = SimpleNamespace(
        prompts=PromptRegistry.default(),
        workspace=ws,
        gsd_pi_config=gsd_pi_config,
        limits=SimpleNamespace(command_timeout=60.0),
    )
    return SimpleNamespace(context=context, stream_writer=events.append, events=events)


async def test_a_blocker_after_a_verification_retry_goes_to_replan_slice(ws: Any, rows_with: Any) -> None:
    """``gsd_task_complete`` with ``blockerDiscovered`` is not verified again and surfaces for replanning."""
    rows = rows_with(tasks=2)
    rows = apply_ops(
        rows,
        [
            patch("tasks", "M001/S01/T01", verify="python3 -c 'import nowhere'"),
            set_meta("retry/execute-task/M001/S01", "T01"),
            set_meta("retry/verification/M001/S01/T01", {"failureContext": "x", "attempt": 1}),
            patch("tasks", "M001/S01/T01", status="complete", blocker_discovered=True),
        ],
    )
    command = await post_unit({"unit": TASK, "rows": rows, "unit_outcome": {"tool_calls": 1}}, _runtime(ws))
    rows = apply_ops(rows, command.update["rows"])
    assert rows.meta.get("retry/execute-task/M001/S01") is None
    assert rows.meta.get("retry/verification/M001/S01/T01") is None
    decision = await dispatch(DispatchContext(derive_position(rows), rows, PiConfig(), ws))
    assert isinstance(decision, Dispatch) and decision.unit.unit_type == "replan-slice"


async def test_a_unit_without_tool_calls_is_sent_again_once_then_stops(ws: Any, rows_with: Any) -> None:
    """The zero tool-call guard (auto/unit-phase.ts:869-968): one retry in a fresh context, then a pause."""
    rows = rows_with(tasks=1)
    runtime = _runtime(ws)
    state = {"unit": TASK, "rows": rows, "unit_outcome": {"tool_calls": 0, "text": "I will now do it."}}
    first = await post_unit(state, runtime)
    assert first.goto == "unit_execute_task"
    rows = apply_ops(rows, first.update["rows"])
    assert rows.counters["zero_tool_retries:M001/S01/T01"] == MAX_ZERO_TOOL_RETRIES
    assert runtime.events[-1]["message"] == (
        "execute-task M001/S01/T01 completed with 0 tool calls — context exhaustion, will retry (attempt 1/1)"
    )
    second = await post_unit({**state, "rows": rows}, runtime)
    stop = second.update["unit_outcome"]["stop"]
    assert stop["reason"] == (
        "execute-task M001/S01/T01 completed with 0 tool calls — context exhaustion, pausing auto-mode after 1 retry."
    )
    assert not apply_ops(rows, second.update["rows"]).counters.get("zero_tool_retries:M001/S01/T01")


async def test_a_pseudo_tool_call_in_the_text_stops_the_loop(ws: Any, rows_with: Any) -> None:
    """Provider serialization drift: a tool call written as ``<arg_key>``/``<arg_value>`` text pauses at once."""
    text = "gsd_task_complete<arg_key>taskId</arg_key><arg_value>T01</arg_value></tool_call>" + " pad" * 80
    state = {"unit": TASK, "rows": rows_with(tasks=1), "unit_outcome": {"tool_calls": 0, "text": text}}
    command = await post_unit(state, _runtime(ws))
    reason = command.update["unit_outcome"]["stop"]["reason"]
    prefix = (
        "execute-task M001/S01/T01 completed with 0 tool calls - provider serialization drift: "
        "model emitted pseudo-tool-call text. Snippet: "
    )
    assert reason.startswith(prefix + "gsd_task_complete<arg_key>taskId</arg_key>")
    assert reason.endswith("...") and len(reason) == len(prefix) + 200


async def test_a_unit_with_tool_calls_passes_the_guard(ws: Any, rows_with: Any) -> None:
    """A conversation unit or a code unit reports no tool-call count and is not guarded."""
    rows = rows_with(tasks=1)
    plan = UnitRequest(unit_type="plan-slice", unit_id="M001/S01", milestone="M001", slice="S01")
    command = await post_unit({"unit": plan, "rows": rows, "unit_outcome": {"text": ""}}, _runtime(ws))
    assert "stop" not in (command.update or {}).get("unit_outcome", {})
