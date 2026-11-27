"""The post-unit check of validate-milestone (``runValidateMilestonePostCheck``) and the reassessment that withdraws a validation."""

from __future__ import annotations

from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from gsd_langgraph.config import PiConfig
from gsd_langgraph.pi import build_auto_graph
from gsd_langgraph.pi.auto import post_unit
from gsd_langgraph.pi.derive import derive_position
from gsd_langgraph.pi.dispatch import Dispatch, DispatchContext, dispatch
from gsd_langgraph.pi.state import PiRows, UnitRequest, add, apply_ops, patch, set_meta
from gsd_langgraph.pi.tools import call_tool
from gsd_langgraph.pi.units import retry_prompt
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.serde import serializer
from gsd_langgraph.testing import ScriptExhausted, run_until_interrupt, tool_call
from gsd_langgraph.testing.harness import UnansweredQuestion
from tests.pi.test_auto_whole import CONFIG, SPEC, scripts
from tests.pi.test_retry import _runtime

VALIDATE = UnitRequest(unit_type="validate-milestone", unit_id="M001", milestone="M001")
FRESH = (
    "Milestone M001 canonical validation needs fresh objective evidence. Repair or rerun verification, "
    "then call gsd_validate_milestone again."
)
RETRY_KEY = "retry/unit/validate-milestone/M001"


def _validated(rows: PiRows, verdict: str) -> PiRows:
    return apply_ops(rows, [patch("milestones", "M001", validation={"verdict": verdict})])


async def _state(graph: Any, thread: str) -> Any:
    return (await graph.aget_state({"configurable": {"thread_id": thread}})).values


async def test_a_needs_attention_verdict_stores_one_re_validation_then_the_derived_block_stops(
    ws: Any, pictx: Any
) -> None:
    """auto-verification.ts:607-623: the first needs-attention verdict spends the budget and stores the retry."""
    script = scripts()
    script["pi:validate-milestone"][0].tool_calls[0]["args"]["verdict"] = "needs-attention"
    ctx = pictx(ws, script, pi_config=CONFIG)
    graph = build_auto_graph(checkpointer=InMemorySaver(serde=serializer()))
    with pytest.raises(UnansweredQuestion, match=r"Resolve M001 validation attention before proceeding\."):
        await run_until_interrupt(graph, {"spec": SPEC}, ctx, {}, thread_id="attention")
    rows: PiRows = (await _state(graph, "attention"))["rows"]
    assert rows.meta[RETRY_KEY] == {"failureContext": FRESH, "attempt": 1}
    assert rows.counters["verification_retries:M001"] == 1


async def test_the_re_validation_carries_the_retry_and_a_second_needs_attention_pauses(
    ws: Any, rows_with: Any
) -> None:
    """The stored retry reaches the next validate-milestone prompt; with the budget spent the verdict pauses."""
    rows = rows_with(tasks=1, task_done=[True], slice_done=True)
    rows = apply_ops(
        rows,
        [
            set_meta(RETRY_KEY, {"failureContext": FRESH, "attempt": 1}),
            add("verification_retries:M001"),
        ],
    )
    decision = await dispatch(DispatchContext(derive_position(rows), rows, PiConfig(), ws))
    assert isinstance(decision, Dispatch) and decision.unit.unit_type == "validate-milestone"
    prompt = retry_prompt(PromptRegistry.default(), decision.unit, "PROMPT")
    assert prompt == (
        "**VERIFICATION FAILED — AUTO-FIX ATTEMPT 1**\n\nThe verification gate ran after your previous attempt and "
        f"found failures. Fix these issues before completing the task.\n\n{FRESH}\n\n---\n\nPROMPT"
    )
    runtime = _runtime(ws)
    command = await post_unit(
        {"unit": VALIDATE, "rows": _validated(rows, "needs-attention"), "unit_outcome": {"tool_calls": 2}},
        runtime,
    )
    assert command.update["unit_outcome"]["stop"]["reason"] == "Milestone M001 validation needs attention."
    assert [e["message"] for e in runtime.events][-2:] == [
        "Milestone M001 validation returned verdict=needs-attention. Pausing for human review.",
        "validate-milestone: pausing — verdict=needs-attention for M001.\nReview details with /gsd status.\n"
        "After fixing the issue, run /gsd validate-milestone.\n"
        "Canonical validation cannot be overridden; re-validate with current evidence.\n"
        "To defer it, run /gsd park M001.\n",
    ]
    after = apply_ops(rows, command.update["rows"])
    assert after.meta.get(RETRY_KEY) is None and not after.counters.get("verification_retries:M001")


async def test_needs_remediation_without_open_slices_retries_and_a_repeat_pauses(
    ws: Any, rows_with: Any
) -> None:
    """auto-verification.ts:683-689 and applyVerificationRetryPolicy's duplicate-context pause."""
    rows = _validated(rows_with(tasks=1, task_done=[True], slice_done=True), "needs-remediation")
    state = {"unit": VALIDATE, "rows": rows, "unit_outcome": {"tool_calls": 2}}
    first = await post_unit(state, _runtime(ws))
    assert first.goto == "derive"
    rows = apply_ops(rows, first.update["rows"])
    assert rows.meta[RETRY_KEY] == {
        "failureContext": "Milestone M001 needs remediation. Call gsd_reassess_roadmap to add remediation slices, "
        "then re-run validation.",
        "attempt": 1,
    }
    second = await post_unit({**state, "rows": rows}, _runtime(ws))
    assert second.update["unit_outcome"]["stop"]["reason"] == (
        "Verification retry for validate-milestone M001 produced the same failure context. "
        "Pausing auto-mode instead of re-dispatching."
    )
    assert apply_ops(rows, second.update["rows"]).meta.get(RETRY_KEY) is None


async def test_needs_remediation_with_open_slices_and_a_pass_continue(ws: Any, rows_with: Any) -> None:
    """Remediation slices queued, or any other verdict: the unit passes the check."""
    rows = _validated(rows_with(tasks=1), "needs-remediation")
    command = await post_unit(
        {"unit": VALIDATE, "rows": rows, "unit_outcome": {"tool_calls": 2}}, _runtime(ws)
    )
    assert command.goto != "derive" or RETRY_KEY not in apply_ops(rows, command.update.get("rows", [])).meta
    passed = _validated(rows_with(tasks=1, task_done=[True], slice_done=True), "pass")
    command = await post_unit(
        {"unit": VALIDATE, "rows": passed, "unit_outcome": {"tool_calls": 2}}, _runtime(ws)
    )
    assert "stop" not in (command.update or {}).get("unit_outcome", {})
    assert RETRY_KEY not in apply_ops(passed, (command.update or {}).get("rows", [])).meta


async def test_a_validation_unit_that_reassessed_instead_goes_on_to_the_new_slice(
    ws: Any, pictx: Any
) -> None:
    """auto-post-unit.ts:2203: a reassessment that left open slices is a valid outcome, not a missing validation."""
    script = scripts()
    script["pi:validate-milestone"] = [
        tool_call(
            "gsd_reassess_roadmap",
            milestoneId="M001",
            completedSliceId="S01",
            verdict="roadmap-adjusted",
            assessment="hello.txt lacks a newline check",
            sliceChanges={
                "modified": [],
                "removed": [],
                "added": [
                    {"sliceId": "S02", "title": "Fix", "risk": "low", "depends": ["S01"], "demo": "ok"}
                ],
            },
        ),
        script["pi:validate-milestone"][-1],
    ]
    ctx = pictx(ws, script, pi_config=CONFIG)
    graph = build_auto_graph(checkpointer=InMemorySaver(serde=serializer()))
    with pytest.raises(ScriptExhausted) as exhausted:
        await run_until_interrupt(graph, {"spec": SPEC}, ctx, {}, thread_id="reassessed")
    assert exhausted.value.role == "pi:plan-slice"
    rows: PiRows = (await _state(graph, "reassessed"))["rows"]
    assert rows.milestones["M001"].validation is None and "M001/S02" in rows.slices


async def test_a_structural_reassessment_withdraws_any_validation(
    ws: Any, scope: Any, rows_with: Any
) -> None:
    """reassess-roadmap.ts:292: a structural change withdraws the validation whatever its verdict."""
    rows = _validated(rows_with(tasks=1), "pass")
    _text, ops = await call_tool(
        "gsd_reassess_roadmap",
        {
            "milestoneId": "M001",
            "completedSliceId": "S01",
            "verdict": "roadmap-adjusted",
            "assessment": "rename",
            "sliceChanges": {
                "modified": [{"sliceId": "S01", "title": "Write hello"}],
                "removed": [],
                "added": [],
            },
        },
        rows,
        scope(ws, rows),
    )
    assert apply_ops(rows, ops).milestones["M001"].validation is None
