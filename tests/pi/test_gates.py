"""The gate registry and how owner units carry their pending gates."""

from __future__ import annotations

from typing import Any

from gsd_langgraph.pi.gates import (
    gates_for_turn,
    pending_gates,
    registry,
    render_gates_to_close,
    seed_slice_gates,
)
from gsd_langgraph.pi.prompts import PromptInputs, build_complete_slice, build_execute_task, gate_child
from gsd_langgraph.pi.state import UnitRequest, apply_ops
from gsd_langgraph.prompts.registry import PromptRegistry


def test_registry_texts_and_owners(prompts: PromptRegistry) -> None:
    gates = {g.id: g for g in registry(prompts)}
    assert gates["Q3"].question == "How can this be exploited?" and gates["Q3"].owner_turn == "gate-evaluate"
    assert (
        gates["Q8"].prompt_section == "Operational Readiness" and gates["Q8"].owner_turn == "complete-slice"
    )
    assert gates["Q5"].guidance.count("\n") == 3
    assert [g.id for g in gates_for_turn(prompts, "validate-milestone")] == ["MV01", "MV02", "MV03", "MV04"]


def test_gates_to_close_block(prompts: PromptRegistry) -> None:
    block = render_gates_to_close(gates_for_turn(prompts, "execute-task"), {"Q5"}, allow_omit=True)
    assert block.startswith("## Gates to Close")
    assert "### Q5 — Failure Modes" in block and "Q6" not in block
    assert (
        "Leave the section empty only if the task has no external dependencies" in block
    )  # sectionModeGuidance
    assert render_gates_to_close(gates_for_turn(prompts, "execute-task"), set(), allow_omit=True) == ""


async def test_owner_prompts_carry_pending_gates(ws: Any, rows_with: Any, prompts: PromptRegistry) -> None:
    rows = rows_with(tasks=1)
    rows = apply_ops(rows, seed_slice_gates(rows, "M001", "S01", ["T01"], {}))
    unit = UnitRequest(
        unit_type="execute-task", unit_id="M001/S01/T01", milestone="M001", slice="S01", task="T01"
    )
    from gsd_langgraph.config import PiConfig

    prompt = await build_execute_task(
        PromptInputs(rows=rows, unit=unit, prompts=prompts, config=PiConfig(), workspace=ws)
    )
    assert "### Q5 — Failure Modes" in prompt and "### Q7 — Negative Tests" in prompt and "Q8" not in prompt
    unit = UnitRequest(unit_type="complete-slice", unit_id="M001/S01", milestone="M001", slice="S01")
    done = apply_ops(
        rows, [{"op": "patch", "table": "tasks", "key": "M001/S01/T01", "fields": {"status": "complete"}}]
    )
    prompt = await build_complete_slice(
        PromptInputs(rows=done, unit=unit, prompts=prompts, config=PiConfig(), workspace=ws)
    )
    assert "### Q8 — Operational Readiness" in prompt
    gate_prompt = gate_child(
        PromptInputs(rows=rows, unit=unit, prompts=prompts, config=PiConfig(), workspace=ws), "Q3"
    )
    assert (
        "You are evaluating quality gate **Q3** for slice S01" in gate_prompt
        and '`gateId`: "Q3"' in gate_prompt
    )
    assert [g.gate_id for g in pending_gates(rows, "M001", "S01", "gate-evaluate")] == ["Q3", "Q4"]
