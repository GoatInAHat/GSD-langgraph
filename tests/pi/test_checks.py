"""Pre-execution checks, the verification gate, post-execution checks and artifact verification."""

from __future__ import annotations

from typing import Any

from gsd_langgraph.config import PiConfig
from gsd_langgraph.pi.checks import (
    post_execution_checks,
    pre_execution_checks,
    verification_failure_context,
    verification_gate,
    verify_unit_artifacts,
)
from gsd_langgraph.pi.state import UnitRequest, apply_ops, patch


async def test_pre_execution_findings(ws: Any, rows_with: Any) -> None:
    rows = rows_with(tasks=2)
    rows = apply_ops(
        rows,
        [
            patch(
                "tasks",
                "M001/S01/T01",
                inputs=["f2.txt"],
                expected_output=["f1.txt", ".gsd/milestones/M001/M001-CONTEXT.md"],
            ),
            patch("tasks", "M001/S01/T02", inputs=["f1.txt", "missing.txt"]),
        ],
    )
    report = await pre_execution_checks(rows, "M001", "S01", ws)
    messages = report.render()
    assert not report.passed
    assert "planning artifact" in messages
    assert "produced only by a later task (T02)" in messages
    assert "`missing.txt` does not exist" in messages
    assert "f1.txt` does not exist" not in messages  # produced by T01 before T02


async def test_clean_plan_passes(ws: Any, rows_with: Any) -> None:
    report = await pre_execution_checks(rows_with(tasks=2), "M001", "S01", ws)
    assert report.passed, report.render()


async def test_verification_gate_and_post_checks(ws: Any, rows_with: Any) -> None:
    rows = rows_with(tasks=1)
    failed = await verification_gate(
        rows, "M001", "S01", "T01", ws, PiConfig.from_mapping({"verification_commands": ["true"]})
    )
    assert [o.exit_code != 0 for o in failed] == [True, False]
    assert "VERIFICATION FAILED" in verification_failure_context(failed)
    await ws.write_text("f1.txt", "import x from './nowhere'\n")
    passed = await verification_gate(rows, "M001", "S01", "T01", ws, PiConfig())
    assert all(o.exit_code == 0 for o in passed)
    post = await post_execution_checks(rows, "M001", "S01", "T01", ws)
    assert not post.passed and "does not resolve" in post.render()
    await ws.write_text("nowhere.ts", "export default 1\n")
    assert (await post_execution_checks(rows, "M001", "S01", "T01", ws)).passed


def test_artifact_verification_includes_owner_gates(rows_with: Any) -> None:
    from gsd_langgraph.pi.gates import seed_task_gates

    rows = rows_with(tasks=1)
    unit = UnitRequest(
        unit_type="execute-task", unit_id="M001/S01/T01", milestone="M001", slice="S01", task="T01"
    )
    assert verify_unit_artifacts(unit, rows) == ["M001/S01/T01 completion (gsd_task_complete)"]
    rows = apply_ops(rows, seed_task_gates(rows, "M001", "S01", "T01"))
    rows = apply_ops(rows, [patch("tasks", "M001/S01/T01", status="complete")])
    missing = verify_unit_artifacts(unit, rows)
    assert missing == ["gate Q5 verdict", "gate Q6 verdict", "gate Q7 verdict"]
