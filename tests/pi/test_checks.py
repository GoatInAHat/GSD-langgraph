"""Pre-execution checks, the verification gate, post-execution checks and artifact verification."""

from __future__ import annotations

from typing import Any

from gsd_langgraph.config import PiConfig
from gsd_langgraph.pi.checks import (
    CheckReport,
    CommandOutcome,
    Finding,
    format_failure_context,
    post_execution_checks,
    post_execution_failure_summary,
    pre_execution_checks,
    pre_execution_retry_context,
    verification_gate,
    verify_unit_artifacts,
)
from gsd_langgraph.pi.state import UnitRequest, apply_ops, patch
from gsd_langgraph.prompts.registry import PromptRegistry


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
    assert format_failure_context(PromptRegistry.default(), failed).startswith(
        "## Verification Failures\n\n### ❌ `test -f f1.txt` (exit code 1)\n```stdout\n"
    )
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


def test_failure_context_is_upstreams_format_failure_context(prompts: PromptRegistry) -> None:
    """``formatFailureContext`` (verification-gate.ts:473): stderr when there is any, stdout otherwise, both capped."""
    outcomes = [
        CommandOutcome("true", 0, "fine", ""),
        CommandOutcome(
            'python3 -c "from tasktxt.format import parse"', 1, "", "ModuleNotFoundError: tasktxt\n"
        ),
        CommandOutcome("npm test", 2, "x" * 2_500, "  "),
    ]
    assert format_failure_context(prompts, outcomes) == (
        "## Verification Failures\n\n"
        '### ❌ `python3 -c "from tasktxt.format import parse"` (exit code 1)\n'
        "```stderr\nModuleNotFoundError: tasktxt\n\n```\n\n"
        "### ❌ `npm test` (exit code 2)\n```stdout\n" + "x" * 2_000 + "\n…[truncated]\n```"
    )
    assert format_failure_context(prompts, outcomes[:1]) == ""
    many = [CommandOutcome(f"c{i}", 1, "", "e" * 1_900) for i in range(8)]
    text = format_failure_context(prompts, many)
    assert text.endswith("\n\n…[remaining failures truncated]")
    assert len(text) == 10_000 + len("\n\n…[remaining failures truncated]")


def test_post_and_pre_execution_contexts_are_upstreams(prompts: PromptRegistry) -> None:
    """``postExecFailureSummary`` (auto-verification.ts:1233) and ``formatPreExecutionRetryContext`` (auto-post-unit.ts:279)."""
    report = CheckReport(
        [
            Finding("expected-output", "`a.ts` was not created", "T01", blocking=False),
            Finding("import-resolution", "`b.ts` imports `./c`, which does not resolve\nmore", "T02"),
        ]
    )
    assert post_execution_failure_summary(prompts, report) == (
        "[import-resolution] T02: `b.ts` imports `./c`, which does not resolve\nmore"
    )
    assert post_execution_failure_summary(prompts, CheckReport()) == ""
    assert pre_execution_retry_context(prompts, "plan-slice", "M001/S01", report) == (
        "Pre-execution checks failed after plan-slice M001/S01: status=fail; 1 blocking issue detected\n"
        "Findings:\n"
        "- [import-resolution] T02: `b.ts` imports `./c`, which does not resolve"
    )
    two = CheckReport([Finding("file-path", "x", ""), Finding("verify-command", "", "T03")])
    assert pre_execution_retry_context(prompts, "refine-slice", "M001/S02", two).splitlines() == [
        "Pre-execution checks failed after refine-slice M001/S02: status=fail; 2 blocking issues detected",
        "Findings:",
        "- [file-path] unknown target: x",
        "- [verify-command] T03: No details provided",
    ]
