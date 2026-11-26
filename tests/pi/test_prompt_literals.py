"""The gsd-pi prompt assembly writes no text of its own: every heading and sentence is an upstream literal.

The builders render upstream's string literals from ``prompts/data/pi/builders.toml`` (each carried
verbatim with its file and line, ``prompts/pi-builders.toml``).  These tests fail when a builder emits
a heading or sentence that is not one of them, and check the blocks that an earlier version had
paraphrased against upstream's wording.
"""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path
from typing import Any

import pytest

from gsd_langgraph.config import PiConfig
from gsd_langgraph.pi import prompts as builders
from gsd_langgraph.pi.literals import lit, render_literal
from gsd_langgraph.pi.prompts import PromptInputs, build_prompt, build_validate_milestone
from gsd_langgraph.pi.state import (
    Checkpoint,
    Override,
    PiRows,
    ReworkFinding,
    TaskRecovery,
    UnitRequest,
    apply_ops,
    patch,
    put,
)
from gsd_langgraph.prompts import PromptRegistry

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "gsd_langgraph" / "pi"
WORDS = re.compile(r"[A-Za-z]{2,}\s+[A-Za-z]{2,}")
# Calls whose string arguments are keys, patterns or search needles, never emitted text.
KEY_CALLS = {
    "lit",
    "t",
    "data",
    "text",
    "find",
    "rfind",
    "extract_section",
    "extract_markdown_section",
    "get",
}
# Search needles and regex patterns that are matched against text, never emitted.
NEEDLES = {"### Output Template:", "### Task Summary:", "### Output Template: Slice Summary"}


def _emitted_constants(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    skip: set[int] = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (
            isinstance(body, list)
            and body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
        ):
            skip.add(id(body[0].value))  # docstrings
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            skip.add(id(node.value))  # attribute docstrings
        if isinstance(node, ast.Raise):
            skip.update(id(n) for n in ast.walk(node))  # error messages are not prompt text
        if isinstance(node, ast.Call):
            func = node.func
            name = (
                func.attr
                if isinstance(func, ast.Attribute)
                else func.id
                if isinstance(func, ast.Name)
                else ""
            )
            owner = (
                func.value.id if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) else ""
            )
            if name in KEY_CALLS or owner == "re":
                for arg in [*node.args, *(k.value for k in node.keywords)]:
                    skip.update(id(n) for n in ast.walk(arg) if isinstance(n, ast.Constant))
    out = []
    for node in ast.walk(tree):
        emitted = isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip
        if (
            emitted
            and WORDS.search(node.value)
            and node.value not in NEEDLES
            and not node.value.startswith("^")
        ):
            out.append((node.lineno, node.value))
    return out


@pytest.mark.parametrize("module", ["prompts.py", "agent.py"])
def test_the_builders_write_no_text_of_their_own(module: str) -> None:
    found = _emitted_constants(SRC / module)
    assert not found, f"text in {module} that is not an upstream literal: {found[:10]}"


def test_the_gate_renderers_write_no_text_of_their_own() -> None:
    tree = ast.parse((SRC / "gates.py").read_text(encoding="utf-8"))
    renderers = {"render_gates_to_close", "gate_child_prompt", "section_mode_guidance"}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in renderers:
            body = node.body[1:]  # without the docstring
            texts = [
                n.value
                for stmt in body
                for n in ast.walk(stmt)
                if isinstance(n, ast.Constant) and isinstance(n.value, str) and WORDS.search(n.value)
            ]
            texts = [t for t in texts if not t.startswith("Return verdict")]  # the pattern upstream rewrites
            assert not texts, (node.name, texts)


def test_every_literal_names_its_upstream_line() -> None:
    manifest = tomllib.loads((ROOT / "prompts" / "pi-builders.toml").read_text(encoding="utf-8"))
    upstream = ROOT / "upstream"
    for entry in manifest["x1"]:
        lines = (upstream / entry["source"]).read_text(encoding="utf-8").splitlines()
        span = "\n".join(lines[entry["line"] - 1 : entry["end_line"]])
        for part in entry["parts"]:
            assert part in span, (entry["key"], part[:60])


def test_render_literal_fills_placeholders_in_order_and_resolves_escapes() -> None:
    raw = "### ${label}\\nSource: \\`${narrative.relPath}\\`\\n\\n${narrative.content.trim()}"
    assert render_literal(raw, ("L", "a/b.md", "body")) == "### L\nSource: `a/b.md`\n\nbody"
    with pytest.raises(ValueError):
        render_literal(raw, ("only one",))
    nested = '${s.blocker ? "yes" : "no"} and ${`x${y}`}'
    assert render_literal(nested, ("A", "B")) == "A and B"


# -- the blocks that had been paraphrased ------------------------------------------------------------------------
@pytest.fixture
def prompts() -> PromptRegistry:
    return PromptRegistry.default()


def _inputs(rows: PiRows, unit: UnitRequest, prompts: PromptRegistry, ws: Any, **config: Any) -> PromptInputs:
    return PromptInputs(
        rows=rows,
        unit=unit,
        prompts=prompts,
        config=PiConfig.from_mapping(config),
        workspace=ws,
        gsd_tools=("gsd_task_complete", "gsd_exec", "gsd_exec_search", "gsd_resume"),
    )


def _task_unit() -> UnitRequest:
    return UnitRequest(
        unit_type="execute-task", unit_id="M001/S01/T01", milestone="M001", slice="S01", task="T01"
    )


async def test_execute_task_carries_upstreams_blocks(
    ws: Any, rows_with: Any, prompts: PromptRegistry
) -> None:
    rows = rows_with(tasks=1)
    recovery = TaskRecovery(
        action="continue",
        recovery_action_id="RA-1",
        attempt_id="A-1",
        result_id="R-1",
        failure_kind="verification",
        summary="tests failed",
        rationale="flaky fixture",
        resume_authorized=True,
        evidence={"exit": 1},
    )
    rows = apply_ops(
        rows,
        [
            patch(
                "tasks",
                "M001/S01/T01",
                recovery=recovery.model_dump(),
                reopen_reason="the full suite fails in test_x",
                rework_findings=[
                    ReworkFinding(
                        finding_id="F1",
                        severity="high",
                        description="leaks a handle",
                        required_fix="close it",
                        verification_commands=["pytest -k x"],
                    ).model_dump()
                ],
            ),
            put(
                "overrides",
                "OVR-001",
                Override(
                    id="OVR-001", content="use sqlite", issued_at="2026-01-01", applied_at="execute-task"
                ),
            ),
            put(
                "checkpoints",
                "M001/S01/T01#1",
                Checkpoint(
                    milestone_id="M001",
                    slice_id="S01",
                    task_id="T01",
                    kind="progress",
                    confirmed_context="half done",
                    next_action="finish",
                    created_at="2026-01-02",
                ),
            ),
        ],
    )
    prompt = await build_prompt(_inputs(rows, _task_unit(), prompts, ws))
    assert lit(prompts, "overrides.heading") in prompt and lit(prompts, "overrides.rule") in prompt
    assert "1. **use sqlite**\n   _Issued: 2026-01-01 during execute-task_" in prompt
    assert "## Durable Task Recovery" in prompt and lit(prompts, "recovery.contract.continue") in prompt
    assert "**Repair summary:**" in prompt and "### Authorized Resume Evidence" in prompt
    assert "## Reopened — Reason (from T01)" in prompt and lit(prompts, "reopen.rule") in prompt
    assert "## Blocking Rework Findings (non-optional)" in prompt and "  - `pytest -k x`" in prompt
    assert "## Resume State\nSource: Work Checkpoint of M001/S01/T01 saved 2026-01-02 (progress)" in prompt
    assert "## Tool Surface" in prompt and lit(prompts, "surface.unit.execute-task") in prompt
    assert "## Context Mode" in prompt and "Lane: **execution lane**." in prompt
    # the order of upstream's phaseAnchorSection: rework, reopen, recovery
    assert (
        prompt.index("## Blocking Rework")
        < prompt.index("## Reopened")
        < prompt.index("## Durable Task Recovery")
    )


async def test_resume_state_without_a_checkpoint(ws: Any, rows_with: Any, prompts: PromptRegistry) -> None:
    prompt = await build_prompt(_inputs(rows_with(tasks=1), _task_unit(), prompts, ws))
    assert (
        "## Resume State\n- No Work Checkpoint saved for this task. Start from the top of the task plan."
        in prompt
    )


async def test_replan_task_renders_the_recovery_block(
    ws: Any, rows_with: Any, prompts: PromptRegistry
) -> None:
    rows = apply_ops(
        rows_with(tasks=1),
        [patch("tasks", "M001/S01/T01", recovery={"action": "replan", "summary": "bad plan"})],
    )
    unit = UnitRequest(
        unit_type="replan-task", unit_id="M001/S01/T01", milestone="M001", slice="S01", task="T01"
    )
    prompt = await build_prompt(_inputs(rows, unit, prompts, ws))
    assert "## Durable Task Recovery" in prompt and lit(prompts, "recovery.contract.replan_pending") in prompt
    assert "**Failure:** bad plan" in prompt


async def test_validate_milestone_classes_and_excerpts(
    ws: Any, rows_with: Any, prompts: PromptRegistry
) -> None:
    rows = rows_with(tasks=1, task_done=[True], slice_done=True)
    rows = apply_ops(rows, [patch("milestones", "M001", verification_contract="a | b\nc")])
    unit = UnitRequest(unit_type="validate-milestone", unit_id="M001", milestone="M001")
    prompt = await build_validate_milestone(_inputs(rows, unit, prompts, ws))
    assert lit(prompts, "validate.classes_rule") in prompt
    assert "| Class | Planned Check |\n| --- | --- |\n| Contract | a \\| b c |" in prompt
    assert "### On-demand Validation Artifacts" in prompt
    empty = await build_validate_milestone(_inputs(rows_with(tasks=0), unit, prompts, ws))
    assert "### Verification Classes" not in empty and "No verification classes were planned" not in empty


async def test_complete_milestone_validation_variants(
    ws: Any, rows_with: Any, prompts: PromptRegistry
) -> None:
    rows = rows_with(tasks=1, task_done=[True], slice_done=True)
    unit = UnitRequest(unit_type="complete-milestone", unit_id="M001", milestone="M001")
    none = await build_prompt(_inputs(rows, unit, prompts, ws))
    assert "### No Passing Validation Artifact" in none and "### On-demand Slice Summaries" in none
    receipt = apply_ops(
        rows, [patch("milestones", "M001", validation={"verdict": "pass", "eventId": "EV1", "revision": 2})]
    )
    satisfied = await build_prompt(_inputs(receipt, unit, prompts, ws))
    assert "### Validation Satisfied by Current Database Receipt" in satisfied
    assert "do not delegate fresh reviewer/security/tester audits" in satisfied
    assert "### Milestone Validation\nSource:" in satisfied


async def test_slice_prompts_carry_upstreams_labels_and_scope_blocks(
    ws: Any, rows_with: Any, prompts: PromptRegistry
) -> None:
    rows = apply_ops(rows_with(tasks=0), [patch("slices", "M001/S01", sketch_scope="only the CLI")])
    unit = UnitRequest(unit_type="refine-slice", unit_id="M001/S01", milestone="M001", slice="S01")
    prompt = await build_prompt(_inputs(rows, unit, prompts, ws))
    assert (
        "## Sketch Scope (hard constraint)\n\nonly the CLI\n\n" + lit(prompts, "slice.hard_scope_text")
        in prompt
    )
    plan = UnitRequest(
        unit_type="plan-slice",
        unit_id="M001/S01",
        milestone="M001",
        slice="S01",
        params={"soft_scope": "maybe"},
    )
    soft = await build_prompt(_inputs(rows, plan, prompts, ws))
    assert "## Prior Sketch Scope (soft hint — non-binding)" in soft and "Treat it as context only" in soft
    assert "### Milestone Roadmap" in soft and "\n### Roadmap\n" not in soft
    assert "- Recommended task count for this slice: **2–6 tasks**" in soft


def test_every_builder_module_is_claimed() -> None:
    assert builders.__doc__ and "builders.toml" in builders.__doc__


async def test_the_assessment_excerpt_reads_the_verdict(
    ws: Any, rows_with: Any, prompts: PromptRegistry
) -> None:
    from gsd_langgraph.pi.state import Artifact, artifact_key

    rows = rows_with(tasks=1, task_done=[True], slice_done=True)
    content = "# S01 Assessment\n\n**Verdict:** PASS\n\n3/3 checks passed\n\n## Edge Cases\n\nempty input\n"
    rows = apply_ops(
        rows,
        [
            put(
                "artifacts",
                artifact_key("M001", "S01", None, "ASSESSMENT"),
                Artifact(
                    milestone_id="M001", slice_id="S01", artifact_type="ASSESSMENT", path="x", content=content
                ),
            )
        ],
    )
    unit = UnitRequest(unit_type="validate-milestone", unit_id="M001", milestone="M001")
    prompt = await build_validate_milestone(_inputs(rows, unit, prompts, ws))
    assert "### S01 Assessment (excerpt)" in prompt and "**Verdict:** `PASS`" in prompt
    assert "**Checks:** 3/3 passed" in prompt and "#### Edge cases\nempty input" in prompt
