"""The whole auto loop: from a headless specification to a completed milestone; escalation; resume after a crash."""

from __future__ import annotations

from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from gsd_langgraph.config import PiConfig
from gsd_langgraph.pi import build_auto_graph
from gsd_langgraph.pi.state import Milestone, PiRows, Slice, Task, apply_ops, put, set_meta
from gsd_langgraph.serde import serializer
from gsd_langgraph.testing import (
    InjectedCrash,
    ScriptExhausted,
    crash_after,
    run_until_interrupt,
    says,
    tool_call,
)

SPEC = "Build a CLI that writes hello.txt containing 'hi'."
UAT = "# S01 UAT\n\n## UAT Type\n\n- UAT mode: artifact-driven\n\n## Checks\n\n- hello.txt exists\n"


def scripts() -> dict[str, list[Any]]:
    return {
        "pi:discuss-headless": [
            tool_call("gsd_summary_save", artifact_type="PROJECT", content="# Project\n\nA greeter CLI."),
            tool_call(
                "gsd_requirement_save",
                **{
                    "class": "core-capability",
                    "description": "writes hello.txt",
                    "why": "the product",
                    "source": "user",
                    "status": "active",
                },
            ),
            tool_call("gsd_summary_save", artifact_type="REQUIREMENTS", content="# Requirements"),
            tool_call(
                "gsd_summary_save",
                milestone_id="M001",
                artifact_type="CONTEXT",
                content="# M001 Context\n\nGreeter.",
            ),
            tool_call(
                "gsd_plan_milestone",
                milestoneId="M001",
                title="Greeter",
                vision="say hi",
                successCriteria=["hello.txt says hi"],
                slices=[
                    {
                        "sliceId": "S01",
                        "title": "Write hello",
                        "risk": "low",
                        "depends": [],
                        "demo": "hello.txt exists",
                        "goal": "write hello.txt",
                    }
                ],
            ),
            says("Milestone M001 ready."),
        ],
        "pi:plan-slice": [
            tool_call("gsd_plan_slice", milestoneId="M001", sliceId="S01", goal="write hello.txt"),
            tool_call(
                "gsd_plan_task",
                milestoneId="M001",
                sliceId="S01",
                taskId="T01",
                title="Write hello.txt",
                description="Create hello.txt with hi.",
                estimate="5m",
                files=["hello.txt"],
                verify="test -f hello.txt",
                inputs=[],
                expectedOutput=["hello.txt"],
                requiredWorkflowTools=[],
            ),
            says("Slice S01 planned."),
        ],
        "pi:execute-task": [
            tool_call("bash", command="echo hi > hello.txt"),
            tool_call(
                "gsd_task_complete",
                milestoneId="M001",
                sliceId="S01",
                taskId="T01",
                oneLiner="wrote hello.txt",
                narrative="Wrote the file.",
                verification="test -f hello.txt",
            ),
            says("Task T01 closeout submitted."),
        ],
        "pi:complete-slice": [
            tool_call(
                "gsd_slice_complete",
                milestoneId="M001",
                sliceId="S01",
                sliceTitle="Write hello",
                oneLiner="hello works",
                narrative="All good.",
                verification="test -f hello.txt",
                uatContent=UAT,
            ),
            says("Slice S01 closeout submitted."),
        ],
        "pi:reviewer": [
            says("Requirement R001 COVERED. PASS"),
            says("No boundaries. PASS"),
            says("Criteria met. PASS"),
        ],
        "pi:validate-milestone": [
            tool_call(
                "gsd_validate_milestone",
                milestoneId="M001",
                verdict="pass",
                remediationRound=0,
                successCriteriaChecklist="- [x] hello.txt says hi",
                sliceDeliveryAudit="S01 delivered",
                crossSliceIntegration="single slice",
                requirementCoverage="R001 covered",
                verdictRationale="all pass",
            ),
            says("Milestone M001 validation complete — verdict: pass."),
        ],
        "pi:complete-milestone": [
            tool_call(
                "gsd_complete_milestone",
                milestoneId="M001",
                title="Greeter",
                oneLiner="greets",
                narrative="Shipped.",
                verificationPassed=True,
            ),
            says("Milestone M001 closeout submitted."),
        ],
    }


CONFIG = PiConfig.from_mapping({"phases": {"skip_research": True}})


async def test_headless_spec_to_completed_milestone(ws: Any, pictx: Any) -> None:
    ctx = pictx(ws, scripts(), pi_config=CONFIG)
    graph = build_auto_graph(checkpointer=InMemorySaver(serde=serializer()))
    run = await run_until_interrupt(graph, {"spec": SPEC}, ctx, {})
    out = run.output
    assert run.interrupts == []
    assert out["stopped_reason"] == "All milestones complete."
    rows: PiRows = out["rows"]
    m = rows.milestones["M001"]
    assert m.closed and m.validation is not None and m.validation["verdict"] == "pass"
    assert {g.gate_id: g.verdict for g in rows.gates.values() if g.gate_id.startswith("MV")} == {
        "MV01": "pass",
        "MV02": "pass",
        "MV03": "pass",
        "MV04": "pass",
    }
    assert (ws.root / "hello.txt").read_text().strip() == "hi"
    assert (ws.root / ".gsd/milestones/M001/M001-ROADMAP.md").read_text().count("- [x] **S01") == 1
    assert (ws.root / ".gsd/milestones/M001/M001-SUMMARY.md").exists()
    for role, model in ctx.models.roles.items():
        assert model.remaining == 0, role  # every scripted unit ran exactly as scripted
    headless_prompt = ctx.models.for_role("pi:discuss-headless").calls[0][1].content
    assert (
        headless_prompt.startswith("Read the following GSD workflow protocol excerpt")
        and SPEC in headless_prompt
    )


async def test_resume_after_a_crash_repeats_only_the_step_in_flight(ws: Any, pictx: Any) -> None:
    ctx = pictx(ws, scripts(), pi_config=CONFIG)
    executor = ctx.models.for_role("pi:execute-task")
    crash_after(executor, 1)  # the second model call of execute-task raises once
    graph = build_auto_graph(checkpointer=InMemorySaver(serde=serializer()))
    cfg: Any = {"configurable": {"thread_id": "crash"}, "recursion_limit": 10_000}
    with pytest.raises(InjectedCrash):
        await graph.ainvoke({"spec": SPEC}, cfg, context=ctx, durability="sync")
    out = await graph.ainvoke(None, cfg, context=ctx, durability="sync")
    assert out["stopped_reason"] == "All milestones complete."
    for role, model in ctx.models.roles.items():
        assert model.remaining == 0, role
    assert len(ctx.models.for_role("pi:plan-slice").calls) == 3  # no completed unit ran again
    assert len(executor.calls) == 4  # three scripted calls; the crashed call is the only one made twice


async def test_escalation_interrupts_with_the_tasks_options(ws: Any, pictx: Any) -> None:
    rows = apply_ops(
        PiRows(),
        [
            put("milestones", "M001", Milestone(id="M001", title="Greeter")),
            set_meta("milestone_order", ["M001"]),
            put("slices", "M001/S01", Slice(milestone_id="M001", id="S01", title="Write", planned=True)),
            put(
                "tasks",
                "M001/S01/T01",
                Task(
                    milestone_id="M001",
                    slice_id="S01",
                    id="T01",
                    title="a",
                    status="complete",
                    escalation={
                        "question": "Which format?",
                        "pending": True,
                        "recommendation": "json",
                        "options": [
                            {"id": "json", "label": "JSON", "tradeoffs": "simple"},
                            {"id": "yaml", "label": "YAML", "tradeoffs": "readable"},
                        ],
                    },
                ),
            ),
            put(
                "tasks",
                "M001/S01/T02",
                Task(milestone_id="M001", slice_id="S01", id="T02", title="b", verify="true"),
            ),
        ],
    )
    ctx = pictx(ws, {}, pi_config=CONFIG)
    graph = build_auto_graph(checkpointer=InMemorySaver(serde=serializer()))
    cfg: Any = {"configurable": {"thread_id": "esc"}}
    out = await graph.ainvoke({"rows": rows}, cfg, context=ctx, durability="sync")
    payload = out["__interrupt__"][0].value
    assert payload["id"] == "pi.escalation" and payload["text"] == "Which format?"
    assert [o["label"] for o in payload["options"]] == ["JSON", "YAML"] and payload["options"][0][
        "recommended"
    ]
    with pytest.raises(ScriptExhausted):  # after the answer the loop goes on to execute T02 (no script given)
        await graph.ainvoke(Command(resume={"choice": "JSON"}), cfg, context=ctx, durability="sync")
    state = (await graph.aget_state(cfg)).values
    esc = state["rows"].tasks["M001/S01/T01"].escalation
    assert esc["resolved"] and esc["choice"] == "JSON"


async def test_verification_gate_failure_re_dispatches_the_task_with_its_output(ws: Any, pictx: Any) -> None:
    script = scripts()
    complete = script["pi:execute-task"][1]
    script["pi:execute-task"] = [complete, says("Task T01 closeout submitted."), *script["pi:execute-task"]]
    ctx = pictx(ws, script, pi_config=CONFIG)
    graph = build_auto_graph(checkpointer=InMemorySaver(serde=serializer()))
    run = await run_until_interrupt(graph, {"spec": SPEC}, ctx, {})
    assert run.output["stopped_reason"] == "All milestones complete."
    executor = ctx.models.for_role("pi:execute-task")
    retry_prompt = str(executor.calls[2][1].content)
    assert retry_prompt.startswith(
        "**VERIFICATION FAILED — AUTO-FIX ATTEMPT 1**\n\nThe verification gate ran after your previous attempt "
        "and found failures. Fix these issues before completing the task. If the failing check itself is defective"
    )
    assert "call `gsd_task_complete` with `blockerDiscovered: true`" in retry_prompt
    assert (
        "\n\n## Verification Failures\n\n### ❌ `test -f hello.txt` (exit code 1)\n```stdout\n"
        in retry_prompt
    )
    assert "\n```\n\n---\n\n" in retry_prompt
    assert "The orchestrator has assembled these inputs for you:" not in retry_prompt
