"""The gsd_* tools: upstream schemas and normalisers, upstream refusals, row operations, rendered files."""

from __future__ import annotations

from typing import Any

import pytest
from langchain.agents import create_agent

from gsd_langgraph.pi.args import args_model, prepare_save_gate_result, tool_description
from gsd_langgraph.pi.schemas import SCHEMAS
from gsd_langgraph.pi.state import PiRows, apply_ops
from gsd_langgraph.pi.tools import TOOL_NAMES, Refusal, call_tool, gsd_tools
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.testing import ScriptedChatModel, says, tool_call


async def run(name: str, args: dict[str, Any], rows: PiRows, scope: Any, ws: Any) -> PiRows:
    text, ops = await call_tool(name, args, rows, scope(ws, rows))
    assert text
    return apply_ops(rows, ops)


def test_every_schema_has_upstream_descriptions(prompts: PromptRegistry) -> None:
    for name in SCHEMAS:
        assert tool_description(name, prompts)
        model = args_model(name, prompts)
        described = [f for f in model.model_fields.values() if f.description]
        assert described or not model.model_fields, name
    plan = args_model("gsd_plan_milestone", prompts).model_json_schema()
    assert set(plan["required"]) == {"milestoneId", "title", "vision", "slices"}
    assert "Milestone ID (e.g. M001)" in plan["properties"]["milestoneId"]["description"]


def test_save_gate_result_normaliser_matches_upstream() -> None:
    out = prepare_save_gate_result(
        {
            "args": {
                "mid": "M001",
                "slice": "S01",
                "gate": "q3",
                "result": "ok",
                "reason": "fine",
                "details": "none",
            }
        }
    )
    assert out["milestoneId"] == "M001" and out["sliceId"] == "S01" and out["gateId"] == "Q3"
    assert out["verdict"] == "pass" and out["rationale"] == "fine" and out["findings"] == "none"
    assert prepare_save_gate_result({"verdict": "concerns"})["verdict"] == "flag"
    assert prepare_save_gate_result({"verdict": "n/a"})["verdict"] == "omitted"
    assert (
        "gateId" not in prepare_save_gate_result({"gateId": "Q9"})
        or prepare_save_gate_result({"gateId": "Q9"})["gateId"] == "Q9"
    )


def test_plan_milestone_title_normalised(prompts: PromptRegistry) -> None:
    model = args_model("gsd_plan_milestone", prompts)
    args = model.model_validate(
        {
            "milestoneId": "M001",
            "title": "A/B — C",
            "vision": "v",
            "slices": [
                {"sliceId": "S01", "title": "x/y", "risk": "low", "depends": [], "demo": "d", "goal": "g"}
            ],
        }
    )
    data = args.model_dump()
    assert data["title"] == "A-B - C" and data["slices"][0]["title"] == "x-y"


async def test_planning_flow_writes_rows_and_files(ws: Any, scope: Any) -> None:
    rows = PiRows()
    rows = await run(
        "gsd_summary_save",
        {"milestone_id": "M001", "artifact_type": "CONTEXT", "content": "# ctx"},
        rows,
        scope,
        ws,
    )
    assert "M001" in rows.milestones and rows.has_artifact("M001", None, "CONTEXT")
    rows = await run(
        "gsd_plan_milestone",
        {
            "milestoneId": "M001",
            "title": "Hello",
            "vision": "v",
            "slices": [
                {"sliceId": "S01", "title": "One", "risk": "high", "depends": [], "demo": "d1", "goal": "g1"},
                {
                    "sliceId": "S02",
                    "title": "Two",
                    "risk": "low",
                    "depends": ["S01"],
                    "demo": "d2",
                    "goal": "g2",
                },
            ],
        },
        rows,
        scope,
        ws,
    )
    assert [s.id for s in rows.milestone_slices("M001")] == ["S01", "S02"]
    rows = await run(
        "gsd_plan_slice", {"milestoneId": "M001", "sliceId": "S01", "goal": "g1"}, rows, scope, ws
    )
    rows = await run(
        "gsd_plan_task",
        {
            "milestoneId": "M001",
            "sliceId": "S01",
            "taskId": "T01",
            "title": "t",
            "description": "d",
            "estimate": "5m",
            "files": ["a.txt"],
            "verify": "test -f a.txt",
            "inputs": [],
            "expectedOutput": ["a.txt"],
            "requiredWorkflowTools": [],
        },
        rows,
        scope,
        ws,
    )
    assert [t.id for t in rows.slice_tasks("M001", "S01")] == ["T01"]
    gate_ids = sorted(g.gate_id for g in rows.slice_gates("M001", "S01"))
    assert gate_ids == ["Q3", "Q4", "Q5", "Q6", "Q7", "Q8"]
    from gsd_langgraph.pi.render import write_projection

    await write_projection(ws, None, rows)
    roadmap = await ws.read_text(".gsd/milestones/M001/M001-ROADMAP.md")
    assert "- [ ] **S01: One** `risk:high` `depends:[]`" in roadmap
    assert "- [ ] **S02: Two** `risk:low` `depends:[S01]`" in roadmap
    plan = await ws.read_text(".gsd/milestones/M001/slices/S01/S01-PLAN.md")
    assert "- [ ] **T01**: t _(5m)_" in plan and "<tasks>" in plan


async def test_refusals_are_upstreams(ws: Any, scope: Any, rows_with: Any) -> None:
    rows = rows_with(tasks=2, task_done=[True, False])
    with pytest.raises(Refusal, match="cannot remove completed task T01"):
        await call_tool(
            "gsd_plan_slice",
            {
                "milestoneId": "M001",
                "sliceId": "S01",
                "goal": "g",
                "tasks": [
                    {
                        "taskId": "T02",
                        "title": "t",
                        "description": "d",
                        "estimate": "1m",
                        "files": [],
                        "verify": "true",
                        "inputs": [],
                        "expectedOutput": [],
                        "requiredWorkflowTools": [],
                    }
                ],
            },
            rows,
            scope(ws, rows),
        )
    with pytest.raises(Refusal, match="verification is required unless verificationEvidence is provided"):
        await call_tool(
            "gsd_task_complete",
            {"milestoneId": "M001", "sliceId": "S01", "taskId": "T02", "oneLiner": "x", "narrative": "y"},
            rows,
            scope(ws, rows),
        )
    with pytest.raises(Refusal, match="milestone not found: M009"):
        await call_tool(
            "gsd_plan_slice", {"milestoneId": "M009", "sliceId": "S01", "goal": "g"}, rows, scope(ws, rows)
        )
    with pytest.raises(Refusal, match="Cannot save REQUIREMENTS artifact"):
        await call_tool(
            "gsd_summary_save", {"artifact_type": "REQUIREMENTS", "content": "x"}, rows, scope(ws, rows)
        )
    with pytest.raises(Refusal, match="owned by execute-task"):
        await call_tool(
            "gsd_save_gate_result",
            {"milestoneId": "M001", "sliceId": "S01", "gateId": "Q5", "verdict": "pass", "rationale": "r"},
            rows,
            scope(ws, rows),
        )


async def test_task_complete_closes_its_gates(ws: Any, scope: Any, rows_with: Any) -> None:
    rows = rows_with(tasks=1)
    rows = await run(
        "gsd_plan_slice", {"milestoneId": "M001", "sliceId": "S01", "goal": "g"}, rows, scope, ws
    )
    from gsd_langgraph.pi.gates import seed_task_gates

    rows = apply_ops(rows, seed_task_gates(rows, "M001", "S01", "T01"))
    rows = await run(
        "gsd_task_complete",
        {
            "milestoneId": "M001",
            "sliceId": "S01",
            "taskId": "T01",
            "oneLiner": "made f1",
            "narrative": "n",
            "verification": "test -f f1.txt",
            "failureModes": "disk full",
        },
        rows,
        scope,
        ws,
    )
    gates = {g.gate_id: g for g in rows.slice_gates("M001", "S01") if g.task_id == "T01"}
    assert (
        gates["Q5"].verdict == "pass"
        and gates["Q6"].verdict == "omitted"
        and gates["Q7"].verdict == "omitted"
    )
    assert gates["Q5"].rationale == "Failure Modes section populated in task summary"
    assert gates["Q5"].findings == "disk full"
    assert gates["Q6"].rationale == "Load Profile section left empty — recorded as omitted"
    assert gates["Q6"].findings == ""
    assert rows.tasks["M001/S01/T01"].done and "made f1" in rows.tasks["M001/S01/T01"].full_summary_md


async def test_slice_complete_renders_the_summary_and_uat_and_closes_q8(
    ws: Any, scope: Any, rows_with: Any
) -> None:
    """``renderSliceSummaryMarkdown``/``renderUatMarkdown`` at the call's time; Q8 closed by ``closureEvidence``."""
    from gsd_langgraph.pi.gates import seed_slice_gates

    rows = rows_with(tasks=1, task_done=[True])
    rows = apply_ops(rows, seed_slice_gates(rows, "M001", "S01", [], {"task_gates": False}))
    text, ops = await call_tool(
        "gsd_slice_complete",
        {
            "milestoneId": "M001",
            "sliceId": "S01",
            "sliceTitle": "Greeter",
            "oneLiner": "prints hi",
            "narrative": "built it",
            "verification": "ran it",
            "uatContent": "## UAT Type\n\nartifact-driven",
        },
        rows,
        scope(ws, rows, now=lambda: "2026-03-04T05:06:07.890Z"),
    )
    assert text == "Completed slice S01 (M001)."
    rows = apply_ops(rows, ops)
    slice_ = rows.slices["M001/S01"]
    assert slice_.completed_at == "2026-03-04T05:06:07.890Z"
    assert "\ncompleted_at: 2026-03-04T05:06:07.890Z\n" in slice_.full_summary_md
    assert "## Operational Readiness\n\nNone.\n" in slice_.full_summary_md
    assert slice_.full_uat_md == (
        "# S01: Greeter — UAT\n\n**Milestone:** M001\n**Written:** 2026-03-04T05:06:07.890Z\n\n"
        "## UAT Type\n\nartifact-driven\n"
    )
    q8 = rows.gates["M001/S01/Q8"]
    assert (q8.status, q8.verdict, q8.findings) == ("complete", "pass", "None.")
    assert q8.rationale == "Operational Readiness evidence found in durable artifact"


async def test_validate_milestone_records_upstreams_validation_gates(
    ws: Any, scope: Any, rows_with: Any
) -> None:
    """``insertMilestoneValidationGates``: every MV gate takes the run's verdict, pass or flag."""
    rows = rows_with(tasks=1, task_done=[True], slice_done=True)
    args = {
        "milestoneId": "M001",
        "verdict": "needs-attention",
        "remediationRound": 0,
        "successCriteriaChecklist": "- [x] hi printed",
        "sliceDeliveryAudit": "S01 delivered",
        "crossSliceIntegration": "n/a",
        "requirementCoverage": "none",
        "verdictRationale": "minor gaps",
    }
    flagged = await run("gsd_validate_milestone", args, rows, scope, ws)
    mv = [g for g in flagged.gates.values() if g.gate_id.startswith("MV")]
    assert [g.gate_id for g in mv] == ["MV01", "MV02", "MV03", "MV04"]
    assert all(g.verdict == "flag" and g.findings == "" for g in mv)
    assert mv[0].rationale == "Success Criteria Checklist — milestone validation verdict: needs-attention"
    passed = await run("gsd_validate_milestone", {**args, "verdict": "pass"}, rows, scope, ws)
    assert {g.verdict for g in passed.gates.values() if g.gate_id.startswith("MV")} == {"pass"}


async def test_tools_in_an_agent_carry_row_ops(ws: Any, scope: Any) -> None:
    tools = gsd_tools(["gsd_summary_save", "gsd_save_gate_result", "gsd_milestone_status"], scope(ws))
    model = ScriptedChatModel(
        script=[
            tool_call("gsd_summary_save", milestone_id="M001", artifact_type="CONTEXT", content="ctx"),
            tool_call("gsd_milestone_status", milestoneId="M001"),
            tool_call("gsd_save_gate_result", mid="M001", slice="S01", gate="q3", result="ok", reason="fine"),
            says("done"),
        ]
    )
    agent: Any = create_agent(model, tools)
    out = await agent.ainvoke({"messages": [("user", "go")]})
    from gsd_langgraph.pi.state import ops_from_messages

    rows = apply_ops(PiRows(), ops_from_messages(out["messages"]))
    assert rows.has_artifact("M001", None, "CONTEXT")
    assert rows.gates["M001/S01/Q3"].verdict == "pass"
    status = next(m for m in out["messages"] if getattr(m, "name", "") == "gsd_milestone_status")
    assert '"id": "M001"' in status.content  # the status tool saw the row written earlier in the run
    assert (ws.root / ".gsd/milestones/M001/M001-CONTEXT.md").read_text().startswith("ctx")


def test_tool_names_cover_the_carried_prompts() -> None:
    for name in (
        "gsd_summary_save",
        "gsd_plan_milestone",
        "gsd_plan_slice",
        "gsd_plan_task",
        "gsd_task_complete",
        "gsd_slice_complete",
        "gsd_task_reopen",
        "gsd_replan_slice",
        "gsd_replan_task",
        "gsd_reassess_roadmap",
        "gsd_validate_milestone",
        "gsd_complete_milestone",
        "gsd_save_gate_result",
        "gsd_uat_result_save",
        "gsd_milestone_status",
        "gsd_milestone_generate_id",
        "gsd_milestone_set_dependencies",
        "gsd_checkpoint_save",
        "gsd_capture_resolve",
        "gsd_exec",
        "gsd_uat_exec",
        "memory_query",
        "capture_thought",
        "gsd_research_decision_save",
        "gsd_decision_save",
        "gsd_requirement_save",
        "gsd_requirement_update",
    ):
        assert name in TOOL_NAMES


async def test_reassess_after_remediation_clears_validation(ws: Any, scope: Any, rows_with: Any) -> None:
    rows = rows_with(tasks=1, task_done=[True], slice_done=True)
    from gsd_langgraph.pi.state import patch

    rows = apply_ops(rows, [patch("milestones", "M001", validation={"verdict": "needs-remediation"})])
    rows = await run(
        "gsd_reassess_roadmap",
        {
            "milestoneId": "M001",
            "completedSliceId": "S01",
            "verdict": "roadmap-adjusted",
            "assessment": "add a fix",
            "sliceChanges": {
                "modified": [],
                "removed": [],
                "added": [
                    {"sliceId": "S02", "title": "Fix", "risk": "low", "depends": ["S01"], "demo": "fixed"}
                ],
            },
        },
        rows,
        scope,
        ws,
    )
    assert rows.milestones["M001"].validation is None and rows.milestones["M001"].remediation_rounds == 1
    assert [s.id for s in rows.milestone_slices("M001")] == ["S01", "S02"]


def test_the_model_sees_every_field_of_upstreams_schema_under_its_name() -> None:
    from langchain_core.utils.function_calling import convert_to_openai_tool

    from gsd_langgraph import LocalWorkspace, PromptRegistry
    from gsd_langgraph.config import PiConfig
    from gsd_langgraph.pi.schemas import SCHEMAS
    from gsd_langgraph.pi.state import PiRows
    from gsd_langgraph.pi.tools import ToolScope, gsd_tools

    scope = ToolScope(
        workspace=LocalWorkspace("."), prompts=PromptRegistry.default(), config=PiConfig(), base_rows=PiRows()
    )
    for tool in gsd_tools(list(SCHEMAS), scope):
        params = convert_to_openai_tool(tool)["function"]["parameters"]
        schema = SCHEMAS[tool.name]
        assert set(params.get("properties", {})) == set(schema.get("properties", {})), tool.name
        assert set(params.get("required", [])) == set(schema.get("required", [])), tool.name


async def test_upstreams_runtime_argument_reaches_gsd_exec(tmp_path) -> None:
    from langchain_core.messages import AIMessage
    from langgraph.graph import START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode

    from gsd_langgraph import LocalWorkspace, PromptRegistry
    from gsd_langgraph.config import PiConfig
    from gsd_langgraph.pi.state import PiRows
    from gsd_langgraph.pi.tools import ToolScope, gsd_tools

    scope = ToolScope(
        workspace=LocalWorkspace(tmp_path),
        prompts=PromptRegistry.default(),
        config=PiConfig(),
        base_rows=PiRows(),
    )
    tools = gsd_tools(["gsd_exec", "gsd_requirement_save"], scope)
    builder = StateGraph(MessagesState)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "tools")
    calls = [
        {"name": "gsd_exec", "args": {"purpose": "probe", "script": "echo hi", "runtime": "bash"}, "id": "1"},
        {
            "name": "gsd_requirement_save",
            "args": {"class": "core-capability", "description": "d", "why": "w", "source": "spec"},
            "id": "2",
        },
    ]
    out = await builder.compile().ainvoke({"messages": [AIMessage("", tool_calls=calls)]})
    results = {m.tool_call_id: m for m in out["messages"][1:]}
    assert results["1"].status != "error" and "hi" in str(results["1"].content), results["1"]
    assert results["2"].status != "error", results["2"]
    assert results["2"].artifact["gsd_row_ops"][0]["row"]["class"] == "core-capability"
