"""Unit prompts filled as auto-prompts.ts fills them; conversational units; fan-out units by Send."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from gsd_langgraph.config import PiConfig
from gsd_langgraph.pi.agent import unit_system_prompt
from gsd_langgraph.pi.prompts import (
    BUILDERS,
    PromptInputs,
    build_discuss,
    build_discuss_headless,
    build_prompt,
    build_validate_milestone,
    workflow_dispatch,
)
from gsd_langgraph.pi.state import Gate, PiRows, UnitRequest, apply_ops, gate_key, patch, put
from gsd_langgraph.pi.units import UNIT_TYPES, build_unit_graph
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.skills import SkillCatalog, package_skills
from gsd_langgraph.testing import run_until_interrupt, says, tool_call


def _unit(unit_type: str) -> UnitRequest:
    return UnitRequest(
        unit_type=unit_type,
        unit_id="M001/S01/T01",
        milestone="M001",
        slice="S01",
        task="T01",
        params={"completed_slice": "S01"},
    )


@pytest.mark.parametrize("unit_type", [*sorted(BUILDERS), "refine-slice"])
async def test_every_unit_prompt_renders(
    unit_type: str, ws: Any, rows_with: Any, prompts: PromptRegistry
) -> None:
    rows = rows_with(tasks=1, task_done=[unit_type in ("complete-slice", "reassess-roadmap")])
    rows = apply_ops(
        rows, [patch("tasks", "M001/S01/T01", recovery={"action": "replan", "reason": "bad plan"})]
    )
    config = PiConfig.from_mapping({"language": "French"})
    inp = PromptInputs(
        rows=rows,
        unit=_unit(unit_type),
        prompts=prompts,
        config=config,
        workspace=ws,
        catalog=SkillCatalog(tuple(package_skills(prompts))),
    )
    prompt = await build_prompt(inp, config.language)
    assert prompt.startswith("## Response Language\n\nAlways respond in French")
    head = prompt.split("## Inlined Context")[0].split("{{inlined")[0][:600]
    assert "{{" not in head, head  # the unit's own placeholders are filled; inlined templates keep theirs


async def test_special_prompts_render(ws: Any, rows_with: Any, prompts: PromptRegistry) -> None:
    rows = rows_with(tasks=1, task_done=[True], slice_done=True)
    inp = PromptInputs(
        rows=rows, unit=_unit("validate-milestone"), prompts=prompts, config=PiConfig(), workspace=ws
    )
    synthesis = await build_validate_milestone(inp, "REPORTS-HERE")
    assert "REPORTS-HERE" in synthesis and "### Step 2 - Synthesize Findings" in synthesis
    assert "Call `subagent` with `tasks: [...]`" not in synthesis  # the dispatch step is the graph's
    assert "### MV01 — Success Criteria Checklist" in synthesis
    headless = await build_discuss_headless(inp, "Build a greeter.")
    assert "Build a greeter." in headless and "Milestone M001 ready." in headless
    wrapped = workflow_dispatch(prompts, await build_discuss(inp))
    assert wrapped.startswith("Read the following GSD workflow protocol excerpt and execute exactly.")
    assert "## GSD Workflow Protocol Excerpt" in wrapped and "## Your Task" in wrapped


async def test_skill_blocks(ws: Any, rows_with: Any, prompts: PromptRegistry) -> None:
    catalog = SkillCatalog(tuple(package_skills(prompts)))
    config = PiConfig.from_mapping({"always_use_skills": ["tdd"]})
    inp = PromptInputs(
        rows=rows_with(tasks=0),
        unit=_unit("plan-slice"),
        prompts=prompts,
        config=config,
        workspace=ws,
        catalog=catalog,
    )
    prompt = await build_prompt(inp)
    assert "<skill_activation>Skill files listed below are read-only activation inputs." in prompt
    assert "Read the skill file at `~/.gsd/agent/skills/tdd/SKILL.md`" in prompt
    system = await unit_system_prompt(prompts, catalog, "plan-slice", ["gsd_plan_slice"])
    assert system.startswith("## GSD - Git Ship Done")
    assert (
        "<available_skills>" in system and "<name>tdd</name>" in system and "<name>lint</name>" not in system
    )
    assert "Use gsd_plan_slice" in system  # the tool's prompt guidelines follow


async def test_conversational_unit_relays_and_ends_on_its_artefact(ws: Any, pictx: Any) -> None:
    rows = apply_ops(PiRows(), [put("milestones", "M001", {"id": "M001", "title": "Hello"})])
    ctx = pictx(
        ws,
        {
            "pi:discuss-milestone": [
                says("I'll write the context now."),
                says("What should M001 greet?"),
                tool_call(
                    "gsd_summary_save",
                    milestone_id="M001",
                    artifact_type="CONTEXT",
                    content="# M001 Context\nGreets the world.",
                ),
                says('"M001 context written."'),
            ]
        },
    )
    graph = build_unit_graph("discuss-milestone", checkpointer=InMemorySaver())
    unit = UnitRequest(unit_type="discuss-milestone", unit_id="M001", milestone="M001")
    run = await run_until_interrupt(
        graph, {"rows": rows, "unit": unit}, ctx, {"discuss-milestone.conversation": "the world"}
    )
    assert run.question_ids == ["discuss-milestone.conversation"]
    assert run.output["rows"].has_artifact("M001", None, "CONTEXT")
    calls = ctx.models.for_role("pi:discuss-milestone").calls
    nudge = calls[1][-1].content  # the empty-turn recovery after an announced intent without a tool call
    assert nudge.startswith("Your last turn announced an action") and nudge.endswith("Retry 1/2.")


async def test_conversational_unit_reports_the_text_of_content_blocks(ws: Any, pictx: Any) -> None:
    rows = apply_ops(PiRows(), [put("milestones", "M001", {"id": "M001", "title": "Hello"})])
    ctx = pictx(
        ws,
        {
            "pi:discuss-milestone": [
                tool_call(
                    "gsd_summary_save",
                    milestone_id="M001",
                    artifact_type="CONTEXT",
                    content="# M001 Context\nGreets the world.",
                ),
                AIMessage(content=[{"type": "text", "text": "M001 context written."}]),
            ]
        },
    )
    graph = build_unit_graph("discuss-milestone", checkpointer=InMemorySaver())
    unit = UnitRequest(unit_type="discuss-milestone", unit_id="M001", milestone="M001")
    run = await run_until_interrupt(graph, {"rows": rows, "unit": unit}, ctx, {})
    assert run.output["unit_outcome"]["text"] == "M001 context written."


async def test_gate_evaluate_fans_out_testers(ws: Any, pictx: Any, rows_with: Any) -> None:
    rows = apply_ops(
        rows_with(tasks=1),
        [
            put("gates", gate_key("M001", "S01", g), Gate(milestone_id="M001", slice_id="S01", gate_id=g))
            for g in ("Q3", "Q4")
        ],
    )
    ctx = pictx(
        ws,
        {
            "pi:tester": [
                tool_call(
                    "gsd_save_gate_result",
                    milestoneId="M001",
                    sliceId="S01",
                    gateId="Q3",
                    verdict="omitted",
                    rationale="no auth",
                ),
                tool_call(
                    "gsd_save_gate_result",
                    milestoneId="M001",
                    sliceId="S01",
                    gateId="Q4",
                    verdict="pass",
                    rationale="ok",
                ),
                says("saved"),
                says("saved"),
            ]
        },
    )
    unit = UnitRequest(
        unit_type="gate-evaluate",
        unit_id="M001/S01/gates+Q3,Q4",
        milestone="M001",
        slice="S01",
        params={"gates": ["Q3", "Q4"]},
    )
    graph = build_unit_graph("gate-evaluate", checkpointer=InMemorySaver())
    seen: list[str] = []
    cfg: Any = {"configurable": {"thread_id": "g"}}
    async for chunk in graph.astream({"rows": rows, "unit": unit}, cfg, context=ctx, stream_mode="tasks"):
        if isinstance(chunk, dict) and "name" in chunk and "input" in chunk:
            seen.append(chunk["name"])
    out = (await graph.aget_state(cfg)).values
    assert seen.count("gate_child") == 2
    assert {g.gate_id: g.verdict for g in out["rows"].slice_gates("M001", "S01")} == {
        "Q3": "omitted",
        "Q4": "pass",
    }


def test_every_unit_compiles() -> None:
    for unit_type in UNIT_TYPES:
        assert build_unit_graph(unit_type) is not None
    with pytest.raises(ValueError):
        build_unit_graph("not-a-unit")


def _slice_of(messages: Any) -> str:
    text = str(messages[-1].content if messages else "")
    first = next((m for m in messages if getattr(m, "type", "") == "human"), None)
    body = str(first.content) if first is not None else text
    return "S01" if "Research Slice S01" in body else "S02"


async def test_parallel_research_retries_once_then_writes_a_blocker(
    ws: Any, pictx: Any, rows_with: Any
) -> None:
    from gsd_langgraph.pi.state import Slice, set_meta

    rows = apply_ops(
        rows_with(tasks=0),
        [
            put("slices", "M001/S02", Slice(milestone_id="M001", id="S02", title="Two")),
            set_meta("slice_order/M001", ["S01", "S02"]),
        ],
    )

    def researcher(messages: Any) -> Any:
        sid = _slice_of(messages)
        if messages[-1].type == "tool" or sid == "S02":
            return says(f"Slice {sid} researched.")
        return tool_call(
            "gsd_summary_save",
            milestone_id="M001",
            slice_id="S01",
            artifact_type="RESEARCH",
            content="# S01 research",
        )

    ctx = pictx(ws, {"pi:research-slice": [researcher] * 5})
    unit = UnitRequest(
        unit_type="parallel-research-slices",
        unit_id="M001/parallel-research",
        milestone="M001",
        params={"slices": ["S01", "S02"]},
    )
    graph = build_unit_graph("parallel-research-slices", checkpointer=InMemorySaver())
    cfg: Any = {"configurable": {"thread_id": "pr"}}
    children = []
    async for chunk in graph.astream({"rows": rows, "unit": unit}, cfg, context=ctx, stream_mode="tasks"):
        if isinstance(chunk, dict) and chunk.get("name") == "research_child" and "input" in chunk:
            children.append(chunk["input"]["child"]["slice"])
    out = (await graph.aget_state(cfg)).values
    assert sorted(children) == ["S01", "S02", "S02"]  # one retry of the failed slice only
    rows_after: PiRows = out["rows"]
    assert rows_after.artifact("M001", "S01", None, "RESEARCH").content == "# S01 research"  # type: ignore[union-attr]
    assert "## BLOCKER" in rows_after.artifact("M001", "S02", None, "RESEARCH").content  # type: ignore[union-attr]


async def test_reactive_execute_sends_keys_and_integrates(ws: Any, pictx: Any, rows_with: Any) -> None:
    rows = rows_with(tasks=2)

    def executor(messages: Any) -> Any:
        human = next(m for m in messages if getattr(m, "type", "") == "human")
        tid = "T01" if 'Execute Task T01 ("' in str(human.content) else "T02"
        if messages[-1].type == "tool":
            return says(f"Task {tid} closeout submitted.")
        return tool_call(
            "gsd_task_complete",
            milestoneId="M001",
            sliceId="S01",
            taskId=tid,
            oneLiner="done",
            narrative="n",
            verification="ok",
        )

    ctx = pictx(ws, {"pi:execute-task": [executor] * 4})
    unit = UnitRequest(
        unit_type="reactive-execute",
        unit_id="M001/S01/reactive+T01,T02",
        milestone="M001",
        slice="S01",
        params={"tasks": ["T01", "T02"]},
    )
    graph = build_unit_graph("reactive-execute", checkpointer=InMemorySaver())
    cfg: Any = {"configurable": {"thread_id": "rx"}}
    payloads = []
    async for chunk in graph.astream({"rows": rows, "unit": unit}, cfg, context=ctx, stream_mode="tasks"):
        if isinstance(chunk, dict) and chunk.get("name") == "reactive_child" and "input" in chunk:
            payloads.append(chunk["input"]["child"])
    assert sorted(p["task"] for p in payloads) == ["T01", "T02"]
    assert all(
        isinstance(p["workspace_key"], str) for p in payloads
    )  # a Send carries a key, never a workspace
    out = (await graph.aget_state(cfg)).values
    assert all(t.done for t in out["rows"].slice_tasks("M001", "S01"))
