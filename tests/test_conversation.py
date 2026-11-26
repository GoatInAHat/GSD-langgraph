"""The conversation loop: relay of plain-text turns, ends, bounded recoveries, resume."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from gsd_langgraph import AgentSpec, GSDContext, Recovery
from gsd_langgraph.agents import conversation_graph
from gsd_langgraph.testing import returns, run_until_interrupt, says, write_file

TALKER = "---\nname: gsd-talker\ntools: Read, Write\n---\nTalk with the person.\n"
SPEC = AgentSpec(role="core/agents/gsd-talker")

# The shape of gsd-pi's recoveries (guided-unit-completion.ts), with test messages.
READY_PHRASE_RE = re.compile(r"\bMilestone\s+M\d{3}[A-Z0-9-]*\s+ready\.?", re.IGNORECASE)
COMMIT_INTENT_RE = re.compile(
    r"\b(?:I['’]ll|I will|Next,? I['’]ll|Now I['’]ll|Let me|I['’]m going to|I am going to)\s+(?:now\s+)?"
    r"(?:write|create|call|invoke|update|add|run|execute|generate|produce|emit|compose|implement|save|apply|commit)\b",
    re.IGNORECASE,
)


async def artefacts_exist(state: Mapping[str, Any], ctx: GSDContext) -> bool:
    return await ctx.workspace.exists("M001-CONTEXT.md")


async def ready_without_files(state: Mapping[str, Any], runtime: Any, attempt: int) -> str | None:
    if not READY_PHRASE_RE.search(state.get("last_text", "")):
        return None
    if await runtime.context.workspace.exists("M001-CONTEXT.md"):
        return None
    return f"READY REJECTED retry {attempt}/2"


async def empty_intent(state: Mapping[str, Any], runtime: Any, attempt: int) -> str | None:
    text = state.get("last_text", "").strip()
    if not state.get("system_started") or not text or READY_PHRASE_RE.search(text):
        return None
    if re.search(r"\?(?:\s|$)", text) or not COMMIT_INTENT_RE.search(text):
        return None
    return f"EMPTY TURN retry {attempt}/2"


RECOVERIES = (
    Recovery(
        name="ready",
        check=ready_without_files,
        cap=2,
        on_exhausted="stop",
        stop_message="ready without files",
    ),
    Recovery(name="empty", check=empty_intent, cap=2, on_exhausted="relay", reset_on_tool_use=True),
)


def graph(result: Any = None, **kw: Any) -> Any:
    spec = AgentSpec(role="core/agents/gsd-talker", result=result)
    return conversation_graph(spec, checkpointer=InMemorySaver(), **kw)


class Finished(BaseModel):
    summary: str


async def test_plain_text_turn_is_relayed_and_the_answer_continues_the_history(make_ctx: Any) -> None:
    script = {
        "gsd-talker": [
            says("What are we building?"),
            says("And who uses it?"),
            returns(Finished(summary="a CLI for photographers")),
        ]
    }
    ctx = make_ctx(script, prompts={"core/agents/gsd-talker": TALKER})
    run = await run_until_interrupt(
        graph(Finished),
        {"task": "Start questioning."},
        ctx,
        answers=lambda q: {"text": f"answer to turn {q['data']['turn']}"},
    )
    assert [p["text"] for p in run.interrupts] == ["What are we building?", "And who uses it?"]
    assert all(p["id"] == "gsd-talker.conversation" and p["free_text"] for p in run.interrupts)
    assert run.output["status"] == "complete"
    assert run.output["result"] == Finished(summary="a CLI for photographers")
    model = ctx.models.roles["gsd-talker"]
    last = model.calls[-1]
    human = [m.content for m in last if isinstance(m, HumanMessage)]
    assert human == ["Start questioning.", "answer to turn 1", "answer to turn 2"]
    assert [a.by for a in run.output["answers"]] == ["person", "person"]


async def test_done_check_ends_the_loop(make_ctx: Any) -> None:
    script = {"gsd-talker": [says("Shall I write it?"), write_file("M001-CONTEXT.md", "ctx")]}
    script["gsd-talker"].append(says("Milestone M001 ready."))
    ctx = make_ctx(script, prompts={"core/agents/gsd-talker": TALKER})
    run = await run_until_interrupt(
        graph(done=artefacts_exist, recoveries=RECOVERIES),
        {"task": "Discuss."},
        ctx,
        answers={"gsd-talker.conversation": "yes"},
    )
    assert run.output["status"] == "done"
    assert len(run.interrupts) == 1


async def test_ready_phrase_recovery_fires_before_artefacts_and_stops_after_two(make_ctx: Any) -> None:
    script = {
        "gsd-talker": [
            says("Milestone M001 ready."),
            says("Milestone M001 ready."),
            says("Milestone M001 ready."),
        ]
    }
    ctx = make_ctx(script, prompts={"core/agents/gsd-talker": TALKER})
    run = await run_until_interrupt(
        graph(done=artefacts_exist, recoveries=RECOVERIES), {"task": "Discuss."}, ctx
    )
    assert run.interrupts == []
    assert run.output["status"] == "stopped" and run.output["stop_reason"] == "ready without files"
    nudges = [m.content for m in ctx.models.roles["gsd-talker"].calls[-1] if isinstance(m, HumanMessage)]
    assert nudges == ["Discuss.", "READY REJECTED retry 1/2", "READY REJECTED retry 2/2"]


async def test_empty_turn_nudge_only_for_system_started_units_and_capped(make_ctx: Any) -> None:
    intent = "I'll write the requirements now."
    script = {"gsd-talker": [says(intent), says(intent), says(intent), returns(Finished(summary="x"))]}
    ctx = make_ctx(script, prompts={"core/agents/gsd-talker": TALKER})
    run = await run_until_interrupt(
        graph(Finished, recoveries=RECOVERIES),
        {"task": "Go.", "system_started": True},
        ctx,
        answers={"gsd-talker.conversation": "carry on"},
    )
    nudges = [m.content for m in ctx.models.roles["gsd-talker"].calls[-1] if isinstance(m, HumanMessage)]
    assert nudges == ["Go.", "EMPTY TURN retry 1/2", "EMPTY TURN retry 2/2", "carry on"]
    assert len(run.interrupts) == 1 and run.output["status"] == "complete"

    person = {"gsd-talker": [says(intent), returns(Finished(summary="y"))]}
    ctx = make_ctx(person, prompts={"core/agents/gsd-talker": TALKER})
    run = await run_until_interrupt(
        graph(Finished, recoveries=RECOVERIES),
        {"task": "Go."},
        ctx,
        answers={"gsd-talker.conversation": "fine"},
    )
    assert len(run.interrupts) == 1  # a person-started unit is relayed, never nudged


async def test_resume_after_the_answer_runs_no_turn_twice(make_ctx: Any) -> None:
    script = {"gsd-talker": [says("Question one?"), returns(Finished(summary="done"))]}
    ctx = make_ctx(script, prompts={"core/agents/gsd-talker": TALKER})
    g = graph(Finished)
    cfg = {"configurable": {"thread_id": "c"}}
    out = await g.ainvoke({"task": "Go."}, cfg, context=ctx, durability="sync")
    model = ctx.models.roles["gsd-talker"]
    assert len(model.calls) == 1 and out["__interrupt__"]
    from langgraph.types import Command

    out = await g.ainvoke(
        Command(resume={out["__interrupt__"][0].id: "the answer"}), cfg, context=ctx, durability="sync"
    )
    assert out["status"] == "complete" and len(model.calls) == 2 and model.remaining == 0


async def test_turn_limit_bounds_the_loop(make_ctx: Any) -> None:
    script = {"gsd-talker": [says("again?"), says("again?"), says("again?")]}
    ctx = make_ctx(script, prompts={"core/agents/gsd-talker": TALKER})
    run = await run_until_interrupt(
        graph(max_turns=2), {"task": "Go."}, ctx, answers={"gsd-talker.conversation": "yes"}
    )
    assert run.output["status"] == "turn_limit" and run.output["turns"] == 2
