"""Questions: rules, then the policy, then at most one interrupt; the resume value is authoritative."""

from __future__ import annotations

import operator
from collections.abc import Mapping
from typing import Annotated, Any, TypedDict

import pytest
from langchain_core.messages import ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send
from pydantic import BaseModel

from gsd_langgraph import (
    AgentSpec,
    Answer,
    CallablePolicy,
    ChainPolicy,
    GSDContext,
    Option,
    Question,
    RecommendedPolicy,
    StaticPolicy,
)
from gsd_langgraph.agents import add_agent_node
from gsd_langgraph.core.nodes import agent_node, ask_node
from gsd_langgraph.interaction import AnsweredQuestion, InvalidAnswer, read_resume, validate_answer
from gsd_langgraph.testing import returns, run_until_interrupt, tool_calls
from gsd_langgraph.tools.ask import tool_question_id

Q1 = Question(
    id="t.q1", text="Research first?", options=(Option("Research first", recommended=True), Option("Skip"))
)
Q2 = Question(
    id="t.q2", text="Which mode?", options=(Option("Vertical MVP", recommended=True), Option("Horizontal"))
)
STRICT = Question(id="t.strict", text="Pick", options=(Option("A"), Option("B")), free_text=False)


class S(TypedDict, total=False):
    answers: Annotated[list[AnsweredQuestion], operator.add]
    auto: bool
    seen: list[str]


def build(questions: list[Question], rules: tuple[Any, ...] = ()) -> Any:
    def then(state: Mapping[str, Any], qs: list[Question], answers: list[Answer]) -> dict[str, Any]:
        return {"seen": [f"{q.id}={a.value}/{a.by}" for q, a in zip(qs, answers, strict=True)]}

    builder = StateGraph(S, context_schema=GSDContext)
    builder.add_node("ask", ask_node(lambda s, r: questions, rules=rules, then=then))
    builder.add_edge(START, "ask")
    builder.add_edge("ask", END)
    return builder.compile(checkpointer=InMemorySaver())


def auto_rule(question: Question, state: Mapping[str, Any]) -> Answer | None:
    if state.get("auto") and question.id == "t.q1":
        return Answer(choice="Skip")
    return None


async def test_rules_then_policy_then_no_interrupt(make_ctx: Any) -> None:
    consulted: list[str] = []

    async def policy(question: Question, **_: Any) -> Answer | None:
        consulted.append(question.id)
        return Answer(choice="Horizontal")

    ctx = make_ctx(policy=CallablePolicy(policy))
    run = await run_until_interrupt(build([Q1, Q2], rules=(auto_rule,)), {"auto": True}, ctx)
    assert run.interrupts == []
    assert run.output["seen"] == ["t.q1=Skip/rule", "t.q2=Horizontal/policy"]
    assert consulted == ["t.q2"]
    assert [a.by for a in run.output["answers"]] == ["rule", "policy"]


async def test_recommended_policy_takes_upstreams_recommendation(make_ctx: Any) -> None:
    run = await run_until_interrupt(build([Q1, Q2]), {}, make_ctx(policy=RecommendedPolicy()))
    assert run.output["seen"] == ["t.q1=Research first/policy", "t.q2=Vertical MVP/policy"]


async def test_static_and_chain_policies(make_ctx: Any) -> None:
    policy = ChainPolicy([StaticPolicy({"t.q1": "Skip"}), RecommendedPolicy()])
    run = await run_until_interrupt(build([Q1, Q2]), {}, make_ctx(policy=policy))
    assert run.output["seen"] == ["t.q1=Skip/policy", "t.q2=Vertical MVP/policy"]


async def test_one_interrupt_carries_policy_answers_as_proposed(make_ctx: Any) -> None:
    ctx = make_ctx(policy=StaticPolicy({"t.q1": {"choice": "Skip"}}))
    graph = build([Q1, Q2])
    cfg = {"configurable": {"thread_id": "one"}}
    out = await graph.ainvoke({}, cfg, context=ctx)
    [pending] = out["__interrupt__"]
    payload = pending.value
    assert [q["id"] for q in payload["questions"]] == ["t.q1", "t.q2"]
    assert payload["questions"][0]["proposed"] == {"choice": "Skip", "text": None, "by": "policy"}
    assert payload["questions"][1]["proposed"] is None
    out = await graph.ainvoke(
        Command(resume={pending.id: {"t.q1": {"choice": "Research first"}, "t.q2": "Horizontal"}}),
        cfg,
        context=ctx,
    )
    assert out["seen"] == ["t.q1=Research first/person", "t.q2=Horizontal/person"]


async def test_resume_value_wins_over_a_policy_that_changes_its_mind(make_ctx: Any) -> None:
    calls = {"n": 0}

    def fickle(question: Question, **_: Any) -> Answer | None:
        if question.id != "t.q1":
            return None
        calls["n"] += 1
        return Answer(choice="Research first" if calls["n"] == 1 else "Skip")

    run = await run_until_interrupt(
        build([Q1, Q2]), {}, make_ctx(policy=CallablePolicy(fickle)), answers={"t.q2": "Vertical MVP"}
    )
    assert calls["n"] == 2  # consulted again on replay
    assert run.output["seen"] == ["t.q1=Research first/policy", "t.q2=Vertical MVP/person"]


async def test_with_a_store_the_policy_is_consulted_once_per_interrupt(make_ctx: Any) -> None:
    from langgraph.store.memory import InMemoryStore

    calls = {"n": 0}

    def counted(question: Question, **_: Any) -> Answer | None:
        if question.id != "t.q1":
            return None
        calls["n"] += 1
        return Answer(choice="Research first")

    def then(state: Mapping[str, Any], qs: list[Question], answers: list[Answer]) -> dict[str, Any]:
        return {"seen": [f"{q.id}={a.value}/{a.by}" for q, a in zip(qs, answers, strict=True)]}

    builder = StateGraph(S, context_schema=GSDContext)
    builder.add_node("ask", ask_node(lambda s, r: [Q1, Q2], then=then))
    builder.add_edge(START, "ask")
    builder.add_edge("ask", END)
    store = InMemoryStore()
    graph = builder.compile(checkpointer=InMemorySaver(), store=store)
    run = await run_until_interrupt(
        graph, {}, make_ctx(policy=CallablePolicy(counted)), answers={"t.q2": "Vertical MVP"}
    )
    assert calls["n"] == 1  # the replay read the policy's answer from the store
    assert run.output["seen"] == ["t.q1=Research first/policy", "t.q2=Vertical MVP/person"]
    assert await store.asearch(("gsd_langgraph", "policy_answers")) == []  # removed once resumed


async def test_two_parallel_interrupts_resumed_by_id(make_ctx: Any) -> None:
    class P(TypedDict, total=False):
        answers: Annotated[list[AnsweredQuestion], operator.add]
        item: str

    def fan(state: Any) -> list[Send]:
        return [Send("ask", {"item": "a"}), Send("ask", {"item": "b"})]

    builder = StateGraph(P, context_schema=GSDContext)
    builder.add_node("ask", ask_node(lambda s, r: Question(id=f"t.{s['item']}", text=f"about {s['item']}?")))
    builder.add_conditional_edges(START, fan, ["ask"])
    builder.add_edge("ask", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    run = await run_until_interrupt(graph, {}, make_ctx(), answers={"t.a": "yes a", "t.b": "yes b"})
    assert len(run.interrupts) == 2
    assert sorted(a.answer_text or "" for a in run.output["answers"]) == ["yes a", "yes b"]


def test_resume_values_are_validated() -> None:
    assert validate_answer(Q1, "skip") == Answer(choice="Skip")
    assert validate_answer(Q1, "something else") == Answer(text="something else")
    assert validate_answer(Q1, {"choice": "Elsewhere"}) == Answer(text="Elsewhere")
    with pytest.raises(InvalidAnswer):
        validate_answer(STRICT, "C")
    with pytest.raises(InvalidAnswer):
        validate_answer(STRICT, {"text": "words"})
    multi = Question(id="m", text="pick", options=(Option("x"), Option("y")), multi_select=True)
    assert validate_answer(multi, ["x", "y"]) == Answer(choice=("x", "y"))
    with pytest.raises(InvalidAnswer):
        validate_answer(Q1, ["Skip", "Research first"])
    with pytest.raises(InvalidAnswer):
        read_resume([Q1, Q2], {"t.q1": "Skip"})


async def test_invalid_resume_value_fails_the_step(make_ctx: Any) -> None:
    graph = build([STRICT])
    cfg = {"configurable": {"thread_id": "bad"}}
    out = await graph.ainvoke({}, cfg, context=make_ctx())
    with pytest.raises(InvalidAnswer):
        await graph.ainvoke(Command(resume={out["__interrupt__"][0].id: "C"}), cfg, context=make_ctx())


class Done(BaseModel):
    marker: str


ASK_ARGS = {
    "questions": [
        {
            "question": "Which database?",
            "header": "Database",
            "options": [
                {"label": "Postgres (Recommended)", "description": "d"},
                {"label": "SQLite", "description": "d"},
            ],
            "multiSelect": False,
        }
    ]
}


def toy_agent_graph() -> Any:
    class T(TypedDict, total=False):
        result: Any

    builder = StateGraph(T, context_schema=GSDContext)
    add_agent_node(
        builder, "agent", agent_node(AgentSpec(role="core/agents/gsd-toy", result=Done), lambda s, r: "go")
    )
    builder.add_edge(START, "agent")
    builder.add_edge("agent", END)
    return builder.compile(checkpointer=InMemorySaver())


async def test_ask_tool_sharing_a_turn_with_write_resumes_without_rerunning_write(
    make_ctx: Any, workspace: Any
) -> None:
    script = {
        "gsd-toy": [
            tool_calls(("Write", {"file_path": "notes.md", "content": "one"}), ("AskUserQuestion", ASK_ARGS)),
            returns(Done(marker="## DONE")),
        ]
    }
    ctx = make_ctx(script)
    qid = tool_question_id("gsd-toy", "Database", "Which database?")
    run = await run_until_interrupt(toy_agent_graph(), {}, ctx, answers={qid: "SQLite"})
    assert run.question_ids == [qid]
    assert run.interrupts[0]["options"][0]["recommended"] is True
    assert run.output["result"] == Done(marker="## DONE")
    model = ctx.models.roles["gsd-toy"]
    assert len(model.calls) == 2 and model.remaining == 0
    tool_results = [m for m in model.calls[1] if isinstance(m, ToolMessage)]
    write_result = next(m for m in tool_results if m.name == "Write")
    assert write_result.content == "File created successfully at: notes.md"
    ask_result = next(m for m in tool_results if m.name == "AskUserQuestion")
    assert '"Which database?"="SQLite"' in str(ask_result.content)


def test_tool_question_ids_are_stable() -> None:
    first = tool_question_id("gsd-debug-session-manager", "Fix", "Apply the fix?")
    assert first == tool_question_id("gsd-debug-session-manager", "Fix", "Apply the fix?")
    assert first.startswith("gsd-debug-session-manager.tool.") and len(first.rsplit(".", 1)[1]) == 12
    assert first != tool_question_id("gsd-debug-session-manager", "Fix", "Apply the fix now?")


async def test_policy_answers_a_tool_question_by_id(make_ctx: Any) -> None:
    script = {"gsd-toy": [tool_calls(("AskUserQuestion", ASK_ARGS)), returns(Done(marker="ok"))]}
    qid = tool_question_id("gsd-toy", "Database", "Which database?")
    ctx = make_ctx(script, policy=StaticPolicy({qid: "Postgres (Recommended)"}))
    run = await run_until_interrupt(toy_agent_graph(), {}, ctx)
    assert run.interrupts == []
    model = ctx.models.roles["gsd-toy"]
    answer = next(m for m in model.calls[1] if isinstance(m, ToolMessage))
    assert "Postgres (Recommended)" in str(answer.content)


async def test_a_policy_answer_that_does_not_fit_goes_on_to_the_interrupt(make_ctx: Any) -> None:
    async def unusable(question: Question, **_: Any) -> Answer | None:
        return Answer() if question.id == "t.q1" else Answer(choice="C")

    graph = build([Q1, STRICT])
    cfg = {"configurable": {"thread_id": "unusable"}}
    out = await graph.ainvoke({}, cfg, context=make_ctx(policy=CallablePolicy(unusable)))
    [pending] = out["__interrupt__"]
    assert [q["proposed"] for q in pending.value["questions"]] == [None, None]
    out = await graph.ainvoke(
        Command(resume={pending.id: {"t.q1": "Skip", "t.strict": "B"}}),
        cfg,
        context=make_ctx(policy=CallablePolicy(unusable)),
    )
    assert out["seen"] == ["t.q1=Skip/person", "t.strict=B/person"]
