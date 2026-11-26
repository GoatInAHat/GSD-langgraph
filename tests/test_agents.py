"""The agent runner: middleware, retries, fallbacks, limits, timeouts, resume, tools, delegation, the toy graph."""

from __future__ import annotations

import operator
from collections.abc import Mapping
from typing import Annotated, Any, Literal, TypedDict

import pytest
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    ModelRetryMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
    ToolRetryMiddleware,
)
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel

from gsd_langgraph import (
    AgentLimitReached,
    AgentReply,
    AgentSpec,
    GSDContext,
    Guard,
    GuardSet,
    HookRegistry,
    Limits,
    ModelRegistry,
    PiConfig,
    Question,
    Step,
)
from gsd_langgraph.agents import (
    LeakedToolCallRetry,
    ToolErrorToModel,
    add_agent_node,
    agent_middleware,
    conversation_graph,
    last_ai_text,
)
from gsd_langgraph.core.nodes import add_hook_point, agent_node, ask_node
from gsd_langgraph.core.state import StageState
from gsd_langgraph.guards.middleware import GuardContext, GuardDecision, ToolGuard
from gsd_langgraph.testing import (
    InjectedCrash,
    ScriptedChatModel,
    crash_after,
    returns,
    run_until_interrupt,
    says,
    tool_call,
    write_file,
)


class Done(BaseModel):
    marker: Literal["## DONE"]
    body: str = ""


class Blocked(BaseModel):
    marker: Literal["## BLOCKED"]
    reason: str


SPEC = AgentSpec(role="core/agents/gsd-toy", result=Done)


class S(TypedDict, total=False):
    result: Any
    entries: Annotated[list[str], operator.add]


def single_agent_graph(spec: AgentSpec = SPEC, counter: dict[str, int] | None = None) -> Any:
    inner = agent_node(spec, lambda s, r: "Do the task.")

    async def node(state: Mapping[str, Any], runtime: Any) -> Any:
        if counter is not None:
            counter["entries"] = counter.get("entries", 0) + 1
        return await inner(state, runtime)

    builder = StateGraph(S, context_schema=GSDContext)
    add_agent_node(builder, "agent", node)
    builder.add_edge(START, "agent")
    builder.add_edge("agent", END)
    return builder.compile(checkpointer=InMemorySaver())


def test_middleware_order(make_ctx: Any) -> None:
    class Noop(ToolGuard):
        pass

    guards = GuardSet((Guard(name="noop", build=Noop),))
    fallback = ScriptedChatModel(script=[], role="fb")
    ctx = make_ctx(
        guards=guards, models=ModelRegistry(default=ScriptedChatModel(), fallbacks={"*": [fallback]})
    )
    middleware = agent_middleware(
        SPEC,
        ctx,
        guard_context=GuardContext(
            ctx.workspace, ctx.config or __import__("gsd_langgraph").GSDConfig(), ctx.prompts, SPEC.role
        ),
    )
    kinds = [type(m) for m in middleware]
    assert kinds == [
        ToolErrorToModel,
        Noop,
        ToolRetryMiddleware,
        ModelRetryMiddleware,
        LeakedToolCallRetry,
        ModelFallbackMiddleware,
        ModelCallLimitMiddleware,
        ToolCallLimitMiddleware,
        SummarizationMiddleware,
    ]
    limit = middleware[6]
    assert isinstance(limit, ModelCallLimitMiddleware) and limit.exit_behavior == "error"
    assert limit.run_limit == ctx.limits.agent_model_calls


async def test_a_pi_window_override_sets_the_summarisation_trigger(
    make_ctx: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gsd_langgraph.agents as agents

    windows: list[int] = []
    real = agents.agent_middleware

    def recording(spec: Any, ctx: Any, **kw: Any) -> Any:
        windows.append(ctx.limits.context_window)
        return real(spec, ctx, **kw)

    monkeypatch.setattr(agents, "agent_middleware", recording)
    ctx = make_ctx({"pi:scout": [says("done")]}, pi_config=PiConfig(context_window_override=32_000))
    spec = AgentSpec(role="pi/agents/scout", tools=(), model_role="pi:scout")
    run = await agents.invoke_agent(spec, "look", Runtime(context=ctx), system_prompt="You scout.")
    assert last_ai_text(run.messages) == "done"
    assert windows == [32_000]


async def test_transient_model_error_is_retried_inside_the_agent(make_ctx: Any) -> None:
    attempts = {"n": 0}

    def flaky(messages: list[BaseMessage]) -> AIMessage:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise ConnectionError("connection reset")
        return returns(Done(marker="## DONE"))

    model = ScriptedChatModel(script=[flaky, flaky], role="gsd-toy")
    ctx = make_ctx(models=ModelRegistry(default=model))
    counter: dict[str, int] = {}
    run = await run_until_interrupt(single_agent_graph(counter=counter), {}, ctx)
    assert run.output["result"] == Done(marker="## DONE")
    assert attempts["n"] == 2 and counter["entries"] == 1


async def test_fallback_model_answers_when_the_primary_fails(make_ctx: Any) -> None:
    def broken(messages: list[BaseMessage]) -> AIMessage:
        raise ValueError("primary model rejected the request")

    primary = ScriptedChatModel(script=[broken], role="primary")
    fallback = ScriptedChatModel(
        script=[returns(Done(marker="## DONE", body="from fallback"))], role="fallback"
    )
    ctx = make_ctx(models=ModelRegistry(default=primary, fallbacks={"gsd-toy": [fallback]}))
    run = await run_until_interrupt(single_agent_graph(), {}, ctx)
    assert run.output["result"].body == "from fallback"
    assert len(primary.calls) == 1 and len(fallback.calls) == 1


async def test_node_timeout_yields_agent_limit_reached_without_retry(make_ctx: Any) -> None:
    script = {"gsd-toy": [tool_call("Bash", command="sleep 5"), returns(Done(marker="## DONE"))]}
    ctx = make_ctx(script, limits=Limits(node_timeout=0.3, retry_initial_delay=0.0))
    counter: dict[str, int] = {}
    run = await run_until_interrupt(single_agent_graph(counter=counter), {}, ctx)
    assert run.output["result"] == AgentLimitReached(limit="timeout")
    assert counter["entries"] == 1


async def test_model_call_limit_yields_agent_limit_reached(make_ctx: Any) -> None:
    script = {"gsd-toy": [write_file("a.md", "1"), write_file("b.md", "2"), returns(Done(marker="## DONE"))]}
    ctx = make_ctx(script, limits=Limits(agent_model_calls=2, retry_initial_delay=0.0))
    run = await run_until_interrupt(single_agent_graph(), {}, ctx)
    assert run.output["result"] == AgentLimitReached(limit="model_calls")
    assert ctx.models.roles["gsd-toy"].remaining == 1


async def test_tool_call_limit_yields_agent_limit_reached(make_ctx: Any) -> None:
    script = {"gsd-toy": [write_file("a.md", "1"), write_file("b.md", "2"), returns(Done(marker="## DONE"))]}
    ctx = make_ctx(script, limits=Limits(agent_tool_calls=1, retry_initial_delay=0.0))
    run = await run_until_interrupt(single_agent_graph(), {}, ctx)
    assert run.output["result"] == AgentLimitReached(limit="tool_calls")


async def test_crash_on_third_model_call_repeats_only_the_step_in_flight(
    make_ctx: Any, workspace: Any
) -> None:
    script = {
        "gsd-toy": [
            write_file("a.md", "1"),
            write_file("b.md", "2"),
            write_file("c.md", "3"),
            returns(Done(marker="## DONE")),
        ]
    }
    ctx = make_ctx(script)
    model = crash_after(ctx.models.roles["gsd-toy"], 2)
    graph = single_agent_graph()
    cfg = {"configurable": {"thread_id": "crash"}}
    with pytest.raises(InjectedCrash):
        await graph.ainvoke({}, cfg, context=ctx, durability="sync")
    assert len(model.calls) == 3
    out = await graph.ainvoke(None, cfg, context=ctx, durability="sync")
    assert out["result"] == Done(marker="## DONE")
    # Calls 1 and 2 were not repeated: the request of call 3 was sent again (call 4), then call 5.
    assert len(model.calls) == 5 and model.remaining == 0
    assert [len(c) for c in model.calls][2] == [len(c) for c in model.calls][3]
    writes = [m for m in model.calls[-1] if isinstance(m, ToolMessage)]
    assert [m.content for m in writes] == [f"File created successfully at: {n}.md" for n in "abc"]


async def test_structured_result_is_validated(make_ctx: Any) -> None:
    script = {
        "gsd-toy": [
            tool_call("Blocked", marker="## BLOCKED"),
            tool_call("Blocked", marker="## BLOCKED", reason="no context"),
        ]
    }
    spec = AgentSpec(role="core/agents/gsd-toy", result=Done | Blocked)
    run = await run_until_interrupt(single_agent_graph(spec), {}, make_ctx(script))
    assert run.output["result"] == Blocked(marker="## BLOCKED", reason="no context")


async def test_plain_text_end_is_a_reply(make_ctx: Any) -> None:
    run = await run_until_interrupt(
        single_agent_graph(), {}, make_ctx({"gsd-toy": [says("I could not finish.")]})
    )
    assert run.output["result"] == AgentReply(text="I could not finish.")


async def test_tools_are_the_frontmatter_list_intersected_with_tools_present(make_ctx: Any) -> None:
    role = "---\nname: gsd-scout\ntools: Read, Grep, WebSearch, mcp__context7__*\n---\nScout.\n"

    async def resolve(library: str) -> str:
        return f"id:{library}"

    context7 = StructuredTool.from_function(
        coroutine=resolve, name="mcp__context7__resolve", description="resolve"
    )
    other = StructuredTool.from_function(coroutine=resolve, name="mcp__other__x", description="other")
    script = {"gsd-scout": [returns(Done(marker="## DONE"))]}
    ctx = make_ctx(script, prompts={"core/agents/gsd-scout": role}, tools=[context7, other])
    spec = AgentSpec(role="core/agents/gsd-scout", result=Done)
    await run_until_interrupt(single_agent_graph(spec), {}, ctx)
    bound = ctx.models.roles["gsd-scout"].bound_tools
    assert sorted(bound) == ["Done", "Grep", "Read", "mcp__context7__resolve"]


async def test_agent_tool_delegates_to_a_child_with_a_fresh_context(make_ctx: Any) -> None:
    manager = "---\nname: gsd-manager\ntools: Read, Agent\n---\nManage.\n"
    child = "---\nname: gsd-child\ntools: Read\n---\nChild.\n"
    script = {
        "gsd-manager": [
            tool_call(
                "Agent", subagent_type="gsd-child", description="Debug x", prompt="Find the root cause."
            ),
            returns(Done(marker="## DONE", body="manager done")),
        ],
        "gsd-child": [says("## ROOT CAUSE FOUND\nthe cache")],
    }
    ctx = make_ctx(script, prompts={"core/agents/gsd-manager": manager, "core/agents/gsd-child": child})
    run = await run_until_interrupt(
        single_agent_graph(AgentSpec(role="core/agents/gsd-manager", result=Done)), {}, ctx
    )
    assert run.output["result"].body == "manager done"
    child_model = ctx.models.roles["gsd-child"]
    assert [type(m).__name__ for m in child_model.calls[0]] == ["SystemMessage", "HumanMessage"]
    result = next(m for m in ctx.models.roles["gsd-manager"].calls[1] if isinstance(m, ToolMessage))
    assert "ROOT CAUSE FOUND" in str(result.content)


async def test_agent_tool_runs_the_general_purpose_child_without_a_role_file(make_ctx: Any) -> None:
    manager = "---\nname: gsd-manager\ntools: Read, Agent\n---\nManage.\n"
    script = {
        "gsd-manager": [
            tool_call("Agent", subagent_type="general-purpose", description="Research", prompt="Look it up."),
            returns(Done(marker="## DONE", body="ok")),
        ],
        "general-purpose": [says("found it")],
    }
    ctx = make_ctx(script, prompts={"core/agents/gsd-manager": manager})
    await run_until_interrupt(
        single_agent_graph(AgentSpec(role="core/agents/gsd-manager", result=Done)), {}, ctx
    )
    child_calls = ctx.models.roles["general-purpose"].calls
    assert [type(m).__name__ for m in child_calls[0]] == ["HumanMessage"]
    result = next(m for m in ctx.models.roles["gsd-manager"].calls[1] if isinstance(m, ToolMessage))
    assert "found it" in str(result.content)


async def test_guard_refusal_reaches_the_model(make_ctx: Any) -> None:
    class NoWrites(ToolGuard):
        matcher = frozenset({"Write"})

        async def before(self, request: Any) -> GuardDecision | None:
            return GuardDecision("block", "BLOCKED by test guard")

    script = {"gsd-toy": [write_file("x.md", "1"), returns(Done(marker="## DONE"))]}
    ctx = make_ctx(script, guards=GuardSet((Guard(name="no-writes", build=NoWrites),)))
    await run_until_interrupt(single_agent_graph(), {}, ctx)
    refusal = next(m for m in ctx.models.roles["gsd-toy"].calls[1] if isinstance(m, ToolMessage))
    assert refusal.content == "BLOCKED by test guard" and refusal.status == "error"
    assert not await ctx.workspace.exists("x.md")


async def test_bash_runs_in_the_workspace(make_ctx: Any) -> None:
    script = {
        "gsd-toy": [
            tool_call("Bash", command="echo hi > out.txt && cat out.txt"),
            returns(Done(marker="## DONE")),
        ]
    }
    ctx = make_ctx(script)
    await run_until_interrupt(single_agent_graph(), {}, ctx)
    result = next(m for m in ctx.models.roles["gsd-toy"].calls[1] if isinstance(m, ToolMessage))
    assert result.content == "hi"


# -- the toy graph: agent_node + hook_point + ask_node + conversation_graph ------------------------
class Toy(StageState, total=False):
    result: Any
    discussion: Any
    choice: str


def toy_graph(checkpointer: Any = None) -> Any:
    builder = StateGraph(Toy, context_schema=GSDContext)
    conversation = conversation_graph(AgentSpec(role="core/agents/gsd-talker", result=Done))

    async def discuss(state: Mapping[str, Any], runtime: Any) -> dict[str, Any]:
        out = await conversation.ainvoke({"task": "Discuss the phase."})
        return {"discussion": out.get("result")}

    def question(state: Mapping[str, Any], runtime: Any) -> Question:
        return Question(id="toy.go", text="Proceed to planning?")

    def then(state: Mapping[str, Any], qs: list[Question], answers: list[Any]) -> dict[str, Any]:
        return {"choice": answers[0].value}

    builder.add_node("discuss", discuss)
    builder.add_node("ask", ask_node(question, then=then))
    add_agent_node(
        builder,
        "plan",
        agent_node(
            AgentSpec(role="core/agents/gsd-toy", result=Done, into="planner"),
            lambda s, r: f"Plan with choice {s['choice']}.",
        ),
    )
    builder.add_node("blocked", lambda s: {})
    builder.add_edge(START, "discuss")
    builder.add_edge("discuss", "ask")
    add_hook_point(builder, "plan:pre", stage="toy", source="ask", next_node="plan")
    builder.add_edge("plan", END)
    builder.add_edge("blocked", END)
    return builder.compile(checkpointer=checkpointer, name="toy")


TALKER = "---\nname: gsd-talker\ntools: Read, Write\n---\nTalk.\n"


def toy_script() -> dict[str, list[Any]]:
    return {
        "gsd-talker": [says("What is the goal?"), returns(Done(marker="## DONE", body="discussed"))],
        "gsd-toy": [write_file("PLAN.md", "plan"), returns(Done(marker="## DONE", body="planned"))],
    }


def toy_hooks() -> HookRegistry:
    from gsd_langgraph import Contribution

    async def note(hook_input: Any, runtime: Any) -> dict[str, Any]:
        return {"noted": True}

    return (
        HookRegistry.empty()
        .register("plan:pre", Contribution(name="c", into="planner", text="CONTRIBUTED"))
        .register("plan:pre", Step(name="s", run=note))
    )


async def test_toy_graph_runs_interrupts_and_resumes_without_repeating_calls(make_ctx: Any) -> None:
    ctx = make_ctx(toy_script(), prompts={"core/agents/gsd-talker": TALKER}, hooks=toy_hooks())
    graph = toy_graph(InMemorySaver())
    run = await run_until_interrupt(
        graph, {}, ctx, answers={"gsd-talker.conversation": "Ship a CLI.", "toy.go": "yes"}
    )
    assert run.question_ids == ["gsd-talker.conversation", "toy.go"]
    assert run.output["discussion"].body == "discussed"
    assert run.output["result"].body == "planned"
    talker = ctx.models.roles["gsd-talker"]
    planner = ctx.models.roles["gsd-toy"]
    assert len(talker.calls) == 2 and talker.remaining == 0
    assert len(planner.calls) == 2 and planner.remaining == 0
    assert "CONTRIBUTED" in str(planner.calls[0][0].content)
    assert talker.calls[1][-1].content == "Ship a CLI."


async def test_toy_graph_mounts_as_a_subgraph_with_an_inherited_checkpointer(make_ctx: Any) -> None:
    ctx = make_ctx(toy_script(), prompts={"core/agents/gsd-talker": TALKER}, hooks=toy_hooks())
    inner = toy_graph()  # checkpointer=None: inherits the parent's

    class Parent(Toy, total=False):
        before: str

    parent = StateGraph(Parent, context_schema=GSDContext)
    parent.add_node("before", lambda s: {"before": "yes"})
    parent.add_node("toy", inner)
    parent.add_edge(START, "before")
    parent.add_edge("before", "toy")
    parent.add_edge("toy", END)
    saver = InMemorySaver()
    graph = parent.compile(checkpointer=saver)
    run = await run_until_interrupt(
        graph,
        {},
        ctx,
        answers={"gsd-talker.conversation": "Ship a CLI.", "toy.go": "yes"},
        thread_id="mounted",
    )
    assert run.output["result"].body == "planned" and run.output["before"] == "yes"
    namespaces = {
        c.config["configurable"]["checkpoint_ns"].split(":")[0]
        for c in saver.list({"configurable": {"thread_id": "mounted"}})
    }
    assert "toy" in namespaces
    assert ctx.models.roles["gsd-talker"].remaining == 0 and ctx.models.roles["gsd-toy"].remaining == 0


async def test_build_time_node_timeout_reaches_the_error_handler(make_ctx: Any) -> None:
    script = {"gsd-toy": [tool_call("Bash", command="sleep 5"), returns(Done(marker="## DONE"))]}
    ctx = make_ctx(script)
    counter: dict[str, int] = {}
    inner = agent_node(SPEC, lambda s, r: "Do the task.")

    async def node(state: Mapping[str, Any], runtime: Any) -> Any:
        counter["entries"] = counter.get("entries", 0) + 1
        return await inner(state, runtime)

    builder = StateGraph(S, context_schema=GSDContext)
    add_agent_node(builder, "agent", node, timeout=0.3)
    builder.add_edge(START, "agent")
    builder.add_edge("agent", END)
    run = await run_until_interrupt(builder.compile(checkpointer=InMemorySaver()), {}, ctx)
    assert run.output["result"] == AgentLimitReached(limit="timeout")
    assert counter["entries"] == 1


async def test_only_the_runs_own_bound_is_a_timeout_limit() -> None:
    import asyncio

    import pytest

    from gsd_langgraph.agents import _AgentTimeout, _invoke, _limit_from, _Prepared

    class Raising:
        async def ainvoke(self, *_: Any) -> Any:
            raise TimeoutError("the transport timed out")

    class Slow:
        async def ainvoke(self, *_: Any) -> Any:
            await asyncio.sleep(1)
            return {}

    with pytest.raises(TimeoutError) as caught:
        await _invoke(_Prepared(Raising(), {}), [], timeout=5)
    assert not isinstance(caught.value, _AgentTimeout) and _limit_from(caught.value) is None
    with pytest.raises(_AgentTimeout) as bound:
        await _invoke(_Prepared(Slow(), {}), [], timeout=0.01)
    limit = _limit_from(bound.value)
    assert limit is not None and limit.limit == "timeout"


async def test_a_tool_call_left_as_text_is_asked_again() -> None:
    from langchain_core.messages import AIMessage

    from gsd_langgraph.agents import LeakedToolCallRetry

    leaked = AIMessage(
        '<\uff5cDSML\uff5c calls>\n<\uff5cDSML\uff5c invoke name="Read">x</\uff5cDSML\uff5c invoke>'
    )
    good = AIMessage("", tool_calls=[{"name": "Read", "args": {"file_path": "x"}, "id": "1"}])
    replies = [leaked, good]
    calls = []

    async def handler(request: object) -> AIMessage:
        calls.append(request)
        return replies.pop(0)

    assert await LeakedToolCallRetry(max_retries=2).awrap_model_call("req", handler) is good
    assert len(calls) == 2

    always = [leaked, leaked, leaked]

    async def stubborn(request: object) -> AIMessage:
        return always.pop(0)

    assert await LeakedToolCallRetry(max_retries=1).awrap_model_call("req", stubborn) is leaked
    assert len(always) == 1
    plain = AIMessage("All done; the summary is written.")

    async def fine(request: object) -> AIMessage:
        return plain

    assert await LeakedToolCallRetry(max_retries=2).awrap_model_call("req", fine) is plain


async def test_a_tool_that_fails_returns_its_error_to_the_model(make_ctx: Any) -> None:

    ctx = make_ctx()
    middleware = agent_middleware(SPEC, ctx)
    first = middleware[0]
    call = {"name": "Glob", "args": {"pattern": "*", "path": "/"}, "id": "1"}

    class Request:
        tool_call = call
        tool = None

    async def failing(request: Any) -> Any:
        from gsd_langgraph.workspace.protocol import WorkspaceError

        raise WorkspaceError("path escapes the workspace root: /")

    message = await first.awrap_tool_call(Request(), failing)
    assert message.status == "error"
    assert "Error: path escapes the workspace root: /" in message.content
