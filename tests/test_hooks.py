"""Loop points: upstream's dispatch rules, the run-time point router, replacement, capability registration."""

from __future__ import annotations

import json
import operator
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from gsd_langgraph import (
    Contribution,
    Gate,
    GateVerdict,
    GSDConfig,
    GSDContext,
    HookInput,
    HookRegistry,
    PromptRegistry,
    Step,
)
from gsd_langgraph.capabilities import register_capabilities, register_manifest
from gsd_langgraph.core.nodes import add_hook_point, replaceable
from gsd_langgraph.core.state import StageState
from gsd_langgraph.hooks import LOOP_POINTS, BlockedInfo, HookReport, is_point

UPSTREAM = Path(__file__).resolve().parents[1] / "upstream" / "gsd-core"


class S(StageState, total=False):
    trail: Annotated[list[str], operator.add]


def build(point: str = "plan:post", *, with_replaceable: bool = False) -> Any:
    builder = StateGraph(S, context_schema=GSDContext)
    builder.add_node("before", lambda s: {"trail": ["before"]})

    def work(state: Any) -> dict[str, Any]:
        return {"trail": ["work"]}

    builder.add_node("work", replaceable("work", work) if with_replaceable else work)
    builder.add_node("after", lambda s: {"trail": ["after"]})
    builder.add_node("blocked", lambda s: {"trail": ["blocked"]})
    builder.add_edge(START, "before")
    add_hook_point(builder, point, stage="test", source="before", next_node="work")
    builder.add_edge("work", "after")
    builder.add_edge("after", END)
    builder.add_edge("blocked", END)
    return builder.compile(checkpointer=InMemorySaver())


async def run(graph: Any, ctx: GSDContext, thread: str = "t") -> tuple[dict[str, Any], list[str]]:
    cfg = {"configurable": {"thread_id": thread}}
    nodes: list[str] = []
    async for chunk in graph.astream({"trail": []}, cfg, context=ctx, stream_mode="updates"):
        nodes.extend(chunk)
    return (await graph.aget_state(cfg)).values, nodes


def gate(outcome: str, *, blocking: bool = True, on_error: str = "halt", name: str = "g") -> Gate:
    async def check(_i: HookInput, _r: Any) -> GateVerdict:
        if outcome == "raise":
            raise RuntimeError("cannot read evidence")
        return GateVerdict(outcome, f"{name} said {outcome}")  # type: ignore[arg-type]

    return Gate(name=name, check=check, blocking=blocking, on_error=on_error)  # type: ignore[arg-type]


def step(name: str, *, fail: bool = False, on_error: str = "skip", seen: list[str] | None = None) -> Step:
    async def run_step(hook_input: HookInput, _r: Any) -> Mapping[str, Any]:
        if seen is not None:
            seen.append(name)
        if fail:
            raise RuntimeError(f"{name} failed")
        return {"ok": name}

    return Step(name=name, run=run_step, on_error=on_error)  # type: ignore[arg-type]


async def test_empty_point_adds_no_superstep(make_ctx: Any) -> None:
    hooks = HookRegistry.empty().register("plan:pre", step("elsewhere"))
    values, nodes = await run(build(), make_ctx(hooks=hooks))
    assert values["trail"] == ["before", "work", "after"]
    assert "hooks_plan_post" not in nodes


async def test_contributions_before_steps_before_gates(make_ctx: Any) -> None:
    seen: list[str] = []
    hooks = (
        HookRegistry.empty()
        .register("plan:post", gate("pass", name="g1"))
        .register("plan:post", step("s1", seen=seen))
        .register("plan:post", Contribution(name="c1", into="planner", text="FRAGMENT"))
    )
    values, nodes = await run(build(), make_ctx(hooks=hooks))
    assert "hooks_plan_post" in nodes
    assert [r.hook for r in values["hook_reports"]] == ["c1", "s1", "g1"]
    assert values["contributions"] == {"planner": ["FRAGMENT"]}
    assert values["trail"] == ["before", "work", "after"]


async def test_advisory_step_error_continues_and_halting_step_stops(make_ctx: Any) -> None:
    advisory = HookRegistry.empty().register("plan:post", step("s", fail=True))
    values, _ = await run(build(), make_ctx(hooks=advisory), "a")
    assert values["trail"] == ["before", "work", "after"]
    assert values["hook_reports"][0].outcome == "error"
    halting = (
        HookRegistry.empty()
        .register("plan:post", step("s", fail=True, on_error="halt"))
        .register("plan:post", gate("pass", name="never"))
    )
    values, _ = await run(build(), make_ctx(hooks=halting), "b")
    assert values["trail"] == ["before", "blocked"]
    assert values["blocked"].hook == "s"
    assert [r.hook for r in values["hook_reports"]] == ["s"]


async def test_blocking_gate_routes_to_blocked_and_advisory_continues(make_ctx: Any) -> None:
    values, _ = await run(
        build(), make_ctx(hooks=HookRegistry.empty().register("plan:post", gate("block"))), "a"
    )
    assert values["trail"] == ["before", "blocked"]
    assert values["blocked"] == BlockedInfo(point="plan:post", hook="g", message="g said block")
    non_blocking = HookRegistry.empty().register("plan:post", gate("block", blocking=False))
    values, _ = await run(build(), make_ctx(hooks=non_blocking), "b")
    assert values["trail"] == ["before", "work", "after"]
    assert values["hook_reports"][0].outcome == "advisory"


async def test_unavailable_is_never_a_pass(make_ctx: Any) -> None:
    for outcome in ("unavailable", "raise"):
        skip = HookRegistry.empty().register("plan:post", gate(outcome, on_error="skip"))
        values, _ = await run(build(), make_ctx(hooks=skip), f"{outcome}-skip")
        assert values["trail"] == ["before", "work", "after"]
        assert values["hook_reports"][0].outcome == "unavailable"
        halt = HookRegistry.empty().register("plan:post", gate(outcome, on_error="halt"))
        values, _ = await run(build(), make_ctx(hooks=halt), f"{outcome}-halt")
        assert values["trail"] == ["before", "blocked"]


async def test_inactive_hooks_are_skipped_by_when(make_ctx: Any) -> None:
    hooks = HookRegistry.empty().register(
        "plan:post", Gate(name="g", check=gate("block").check, when=lambda c: bool(c.workflow.tdd_mode))
    )
    values, nodes = await run(build(), make_ctx(hooks=hooks), "off")
    assert "hooks_plan_post" not in nodes and values["trail"][-1] == "after"
    on = make_ctx(hooks=hooks, config=GSDConfig.from_mapping({"workflow": {"tdd_mode": True}}))
    values, _ = await run(build(), on, "on")
    assert values["trail"][-1] == "blocked"


async def test_replaces_skips_the_node(make_ctx: Any) -> None:
    hooks = HookRegistry.empty().register(
        "plan:post", Step(name="mine", run=step("mine").run, replaces="work")
    )
    values, _ = await run(build(with_replaceable=True), make_ctx(hooks=hooks))
    assert values["trail"] == ["before", "after"]
    assert any(r.outcome == "skip" and r.hook == "mine" for r in values["hook_reports"])
    values, _ = await run(build(with_replaceable=True), make_ctx(), "plain")
    assert values["trail"] == ["before", "work", "after"]


async def test_compiled_graph_step_runs_as_subgraph(make_ctx: Any) -> None:
    class Sub(TypedDict, total=False):
        phase: str | None
        hook_point: str
        done: str

    sub = StateGraph(Sub)
    sub.add_node("inner", lambda s: {"done": f"inner at {s['hook_point']}"})
    sub.add_edge(START, "inner")
    compiled = sub.compile()
    hooks = HookRegistry.empty().register("plan:post", Step(name="graph-step", run=compiled))
    graph = build()
    cfg = {"configurable": {"thread_id": "sub"}}
    namespaces = []
    async for ns, _chunk in graph.astream(
        {"trail": []}, cfg, context=make_ctx(hooks=hooks), stream_mode="updates", subgraphs=True
    ):
        namespaces.append(ns)
    assert any(ns and ns[0].startswith("hooks_plan_post") for ns in namespaces)
    values = (await graph.aget_state(cfg)).values
    assert values["hook_reports"][0] == HookReport(
        point="plan:post", hook="graph-step", kind="step", outcome="ran"
    )


def test_points() -> None:
    assert len(LOOP_POINTS) == 13 and "execute:task" in LOOP_POINTS
    assert is_point("unit:execute-task:pre") and is_point("project:post") and not is_point("plan:middle")


def _manifest(name: str) -> dict[str, Any]:
    return json.loads((UPSTREAM / "capabilities" / name / "capability.json").read_text())


def test_capability_registration_from_upstream_manifests(tmp_path: Path) -> None:
    data = tmp_path / "data"
    for cap in ("code-review", "security", "tdd", "research", "drift"):
        target = data / "core" / "capabilities" / cap / "capability.json"
        target.parent.mkdir(parents=True)
        target.write_text((UPSTREAM / "capabilities" / cap / "capability.json").read_text())
    fragment = data / "core" / "capabilities" / "research" / "fragments" / "plan-pre.md"
    fragment.parent.mkdir(parents=True)
    fragment.write_text((UPSTREAM / "capabilities" / "research" / "fragments" / "plan-pre.md").read_text())
    registry = register_capabilities(HookRegistry.empty(), PromptRegistry.from_directory(data))
    default = GSDConfig.from_mapping({})
    # code-review: registered at both points, live only at workflow.code_review_point.
    assert [h.name for h in registry.active("execute:post", default)][:1] == ["code-review.step.0"]
    assert not [h for h in registry.active("execute:wave:post", default) if h.capability == "code-review"]
    wave = GSDConfig.from_mapping({"workflow": {"code_review_point": "execute:wave:post"}})
    assert [h.name for h in registry.active("execute:wave:post", wave) if h.capability == "code-review"] == [
        "code-review.step.1"
    ]
    # tdd: off by default (manifest default false), on with the key.
    assert not [h for h in registry.active("plan:pre", default) if h.capability == "tdd"]
    tdd = GSDConfig.from_mapping({"workflow": {"tdd_mode": True}})
    assert [h.name for h in registry.active("plan:pre", tdd) if h.capability == "tdd"] == [
        "tdd.contribution.0"
    ]
    # research: an agent step with the carried fragment as its task.
    research = [h for h in registry.active("plan:pre", default) if h.capability == "research"]
    assert len(research) == 1 and isinstance(research[0], Step)
    # without the planning library, query and predicate gates answer "unavailable" (never a pass).
    drift = [h for h in registry.at("execute:wave:post") if h.capability == "drift"]
    assert drift and all(isinstance(h, Gate) for h in drift)
    assert registry.without("drift").at("execute:wave:post") == [
        h for h in registry.at("execute:wave:post") if h.capability != "drift"
    ]


async def test_contribution_config_values_are_appended() -> None:
    registry = register_manifest(HookRegistry.empty(), _manifest("security"), PromptRegistry({}))
    config = GSDConfig.from_mapping({"workflow": {"security_asvs_level": 2}})
    [contribution] = [h for h in registry.active("plan:pre", config) if isinstance(h, Contribution)]
    assert contribution.into == "planner"
    assert callable(contribution.text)
    text = contribution.text(HookInput(point="plan:pre", stage="plan", config=config))
    assert text.startswith("Each PLAN.md must include a <threat_model> block")
    assert text.endswith("security_asvs_level: 2\nsecurity_block_on: high")


def test_malformed_manifest_values_register_unavailable_gates() -> None:
    manifest = {
        "id": "bad",
        "steps": [{"point": "plan:pre", "ref": {"command": "rm -rf /; echo"}}],
        "gates": [{"point": "plan:pre", "check": {"query": "x;y"}, "blocking": True}],
        "contributions": [
            {"point": "plan:pre", "into": "planner", "fragment": {"path": "fragments/absent.md"}}
        ],
    }
    registry = register_manifest(HookRegistry.empty(), manifest, PromptRegistry({}))
    hooks = registry.at("plan:pre")
    assert len(hooks) == 3 and all(isinstance(h, Gate) for h in hooks)
