"""A caller's blocking gate with ``{"retry": True}`` enters upstream's repair routes instead of pausing the loop."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from gsd_langgraph import Gate, GateVerdict, HookRegistry
from gsd_langgraph.pi import build_auto_graph
from gsd_langgraph.serde import serializer
from gsd_langgraph.testing import run_until_interrupt

from .test_auto_whole import CONFIG, SPEC, scripts

FINDING = "acceptance: hello.txt must end with a newline"
HEADER = "**VERIFICATION FAILED — AUTO-FIX ATTEMPT"


def _gate(point: str, verdicts: list[GateVerdict]) -> tuple[HookRegistry, list[str]]:
    seen: list[str] = []

    async def check(hook_input: Any, runtime: Any) -> GateVerdict:
        seen.append(hook_input.point)
        return verdicts.pop(0) if verdicts else GateVerdict("pass")

    return HookRegistry.default().register(point, Gate(name="acceptance", check=check)), seen


def _executions(n: int) -> list[Any]:
    one = scripts()["pi:execute-task"]
    return [turn for _ in range(n) for turn in one]


async def test_a_retry_gate_sends_the_task_back_with_its_message(ws: Any, pictx: Any) -> None:
    hooks, seen = _gate("unit:execute-task:post", [GateVerdict("block", FINDING, {"retry": True})])
    script = scripts()
    script["pi:execute-task"] = _executions(2)
    ctx = pictx(ws, script, pi_config=CONFIG, hooks=hooks)
    graph = build_auto_graph(checkpointer=InMemorySaver(serde=serializer()))
    run = await run_until_interrupt(graph, {"spec": SPEC}, ctx, {})
    assert run.interrupts == []
    assert run.output["stopped_reason"] == "All milestones complete."
    assert seen == ["unit:execute-task:post", "unit:execute-task:post"]
    executor = ctx.models.for_role("pi:execute-task")
    retry = str(executor.calls[3][1].content)
    assert retry.startswith(f"{HEADER} 1**\n\nThe verification gate ran after your previous attempt")
    assert f"\n\n{FINDING}\n\n---\n\n" in retry
    assert run.output["rows"].counters["verification_retries:M001/S01/T01"] == 1
    for role, model in ctx.models.roles.items():
        assert model.remaining == 0, role


async def test_a_gate_that_always_blocks_stops_after_the_verification_retries(ws: Any, pictx: Any) -> None:
    always = [GateVerdict("block", FINDING, {"retry": True}) for _ in range(5)]
    hooks, seen = _gate("unit:execute-task:post", always)
    script = scripts()
    script["pi:execute-task"] = _executions(3)
    ctx = pictx(ws, script, pi_config=CONFIG, hooks=hooks)
    graph = build_auto_graph(checkpointer=InMemorySaver(serde=serializer()))
    out = await graph.ainvoke(
        {"spec": SPEC}, {"configurable": {"thread_id": "always"}}, context=ctx, durability="sync"
    )
    payload = out["__interrupt__"][0].value
    assert payload["id"] == "pi.blocked"
    assert f"Verification failed for M001/S01/T01 after 2 retries.\n{FINDING}" in payload["text"]
    assert len(seen) == 3
    executor = ctx.models.for_role("pi:execute-task")
    assert str(executor.calls[6][1].content).startswith(f"{HEADER} 2**")
    assert executor.remaining == 0


async def test_a_gate_without_retry_still_pauses_the_loop(ws: Any, pictx: Any) -> None:
    verdicts = [GateVerdict("block", FINDING, {"retry": True}), GateVerdict("block", "manual review")]
    hooks, seen = _gate("unit:execute-task:post", verdicts)
    script = scripts()
    script["pi:execute-task"] = _executions(2)
    ctx = pictx(ws, script, pi_config=CONFIG, hooks=hooks)
    graph = build_auto_graph(checkpointer=InMemorySaver(serde=serializer()))
    out = await graph.ainvoke(
        {"spec": SPEC}, {"configurable": {"thread_id": "pause"}}, context=ctx, durability="sync"
    )
    payload = out["__interrupt__"][0].value
    assert payload["id"] == "pi.blocked"
    assert payload["text"].startswith("Unit execute-task M001/S01/T01 was blocked by a hook: manual review")
    assert len(seen) == 2
    assert ctx.models.for_role("pi:execute-task").remaining == 0


async def test_a_retry_gate_at_validation_lowers_the_verdict_and_upstreams_post_check_stops(
    ws: Any, pictx: Any
) -> None:
    hooks, seen = _gate("unit:validate-milestone:post", [GateVerdict("block", FINDING, {"retry": True})])
    script = scripts()
    ctx = pictx(ws, script, pi_config=CONFIG, hooks=hooks)
    graph = build_auto_graph(checkpointer=InMemorySaver(serde=serializer()))
    cfg: Any = {"configurable": {"thread_id": "validation"}, "recursion_limit": 10_000}
    out = await graph.ainvoke({"spec": SPEC}, cfg, context=ctx, durability="sync")
    assert seen == ["unit:validate-milestone:post"]
    assert out["phase"] == "blocked"
    payload = out["__interrupt__"][0].value
    assert payload["id"] == "pi.blocked"
    assert payload["text"].startswith("Resolve M001 remediation before proceeding.")
    rows = (await graph.aget_state(cfg)).values["rows"]
    m = rows.milestones["M001"]
    assert m.validation["verdict"] == "needs-remediation"
    assert FINDING in m.validation["remediationPlan"]
    stored = rows.meta.get("retry/unit/validate-milestone/M001")
    assert stored and "Milestone M001 needs remediation. Call gsd_reassess_roadmap" in str(stored)
    assert {g.gate_id: g.verdict for g in rows.gates.values() if g.gate_id.startswith("MV")} == {
        "MV01": "flag",
        "MV02": "flag",
        "MV03": "flag",
        "MV04": "flag",
    }


def test_a_caller_verdict_lowers_a_validation_and_never_raises_one(rows_with: Any, prompts: Any) -> None:
    from gsd_langgraph.pi.auto import lowered_validation
    from gsd_langgraph.pi.state import apply_ops, patch

    rows = rows_with(tasks=1, task_done=[True], slice_done=True)
    for verdict, plan, expected in (
        ("pass", None, FINDING),
        ("needs-attention", "", FINDING),
        ("needs-remediation", "add a newline", f"add a newline\n\n{FINDING}"),
    ):
        recorded = apply_ops(
            rows, [patch("milestones", "M001", validation={"verdict": verdict, "remediationPlan": plan})]
        )
        after = apply_ops(recorded, lowered_validation(prompts, recorded, "M001", FINDING))
        validation = after.milestones["M001"].validation
        assert validation == {"verdict": "needs-remediation", "remediationPlan": expected}, verdict
    assert lowered_validation(prompts, rows, "M001", FINDING) == []
