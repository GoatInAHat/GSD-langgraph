"""``capabilities.py`` registers each graph of this package from its manifest, at its loop point, with upstream's activation rules."""

from __future__ import annotations

import importlib
import json
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from gsd_langgraph import GSDContext
from gsd_langgraph.capabilities import SKILL_GRAPHS, carried_manifests, module_available
from gsd_langgraph.config import GSDConfig
from gsd_langgraph.core.capabilities.security import RecordDone, Secured, Threat, ThreatRegister
from gsd_langgraph.core.nodes import hook_point
from gsd_langgraph.core.state import StageState
from gsd_langgraph.hooks import Gate, HookRegistry, Step
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.testing import returns, run_until_interrupt, says, write_file

PHASE_DIR = ".planning/phases/01-foo"
EXPECTED = {
    "code-review": "gsd_langgraph.core.review:build_code_review_graph",
    "secure-phase": "gsd_langgraph.core.capabilities.security:build_secure_graph",
    "validate-phase": "gsd_langgraph.core.capabilities.nyquist:build_validate_graph",
    "ui-phase": "gsd_langgraph.core.capabilities.ui:build_ui_graph",
    "ui-review": "gsd_langgraph.core.capabilities.ui:build_ui_review_graph",
    "ai-integration-phase": "gsd_langgraph.core.capabilities.ai_integration:build_ai_integration_graph",
}


def skill_steps() -> list[tuple[str, int, dict[str, Any]]]:
    out = []
    for manifest in carried_manifests(PromptRegistry.default()):
        for index, step in enumerate(manifest.get("steps") or []):
            if "skill" in (step.get("ref") or {}):
                out.append((str(manifest["id"]), index, step))
    return out


def test_every_skill_of_the_manifests_is_a_graph_of_this_package() -> None:
    assert {s["ref"]["skill"] for _, _, s in skill_steps()} == set(EXPECTED)
    assert dict(SKILL_GRAPHS) == EXPECTED
    for target in EXPECTED.values():
        module, _, name = target.partition(":")
        assert module_available(module)
        factory = getattr(importlib.import_module(module), name)
        factory()  # compiles alone, with no argument, as the step runner calls it


@pytest.mark.parametrize(
    ("cap", "index", "step"), skill_steps(), ids=lambda v: v if isinstance(v, str) else None
)
def test_each_manifest_step_is_registered_at_its_point_as_a_step_not_an_unavailable_gate(
    cap: str, index: int, step: dict[str, Any]
) -> None:
    registry = HookRegistry.default()
    name = f"{cap}.step.{index}"
    hooks = [h for h in registry.at(step["point"]) if h.name == name]
    assert len(hooks) == 1 and isinstance(hooks[0], Step), (name, hooks)
    registered = hooks[0]
    assert registered.capability == cap
    assert registered.on_error == step.get("onError", "skip")
    assert registered.produces == tuple(step.get("produces") or ()) and registered.consumes == tuple(
        step.get("consumes") or ()
    )
    assert not any(
        isinstance(h, Gate) and h.name == name for _, h in registry.entries()
    )  # never the visible-failure gate


def test_activation_follows_the_manifests_config_keys_and_the_code_review_point_selector() -> None:
    registry = HookRegistry.default()

    def active(point: str, config: GSDConfig) -> set[str]:
        return {h.name for h in registry.active(point, config) if isinstance(h, Step)}

    defaults = GSDConfig.from_mapping({})
    assert "code-review.step.0" in active("execute:post", defaults) and "code-review.step.1" not in active(
        "execute:wave:post", defaults
    )
    per_wave = GSDConfig.from_mapping({"workflow": {"code_review_point": "execute:wave:post"}})
    assert "code-review.step.1" in active(
        "execute:wave:post", per_wave
    ) and "code-review.step.0" not in active("execute:post", per_wave)
    off = GSDConfig.from_mapping(
        {
            "workflow": {
                "code_review": False,
                "security_enforcement": False,
                "nyquist_validation": False,
                "ui_phase": False,
                "ui_review": False,
                "ai_integration_phase": False,
            }
        }
    )
    assert (
        not active("execute:post", off)
        and not active("verify:post", off)
        and not active("plan:pre", off) & {"ui.step.0", "ai-integration.step.0"}
    )
    assert {"security.step.0", "nyquist.step.0", "ui.step.1"} <= active("verify:post", defaults)
    assert {"ui.step.0", "ai-integration.step.0"} <= active("plan:pre", defaults)


def only(capability: str) -> HookRegistry:
    registry = HookRegistry.empty()
    for point, hook in HookRegistry.default().entries():
        if getattr(hook, "capability", None) == capability:
            registry = registry.register(point, hook)
    return registry


def point_graph(point: str) -> Any:
    builder: StateGraph[Any, Any, Any, Any] = StateGraph(StageState, context_schema=GSDContext)
    builder.add_node("hooks", hook_point(point, stage="verify"))
    builder.add_edge(START, "hooks")
    builder.add_edge("hooks", END)
    return builder.compile(checkpointer=InMemorySaver())


REVIEW = "---\nstatus: clean\ndepth: standard\nfiles_reviewed: 1\nfiles_reviewed_list:\n  - src/app.py\nfindings:\n  critical: 0\n  warning: 0\n  info: 0\n  total: 0\n---\n# R\n"


async def test_the_code_review_step_runs_at_execute_post(make: Any, project: Any) -> None:
    ctx = make(
        {"gsd-code-reviewer": [write_file(f"{PHASE_DIR}/01-REVIEW.md", REVIEW), says("clean")]},
        hooks=only("code-review"),
    )
    out = (await run_until_interrupt(point_graph("execute:post"), {"phase": "1"}, ctx)).output
    assert [(r.hook, r.outcome) for r in out["hook_reports"]] == [("code-review.step.0", "ran")]
    assert await project.exists(f"{PHASE_DIR}/01-REVIEW.md") and out["blocked"] is None


async def test_the_code_review_step_is_advisory_a_failing_reviewer_never_blocks(make: Any) -> None:
    ctx = make({"gsd-code-reviewer": []}, hooks=only("code-review"))
    out = (await run_until_interrupt(point_graph("execute:post"), {"phase": "1"}, ctx)).output
    assert (
        out["blocked"] is None and out["hook_reports"][0].outcome == "ran"
    )  # the stage reports its failure and ends; the point goes on


async def test_the_security_step_runs_at_verify_post_and_its_block_halts_the_point(make: Any) -> None:
    register = ThreatRegister(
        threats=[Threat(threat_id="T-01", severity="high", status="OPEN")],
        register_authored_at_plan_time=True,
    )
    script = {
        "secure-phase:discovery": [returns(register)],
        "gsd-security-auditor": [returns(Secured(body="x", threats_open=0))],
        "secure-phase:record": [
            write_file(f"{PHASE_DIR}/01-SECURITY.md", "---\nthreats_open: 2\n---\n"),
            returns(RecordDone()),
        ],
    }
    ctx = make(script, hooks=only("security"))
    run = await run_until_interrupt(
        point_graph("verify:post"),
        {"phase": "1"},
        ctx,
        answers={"core.secure.threat_plan": "Verify all open threats"},
    )
    out = run.output
    assert (
        out["hook_reports"][0].hook == "security.step.0" and out["hook_reports"][0].outcome == "halt"
    )  # onError: halt
    assert out["blocked"].point == "verify:post" and "2 blocking threats open" in out["blocked"].message
    assert json.dumps(out["blocked"].message)


async def test_the_security_step_passes_the_point_when_threats_are_closed(make: Any) -> None:
    register = ThreatRegister(
        threats=[Threat(threat_id="T-01", severity="high", status="CLOSED")],
        register_authored_at_plan_time=True,
    )
    script = {
        "secure-phase:discovery": [returns(register)],
        "secure-phase:record": [
            write_file(f"{PHASE_DIR}/01-SECURITY.md", "---\nthreats_open: 0\n---\n"),
            returns(RecordDone()),
        ],
    }
    out = (
        await run_until_interrupt(
            point_graph("verify:post"), {"phase": "1"}, make(script, hooks=only("security"))
        )
    ).output
    assert out["blocked"] is None and out["hook_reports"][0].outcome == "ran"
