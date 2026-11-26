"""ModelRegistry: resolution by role key, bare name, role pattern, phase type and default."""

from __future__ import annotations

from gsd_langgraph import ModelRegistry
from gsd_langgraph.testing import ScriptedChatModel


def models(n: int) -> list[ScriptedChatModel]:
    return [ScriptedChatModel() for _ in range(n)]


def test_a_role_pattern_resolves_after_exact_names_and_before_the_phase_type() -> None:
    default, exact, researchers, pi, verification = models(5)
    registry = ModelRegistry(
        default=default,
        roles={"gsd-*-researcher": researchers, "pi:*": pi, "gsd-project-researcher": exact},
        phase_types={"research": verification, "verification": verification},
    )
    assert registry.for_role("core/agents/gsd-project-researcher") is exact
    assert registry.for_role("core/agents/gsd-phase-researcher") is researchers
    assert registry.for_role("gsd-ui-researcher") is researchers
    assert registry.for_role("pi:plan-slice") is pi
    assert registry.for_role("core/agents/gsd-verifier") is verification
    assert registry.for_role("new-milestone:goals") is default


def test_the_first_matching_pattern_wins_in_insertion_order() -> None:
    default, first, second = models(3)
    registry = ModelRegistry(default=default, roles={"reviewer:*": first, "reviewer:a*": second})
    assert registry.for_role("reviewer:alpha") is first
    swapped = ModelRegistry(default=default, roles={"reviewer:a*": second, "reviewer:*": first})
    assert swapped.for_role("reviewer:alpha") is second
    assert swapped.for_role("reviewer:beta") is first


def test_fallback_patterns_resolve_before_the_catch_all() -> None:
    default, backup, planners = models(3)
    registry = ModelRegistry(
        default=default, fallbacks={"*": [backup], "gsd-plan*": [planners], "gsd-executor": []}
    )
    assert [id(m) for m in registry.fallbacks_for("core/agents/gsd-planner")] == [id(planners)]
    assert [id(m) for m in registry.fallbacks_for("core/agents/gsd-plan-checker")] == [id(planners)]
    assert [id(m) for m in registry.fallbacks_for("core/agents/gsd-verifier")] == [id(backup)]
    assert [id(m) for m in registry.fallbacks_for("gsd-executor")] == [id(backup)]
    assert ModelRegistry(default=default).fallbacks_for("gsd-planner") == ()
