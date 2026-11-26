"""CONTEXT.md decisions and the decision-coverage gates."""

from __future__ import annotations

from pathlib import Path

from gsd_langgraph.config import GSDConfig
from gsd_langgraph.planning.decisions import (
    Decision,
    decision_mentioned,
    extract_decisions,
    extract_plan_designated_sections,
    soft_phrase,
)
from gsd_langgraph.planning.gates import (
    check_decision_coverage_plan,
    check_decision_coverage_verify,
    decision_coverage_enabled,
)
from gsd_langgraph.planning.tree import PlanningTree
from gsd_langgraph.workspace.local import LocalWorkspace

from .conftest import plan_text, summary_text, write

CONTEXT = """<domain>Auth</domain>

<decisions>
## Implementation Decisions

### Sessions
- **D-01:** Use JWT tokens with refresh rotation for the session layer
- **D4-02 — Storage** keep sessions in postgres rows
  with a second wrapped line
- **D-03 [informational]:** The team prefers tabs

### Claude's Discretion
- **D-04:** Pick any logging library
</decisions>
"""
P = ".planning/phases/01-foundation"


def test_decisions_parse_in_the_three_bullet_forms() -> None:
    e = extract_decisions(CONTEXT)
    assert e.outcome == "parsed"
    assert [(d.id, d.trackable, d.category) for d in e.decisions] == [
        ("D-01", True, "Sessions"),
        ("D4-02", True, "Sessions"),
        ("D-03", False, "Sessions"),
        ("D-04", False, "Claude's Discretion"),
    ]
    assert e.decisions[1].text == "keep sessions in postgres rows with a second wrapped line" and e.decisions[
        2
    ].tags == ["informational"]


def test_a_malformed_bullet_is_could_not_parse_never_silently_dropped() -> None:
    e = extract_decisions("<decisions>\n- **D-01:** fine\n- **D4x-02:** broken id\n</decisions>")
    assert (
        e.outcome == "could-not-parse"
        and e.unreadable_ids == ["D4x-02"]
        and [d.id for d in e.decisions] == ["D-01"]
    )


def test_decision_shaped_text_with_nothing_readable_is_could_not_parse() -> None:
    assert (
        extract_decisions("<decisions>\n- **DEC-01:** unsupported grammar\n</decisions>").outcome
        == "could-not-parse"
    )
    assert extract_decisions("<decisions>\nplain prose\n</decisions>").outcome == "none-present"
    assert extract_decisions("some D-01 mention").outcome == "could-not-parse"
    assert (
        extract_decisions("").outcome == "none-present" and extract_decisions(None).outcome == "none-present"
    )
    assert extract_decisions("<decisions>\n- **D-01:** x\n```\nunterminated").outcome == "could-not-parse"


def test_a_decisions_heading_works_without_the_tag() -> None:
    e = extract_decisions(
        "# Context\n\n## Decisions\n\n- **D-01:** Use sqlite for the local cache layer\n\n## Notes\n"
    )
    assert e.outcome == "parsed" and e.decisions[0].id == "D-01"


def test_fenced_examples_are_not_decisions() -> None:
    text = "<decisions>\n- **D-01:** real decision about caching layers\n</decisions>\n\n```\n<decisions>\n- **D-99:** an example\n</decisions>\n```\n"
    assert [d.id for d in extract_decisions(text).decisions] == ["D-01"]


def test_citation_by_id_is_word_bounded_and_by_a_six_word_quotation() -> None:
    d = Decision(id="D-01", text="Use JWT tokens with refresh rotation for sessions")
    assert (
        decision_mentioned("covers D-01 here", d)
        and not decision_mentioned("covers D-011 only", d)
        and not decision_mentioned(None, d)
    )
    assert decision_mentioned(
        "we USE jwt tokens with refresh rotation, always", d
    )  # first six words, case and punctuation folded
    assert soft_phrase("too short") == "" and not decision_mentioned(
        "too short", Decision(id="D-9", text="too short")
    )


def test_only_designated_plan_sections_are_scanned() -> None:
    plan = "---\nobjective: cite D-01\n---\n\nProse mentioning D-02.\n\n## tasks\n\nD-03 here\n\n<verify>D-04</verify>\n<!-- D-05 -->\n```\nD-06\n```\n"
    s = extract_plan_designated_sections(plan)
    assert "D-01" in s and "D-03" in s and "D-04" in s
    assert "D-02" not in s and "D-05" not in s and "D-06" not in s


def make(tmp_path: Path, plans: dict[str, str], context: str | None = CONTEXT) -> tuple[PlanningTree, str]:
    for name, text in plans.items():
        write(tmp_path, f"{P}/{name}", text)
    if context is not None:
        write(tmp_path, f"{P}/01-CONTEXT.md", context)
    return PlanningTree(LocalWorkspace(tmp_path)), f"{P}/01-CONTEXT.md"


async def test_the_plan_gate_blocks_uncovered_decisions(tmp_path: Path) -> None:
    tree, ctx = make(tmp_path, {"01-01-PLAN.md": plan_text(extra="objective: D-01\n")})
    v = await check_decision_coverage_plan(tree, P, ctx, GSDConfig())
    assert (
        v.outcome == "block"
        and v.data["covered"] == 1
        and v.data["total"] == 2
        and [u["id"] for u in v.data["uncovered"]] == ["D4-02"]
    )
    assert "## Decision Coverage Gap" in v.message and "D4-02" in v.message


async def test_the_plan_gate_passes_when_every_trackable_decision_is_cited(tmp_path: Path) -> None:
    tree, ctx = make(tmp_path, {"01-01-PLAN.md": plan_text(extra="objective: D-01 and D4-02\n")})
    v = await check_decision_coverage_plan(tree, P, ctx, GSDConfig())
    assert (
        v.outcome == "pass"
        and v.data["covered"] == 2
        and v.message == "All trackable CONTEXT.md decisions are covered by plans."
    )


async def test_the_plan_gate_skips_and_blocks_at_the_edges(tmp_path: Path) -> None:
    tree, ctx = make(tmp_path, {"01-01-PLAN.md": plan_text()}, context=None)
    assert (
        await check_decision_coverage_plan(tree, P, ctx, GSDConfig())
    ).outcome == "skip"  # no CONTEXT.md: nothing to check
    assert (
        await check_decision_coverage_plan(tree, P, "", GSDConfig())
    ).outcome == "block"  # a missing argument is a caller error (#2770)
    assert (
        await check_decision_coverage_plan(
            tree, P, ctx, GSDConfig.from_mapping({"workflow": {"context_coverage_gate": False}})
        )
    ).outcome == "skip"
    write(tmp_path, f"{P}/01-CONTEXT.md", "<decisions>\n- **D-01 broken\n</decisions>")
    bad = await check_decision_coverage_plan(tree, P, ctx, GSDConfig())
    assert bad.outcome == "block" and bad.data["reason"] == "could-not-parse"
    write(tmp_path, f"{P}/01-CONTEXT.md", "<decisions>\n### Claude's Discretion\n- **D-01:** x\n</decisions>")
    assert (await check_decision_coverage_plan(tree, P, ctx, GSDConfig())).data[
        "reason"
    ] == "no trackable decisions"
    assert (
        await check_decision_coverage_plan(tree, ".planning/phases/09-none", ctx, GSDConfig())
    ).outcome in ("skip", "block")


async def test_the_plan_gate_blocks_on_a_phase_directory_with_no_plans(tmp_path: Path) -> None:
    tree, ctx = make(tmp_path, {})
    v = await check_decision_coverage_plan(tree, P, ctx, GSDConfig())
    assert v.outcome == "block" and v.data["reason"] == "phase directory holds no plans"


async def test_the_verify_gate_is_a_soft_warning_over_plans_summaries_files_and_commits(
    tmp_path: Path,
) -> None:
    tree, ctx = make(
        tmp_path,
        {
            "01-01-PLAN.md": plan_text(),
            "01-01-SUMMARY.md": summary_text().replace(
                "status: complete", "status: complete\nfiles_modified: [src/auth.py]"
            ),
        },
    )
    write(tmp_path, "src/auth.py", "# implements D4-02 storage\n")
    v = await check_decision_coverage_verify(tree, P, ctx, GSDConfig(), commit_messages="feat: D-01 jwt")
    assert v.outcome == "pass" and v.data["honored"] == 2
    v = await check_decision_coverage_verify(tree, P, ctx, GSDConfig())
    assert (
        v.outcome == "advisory"
        and [n["id"] for n in v.data["not_honored"]] == ["D-01"]
        and "soft warning" in v.message
    )
    assert v.data["blocking"] is False


def test_the_gate_switch() -> None:
    assert decision_coverage_enabled(GSDConfig())
    assert not decision_coverage_enabled(
        GSDConfig.from_mapping({"workflow": {"context_coverage_gate": False}})
    )
