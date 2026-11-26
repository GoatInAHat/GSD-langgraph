"""UAT: parsing the upstream template, merging human-needed items without ever resetting, severity."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from gsd_langgraph.planning.uat import (
    infer_severity,
    merge_human_items,
    normalize_description,
    overall_status,
    parse_gaps,
    parse_tests,
    parse_uat,
    recompute_summary,
    render_new_uat,
    summary_counts,
    uat_phase_warnings,
)

from .conftest import TEMPLATES

NOW = "2026-04-04T10:00:00Z"


def good_example() -> str:
    text = (TEMPLATES / "UAT.md").read_text(encoding="utf-8")
    return re.search(r"<good_example>\s*```markdown\n(.*?)```", text, re.S).group(1)  # type: ignore[union-attr]


def test_the_upstream_good_example_parses() -> None:
    doc = parse_uat(good_example())
    assert doc.status == "diagnosed" and doc.phase == "04-comments" and doc.started == "2025-01-15T10:30:00Z"
    assert [(t.number, t.result) for t in doc.tests] == [
        (1, "pass"),
        (2, "issue"),
        (3, "pass"),
        (4, "pass"),
        (5, "pass"),
        (6, "pass"),
    ]
    t2 = doc.tests[1]
    assert t2.reported == "works but doesn't show until I refresh the page" and t2.severity == "major"
    assert doc.counts() == {"total": 6, "passed": 5, "issues": 1, "pending": 0, "skipped": 0, "blocked": 0}
    assert doc.summary["total"] == 6
    assert (
        doc.gaps[0]["test"] == "2" and doc.gaps[0]["artifacts"][0]["path"] == "src/components/CommentList.tsx"
    )


def test_blocked_and_skipped_tests_keep_their_tags() -> None:
    text = "## Tests\n\n### 1. A\nexpected: x\nresult: blocked\nblocked_by: server\nreason: down\n\n### 2. B\nexpected: y\nresult: skipped\nreason: n/a\n\n### 3. C\nexpected: z\nresult: [pending]\n"
    t = parse_tests(text)
    assert (t[0].result, t[0].blocked_by, t[0].reason) == ("blocked", "server", "down")
    assert t[1].result == "skipped" and t[2].result == "pending"
    assert overall_status(t, []) == "partial"
    assert overall_status([t[1]], []) == "complete"


def test_merge_appends_only_absent_items_and_recomputes_the_summary() -> None:
    existing = good_example()
    items = [
        {"description": "  view   COMMENTS on post ", "expected": "e"},
        {"description": "Bulk import", "expected": "imports 100 rows"},
    ]
    merged, changed = merge_human_items(
        existing, items, phase_label="04", source="04-VERIFICATION.md", now=NOW
    )
    assert changed
    doc = parse_uat(merged)
    assert [t.number for t in doc.tests] == [1, 2, 3, 4, 5, 6, 7]
    assert (
        doc.tests[6].name == "Bulk import"
        and doc.tests[6].result == "pending"
        and doc.tests[6].expected == "imports 100 rows"
    )
    assert doc.summary == {"total": 7, "passed": 5, "issues": 1, "pending": 1, "skipped": 0, "blocked": 0}
    # everything recorded is kept exactly as written
    assert doc.status == "diagnosed" and doc.started == "2025-01-15T10:30:00Z" and doc.updated == NOW
    assert (
        doc.tests[1].result == "issue"
        and doc.tests[1].reported == "works but doesn't show until I refresh the page"
    )
    assert doc.gaps == parse_gaps(existing) and "## Gaps" in merged and "debug_session" in merged


def test_nothing_to_append_means_no_write_and_no_commit() -> None:
    existing = good_example()
    out, changed = merge_human_items(
        existing,
        [{"description": "Delete own comment ", "expected": "x"}],
        phase_label="04",
        source="s",
        now=NOW,
    )
    assert out == existing and not changed


def test_a_new_uat_is_created_from_the_template() -> None:
    items = [
        {"description": "Cold start", "expected": "app boots"},
        {"description": "Login", "expected": "shows dashboard"},
    ]
    text, changed = merge_human_items(
        None, items, phase_label="04-comments", source="04-VERIFICATION.md", now=NOW
    )
    assert changed and text == render_new_uat(
        phase_label="04-comments", source="04-VERIFICATION.md", items=items, now=NOW
    )
    doc = parse_uat(text)
    assert doc.status == "testing" and doc.source == ["04-VERIFICATION.md"]
    assert doc.counts()["pending"] == 2 and "awaiting: user response" in text and doc.summary["total"] == 2


def test_merging_twice_is_idempotent_and_never_resets() -> None:
    items = [{"description": "A", "expected": "a"}]
    once, _ = merge_human_items(good_example(), items, phase_label="04", source="s", now=NOW)
    twice, changed = merge_human_items(once, items, phase_label="04", source="s", now="later")
    assert not changed and twice == once


def test_the_summary_is_recomputed_from_the_tests() -> None:
    broken = good_example().replace("total: 6", "total: 99").replace("passed: 5", "passed: 0")
    fixed = recompute_summary(broken)
    assert parse_uat(fixed).summary == {
        "total": 6,
        "passed": 5,
        "issues": 1,
        "pending": 0,
        "skipped": 0,
        "blocked": 0,
    }
    assert summary_counts(parse_tests(fixed))["issues"] == 1


@pytest.mark.parametrize(
    "words,severity",
    [
        ("the app crashes on submit", "blocker"),
        ("nothing happens when I click", "major"),
        ("works but slow", "minor"),
        ("the spacing looks off", "cosmetic"),
        ("hmm", "major"),
    ],
)
def test_severity_is_inferred_from_words_and_defaults_to_major(words: str, severity: str) -> None:
    assert infer_severity(words) == severity


def test_description_matching_is_case_and_whitespace_insensitive() -> None:
    assert normalize_description("  A  b\nC ") == "a b c"


def test_diagnosed_when_every_open_gap_has_a_root_cause() -> None:
    tests = parse_tests(good_example())
    assert overall_status(tests, [{"status": "failed", "root_cause": "x"}]) == "diagnosed"
    assert overall_status(tests, [{"status": "failed", "root_cause": ""}]) == "complete"
    assert overall_status(tests, [{"status": "resolved", "root_cause": ""}]) == "complete"


def test_phase_complete_warnings() -> None:
    w = uat_phase_warnings(
        "04-UAT.md", "status: partial\nresult: pending\nresult: blocked\nstatus: diagnosed\n"
    )
    assert w == [
        "04-UAT.md: has pending tests",
        "04-UAT.md: has blocked tests",
        "04-UAT.md: testing incomplete (partial)",
        "04-UAT.md: has diagnosed gaps",
    ]


async def test_a_second_merge_through_the_filesystem(tmp_path: Path) -> None:  # the flow's persist_uat node
    from gsd_langgraph.planning.tree import PlanningTree
    from gsd_langgraph.workspace.local import LocalWorkspace

    tree = PlanningTree(LocalWorkspace(tmp_path))
    path = ".planning/phases/04-comments/04-UAT.md"
    items = [{"description": "A", "expected": "a"}]
    first, _ = merge_human_items(
        await tree.read(path), items, phase_label="04", source="04-VERIFICATION.md", now=NOW
    )
    await tree.write(path, first)
    recorded = first.replace("result: [pending]", "result: pass")
    await tree.write(path, recorded)
    again, changed = merge_human_items(
        await tree.read(path),
        [*items, {"description": "B", "expected": "b"}],
        phase_label="04",
        source="s",
        now=NOW,
    )
    assert changed and "result: pass" in again and parse_uat(again).counts()["pending"] == 1


def test_gap_closure_resolves_the_parent_uat() -> None:
    from gsd_langgraph.planning.uat import resolve_parent_gaps

    text = good_example()
    new, sessions, changed = resolve_parent_gaps(text, now="2026-09-09T00:00:00Z")
    assert changed and sessions == [".planning/debug/comment-not-refreshing.md"]
    doc = parse_uat(new)
    assert (
        doc.status == "resolved"
        and doc.updated == "2026-09-09T00:00:00Z"
        and doc.gaps[0]["status"] == "resolved"
    )
    assert doc.tests[1].result == "issue"  # recorded results are never rewritten
    again, _, changed_again = resolve_parent_gaps(new, now="later")
    assert not changed_again and again == new
    unresolved_elsewhere = text + "\n- truth: other\n  status: investigating\n  test: 3\n"
    partial, _, _ = resolve_parent_gaps(unresolved_elsewhere, now="x")
    assert parse_uat(partial).gaps[0]["status"] == "resolved" and parse_uat(partial).status == "resolved"
    assert resolve_parent_gaps("no gaps here", now="x") == ("no gaps here", [], False)
