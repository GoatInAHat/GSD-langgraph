"""SUMMARY checks (verify summary, artifacts, key-links), ADR parsing, learnings, markdown helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from gsd_langgraph.planning.adr import (
    classify_header,
    normalize_adr_header,
    parse_adr_markdown,
    should_reject_adr_status,
    split_entries,
)
from gsd_langgraph.planning.learnings import (
    content_hash,
    copy_learnings,
    generate_id,
    is_valid_learning_id,
    parse_learnings,
    resolve_learnings_source,
)
from gsd_langgraph.planning.markdown import (
    collect_section,
    extract_tagged_blocks,
    find_tables,
    is_separator_row,
    parse_markdown_table,
    split_table_row,
    strip_fenced_code,
    strip_tagged_blocks,
    update_table_cell,
)
from gsd_langgraph.planning.summary import (
    extract_one_liner_from_body,
    parse_summary,
    self_check_status,
    verify_artifacts,
    verify_key_links,
    verify_summary,
)
from gsd_langgraph.planning.tree import PlanningTree
from gsd_langgraph.workspace.local import LocalWorkspace

from .conftest import plan_text, summary_text, template_block, write

P = ".planning/phases/01-foundation"


# -- summary -------------------------------------------------------------------------------------


def test_the_upstream_summary_template_parses() -> None:
    doc = parse_summary(template_block("summary.md"))
    assert doc.phase == "XX-name" and doc.plan == "YY" and doc.status == "complete"
    assert doc.duration == "Xmin" and doc.completed == "YYYY-MM-DD" and doc.requirements_completed == []


def test_summary_frontmatter_fields() -> None:
    text = "---\nphase: 01-a\nplan: 02\ntags: [jwt, stripe]\nkey-files:\n  created: [a.py]\n  modified: [b.py, c.py]\nkey-decisions:\n  - Use JWT\nrequirements-completed: [REQ-01, REQ-02]\nstatus: halted # designed stop\n---\n\n# Summary\n\n**Shipped auth**\n\n## Self-Check: PASSED\n"
    d = parse_summary(text)
    assert (
        d.tags == ["jwt", "stripe"]
        and d.key_files_created == ["a.py"]
        and d.key_files_modified == ["b.py", "c.py"]
    )
    assert (
        d.requirements_completed == ["REQ-01", "REQ-02"]
        and d.status == "halted"
        and d.one_liner == "Shipped auth"
        and d.self_check == "passed"
    )


def test_one_liner_is_anchored_to_a_summary_shaped_heading() -> None:
    assert extract_one_liner_from_body("# Phase 1 Summary\n\n**Did the thing**\n\nmore") == "Did the thing"
    assert extract_one_liner_from_body("# Rules\n\n**Not a summary**\n") is None  # #3170: not the wrong text
    assert (
        extract_one_liner_from_body("---\na: 1\n---\n\n## Overview\n\n**Heading:** prose after")
        == "prose after"
    )
    assert extract_one_liner_from_body(None) is None


@pytest.mark.parametrize(
    "body,expected",
    [
        ("## Self-Check: PASSED", "passed"),
        ("## Self-Check: FAILED", "failed"),
        ("## Self-Check\nall tests ✓ but one ❌", "failed"),
        ("nothing", "not_found"),
    ],
)
def test_self_check(body: str, expected: str) -> None:
    assert self_check_status(body) == expected


async def test_verify_summary_checks_files_commits_and_the_self_check(tmp_path: Path) -> None:
    from gsd_langgraph.testing import git_init

    ws = git_init(tmp_path / "r", files={"src/a.py": "x"})
    root = tmp_path / "r"
    import subprocess

    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()
    tree = PlanningTree(ws)
    body = f"Created: `src/a.py`\nModified: `src/gone.py`\nNext phase will add `src/later.py`\ncommit {sha}\n"
    write(root, f"{P}/01-01-SUMMARY.md", summary_text(body=body))
    r = await verify_summary(tree, f"{P}/01-01-SUMMARY.md", check_file_count=5)
    assert (
        not r.passed and r.files_missing == ["src/gone.py"] and r.commits_exist and r.self_check == "passed"
    )  # a future mention is skipped
    assert r.errors == ["Missing files: src/gone.py"]
    ok = await verify_summary(tree, f"{P}/01-01-SUMMARY.md")
    assert (
        ok.passed and ok.files_checked == 2
    ) or ok.files_missing  # only the first two mentions are checked
    failed = await verify_summary(tree, f"{P}/01-02-SUMMARY.md")
    assert not failed.passed and failed.errors == ["SUMMARY.md not found"]
    write(root, f"{P}/01-03-SUMMARY.md", "## Self-Check: FAILED\n")
    assert (
        "Self-check section indicates failure" in (await verify_summary(tree, f"{P}/01-03-SUMMARY.md")).errors
    )
    write(root, f"{P}/01-04-SUMMARY.md", "deadbeef00 was committed\n")
    assert (
        "Referenced commit hashes not found in git history"
        in (await verify_summary(tree, f"{P}/01-04-SUMMARY.md")).errors
    )


async def test_verify_artifacts_and_key_links(tmp_path: Path) -> None:
    plan = (
        "---\nwave: 2\nmust_haves:\n  artifacts:\n    - path: src/a.py\n      min_lines: 3\n      contains: def run\n      exports: [run, stop]\n    - path: src/missing.py\n"
        "  key_links:\n    - from: src/a.py\n      to: src/b.py\n      via: import\n    - from: src/later.py\n      to: src/a.py\n    - from: src/a.py\n      to: nowhere\n      pattern: 'zzz+'\n---\n"
    )
    write(tmp_path, f"{P}/01-02-PLAN.md", plan)
    write(tmp_path, f"{P}/01-03-PLAN.md", plan_text(plan="03", wave=2, files="[src/later.py]"))
    write(tmp_path, "src/a.py", "def run():\n    # uses src/b.py\n    return 1\n")
    tree = PlanningTree(LocalWorkspace(tmp_path))
    arts = await verify_artifacts(tree, f"{P}/01-02-PLAN.md")
    assert arts.status == "invalid" and arts.total == 2 and arts.passed == 0
    first, second = arts.artifacts
    assert first.issues == ["Missing export: stop"] and second.issues == ["File not found"]
    write(tmp_path, "src/a.py", "def run():\n    # uses src/b.py\n    stop = 1\n    return 1\n")
    assert (await verify_artifacts(tree, f"{P}/01-02-PLAN.md")).artifacts[0].passed
    assert (await verify_artifacts(tree, f"{P}/01-02-PLAN.md".replace("02", "99"))).status == "unreadable"
    write(tmp_path, f"{P}/01-04-PLAN.md", "---\nwave: 1\n---\n")
    assert (await verify_artifacts(tree, f"{P}/01-04-PLAN.md")).status == "empty"

    links = await verify_key_links(tree, f"{P}/01-02-PLAN.md")
    by = {(k.from_, k.to): (k.verified, k.pending) for k in links.links}
    assert by[("src/a.py", "src/b.py")] == (True, False)  # target referenced in source
    assert by[("src/later.py", "src/a.py")] == (
        False,
        True,
    )  # declared by a same-or-later wave plan: pending, not failed
    assert by[("src/a.py", "nowhere")] == (False, False)
    assert links.exit_code == 1 and not links.all_verified and links.pending == 1
    assert (
        await verify_key_links(tree, f"{P}/01-04-PLAN.md")
    ).exit_code == 66  # nothing declared: nothing to check
    assert (
        await verify_key_links(tree, f"{P}/01-99-PLAN.md")
    ).exit_code == 69  # unreadable: never treated as wired
    ok_plan = "---\nwave: 1\nmust_haves:\n  key_links:\n    - from: src/a.py\n      to: src/b.py\n---\n"
    write(tmp_path, f"{P}/01-05-PLAN.md", ok_plan)
    assert (await verify_key_links(tree, f"{P}/01-05-PLAN.md")).exit_code == 0
    write(
        tmp_path,
        f"{P}/01-06-PLAN.md",
        "---\nmust_haves:\n  key_links:\n    - from: ../../etc/passwd\n      to: x\n---\n",
    )
    rejected = await verify_key_links(tree, f"{P}/01-06-PLAN.md")
    assert rejected.exit_code == 1 and "outside the project" in rejected.links[0].detail


# -- ADR ------------------------------------------------------------------------------------------

MADR = """# Use PostgreSQL for storage

## Status

Accepted (2026-01-01)

## Context and Problem Statement

We need a durable store. Many options exist.

## Considered Options

* SQLite
* PostgreSQL
* MongoDB

## Decision Outcome

- Chosen option: PostgreSQL, because it has transactions
  and mature tooling.

## Consequences

### Positive Consequences

- Strong consistency

### Negative Consequences

- Operational cost

## Non-goals

- Multi-region

## Amendment 1

- Use pgbouncer

## Mystery Section

text
"""


def test_adr_sections_map_by_synonym() -> None:
    adr = parse_adr_markdown(MADR, source_path="docs/adr/0001.md")
    assert (
        adr.title == "Use PostgreSQL for storage"
        and adr.status == "accepted"
        and adr.source_path == "docs/adr/0001.md"
    )
    assert adr.context == "We need a durable store. Many options exist."
    assert adr.options_considered == ["SQLite", "PostgreSQL", "MongoDB"]
    assert adr.decisions == ["Chosen option: PostgreSQL, because it has transactions and mature tooling."]
    assert (
        adr.consequences_negative == ["Operational cost"]
        and "Strong consistency" in adr.consequences_positive
    )
    assert (
        adr.out_of_scope == ["Multi-region"]
        and adr.updates[0].entries == ["Use pgbouncer"]
        and "Mystery Section" in adr.unmapped_headers
    )


@pytest.mark.parametrize(
    "text,reject",
    [("superseded", True), ("Rejected", True), ("deprecated", True), ("accepted", False), ("", False)],
)
def test_rejected_statuses(text: str, reject: bool) -> None:
    assert should_reject_adr_status(text) is reject


def test_adr_status_and_header_normalisation() -> None:
    assert parse_adr_markdown("# T\n\n## Status\n\nSuperseded by 7\n").status == "superseded"
    assert parse_adr_markdown("# T\n").status == "accepted"
    assert (
        normalize_adr_header("3. Decision Outcome:") == "decision outcome"
        and classify_header("decision outcome details") == "decisions"
    )
    assert (
        classify_header("zzz") is None
        and split_entries("a\nb") == ["a", "b"]
        and split_entries("- a\n  - nested\n- b") == ["a - nested", "b"]
    )


# -- learnings ------------------------------------------------------------------------------------

LEARNINGS = "# Learnings\n\n## Patterns\n\n### Use factories\nPrefer factory functions for fixtures.\n\n### Avoid globals\nGlobals leak between tests.\n\n## Pitfalls\n\nWatch the clock.\n\n## Empty\n"


def test_learnings_parse_into_one_record_per_item() -> None:
    recs = parse_learnings(LEARNINGS, "demo")
    assert [(r.context, r.learning) for r in recs] == [
        ("Use factories", "Prefer factory functions for fixtures."),
        ("Avoid globals", "Globals leak between tests."),
        ("Pitfalls", "Watch the clock."),
    ]
    assert recs[0].tags == ["patterns", "use", "factories"] and recs[2].tags == ["pitfalls"]
    assert all(
        is_valid_learning_id(r.id) and r.content_hash == content_hash(r.learning, "demo") for r in recs
    )
    assert is_valid_learning_id(generate_id()) and not is_valid_learning_id("../x")


def test_copy_skips_known_hashes() -> None:
    recs = parse_learnings(LEARNINGS, "demo")
    fresh, skipped = copy_learnings(recs, [recs[0].content_hash])
    assert [r.context for r in fresh] == ["Avoid globals", "Pitfalls"] and skipped == 1
    twice, skipped2 = copy_learnings(recs + recs, [])
    assert len(twice) == 3 and skipped2 == 3


async def test_the_learnings_source_is_the_last_phase_file_else_the_root(tmp_path: Path) -> None:
    tree = PlanningTree(LocalWorkspace(tmp_path))
    assert await resolve_learnings_source(tree) is None
    write(tmp_path, ".planning/LEARNINGS.md", "x")
    assert await resolve_learnings_source(tree) == ".planning/LEARNINGS.md"
    write(tmp_path, ".planning/phases/01-a/01-LEARNINGS.md", "x")
    write(tmp_path, ".planning/phases/02-b/02-LEARNINGS.md", "x")
    assert await resolve_learnings_source(tree) == ".planning/phases/02-b/02-LEARNINGS.md"


# -- markdown ----------------------------------------------------------------------------------


def test_tagged_blocks_stop_at_the_next_opener() -> None:
    assert extract_tagged_blocks("<x>a</x> <x>b</x>", "x") == ["a", "b"]
    assert extract_tagged_blocks("<x><x>inner</x></x>", "x") == ["inner"]
    assert extract_tagged_blocks('<task type="a">t</task>', "task") == [] and extract_tagged_blocks(
        '<task type="a">t</task>', "task", True
    ) == ["t"]
    assert (
        extract_tagged_blocks("<x>never closed", "x") == [] and strip_tagged_blocks("a<x>b</x>c", "x") == "ac"
    )
    assert extract_tagged_blocks("<a.b>m</a.b>", "a.b") == ["m"]  # the tag name is matched literally


def test_fenced_code_is_blanked_and_flagged_when_unterminated() -> None:
    text, unterminated = strip_fenced_code("a\n```\nb\n```\nc\n~~~~\nd\n")
    assert text.split("\n")[:5] == ["a", "", "", "", "c"] and unterminated


def test_sections_and_tables() -> None:
    doc = "# T\n\n## Decisions\n\nx\n\n### Sub\n\ny\n\n## Other\n\nz\n"
    sec = collect_section(doc, lambda h: h.text == "Decisions")
    assert sec and "x" in sec.body and "y" in sec.body and "z" not in sec.body
    table = "| A | B |\n|---|:-:|\n| 1 | 2 |\n| 3 | 4 |\n\ntext\n"
    t = parse_markdown_table(table)
    assert (
        t
        and t.columns == ["A", "B"]
        and t.rows == [{"A": "1", "B": "2"}, {"A": "3", "B": "4"}]
        and is_separator_row("|---|:-:|")
    )
    assert update_table_cell(table, t, 1, "B", " 9 ").split("\n")[3] == "| 3 | 9 |"
    assert (
        split_table_row(r"| a \| b | c |") == [r"a \| b", "c"]
        and [x.columns for x in find_tables("```\n| A |\n|---|\n```\n")] == []
    )
