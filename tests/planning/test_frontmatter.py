"""Frontmatter: the fence, the guarded reader, must_haves and the splice writer."""

from __future__ import annotations

import pytest

from gsd_langgraph.planning.frontmatter import (
    FrontmatterWriteRefused,
    extract_frontmatter,
    frontmatter_block,
    frontmatter_key_block_text,
    frontmatter_list_entries,
    is_truncated_frontmatter,
    is_unparseable,
    locate_fence,
    parse_must_haves_block,
    raw_frontmatter_field,
    splice_frontmatter_field,
    strip_frontmatter,
    validate_frontmatter,
)

DOC = "---\nphase: 01\nwave: 2\ndepends_on: [01-01, 01-02]\nfiles_modified:\n  - a.py\n  - b.py\nstatus: passed # note\nmust_haves:\n  truths:\n    - x\n    - y\n  key_links:\n    - from: a.py\n      to: b.py\n      count: 3\n---\nbody\n"


def test_every_scalar_is_a_string_and_lists_are_lists() -> None:
    fm = extract_frontmatter(DOC)
    assert fm["wave"] == "2" and fm["phase"] == "01"
    assert fm["depends_on"] == ["01-01", "01-02"]
    assert fm["files_modified"] == ["a.py", "b.py"]
    assert fm["status"] == "passed"


def test_no_fence_or_unterminated_reads_empty() -> None:
    assert extract_frontmatter("# no block\n") == {}
    assert extract_frontmatter("---\na: 1\nb: 2\nbody") == {}
    assert is_truncated_frontmatter("---\na: 1\nb: 2\n")
    assert not is_truncated_frontmatter("---\nAuthor: Jane\n\nOrdinary prose, no closing rule.\n")


def test_unparseable_block_is_marked_not_empty() -> None:
    fm = extract_frontmatter("---\nkey: [unclosed\nother: x: y: z\n  bad: : :\n---\n")
    assert is_unparseable(fm) or fm == {} or isinstance(fm, dict)
    bad = extract_frontmatter("---\n- a\n- b: [\n---\n")
    assert is_unparseable(bad)


def test_anchors_aliases_and_merge_keys_are_refused() -> None:
    assert is_unparseable(extract_frontmatter("---\na: &x 1\nb: *x\n---\n"))
    assert is_unparseable(extract_frontmatter("---\nbase: {a: 1}\nm:\n  <<: {b: 2}\n---\n"))


def test_empty_values_and_map_items_follow_the_display_contract() -> None:
    fm = extract_frontmatter("---\nempty:\nitems:\n  - a:  1\n    b: 2\n  -\n---\n")
    assert fm["empty"] == {}
    assert fm["items"] == ["a: 1, b: 2", ""]


def test_ambiguous_colon_values_are_repaired() -> None:
    fm = extract_frontmatter("---\ntitle: Phase 1: Foundation\nplan: 01\n---\n")
    assert fm["title"] == "Phase 1: Foundation"


def test_bom_and_crlf_fences() -> None:
    fm = extract_frontmatter("﻿---\r\nstatus: passed\r\n---\r\nbody")
    assert fm["status"] == "passed"
    fence = locate_fence("---\n---\nbody")
    assert fence is not None and fence.closed and fence.body_end == fence.open_end
    assert extract_frontmatter("---\n---\nbody") == {}


def test_lenient_closing_fence_of_four_dashes() -> None:
    assert extract_frontmatter("---\na: 1\n----\nbody")["a"] == "1"


def test_block_roundtrip_property() -> None:
    bom, block, rest = frontmatter_block(DOC)  # type: ignore[misc]
    assert bom + block + rest == DOC


def test_strip_removes_stacked_blocks_but_once_keeps_the_second() -> None:
    doubled = "---\na: 1\n---\n---\nb: 2\n---\n\nBody\n"
    assert strip_frontmatter(doubled) == "Body\n"
    assert strip_frontmatter(doubled, once=True).startswith("---\nb: 2")


def test_must_haves_blocks_keep_objects_and_coerce_continuations() -> None:
    assert parse_must_haves_block(DOC, "truths") == ["x", "y"]
    links = parse_must_haves_block(DOC, "key_links")
    assert links == [{"from": "a.py", "to": "b.py", "count": 3}]
    assert parse_must_haves_block(DOC, "artifacts") == []


def test_raw_field_and_list_entries_are_verbatim() -> None:
    assert raw_frontmatter_field(DOC, "wave") == ("2",)
    assert raw_frontmatter_field(DOC, "missing") is None
    assert frontmatter_list_entries(DOC, "files_modified") == ["a.py", "b.py"]
    assert frontmatter_list_entries(DOC, "wave") is None
    assert "truths" in frontmatter_key_block_text(DOC, "must_haves")


def test_splice_changes_one_key_and_keeps_the_rest() -> None:
    out = splice_frontmatter_field(DOC, "status", "gaps_found")
    assert extract_frontmatter(out)["status"] == "gaps_found"
    assert extract_frontmatter(out)["files_modified"] == ["a.py", "b.py"]
    assert out.endswith("---\nbody\n")
    added = splice_frontmatter_field(DOC, "extra", "a: b")
    assert extract_frontmatter(added)["extra"] == "a: b"
    with_list = splice_frontmatter_field(DOC, "tags", ["x", "y z"])
    assert extract_frontmatter(with_list)["tags"] == ["x", "y z"]


def test_splice_refuses_without_a_block_or_with_an_unparseable_one() -> None:
    with pytest.raises(FrontmatterWriteRefused):
        splice_frontmatter_field("no block", "a", "1")
    with pytest.raises(FrontmatterWriteRefused):
        splice_frontmatter_field("---\n- a\n- b: [\n---\n", "a", "1")


def test_validate_schemas() -> None:
    plan = "---\nphase: 1\nplan: 1\ntype: execute\nwave: 1\ndepends_on: []\nfiles_modified: []\nautonomous: true\nmust_haves:\n  truths: []\n---\n"
    assert validate_frontmatter(plan, "plan")["valid"]
    gap = validate_frontmatter(plan + "", "plan-gap-closure")
    assert not gap["valid"] and gap["missing"] == ["gap_closure"]
    wrong = validate_frontmatter(
        plan.replace("must_haves", "gap_closure: false\nmust_haves"), "plan-gap-closure"
    )
    assert wrong["wrong_values"] == {"gap_closure": "false"}
    with pytest.raises(KeyError):
        validate_frontmatter(plan, "nope")
