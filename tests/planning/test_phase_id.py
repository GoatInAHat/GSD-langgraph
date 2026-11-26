"""Phase ids: padding, ordering, tokens, directory matching, decimal insertion (ported cases of upstream's phase-id tests)."""

from __future__ import annotations

import pytest

from gsd_langgraph.planning.phase_id import (
    BracketId,
    compare_phase_num,
    extract_phase_token,
    generate_slug,
    is_sentinel_phase_dir,
    is_sentinel_phase_id,
    match_phase_dirs,
    next_decimal,
    normalize_phase_name,
    parse_bracket_id,
    parse_phase_from_prose,
    phase_key,
    phase_markdown_regex_source,
    phase_number_for_match,
    phase_sort_key,
    strip_inserted_marker,
    strip_project_code_prefix,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("1", "01"),
        ("01", "01"),
        ("12", "12"),
        ("12A", "12A"),
        ("12a", "12a"),
        ("2.1", "02.1"),
        ("CK-1", "01"),
        ("3-1", "03-01"),
        ("1-2-3", "01-02-03"),
        ("999.1", "999.1"),
        ("PROJ-42x", "42x"),
    ],
)
def test_normalize_phase_name(raw: str, expected: str) -> None:
    assert normalize_phase_name(raw) == expected


def test_normalize_leaves_non_numeric_ids_alone() -> None:
    assert normalize_phase_name("AUTH") == "AUTH"


def test_ordering_integer_letter_decimal() -> None:
    ids = ["3", "2.1", "2", "02.2", "10", "1A", "1", "2.10", "2.9"]
    assert sorted(ids, key=phase_sort_key) == ["1", "1A", "2", "2.1", "02.2", "2.9", "2.10", "3", "10"]
    assert compare_phase_num("2", "2.1") < 0 and compare_phase_num("02", "2") == 0
    assert compare_phase_num("CK-01", "CK-02") < 0


def test_milestone_prefixed_ordering() -> None:
    assert compare_phase_num("3-01", "3-02") < 0 and compare_phase_num("3-10", "3-2") > 0


@pytest.mark.parametrize(
    "dir_name,token",
    [
        ("01-foundation", "01"),
        ("2.1-fix-auth", "2.1"),
        ("46-6-rs-x", "46"),  # #2043: a single digit after the phase is a slug word
        ("14-2026-photos", "14"),  # #2232: a three-digit run is a year, not a sub-phase
        ("10-24-7-zip", "10-24"),  # the literal reading of the name (#2528)
        ("CK-01-foundation", "CK-01"),
        ("P0.3-2", "P0.3-2"),
        ("notes", "notes"),
        ("10x-thing", "10x"),
    ],
)
def test_extract_phase_token(dir_name: str, token: str) -> None:
    assert extract_phase_token(dir_name) == token


def test_digit_leading_slug_resolves_by_the_bare_integer_fallback() -> None:
    dirs = ["01-a", "02-b", "10-24-7-autonomy"]
    m = match_phase_dirs(dirs, "10")
    assert m.matches == ["10-24-7-autonomy"] and m.used_bare_fallback
    assert phase_number_for_match("10-24-7-autonomy", True) == "10"
    assert match_phase_dirs(dirs, "1").matches == ["01-a"]
    assert match_phase_dirs(dirs, "99").matches == []


def test_project_code_prefix_dirs_match_unprefixed_queries() -> None:
    assert match_phase_dirs(["CK-01-foundation"], "1").matches == ["CK-01-foundation"]
    assert match_phase_dirs(["CK-01-foundation"], "CK-01").matches == ["CK-01-foundation"]
    assert strip_project_code_prefix("CK-01") == "01" and strip_project_code_prefix("AUTH-x") == "AUTH-x"


def test_sentinels() -> None:
    assert is_sentinel_phase_id("0") and is_sentinel_phase_id("999.1") and is_sentinel_phase_id("00")
    assert not is_sentinel_phase_id("1") and not is_sentinel_phase_id("99")
    assert is_sentinel_phase_dir("999.1-backlog") and is_sentinel_phase_dir("GSD.999-07-icebox")
    assert not is_sentinel_phase_dir("P0.0-foundation")


def test_markdown_regex_source_ignores_padding() -> None:
    import re

    src = phase_markdown_regex_source("5")
    assert re.fullmatch(src, "05") and re.fullmatch(src, "5") and not re.fullmatch(src, "50")
    assert re.fullmatch(phase_markdown_regex_source("2.1"), "02.1")


def test_phase_key_collapses_spellings() -> None:
    assert phase_key("5") == phase_key("05") == phase_key("005")


def test_slug_transliterates_cyrillic_and_collapses() -> None:
    assert generate_slug("Fix: the (auth) bug!") == "fix-the-auth-bug"
    assert generate_slug("Привет мир") == "privet-mir"
    assert generate_slug("") is None and generate_slug("---") == ""


@pytest.mark.parametrize(
    "existing,expected_next",
    [
        (["06"], "06.1"),
        (["06", "06.1"], "06.2"),
        (["06", "06.1", "06.2"], "06.3"),
        (["06", "06.1", "06.3"], "06.4"),
        (["07.1"], "06.1"),
    ],
)
def test_next_decimal(existing: list[str], expected_next: str) -> None:
    assert next_decimal("6", existing)["next"] == expected_next


def test_next_decimal_reports_the_existing_ones() -> None:
    r = next_decimal("6", ["06.1", "06.3", "06"])
    assert r == {"base_phase": "06", "next": "06.4", "existing": ["06.1", "06.3"]}


def test_prose_parse_requires_a_leading_phase_token() -> None:
    assert parse_phase_from_prose("3 of 4 (Delta)") == "3"
    assert parse_phase_from_prose("Phase 3A — Delta") == "3A"
    assert parse_phase_from_prose("Milestone v0.5 complete") is None  # #2111
    assert parse_phase_from_prose("v1.0") is None


def test_inserted_marker() -> None:
    assert strip_inserted_marker("Fix auth (INSERTED)") == "Fix auth"
    assert strip_inserted_marker("(INSERTED)") == "(INSERTED)"


def test_bracket_convention_form() -> None:
    bid = parse_bracket_id("[GSD.02] 05.03-01")
    assert bid == BracketId("GSD", 2, 5, 3, 1)
    assert (
        bid is not None and bid.render() == "[GSD.02] 05.03-01" and bid.directory_prefix() == "GSD.02-05.03"
    )
    assert parse_bracket_id("Phase 5") is None
    assert extract_phase_token("GSD.02-05.03-slug", "bracket") == "05.03"
