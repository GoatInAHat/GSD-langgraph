"""``roadmap annotate-dependencies``: the cases of upstream's tests/roadmap.test.cjs, frontmatter.test.cjs and phase.test.cjs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from gsd_langgraph import LocalWorkspace
from gsd_langgraph.testing import seed

from .conftest import parsed

ROADMAP4 = """# Roadmap

### Phase 1: Foundation
**Goal:** Set up project
**Plans:** 4 plans

Plans:
- [ ] 01-01-PLAN.md — One
- [ ] 01-02-PLAN.md — Two
- [ ] 01-03-PLAN.md — Three
- [ ] 01-04-PLAN.md — Four

### Phase 2: Next
**Goal:** Later
"""

ROADMAP2 = """# Roadmap

### Phase 1: Foundation
**Goal:** Set up project
**Plans:** 2 plans

Plans:
- [ ] 01-01-PLAN.md — Set up DB
- [ ] 01-02-PLAN.md — Build API
"""

GENERATED_BLOCK = (
    "\n**Cross-cutting constraints:** <!-- gsd:generated -->\n- Shared rule\n\n- [ ] confirm with design\n"
)


def plan_template(wave: int, truths: list[str] | None = None) -> str:
    body = "\n".join(f"    - {t}" for t in truths or []) or "    - (none)"
    return f"""---
phase: "1"
plan: "01-0{wave}"
type: standard
wave: {wave}
depends_on: []
files_modified: []
autonomous: true
requirements: []
must_haves:
  truths:
{body}
  artifacts: []
  key_links: []
---

<objective>
Plan {wave} objective
</objective>
"""


def make_plan(phase: str, plan: str, wave: int) -> str:
    return f"""---
phase: "{phase}"
plan: "{plan}"
type: standard
wave: {wave}
depends_on: []
files_modified: []
autonomous: true
requirements: []
must_haves:
  truths:
    - (none)
  artifacts: []
  key_links: []
---

<objective>
Plan {plan}
</objective>
"""


class Project:
    def __init__(self, workspace: LocalWorkspace, gsd: Any) -> None:
        self.workspace = workspace
        self.gsd = gsd

    @property
    def roadmap(self) -> str:
        return self.workspace.resolve(".planning/ROADMAP.md").read_text(encoding="utf-8")

    def set_roadmap(self, text: str) -> None:
        self.workspace.resolve(".planning/ROADMAP.md").write_bytes(text.encode("utf-8"))

    def set_plan(self, n: int, wave: int, truths: list[str] | None = None) -> None:
        path = self.workspace.resolve(f".planning/phases/01-foundation/01-0{n}-PLAN.md")
        path.write_text(plan_template(wave, truths), encoding="utf-8")

    async def run(self, phase: str = "1") -> dict[str, Any]:
        result = await self.gsd(self.workspace, "roadmap", "annotate-dependencies", phase)
        assert result.exit_code == 0, result.stderr
        return parsed(result)


@pytest.fixture
def make(tmp_path: Path, gsd: Any):
    counter = iter(range(1000))

    def build(roadmap: str, plans: dict[str, str] | None = None, directory: str = "01-foundation") -> Project:
        files = {".planning/ROADMAP.md": roadmap}
        for name, text in (plans or {}).items():
            files[f".planning/phases/{directory}/{name}"] = text
        workspace = seed(tmp_path / f"p{next(counter)}", files)
        workspace.resolve(".planning/ROADMAP.md").write_bytes(roadmap.encode("utf-8"))
        return Project(workspace, gsd)

    return build


def four(
    make: Any, waves: list[int], truths: list[list[str]] | None = None, roadmap: str = ROADMAP4
) -> Project:
    truths = truths or [[], [], [], []]
    plans = {f"01-0{i + 1}-PLAN.md": plan_template(w, truths[i]) for i, w in enumerate(waves)}
    return make(roadmap, plans)


def after_last_plan(roadmap: str, tail: str) -> str:
    return roadmap.replace("- [ ] 01-04-PLAN.md — Four\n", "- [ ] 01-04-PLAN.md — Four\n" + tail)


async def test_inserts_wave_headers_for_a_multi_wave_plan_set(make) -> None:
    project = make(
        ROADMAP2,
        {"01-01-PLAN.md": plan_template(1, ["DB schema is correct"]), "01-02-PLAN.md": plan_template(2)},
    )
    out = await project.run()
    assert out["updated"] is True and out["waves"] == 2
    assert (
        "**Wave 1**" in project.roadmap and "**Wave 2** *(blocked on Wave 1 completion)*" in project.roadmap
    )


async def test_a_single_wave_gets_no_header(make) -> None:
    project = make(ROADMAP2, {"01-01-PLAN.md": plan_template(1), "01-02-PLAN.md": plan_template(1)})
    await project.run()
    assert "**Wave" not in project.roadmap and "blocked on" not in project.roadmap


async def test_a_truth_in_two_plans_is_a_cross_cutting_constraint(make) -> None:
    shared = "All endpoints require auth"
    project = make(
        ROADMAP2,
        {
            "01-01-PLAN.md": plan_template(1, [shared, "DB schema is correct"]),
            "01-02-PLAN.md": plan_template(2, [shared, "API returns 200"]),
        },
    )
    out = await project.run()
    assert out["cross_cutting_constraints"] == 1
    assert f"**Cross-cutting constraints:** <!-- gsd:generated -->\n- {shared}\n" in project.roadmap


async def test_an_object_form_truth_is_surfaced_by_its_statement(make) -> None:
    truth = "statement: Adjacent touching intervals merge\n      verification: backstop"
    project = make(
        ROADMAP2,
        {"01-01-PLAN.md": plan_template(1, [truth]), "01-02-PLAN.md": plan_template(2, [truth])},
    )
    out = await project.run()
    assert out["cross_cutting_constraints"] == 1
    assert "- Adjacent touching intervals merge" in project.roadmap


async def test_a_truth_in_one_plan_is_not_a_constraint(make) -> None:
    project = make(
        ROADMAP2,
        {
            "01-01-PLAN.md": plan_template(1, ["Only in plan 1"]),
            "01-02-PLAN.md": plan_template(2, ["Only in plan 2"]),
        },
    )
    out = await project.run()
    assert out["cross_cutting_constraints"] == 0 and "Cross-cutting" not in project.roadmap


async def test_a_second_run_changes_nothing(make) -> None:
    project = make(ROADMAP2, {"01-01-PLAN.md": plan_template(1), "01-02-PLAN.md": plan_template(2)})
    await project.run()
    first = project.roadmap
    assert (await project.run())["updated"] is False
    assert len(re.findall(r"\*\*Wave \d+\*\*", project.roadmap)) == 2 and project.roadmap == first


async def test_a_replanned_wave_is_regrouped_without_duplicate_headers(make) -> None:
    project = four(make, [1, 2, 3, 3])
    await project.run()
    project.set_plan(4, 4)
    assert (await project.run())["updated"] is True
    roadmap = project.roadmap
    assert len(re.findall(r"\*\*Wave \d+\*\*", roadmap)) == 4
    assert (
        "**Wave 3** *(blocked on Wave 2 completion)*\n- [ ] 01-03-PLAN.md — Three\n\n"
        "**Wave 4** *(blocked on Wave 3 completion)*\n- [ ] 01-04-PLAN.md — Four\n"
    ) in roadmap
    assert roadmap.count("### Phase 2: Next") == 1
    assert (await project.run())["updated"] is False and project.roadmap == roadmap


async def test_collapsing_to_one_wave_removes_the_headers(make) -> None:
    project = four(make, [1, 2, 3, 3])
    await project.run()
    for n in (1, 2, 3, 4):
        project.set_plan(n, 1)
    assert (await project.run())["updated"] is True
    roadmap = project.roadmap
    assert "**Wave" not in roadmap and "blocked on" not in roadmap
    assert len(re.findall(r"- \[ \] 01-0\d-PLAN\.md", roadmap)) == 4
    assert (await project.run())["updated"] is False and project.roadmap == roadmap


async def test_a_crlf_roadmap_is_reannotated_cleanly(make) -> None:
    project = four(make, [1, 2, 3, 3], roadmap=ROADMAP4.replace("\n", "\r\n"))
    await project.run()
    project.set_plan(4, 4)
    await project.run()
    roadmap = project.roadmap
    assert len(re.findall(r"\*\*Wave \d+\*\*", roadmap)) == 4
    assert "\r" not in roadmap and "\n\n\n" not in roadmap


@pytest.mark.parametrize("truth", ["[Invariant] x", "[ ] x", "[x] x"])
async def test_a_bracket_leading_truth_stays_out_of_the_plan_list(make, truth: str) -> None:
    quoted = json.dumps(truth)
    project = four(make, [1, 1, 2, 2], [[quoted], [quoted], ["Solo A"], ["Solo B"]])
    await project.run()
    first = project.roadmap
    assert f"- {truth}" in first
    assert (await project.run())["updated"] is False and project.roadmap == first
    assert f"- {truth}" not in first.split("**Wave 2**")[0]


@pytest.mark.parametrize("tail", ["**Wave 9** is deferred\n", "**Wave 9**\n\nsome prose\n"])
async def test_prose_that_starts_with_a_wave_marker_is_kept(make, tail: str) -> None:
    project = four(make, [1, 2, 3, 3], roadmap=after_last_plan(ROADMAP4, tail))
    await project.run()
    await project.run()
    assert tail.rstrip("\n") in project.roadmap


async def test_bullets_under_a_generated_heading_are_regenerated_and_reported(make) -> None:
    project = four(make, [1, 1, 2, 2], [["Shared rule"], ["Shared rule"], ["Solo A"], ["Solo B"]])
    await project.run()
    project.set_roadmap(project.roadmap.replace("- Shared rule\n", "- Shared rule\n- my note\n"))
    assert (await project.run())["dropped_generated_constraints"] == ["my note"]
    assert "my note" not in project.roadmap
    assert "**Cross-cutting constraints:** <!-- gsd:generated -->\n- Shared rule\n" in project.roadmap
    assert "dropped_generated_constraints" not in await project.run()


async def test_a_user_bullet_after_a_blank_line_survives_reruns(make) -> None:
    project = four(make, [1, 1, 2, 2], [["Shared rule"], ["Shared rule"], ["Solo A"], ["Solo B"]])
    await project.run()
    project.set_roadmap(project.roadmap.replace("- Shared rule\n", "- Shared rule\n\n- foo\n"))
    await project.run()
    first = project.roadmap
    assert "- Shared rule\n\n- foo\n" in first
    assert (await project.run())["updated"] is False and project.roadmap == first


async def test_dropping_the_generated_block_keeps_the_blank_line_before_user_bullets(make) -> None:
    tail = "\n**Cross-cutting constraints:** <!-- gsd:generated -->\n- Shared\n\n- my note\n"
    project = four(make, [1, 1, 2, 2], [["A"], ["B"], ["C"], ["D"]], roadmap=after_last_plan(ROADMAP4, tail))
    await project.run()
    assert "- [ ] 01-04-PLAN.md — Four\n\n- my note\n" in project.roadmap


async def test_a_hand_written_checklist_bullet_after_the_generated_block_does_not_stall(make) -> None:
    project = four(
        make,
        [1, 2, 3, 3],
        [["Shared rule"], ["Shared rule"], [], []],
        roadmap=after_last_plan(ROADMAP4, GENERATED_BLOCK),
    )
    out = await project.run()
    assert "skipped" not in out and "- [ ] confirm with design" in project.roadmap


@pytest.mark.parametrize(
    "roadmap",
    [
        ROADMAP4.replace("Plans:\n", "Plans:\n\n"),
        ROADMAP4.replace("- [ ] 01-02-PLAN.md", "\n- [ ] 01-02-PLAN.md"),
    ],
)
async def test_a_blank_line_in_the_plans_list_still_annotates(make, roadmap: str) -> None:
    project = four(make, [1, 2, 3, 4], [["A"], ["B"], ["C"], ["D"]], roadmap=roadmap)
    out = await project.run()
    assert out["updated"] is True and "skipped" not in out
    assert "**Wave 2** *(blocked on Wave 1 completion)*" in project.roadmap


async def test_a_legacy_constraints_block_keeps_a_user_bullet(make) -> None:
    legacy = after_last_plan(ROADMAP4, "\n**Cross-cutting constraints:**\n- Shared rule\n- user note\n")
    project = four(
        make, [1, 1, 2, 2], [["Shared rule"], ["Shared rule"], ["Solo A"], ["Solo B"]], roadmap=legacy
    )
    await project.run()
    first = project.roadmap
    assert first.count("- Shared rule") == 1 and "- user note" in first
    assert first.index("- user note") > first.index("- Shared rule")
    assert (await project.run())["updated"] is False and project.roadmap == first


async def test_a_legacy_block_with_no_shared_truth_is_removed_but_its_user_bullet_kept(make) -> None:
    legacy = after_last_plan(ROADMAP4, "\n**Cross-cutting constraints:**\n- user note\n")
    project = four(make, [1, 2, 3, 4], [["A"], ["B"], ["C"], ["D"]], roadmap=legacy)
    await project.run()
    first = project.roadmap
    assert "- user note" in first and "**Cross-cutting constraints:**" not in first
    assert (await project.run())["updated"] is False and project.roadmap == first


async def test_legacy_bullets_equal_to_a_plan_truth_are_regenerated_and_others_reported(make) -> None:
    legacy = after_last_plan(ROADMAP4, "\n**Cross-cutting constraints:**\n- Old rule\n- user note\n")
    project = four(make, [1, 1, 2, 2], [["Old rule"], [], ["Solo A"], ["Solo B"]], roadmap=legacy)
    out = await project.run()
    assert "- Old rule" not in project.roadmap and "- user note" in project.roadmap
    assert out["stale_legacy_constraints"] == ["user note"]


async def test_no_stale_key_when_nothing_legacy_was_kept(make) -> None:
    project = four(make, [1, 1, 2, 2], [["Shared rule"], ["Shared rule"], [], []])
    assert "stale_legacy_constraints" not in await project.run()


async def test_an_indented_detail_line_before_a_plan_row_skips_instead_of_orphaning_it(make) -> None:
    roadmap = ROADMAP4.replace("- [ ] 01-01-PLAN.md — One\n", "- [ ] 01-01-PLAN.md — One\n  - detail line\n")
    project = four(make, [1, 2, 3, 3], roadmap=roadmap)
    out = await project.run()
    assert out["updated"] is False and out["skipped"] == "unrecognised_checklist_row"
    assert project.roadmap == roadmap


async def test_a_checklist_in_a_later_section_is_not_a_stranded_plan_row(make) -> None:
    roadmap = after_last_plan(ROADMAP4, "\n**Success Criteria:**\n- [ ] ships\n")
    project = four(make, [1, 2, 3, 3], roadmap=roadmap)
    out = await project.run()
    assert out["updated"] is True and "skipped" not in out
    assert "**Success Criteria:**\n- [ ] ships" in project.roadmap


async def test_a_user_constraints_header_with_text_is_preserved(make) -> None:
    roadmap = after_last_plan(ROADMAP4, "**Cross-cutting constraints:** keep X\n- user bullet\n")
    project = four(make, [1, 2, 3, 3], roadmap=roadmap)
    await project.run()
    assert "**Cross-cutting constraints:** keep X\n- user bullet" in project.roadmap


async def test_a_constraint_no_longer_shared_is_removed(make) -> None:
    project = four(make, [1, 1, 2, 2], [["Shared rule"], ["Shared rule"], ["Solo A"], ["Solo B"]])
    await project.run()
    assert "**Cross-cutting constraints:**" in project.roadmap
    project.set_plan(2, 1, ["Different rule"])
    assert (await project.run())["updated"] is True
    assert "Cross-cutting" not in project.roadmap and "Shared rule" not in project.roadmap
    assert "### Phase 2: Next" in project.roadmap


async def test_a_user_constraints_header_coexists_with_a_generated_block(make) -> None:
    roadmap = after_last_plan(ROADMAP4, "\n**Cross-cutting constraints:** keep X\n- user bullet\n")
    project = four(
        make, [1, 1, 2, 2], [["Shared rule"], ["Shared rule"], ["Solo A"], ["Solo B"]], roadmap=roadmap
    )
    await project.run()
    first = project.roadmap
    assert "**Cross-cutting constraints:** <!-- gsd:generated -->\n- Shared rule\n" in first
    assert "**Cross-cutting constraints:** keep X\n- user bullet" in first
    assert (await project.run())["updated"] is False and project.roadmap == first


SPLITS = {
    "empty generated wave header": "\n**Wave 2** *(blocked on Wave 1 completion)*\n\n**Wave 3** *(blocked on Wave 2 completion)*\n- [ ] 01-02-PLAN.md — Two\n",
    "double-space checkbox": "- [  ] 01-02-PLAN.md — Two\n",
    "asterisk bullet": "* [ ] 01-02-PLAN.md — Two\n",
}


@pytest.mark.parametrize("middle", SPLITS.values(), ids=SPLITS.keys())
async def test_a_row_the_grammar_rejects_leaves_the_file_untouched(make, middle: str) -> None:
    roadmap = ROADMAP4.replace("- [ ] 01-02-PLAN.md — Two\n", middle)
    project = four(make, [1, 2, 3, 4], [["A"], ["B"], ["C"], ["D"]], roadmap=roadmap)
    out = await project.run()
    assert out["updated"] is False and out["skipped"] == "unrecognised_checklist_row"
    assert project.roadmap == roadmap


async def test_the_skip_warning_quotes_the_stranded_row_once(make, gsd) -> None:
    roadmap = ROADMAP4.replace("- [ ] 01-02-PLAN.md — Two\n", SPLITS["double-space checkbox"])
    project = four(make, [1, 2, 3, 4], [["A"], ["B"], ["C"], ["D"]], roadmap=roadmap)
    result = await gsd(project.workspace, "roadmap", "annotate-dependencies", "1")
    assert 'unrecognised checklist row "- [  ] 01-02-PLAN.md' in result.stderr and '""' not in result.stderr


async def test_the_drop_warning_is_written_to_stderr(make, gsd) -> None:
    project = four(make, [1, 1, 2, 2], [["Shared rule"], ["Shared rule"], ["Solo A"], ["Solo B"]])
    await project.run()
    project.set_roadmap(project.roadmap.replace("- Shared rule\n", "- Shared rule\n- my note\n"))
    result = await gsd(project.workspace, "roadmap", "annotate-dependencies", "1")
    assert (
        "dropped 1 bullet(s) under the generated constraints heading" in result.stderr
        and '"my note"' in result.stderr
    )


async def test_a_hand_written_checklist_bullet_after_a_dropped_block_stays_out_of_the_plans_list(
    make,
) -> None:
    project = four(
        make, [1, 2, 3, 3], [["A"], ["B"], ["C"], ["D"]], roadmap=after_last_plan(ROADMAP4, GENERATED_BLOCK)
    )

    def rows() -> list[str]:
        return [ln for ln in project.roadmap.split("\n") if "-PLAN.md" in ln]

    await project.run()
    first = rows()
    assert (await project.run())["updated"] is False
    lines = project.roadmap.split("\n")
    last_plan = max(i for i, ln in enumerate(lines) if "-PLAN.md" in ln)
    assert lines.index("- [ ] confirm with design") > last_plan and rows() == first


async def test_a_markdown_link_bullet_after_the_list_does_not_block_annotation(make, gsd) -> None:
    roadmap = after_last_plan(ROADMAP4, "- [ADR-12](https://example.com/adr-12)\n")
    project = four(make, [1, 2, 3, 4], [["A"], ["B"], ["C"], ["D"]], roadmap=roadmap)
    result = await gsd(project.workspace, "roadmap", "annotate-dependencies", "1")
    assert parsed(result)["updated"] is True and result.stderr == ""
    assert "- [ADR-12](https://example.com/adr-12)" in project.roadmap


async def test_a_phase_with_no_plan_files_is_a_no_op(make) -> None:
    project = make("# Roadmap\n\n### Phase 1: Foundation\n**Goal:** Set up project\n")
    assert (await project.run())["updated"] is False


async def test_truths_with_colons_do_not_crash(make) -> None:
    truths = [
        "GET /foo/:id resolves to controller#show",
        "Class::Method is idempotent",
        '"Quoted truth with colon: inside"',
    ]
    roadmap = "# Roadmap\n\n### Phase 1: Foundation\n**Goal:** Set up project\n**Plans:** 1 plan\n\nPlans:\n- [ ] 01-01-PLAN.md — Repro plan\n"
    project = make(roadmap, {"01-01-PLAN.md": plan_template(1, truths)})
    assert isinstance((await project.run())["updated"], bool)


async def test_a_listed_plan_without_a_file_defaults_to_wave_one(make) -> None:
    roadmap = "# Roadmap\n\n### Phase 1: Foundation\n**Goal:** Set up project\n**Plans:** 2 plans\n\nPlans:\n- [ ] 01-01-PLAN.md — Known plan\n- [ ] 01-99-PLAN.md — Unknown plan (no PLAN.md)\n"
    project = make(roadmap, {"01-01-PLAN.md": plan_template(2)})
    await project.run()
    text = project.roadmap
    assert (
        text.index("**Wave 1**")
        < text.index("01-99-PLAN.md")
        < text.index("**Wave 2**")
        < text.index("01-01-PLAN.md")
    )


def phase_roadmap(heading: str, header: str, number_lines: list[str]) -> str:
    return "\n".join(["# Roadmap", "", heading, "", header, *number_lines, ""])


@pytest.mark.parametrize(
    "header",
    ["Plans: 2 plans", "Plans: 3 plans across 2 waves", "**Plans:** 2 plans", "Plans:", "**Plans:**"],
)
async def test_a_plans_header_with_inline_text_or_bold_is_detected(make, header: str) -> None:
    roadmap = phase_roadmap(
        "### Phase 1: Foundation", header, ["- [ ] 01-01-PLAN.md — Task A", "- [ ] 01-02-PLAN.md — Task B"]
    )
    project = make(
        roadmap, {"01-01-PLAN.md": make_plan("1", "01-01", 1), "01-02-PLAN.md": make_plan("1", "01-02", 2)}
    )
    out = await project.run()
    assert out["updated"] is True and out["waves"] == 2 and "Wave" in project.roadmap


@pytest.mark.parametrize(
    ("phase", "directory", "ids"),
    [
        ("02.3", "02.3-surgical-edit-ops", ["02.3-01", "02.3-02"]),
        ("001.10", "001.10-extended", ["001.10-01", "001.10-02"]),
    ],
)
async def test_a_decimal_plan_id_is_captured_whole_and_matched_to_its_wave(
    make, phase: str, directory: str, ids: list[str]
) -> None:
    roadmap = phase_roadmap(
        f"### Phase {phase}: Surgical edit ops",
        "Plans: 2 plans across 2 waves",
        [f"- [ ] {ids[0]}-PLAN.md — First", f"- [ ] {ids[1]}-PLAN.md — Second"],
    )
    project = make(
        roadmap,
        {f"{ids[0]}-PLAN.md": make_plan(phase, ids[0], 1), f"{ids[1]}-PLAN.md": make_plan(phase, ids[1], 2)},
        directory=directory,
    )
    out = await project.run(phase)
    assert out["updated"] is True and out["waves"] == 2
    assert "Wave 1" in project.roadmap and "Wave 2" in project.roadmap


async def test_a_leading_dot_plan_id_is_dropped(make) -> None:
    roadmap = phase_roadmap(
        "### Phase 1: Foundation",
        "Plans: 3 items",
        [
            "- [ ] 01-01-PLAN.md — Task A",
            "- [ ] .invalid-PLAN.md — Corrupted entry",
            "- [ ] 01-02-PLAN.md — Task B",
        ],
    )
    project = make(
        roadmap, {"01-01-PLAN.md": make_plan("1", "01-01", 1), "01-02-PLAN.md": make_plan("1", "01-02", 2)}
    )
    out = await project.run()
    assert out["updated"] is True and out["waves"] == 2 and ".invalid-PLAN.md" not in project.roadmap


async def test_a_bold_summary_line_and_a_bare_header_are_not_fused(make) -> None:
    roadmap = phase_roadmap(
        "### Phase 1: Foundation\n\n**Goal:** Set up project",
        "**Plans:** 3 plans\nPlans:",
        ["- [ ] 01-01-PLAN.md — A", "- [ ] 01-02-PLAN.md — B", "- [ ] 01-03-PLAN.md — C"],
    )
    plans = {f"01-0{n}-PLAN.md": make_plan("1", f"01-0{n}", 1 if n < 3 else 2) for n in (1, 2, 3)}
    project = make(roadmap, plans)
    assert (await project.run())["updated"] is True
    assert "plansPlans:" not in project.roadmap and "**Plans:** 3 plans\nPlans:" in project.roadmap


async def test_the_heading_to_header_spacing_is_kept(make) -> None:
    roadmap = "### Phase 1: Foundation\n\nPlans:\n- [ ] 01-01-PLAN.md — A\n- [ ] 01-02-PLAN.md — B\n"
    project = make(
        roadmap, {"01-01-PLAN.md": make_plan("1", "01-01", 1), "01-02-PLAN.md": make_plan("1", "01-02", 2)}
    )
    assert (await project.run())["updated"] is True
    assert (
        "### Phase 1: Foundation\n\nPlans:" in project.roadmap
        and "Foundation\n\n\nPlans:" not in project.roadmap
    )


async def test_a_padded_and_an_unpadded_phase_id_annotate_alike(make) -> None:
    roadmap = phase_roadmap(
        "### Phase 2.7: Seven", "Plans: 2 plans", ["- [ ] 02.7-01-PLAN.md — A", "- [ ] 02.7-02-PLAN.md — B"]
    )
    plans = {
        "02.7-01-PLAN.md": make_plan("2.7", "02.7-01", 1),
        "02.7-02-PLAN.md": make_plan("2.7", "02.7-02", 2),
    }
    padded, plain = make(roadmap, plans, "02.7-seven"), make(roadmap, plans, "02.7-seven")
    await padded.run("02.7")
    await plain.run("2.7")
    assert (
        padded.roadmap == plain.roadmap
        and "### Phase 2.7:" in padded.roadmap
        and "**Wave 2**" in padded.roadmap
    )


@pytest.mark.parametrize("shared", ["42"])
async def test_a_numeric_truth_shared_by_two_plans_is_surfaced(make, shared: str) -> None:
    project = make(
        ROADMAP2.replace("**Plans:** 2 plans\n", "**Plans:** 2 plans\n"),
        {"01-01-PLAN.md": plan_template(1, [shared]), "01-02-PLAN.md": plan_template(2, [shared])},
    )
    out = await project.run()
    assert out["cross_cutting_constraints"] == 1 and re.search(r"-\s*42\b", project.roadmap)


async def test_a_keyed_truth_with_a_numeric_value_uses_its_title(make) -> None:
    truth = "title: shared-rule\n      count: 3"
    project = make(
        ROADMAP2,
        {"01-01-PLAN.md": plan_template(1, [truth, "42"]), "01-02-PLAN.md": plan_template(2, [truth, "42"])},
    )
    out = await project.run()
    assert out["cross_cutting_constraints"] == 2
    assert "shared-rule" in project.roadmap and re.search(r"-\s*42\b", project.roadmap)


async def test_an_unresolvable_phase_is_declined_as_not_found(make, gsd) -> None:
    project = make("# Roadmap\n\n### Phase 1: Foundation\n**Goal:** Set up project\n")
    result = await gsd(project.workspace, "roadmap", "annotate-dependencies", "2")
    out = parsed(result)
    assert out["updated"] is False and out["reason"] == "phase 2 not found"
    assert result.stderr.startswith(
        '[gsd-tools] WARNING: roadmap annotate-dependencies skipped — phase "2" not found.'
    )


async def test_a_phase_without_plans_is_declined_apart_from_not_found(make, gsd) -> None:
    project = make("# Roadmap\n\n### Phase 1: Foundation\n**Goal:** Set up project\n")
    project.workspace.resolve(".planning/phases/01-foundation").mkdir(parents=True)
    project.workspace.resolve(".planning/phases/01-foundation/01-CONTEXT.md").write_text("# Context\n")
    result = await gsd(project.workspace, "roadmap", "annotate-dependencies", "1")
    out = parsed(result)
    assert out["reason"] == "phase 1 has no plans"
    assert result.stderr.startswith(
        '[gsd-tools] WARNING: roadmap annotate-dependencies skipped — phase "1" has no plans.'
    )


async def test_a_missing_roadmap_is_declined(tmp_path: Path, gsd) -> None:
    workspace = seed(tmp_path / "bare", {".planning/config.json": "{}"})
    result = await gsd(workspace, "roadmap", "annotate-dependencies", "1")
    assert parsed(result)["reason"] == "ROADMAP.md not found"
    assert result.stderr.startswith(
        "[gsd-tools] WARNING: roadmap annotate-dependencies skipped — ROADMAP.md not found."
    )


async def test_a_missing_phase_number_is_an_error(make, gsd) -> None:
    project = make(ROADMAP2)
    result = await gsd(project.workspace, "roadmap", "annotate-dependencies")
    assert result.exit_code == 1 and "phase number required" in result.stderr
