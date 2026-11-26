"""Plans: document parsing, summary pairing, the index (waves, ready, blocked_by), file overlap."""

from __future__ import annotations

from pathlib import Path

import pytest

from gsd_langgraph.planning.plans import (
    HaltNode,
    compute_halt_propagation,
    extract_canonical_plan_id,
    find_orphan_summaries,
    find_unsummarized_plans,
    index_phase,
    is_blocked_status,
    is_canonical_plan_file,
    is_halted_status,
    is_root_plan_file,
    parse_plan_document,
    partition_by_file_overlap,
    plan_row_pattern,
    scan_phase_plans,
    summary_candidates,
    tick_plan_row,
    wave_has_overlap,
)
from gsd_langgraph.planning.tree import PlanningTree
from gsd_langgraph.workspace.local import LocalWorkspace

from .conftest import MemoryWorkspace, plan_text, summary_text, write

PHASE = ".planning/phases/01-foundation"


def make(tmp_path: Path, files: dict[str, str]) -> PlanningTree:
    for rel, text in files.items():
        write(tmp_path, f"{PHASE}/{rel}", text)
    return PlanningTree(LocalWorkspace(tmp_path))


# -- the plan document --------------------------------------------------------------------------


def test_plan_document_reads_scheduling_frontmatter_and_tasks() -> None:
    doc = parse_plan_document(
        plan_text(
            wave=2,
            deps="[01-01]",
            files="[a.py, b.py]",
            auto="false",
            extra="agent_hint: gsd-ui-executor\ngap_closure: true\n",
        )
    )
    assert doc.declared_wave == 2 and doc.depends_on == ["01-01"] and doc.files_modified == ["a.py", "b.py"]
    assert doc.autonomous is False and doc.agent_hint == "gsd-ui-executor" and doc.gap_closure is True
    assert doc.task_count == 1 and doc.tasks[0].name == "Task one" and doc.tasks[0].planned_files == ["a.py"]
    assert doc.objective == "Do the thing for 01"


def test_plan_document_defaults_and_strict_gap_closure() -> None:
    doc = parse_plan_document("---\nphase: 1\ngap_closure: True\nwave: nope\n---\nbody")
    assert (
        doc.autonomous is True
        and doc.declared_wave is None
        and doc.gap_closure is False
        and doc.agent_hint is None
    )


def test_checkpoint_tasks_are_not_malformed_auto_tasks_and_attributes_are_read() -> None:
    text = '<task type="checkpoint:human-verify"><decision>x</decision></task>\n<task type="auto" tdd="true" tracker-id="beads:GSD-42"><name> A\n  b </name><files>x.py,\ny.py</files><acceptance_criteria>\n- one\n- two\n</acceptance_criteria></task>'
    doc = parse_plan_document(text)
    assert [t.kind for t in doc.tasks] == ["checkpoint", "auto"]
    auto = doc.tasks[1]
    assert (
        auto.name == "A b"
        and auto.planned_files == ["x.py", "y.py"]
        and auto.acceptance_criteria == ["one", "two"]
    )
    assert auto.tdd == "true" and auto.tracker_id == "beads:GSD-42"


def test_markdown_task_headings_are_the_legacy_fallback() -> None:
    assert parse_plan_document("## Task 1: a\n## Task 2: b\n").task_count == 2


def test_an_unclosed_task_does_not_swallow_its_sibling() -> None:
    assert parse_plan_document("<task><name>a</name>\n<task><name>b</name></task>").task_count == 2


# -- file names and pairing -------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,expected",
    [
        ("01-01-PLAN.md", "01-01"),
        ("68-01-scaffolding-PLAN.md", "68-01"),
        ("3A-01-PLAN.md", "3A-01"),
        ("46-6-rs-PLAN.md", "46-6-rs"),
        ("14-2026-photos-PLAN.md", "14-2026-photos"),
        ("01-01-SUMMARY.md", "01-01"),
        ("setup-PLAN.md", "setup"),
    ],
)
def test_canonical_plan_id(name: str, expected: str) -> None:
    assert extract_canonical_plan_id(name) == expected


def test_summary_candidates_cover_the_three_naming_forms_and_the_canonical_id() -> None:
    assert "01-01-SUMMARY.md" in summary_candidates("01-01-PLAN.md")
    assert "plans/SUMMARY-01.md" in summary_candidates("plans/PLAN-01.md")
    assert "PLAN-SUMMARY.md" in summary_candidates("PLAN.md")
    assert "3-01-SUMMARY.md" in summary_candidates("3-PLAN-01-setup.md")
    assert "68-01-SUMMARY.md" in summary_candidates("68-01-scaffolding-PLAN.md")


def test_pairing_ignores_stray_summaries() -> None:
    plans = ["30-01-PLAN.md"]
    summaries = ["30-01-SUMMARY.md", "30-FIX-CR02-SUMMARY.md", "30-GAPCLOSURE-SUMMARY.md"]
    assert find_unsummarized_plans(plans, summaries) == []
    assert find_orphan_summaries(plans, summaries) == ["30-FIX-CR02-SUMMARY.md", "30-GAPCLOSURE-SUMMARY.md"]
    assert find_unsummarized_plans(["30-02-PLAN.md"], summaries) == ["30-02-PLAN.md"]


def test_plan_file_predicates() -> None:
    assert (
        is_root_plan_file("01-01-PLAN.md")
        and is_root_plan_file("PLAN.md")
        and is_root_plan_file("3-PLAN-01-setup.md")
    )
    for name in (
        "REPLAN-INPUTS.md",
        "PLANNING-NOTES.md",
        "01-OUTLINE.md",
        "01-01-PLAN-REVIEW.md",
        "01-01.pre-bounce.md",
        "01-PLAN-01-SUMMARY.md",
    ):
        assert not is_root_plan_file(name), name
    assert is_canonical_plan_file("01-01-PLAN.md") and not is_canonical_plan_file("3-PLAN-01-setup.md")
    assert is_canonical_plan_file("plans/PLAN-01.md")


def test_status_words_ignore_a_trailing_comment() -> None:
    assert is_halted_status("halted # designed stop") and not is_halted_status("halted#nospace")
    assert is_blocked_status("Blocked") and not is_blocked_status("complete")


def test_plan_row_boundary_does_not_tick_a_longer_id() -> None:
    text = "Plans:\n- [ ] 47-10: ten\n- [ ] 47-1: one\n"
    ticked = tick_plan_row(text, "47-1")
    assert "- [x] 47-1: one" in ticked and "- [ ] 47-10: ten" in ticked
    assert plan_row_pattern("01-01", anchored=True).match("- [ ] **01-01**: a")


# -- the scan ---------------------------------------------------------------------------------


async def test_scan_counts_plans_summaries_and_excludes_superseded_and_blocked(tmp_path: Path) -> None:
    tree = make(
        tmp_path,
        {
            "01-01-PLAN.md": plan_text(),
            "01-02-PLAN.md": plan_text(plan="02"),
            "01-03-PLAN.md": "---\nstatus: superseded\n---\n",
            "01-01-SUMMARY.md": summary_text(),
            "01-02-SUMMARY.md": summary_text(plan="02", status="blocked"),
        },
    )
    scan = await scan_phase_plans(tree, PHASE)
    assert (
        scan.plan_count == 2 and scan.summary_count == 1
    )  # superseded dropped; blocked is no completion record
    assert scan.all_plan_files == ["01-01-PLAN.md", "01-02-PLAN.md", "01-03-PLAN.md"]
    assert not scan.completed


async def test_a_phase_whose_plans_are_all_superseded_reads_complete(tmp_path: Path) -> None:
    tree = make(tmp_path, {"01-01-PLAN.md": "---\nstatus: superseded\n---\n"})
    scan = await scan_phase_plans(tree, PHASE)
    assert scan.plan_count == 0 and scan.completed


async def test_scan_sees_the_nested_plans_layout(tmp_path: Path) -> None:
    tree = make(tmp_path, {"plans/PLAN-01.md": plan_text(), "plans/SUMMARY-01.md": summary_text()})
    scan = await scan_phase_plans(tree, PHASE)
    assert scan.has_nested_plans and scan.plan_count == 1 and scan.summary_count == 1


async def test_scan_of_a_missing_directory_is_unreadable_not_empty(tmp_path: Path) -> None:
    scan = await scan_phase_plans(PlanningTree(LocalWorkspace(tmp_path)), ".planning/phases/09-nope")
    assert not scan.readable


# -- the index ---------------------------------------------------------------------------------


async def test_waves_come_from_depends_on_not_from_the_declared_wave(tmp_path: Path) -> None:
    tree = make(
        tmp_path,
        {
            "01-01-PLAN.md": plan_text(plan="01", wave=1),
            "01-02-PLAN.md": plan_text(plan="02", wave=1, deps="[01-01]"),
            "01-03-PLAN.md": plan_text(plan="03", wave=2, deps="[01-01, 01-02]"),
            "01-04-PLAN.md": plan_text(plan="04", wave=1),
        },
    )
    idx = await index_phase(tree, PHASE, "01")
    assert idx.waves == {"1": ["01-01", "01-04"], "2": ["01-02"], "3": ["01-03"]}
    assert any("declared wave: 1 but depends_on DAG places it in wave 2" in w for w in idx.warnings)
    assert idx.plan("01-03").depends_on == ["01-01", "01-02"]


async def test_ready_requires_every_dependency_to_have_a_summary(tmp_path: Path) -> None:
    tree = make(
        tmp_path,
        {
            "01-01-PLAN.md": plan_text(plan="01"),
            "01-02-PLAN.md": plan_text(plan="02", deps="[01-01]"),
            "01-03-PLAN.md": plan_text(plan="03", deps="[01-02]"),
        },
    )
    idx = await index_phase(tree, PHASE, "01")
    assert idx.ready_plans == ["01-01"]
    assert idx.runnable == [
        "01-01",
        "01-02",
        "01-03",
    ]  # runnable says nothing about completion evidence (#4628)
    assert idx.plan("01-02").ready is False and idx.plan("01-02").unresolved_dependencies == ["01-01"]
    write(tmp_path, f"{PHASE}/01-01-SUMMARY.md", summary_text())
    idx = await index_phase(tree, PHASE, "01")
    assert idx.ready_plans == ["01-02"] and idx.incomplete == ["01-02", "01-03"]
    assert idx.plan("01-01").ready is None and idx.plan("01-01").has_summary


async def test_halted_summary_blocks_transitive_dependents(tmp_path: Path) -> None:
    tree = make(
        tmp_path,
        {
            "01-01-PLAN.md": plan_text(plan="01"),
            "01-01-SUMMARY.md": summary_text(status="halted # designed stop"),
            "01-02-PLAN.md": plan_text(plan="02", deps="[01-01]"),
            "01-03-PLAN.md": plan_text(plan="03", deps="[01-02]"),
            "01-04-PLAN.md": plan_text(plan="04"),
        },
    )
    idx = await index_phase(tree, PHASE, "01")
    assert idx.plan("01-01").halted
    assert idx.plan("01-02").blocked_by == ["01-01"] and idx.plan("01-03").blocked_by == ["01-01"]
    assert idx.runnable == ["01-04"] and idx.ready_plans == ["01-04"]


async def test_an_unresolved_depends_on_token_is_named_and_never_ready(tmp_path: Path) -> None:
    tree = make(tmp_path, {"01-01-PLAN.md": plan_text(plan="01", deps="[99-99]")})
    idx = await index_phase(tree, PHASE, "01")
    assert idx.plan("01-01").ready is False and idx.plan("01-01").unresolved_dependencies == ["99-99"]
    assert any("depends_on token '99-99' does not resolve" in w for w in idx.warnings)
    assert not any("declared wave" in w for w in idx.warnings)


async def test_bare_plan_number_and_canonical_id_resolve(tmp_path: Path) -> None:
    tree = make(
        tmp_path,
        {
            "01-01-setup-PLAN.md": plan_text(plan="01"),
            "01-02-PLAN.md": plan_text(plan="02", deps='["01"]'),
            "01-03-PLAN.md": plan_text(plan="03", deps="[01-01]"),
        },
    )
    idx = await index_phase(tree, PHASE, "01")
    assert idx.plan("01-02-PLAN.md".replace("-PLAN.md", "")).wave == 2
    assert idx.plan("01-03").wave == 2 and not any("does not resolve" in w for w in idx.warnings)


async def test_a_dependency_cycle_is_an_error(tmp_path: Path) -> None:
    tree = make(
        tmp_path,
        {
            "01-01-PLAN.md": plan_text(plan="01", deps="[01-02]"),
            "01-02-PLAN.md": plan_text(plan="02", deps="[01-01]"),
        },
    )
    idx = await index_phase(tree, PHASE, "01")
    assert idx.error and "cycle" in idx.error and "01-01" in idx.error


async def test_case_folded_id_collision_is_an_error() -> None:
    tree = PlanningTree(
        MemoryWorkspace({f"{PHASE}/01-a-PLAN.md": plan_text(), f"{PHASE}/01-A-PLAN.md": plan_text()})
    )
    idx = await index_phase(tree, PHASE, "01")
    assert idx.error and "collision" in idx.error


async def test_index_reports_files_agent_hint_checkpoints_and_gap_closure(tmp_path: Path) -> None:
    tree = make(
        tmp_path,
        {
            "01-01-PLAN.md": plan_text(
                plan="01", files="[a.py, b.py]", extra="agent_hint: gsd-ui-executor\n", auto="false"
            ),
            "01-02-PLAN.md": plan_text(plan="02", extra="gap_closure: true\nfiles_deleted: [old.py]\n"),
        },
    )
    idx = await index_phase(tree, PHASE, "01")
    p1, p2 = idx.plan("01-01"), idx.plan("01-02")
    assert (
        p1.agent_hint == "gsd-ui-executor"
        and p1.files_modified == ["a.py", "b.py"]
        and p1.autonomous is False
    )
    assert idx.has_checkpoints and p2.gap_closure and p2.files_deleted == ["old.py"] and p2.agent_hint is None
    assert p1.task_count == 1


async def test_non_canonical_plan_names_are_warned_about_not_scheduled(tmp_path: Path) -> None:
    tree = make(tmp_path, {"01-01-PLAN.md": plan_text(), "01-PLAN-02-setup.md": plan_text(plan="02")})
    idx = await index_phase(tree, PHASE, "01")
    assert [p.id for p in idx.plans] == ["01-01"] and idx.warning and "01-PLAN-02-setup.md" in idx.warning


async def test_wave_zero_shifts_the_numbering(tmp_path: Path) -> None:
    tree = make(
        tmp_path,
        {
            "01-01-PLAN.md": plan_text(plan="01", wave=0),
            "01-02-PLAN.md": plan_text(plan="02", wave=1, deps="[01-01]"),
        },
    )
    idx = await index_phase(tree, PHASE, "01")
    assert idx.waves == {"0": ["01-01"], "1": ["01-02"]}


def test_halt_propagation_fails_closed_for_a_cycle() -> None:
    nodes = [
        HaltNode(id="a", resolved_depends_on=["b"]),
        HaltNode(id="b", resolved_depends_on=["a"]),
        HaltNode(id="c"),
    ]
    order, blocked = compute_halt_propagation(nodes)
    assert order == ["c"] and blocked["a"] == ["b"] and blocked["b"] == ["a"] and "c" not in blocked


# -- file overlap (ported from upstream file-overlap-partitioner tests) --------------------------


def test_overlapping_plans_get_separate_stages() -> None:
    assert partition_by_file_overlap(
        [("p1", ["shared.ts"]), ("p2", ["shared.ts"]), ("p3", ["shared.ts"])]
    ) == [["p1"], ["p2"], ["p3"]]


def test_disjoint_plans_coalesce_into_stage_zero() -> None:
    stages = partition_by_file_overlap([("p1", ["a.ts"]), ("p2", ["b.ts"]), ("p3", ["c.ts"])])
    assert len(stages) == 1 and sorted(stages[0]) == ["p1", "p2", "p3"]


def test_empty_file_sets_never_collide() -> None:
    assert partition_by_file_overlap([("p1", [])]) == [["p1"]]
    assert partition_by_file_overlap([("p1", []), ("p2", [])]) == [["p1", "p2"]]


def test_duplicate_ids_are_placed_independently() -> None:
    assert partition_by_file_overlap([("p1", ["a.ts"]), ("p1", ["a.ts"])]) == [["p1"], ["p1"]]
    assert partition_by_file_overlap([("p1", ["a.ts"]), ("p1", ["b.ts"])]) == [["p1", "p1"]]


def test_chain_overlap_is_first_fit() -> None:
    assert partition_by_file_overlap([("p1", ["a"]), ("p2", ["a", "b"]), ("p3", ["b"])]) == [
        ["p1", "p3"],
        ["p2"],
    ]


async def test_a_wave_with_overlapping_files_is_sequential(tmp_path: Path) -> None:
    tree = make(
        tmp_path,
        {
            "01-01-PLAN.md": plan_text(plan="01", files="[x.py]"),
            "01-02-PLAN.md": plan_text(plan="02", files="[x.py]"),
            "01-03-PLAN.md": plan_text(plan="03", files="[z.py]"),
        },
    )
    idx = await index_phase(tree, PHASE, "01")
    assert wave_has_overlap(idx.plans, idx.waves["1"])
    assert not wave_has_overlap(idx.plans, ["01-01", "01-03"])


# -- discovery (ready-wave gate and partial wave) ---------------------------------------------------

from gsd_langgraph.planning.plans import incomplete_after_wave, select_plans_to_execute  # noqa: E402


async def test_discovery_dispatches_only_ready_plans_and_names_the_skipped(tmp_path: Path) -> None:
    tree = make(
        tmp_path,
        {
            "01-01-PLAN.md": plan_text(plan="01"),
            "01-02-PLAN.md": plan_text(plan="02", deps="[01-01]"),
            "01-03-PLAN.md": plan_text(plan="03", extra="gap_closure: true\n"),
        },
    )
    idx = await index_phase(tree, PHASE, "01")
    sel = select_plans_to_execute(idx)
    assert [p.id for p in sel.plans] == ["01-01", "01-03"] and sel.skipped_not_ready == [("01-02", ["01-01"])]
    assert (
        "Skipping 01-02: incomplete predecessor 01-01" in sel.messages and not sel.waiting
    )  # a ready plan was dispatched
    assert [p.id for p in select_plans_to_execute(idx, gaps_only=True).plans] == ["01-03"]
    assert [p.id for p in select_plans_to_execute(idx, wave=2).plans] == [] and select_plans_to_execute(
        idx, wave=1
    ).waves == [["01-01", "01-03"]]


async def test_a_phase_whose_only_plans_wait_on_predecessors_is_waiting_not_done(tmp_path: Path) -> None:
    tree = make(
        tmp_path,
        {
            "01-02-PLAN.md": plan_text(plan="02", deps="[01-01]"),
            "01-01-PLAN.md": plan_text(plan="01"),
            "01-01-SUMMARY.md": summary_text(status="blocked"),
        },
    )
    idx = await index_phase(tree, PHASE, "01")
    assert idx.plan("01-01").has_summary is False  # a blocked SUMMARY is no completion record
    only_waiting = select_plans_to_execute(
        idx.model_copy(update={"plans": [p for p in idx.plans if p.id == "01-02"]})
    )
    assert (
        only_waiting.waiting
        and not only_waiting.plans
        and "Phase waiting: 01-02 await incomplete predecessors 01-01" in only_waiting.messages[-1]
    )


async def test_all_summarized_and_the_partial_wave_remainder(tmp_path: Path) -> None:
    tree = make(
        tmp_path,
        {
            "01-01-PLAN.md": plan_text(plan="01"),
            "01-01-SUMMARY.md": summary_text(),
            "01-02-PLAN.md": plan_text(plan="02", deps="[01-01]"),
        },
    )
    idx = await index_phase(tree, PHASE, "01")
    assert incomplete_after_wave(idx) == ["01-02"] and incomplete_after_wave(idx, gaps_only=True) == []
    write(tmp_path, f"{PHASE}/01-02-SUMMARY.md", summary_text(plan="02"))
    idx = await index_phase(tree, PHASE, "01")
    assert select_plans_to_execute(idx).all_summarized and incomplete_after_wave(idx) == []


async def test_a_halted_plan_blocks_its_dependents_in_discovery(tmp_path: Path) -> None:
    tree = make(
        tmp_path,
        {
            "01-01-PLAN.md": plan_text(plan="01"),
            "01-01-SUMMARY.md": summary_text(status="halted"),
            "01-02-PLAN.md": plan_text(plan="02", deps="[01-01]"),
        },
    )
    sel = select_plans_to_execute(await index_phase(tree, PHASE, "01"))
    assert [p.id for p in sel.skipped_blocked] == ["01-02"] and not sel.plans and not sel.waiting
