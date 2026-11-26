"""The probes: failing directions (rows ported from upstream's failing-direction tests) and command paths."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gsd_langgraph.planning.edge_probe import (
    EDGE_VALIDATORS,
    Item,
    ProbeError,
    Requirement,
    Resolution,
    analyze_coverage,
    analyze_items,
    applicable_categories,
    classify_shape,
    propose_edges,
    validate_resolution,
)
from gsd_langgraph.planning.probes import (
    extract_automated_commands,
    extract_declared_paths,
    extract_failing_directions,
    harvest_prior_verify_commands,
    probe_phase_failing_directions,
    probe_phase_verify_commands,
    resolve_failing_direction,
    resolve_verify_command_target,
)
from gsd_langgraph.planning.tree import PlanningTree
from gsd_langgraph.workspace.local import LocalWorkspace

from .conftest import MemoryWorkspace, write

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "upstream"


def task(body: str, name: str = "T") -> str:
    return f"<task><name>{name}</name><verify>{body}</verify></task>"


def auto(cmd: str) -> str:
    return f"<automated>{cmd}</automated>"


def fails(text: str) -> str:
    return f"<fails_when>{text}</fails_when>"


# -- failing direction: upstream rows -----------------------------------------------------------


def test_row1_pairs_a_statement_to_its_preceding_command() -> None:
    r = extract_failing_directions(task(auto("npm test") + fails("non-zero exit")))
    assert [(e.command, e.statement, e.status, e.severity, e.task) for e in r] == [
        ("npm test", "non-zero exit", "ok", "none", "T")
    ]


def test_row2_blocks_a_command_with_no_failing_direction() -> None:
    r = extract_failing_directions(task(auto("npm test")))
    assert [(e.status, e.severity) for e in r] == [("missing", "blocker")]


def test_row9_and_10_a_statement_binds_to_the_command_it_follows() -> None:
    r = extract_failing_directions(task(auto("a") + fails("fa") + auto("b")))
    assert [(e.command, e.status) for e in r] == [("a", "ok"), ("b", "missing")]
    r = extract_failing_directions(task(auto("a") + auto("b") + fails("fb")))
    assert [(e.command, e.status) for e in r] == [("a", "missing"), ("b", "ok")]


def test_row11_n_statements_pair_to_n_commands() -> None:
    body = "".join(auto(f"c{i}") + fails(f"f{i}") for i in range(5))
    r = extract_failing_directions(task(body))
    assert [(e.command, e.statement) for e in r] == [(f"c{i}", f"f{i}") for i in range(5)]


def test_row12b_the_first_statement_after_a_command_is_the_binding_one() -> None:
    r = extract_failing_directions(task(auto("a") + fails("first") + fails("second")))
    assert len(r) == 1 and r[0].statement == "first"


def test_row13_a_statement_bound_to_no_command_is_an_orphan_warning() -> None:
    r = extract_failing_directions(task(fails("alone")))
    assert [(e.command, e.status, e.severity) for e in r] == [("", "orphan", "warning")]


def test_row16_and_17_pairing_covers_outside_tasks_and_never_leaks_across_tasks() -> None:
    plan = auto("outside") + fails("f") + task(auto("inside"), "A") + task(fails("stray"), "B")
    r = extract_failing_directions(plan)
    by = {(e.task, e.command): e.status for e in r}
    assert by == {("A", "inside"): "missing", ("B", ""): "orphan", ("", "outside"): "ok"}


def test_row20_tolerates_attributes_on_the_opening_tag() -> None:
    r = extract_failing_directions(
        '<task><name>T</name><automated type="x">npm test</automated><fails_when kind="exit">non-zero</fails_when></task>'
    )
    assert r[0].status == "ok"


def test_row21_non_string_or_blank_input_yields_nothing() -> None:
    for bad in (None, 5, "", [1]):
        assert extract_failing_directions(bad) == [] and extract_automated_commands(bad) == []


def test_row22_a_bound_walk_on_pathological_unclosed_tags() -> None:
    text = "<automated>" * 50000
    assert extract_failing_directions(text) == []  # linear, no catastrophic backtracking


def test_row36_an_unclosed_opener_does_not_swallow_a_later_block() -> None:
    r = extract_failing_directions("<automated>broken\n<automated>good</automated><fails_when>f</fails_when>")
    assert [(e.command, e.status) for e in r] == [("good", "ok")]


def test_row14_and_15_empty_automated_and_blocks_without_commands_report_nothing() -> None:
    assert extract_failing_directions(task("<automated>   </automated>")) == []
    assert extract_failing_directions(task("no commands")) == []


def test_row18_crlf_text_gives_identical_verdicts() -> None:
    text = task(auto("npm test") + fails("non-zero exit"))
    assert [e.model_dump() for e in extract_failing_directions(text.replace("\n", "\r\n"))] == [
        e.model_dump() for e in extract_failing_directions(text)
    ]


@pytest.mark.parametrize("stmt,status", [("   ", "empty"), ("", "empty")])
def test_row3_whitespace_only_is_empty(stmt: str, status: str) -> None:
    assert resolve_failing_direction("npm test", stmt).status == status


@pytest.mark.parametrize("atom", ["tbd", "TBD", "ToDo", "n/a", "NA", "none", "unknown", "tba", "?", "-"])
def test_row4_every_placeholder_atom_is_rejected_case_insensitively(atom: str) -> None:
    r = resolve_failing_direction("npm test", atom)
    assert (r.status, r.severity) == ("placeholder", "blocker")


def test_row5_prose_that_merely_starts_with_a_placeholder_word_passes() -> None:
    assert resolve_failing_direction("npm test", "TBD in the harness output").status == "ok"
    assert resolve_failing_direction("npm test", 'exit != 0 or "<error>" in output').status == "ok"  # row 19


def test_row6_7_8_the_missing_sentinel_is_exempt_and_consumes_nothing() -> None:
    assert resolve_failing_direction("MISSING — Wave 0 must create tests", None).status == "sentinel"
    assert resolve_failing_direction("MISSING", "x").status == "sentinel"
    r = extract_failing_directions(task(auto("MISSING — Wave 0") + fails("f") + auto("npm test")))
    assert [(e.status) for e in r] == ["sentinel", "missing"]


def test_row34_35_an_env_assignment_named_missing_is_judged_not_exempted() -> None:
    assert resolve_failing_direction("MISSING=1 npm test", None).status == "missing"
    for cmd in ("MISSING — Wave 0 must create x", "MISSING", "MISSING\tfoo"):
        assert resolve_failing_direction(cmd, None).status == "sentinel"


def test_a_closed_enum_for_non_string_input() -> None:
    r = resolve_failing_direction(None, None)
    assert r.status == "orphan" and r.command == ""
    assert resolve_failing_direction(5, None).status == "orphan"


async def test_row25_counts_aggregate_across_plans_and_an_unreadable_dir_is_not_ok(tmp_path: Path) -> None:
    d = ".planning/phases/01-a"
    write(tmp_path, f"{d}/01-01-PLAN.md", task(auto("a")) + task(auto("b") + fails("f")))
    write(tmp_path, f"{d}/01-02-PLAN.md", task(auto("c") + fails("TBD")))
    tree = PlanningTree(LocalWorkspace(tmp_path))
    p = await probe_phase_failing_directions(tree, d)
    assert p.status == "blocked" and p.counts.model_dump() == {"blocker": 2, "warning": 0, "total": 3}
    assert [c.plan for c in p.commands] == ["01-01-PLAN.md", "01-01-PLAN.md", "01-02-PLAN.md"]
    ok = tmp_path / "ok"
    write(ok, f"{d}/01-01-PLAN.md", task(auto("a") + fails("f")))
    assert (await probe_phase_failing_directions(PlanningTree(LocalWorkspace(ok)), d)).status == "ok"
    gone = await probe_phase_failing_directions(tree, ".planning/phases/09-none")
    assert gone.status == "unresolvable" and gone.read_error  # could not look: never "nothing to report"


async def test_row23_an_unreadable_plan_reports_a_read_error_rather_than_a_clean_pass(tmp_path: Path) -> None:
    ws = MemoryWorkspace({".planning/phases/01-a/01-01-PLAN.md": task(auto("a") + fails("f"))})
    tree = PlanningTree(ws)
    orig = ws.read_text

    async def flaky(path: str) -> str:
        if path.endswith("01-02-PLAN.md"):
            raise PermissionError(path)
        return await orig(path)

    ws.files[".planning/phases/01-a/01-02-PLAN.md"] = "x"
    ws.read_text = flaky  # type: ignore[method-assign]
    # PlanningTree.read maps only missing files to None, so a permission error propagates as a failure to read
    with pytest.raises(PermissionError):
        await probe_phase_failing_directions(tree, ".planning/phases/01-a")


async def test_row28_adding_fails_when_does_not_change_the_command_extraction() -> None:
    a = extract_automated_commands(task(auto("x") + auto("y")))
    b = extract_automated_commands(task(auto("x") + fails("f") + auto("y") + fails("g")))
    assert [c.command for c in a] == [c.command for c in b] == ["x", "y"]


# -- command paths ------------------------------------------------------------------------------


def ws(files: dict[str, str]) -> MemoryWorkspace:
    return MemoryWorkspace(files, root="/proj")


async def test_a_cd_into_a_missing_directory_is_a_blocker_and_a_declared_one_is_pending() -> None:
    w = ws({"README.md": "x"})
    r = await resolve_verify_command_target(w, "cd frontend && npm run lint")
    assert (r.status, r.severity, r.reason, r.form, r.raw_target) == (
        "broken",
        "blocker",
        "missing_dir",
        "cd",
        "frontend",
    )
    pending = await resolve_verify_command_target(
        w, "cd frontend && npm run lint", declared_paths=["frontend/package.json"]
    )
    assert (pending.status, pending.severity) == ("pending_creation", "none")


async def test_the_issue_2401_shape_cd_up_to_a_missing_sibling_is_a_blocker() -> None:
    r = await resolve_verify_command_target(ws({"x": "y"}), "cd ../../frontend && npm run lint")
    assert (r.status, r.reason) == ("broken", "missing_dir")


async def test_a_bare_ancestor_climb_and_a_foreign_absolute_path_are_outside_root_warnings() -> None:
    w = ws({"a/b.txt": "x"})
    for cmd in ("cd .. && ls", "cd ../.. && ls", "cd /elsewhere/dir && ls"):
        r = await resolve_verify_command_target(w, cmd)
        assert (r.status, r.severity, r.reason) == ("ok", "warning", "outside_root"), cmd
    inside = await resolve_verify_command_target(w, "cd /proj/a && ls")
    assert inside.status == "ok" and inside.severity == "none"


async def test_dynamic_paths_are_unresolvable_warnings_never_guessed() -> None:
    w = ws({"a/b.txt": "x"})
    for cmd in ('cd "$FRONTEND" && ls', "cd ~/web && ls", "cd src/* && ls", "cd `pwd` && ls"):
        r = await resolve_verify_command_target(w, cmd)
        assert (r.status, r.severity, r.reason) == ("unresolvable", "warning", "dynamic_path"), cmd
    assert (
        await resolve_verify_command_target(w, "cd RUNNER~1 && ls")
    ).reason == "missing_dir"  # a tilde elsewhere is an ordinary character


async def test_npm_needs_a_package_json_and_the_script() -> None:
    w = ws(
        {
            "web/package.json": json.dumps({"scripts": {"lint": "eslint ."}}),
            "api/readme.md": "x",
            "mk/Makefile": "all:\n",
        }
    )
    assert (await resolve_verify_command_target(w, "cd web && npm run lint")).severity == "none"
    miss = await resolve_verify_command_target(w, "cd web && npm run build")
    assert (miss.status, miss.severity, miss.reason, miss.script) == (
        "ok",
        "warning",
        "script_missing",
        "build",
    )
    nm = await resolve_verify_command_target(w, "cd api && npm test")
    assert (nm.status, nm.severity, nm.reason) == ("broken", "blocker", "no_manifest")
    assert (await resolve_verify_command_target(w, "cd mk && make test")).severity == "none"
    assert (await resolve_verify_command_target(w, "cd api && make test")).reason == "no_manifest"


async def test_the_prefix_form_and_quoted_paths() -> None:
    w = ws({"my dir/package.json": json.dumps({"scripts": {"lint": "x"}}), "web/package.json": "{bad json"})
    r = await resolve_verify_command_target(w, 'npm --prefix "my dir" run lint')
    assert (r.form, r.status, r.severity) == ("prefix", "ok", "none")
    assert (
        await resolve_verify_command_target(w, "npm --prefix=./web run lint")
    ).reason == "manifest_unreadable"
    assert (await resolve_verify_command_target(w, "npm --prefix nowhere test")).reason == "missing_dir"


async def test_chained_cd_folds_left_to_right_with_absolute_reset() -> None:
    w = ws({"a/b/package.json": json.dumps({"scripts": {"t": "x"}})})
    assert (await resolve_verify_command_target(w, "cd a && cd b && npm run t")).severity == "none"
    assert (
        await resolve_verify_command_target(w, "cd a && cd /elsewhere && npm run t")
    ).reason == "outside_root"


async def test_entity_escaped_ampersands_give_the_same_verdict() -> None:
    w = ws({"src/x.py": "x"})
    a = await resolve_verify_command_target(w, "cd src &amp;&amp; pytest")
    b = await resolve_verify_command_target(w, "cd src && pytest")
    assert (a.status, a.raw_target) == (b.status, b.raw_target) == ("ok", "src")  # #4730


async def test_non_applicable_and_sentinel_commands() -> None:
    w = ws({})
    for cmd in ("pytest -q", "", "   "):
        assert (await resolve_verify_command_target(w, cmd)).status == "not_applicable"
    assert (await resolve_verify_command_target(w, "MISSING — Wave 0 must create it")).sentinel
    assert (await resolve_verify_command_target(w, 5)).command == ""


def test_declared_paths_come_from_files_blocks_and_the_artifacts_section() -> None:
    text = "<files>a/x.py, b/y.py\nc.py</files>\n\n## Artifacts this phase produces\n\n- web/package.json\n- docs/\n\n## Other\n- nope\n"
    assert extract_declared_paths(text) == ["a/x.py", "b/y.py", "c.py", "web/package.json", "docs/"]


async def test_probe_phase_counts_and_status_priority(tmp_path: Path) -> None:
    d = ".planning/phases/01-a"
    write(tmp_path, "ok/package.json", json.dumps({"scripts": {"t": "x"}}))
    write(
        tmp_path,
        f"{d}/01-01-PLAN.md",
        task(auto("cd ok && npm run t")) + task(auto("cd gone && ls")) + task(auto("pytest")),
    )
    tree = PlanningTree(LocalWorkspace(tmp_path))
    p = await probe_phase_verify_commands(tree, d)
    assert p.status == "broken" and p.counts.model_dump() == {"blocker": 1, "warning": 0, "total": 3}
    assert [c.status for c in p.commands] == ["ok", "broken", "not_applicable"]
    assert (await probe_phase_verify_commands(tree, ".planning/phases/09-x")).status == "unresolvable"


async def test_harvest_walks_back_at_most_three_phases_for_proven_commands(tmp_path: Path) -> None:
    write(tmp_path, ".planning/phases/01-a/01-01-PLAN.md", task(auto("pytest tests/a")))
    write(tmp_path, ".planning/phases/02-b/02-01-PLAN.md", task("no commands"))
    write(
        tmp_path,
        ".planning/phases/03-c/03-01-PLAN.md",
        task(auto("pytest tests/c") + auto("pytest tests/c") + auto("make lint")),
    )
    write(tmp_path, ".planning/phases/notes/x.md", "x")
    tree = PlanningTree(LocalWorkspace(tmp_path))
    cmds, err = await harvest_prior_verify_commands(tree, "4")
    assert (
        [c.command for c in cmds] == ["pytest tests/c", "make lint"] and cmds[0].phase == "03" and err is None
    )  # deduplicated, nearest first
    cmds, _ = await harvest_prior_verify_commands(tree, "3")
    assert [(c.phase, c.command) for c in cmds] == [
        ("01", "pytest tests/a")
    ]  # 02 has none: the walk goes on to 01
    cmds, _ = await harvest_prior_verify_commands(tree, "3", lookback=1)
    assert cmds == []  # the lookback bound


# -- the edge probe on upstream's fixtures --------------------------------------------------------


@pytest.mark.parametrize("name", sorted(p.name for p in (FIXTURES / "edge-probe-fixtures").iterdir()))
def test_edge_probe_fixture(name: str) -> None:
    d = FIXTURES / "edge-probe-fixtures" / name
    reqs = [Requirement(**r) for r in json.loads((d / "requirements.json").read_text())]
    res = (
        [Resolution(**r) for r in json.loads((d / "resolutions.json").read_text())]
        if (d / "resolutions.json").exists()
        else []
    )
    assert analyze_coverage(reqs, res).as_upstream() == json.loads((d / "expected-coverage.json").read_text())


def test_shape_cues_and_categories() -> None:
    assert classify_shape("Round a number to N decimal places") == ["numeric-range"]
    assert classify_shape("Merge overlapping ranges of items") == ["collection"]
    assert classify_shape("nothing relevant here") == []
    assert applicable_categories(["text", "stateful"]) == ["empty", "encoding", "idempotency", "concurrency"]
    only = propose_edges(Requirement(id="R", text="whatever", shapes=["io"]))
    assert [i.category for i in only] == ["concurrency"]
    un = propose_edges(Requirement(id="R", text="whatever"))
    assert un[0].category == "unclassified" and un[0].probe == "unclassified — review manually"


def test_edge_probe_rejects_malformed_input_rather_than_reading_it_as_coverage() -> None:
    req = Requirement(id="R1", text="Round a number")
    with pytest.raises(ProbeError, match="duplicate requirement id"):
        analyze_coverage([req, req])
    with pytest.raises(ProbeError, match="unknown resolution"):
        analyze_coverage(
            [req], [Resolution(requirement_id="R1", category="encoding", status="dismissed", reason="x")]
        )
    with pytest.raises(ProbeError, match="duplicate resolution"):
        r = Resolution(requirement_id="R1", category="boundary", status="dismissed", reason="x")
        analyze_coverage([req], [r, r])
    with pytest.raises(ProbeError, match="invalid shape"):
        propose_edges(Requirement(id="R", shapes=["bogus"]))
    with pytest.raises(ProbeError):
        propose_edges(Requirement(id="R"))
    with pytest.raises(ProbeError, match="unknown category"):
        analyze_items([Item(requirement_id="R", category="zzz", probe="")], [], EDGE_VALIDATORS)


def test_resolution_status_rules() -> None:
    v = EDGE_VALIDATORS
    ok = Resolution(
        requirement_id="R",
        category="boundary",
        status="resolved",
        verification="explicit",
        resolution="half-even",
    )
    assert validate_resolution(ok, v)
    for bad in (
        Resolution(requirement_id="R", category="boundary", status="resolved", verification="explicit"),
        Resolution(requirement_id="R", category="boundary", status="resolved", resolution="x"),
        Resolution(
            requirement_id="R", category="boundary", status="resolved", verification="weak", resolution="x"
        ),
        Resolution(requirement_id="R", category="boundary", status="dismissed", reason=" "),
        Resolution(
            requirement_id="R", category="boundary", status="dismissed", reason="r", verification="explicit"
        ),
        Resolution(requirement_id="R", category="boundary", status="unresolved", reason="r"),
    ):
        with pytest.raises(ProbeError):
            validate_resolution(bad, v)
