"""The gates and QUERIES: verdict mapping, drift, schema, coverage, threat ids, UI, post-merge, regression, predicates."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from gsd_langgraph.config import GSDConfig
from gsd_langgraph.hooks import GateVerdict, HookInput
from gsd_langgraph.planning import commands as cmd
from gsd_langgraph.planning.coverage import (
    extract_threat_register_ids,
    find_duplicate_threat_ids,
    gap_analysis,
    normalize_phase_req_ids,
    parse_requirements_md,
    requirements_coverage,
)
from gsd_langgraph.planning.drift import (
    check_schema_drift,
    choose_affected_paths,
    classify_file,
    compute_context_drift,
    detect_drift,
    display_safe_path,
    is_path_mapped,
    read_mapped_commit,
    sanitize_paths,
    write_mapped_commit,
)
from gsd_langgraph.planning.gates import (
    QUERIES,
    check_codebase_drift,
    check_post_merge,
    check_regression,
    check_requirements_coverage,
    check_tdd_red_evidence,
    check_threat_ids,
    check_ui_plan_gate,
    check_ui_presence,
    check_verify_command_paths,
    check_verify_failure_directions,
    phase_evaluation_scope,
)
from gsd_langgraph.planning.predicates import (
    PredicateContext,
    PredicateError,
    evaluate,
    evaluate_predicate,
    interpolate,
)
from gsd_langgraph.planning.tree import PlanningTree
from gsd_langgraph.workspace.local import LocalWorkspace

from .conftest import MemoryWorkspace, plan_text, summary_text, verification_text, write

P = ".planning/phases/01-foundation"


def runtime_for(ws) -> SimpleNamespace:  # type: ignore[no-untyped-def]
    return SimpleNamespace(context=SimpleNamespace(workspace=ws))


def hook_input(phase: str = "1", **kw) -> HookInput:  # type: ignore[no-untyped-def]
    return HookInput(
        point="plan:post",
        stage="plan",
        phase=phase,
        paths=kw.pop("paths", {}),
        state=kw.pop("state", {}),
        config=kw.pop("config", GSDConfig()),
    )


# -- the registry ------------------------------------------------------------------------------


def test_the_manifest_queries_are_registered() -> None:
    for name in (
        "verify.schema-drift",
        "verify.codebase-drift",
        "verify.context-drift",
        "gap-analysis.plan-post",
        "ui.plan-gate",
        "ui.safety-gate",
        "tdd.review-checkpoint",
        "api-coverage.verify-pre",
    ):
        assert name in QUERIES, name


async def test_queries_resolve_the_phase_directory_and_never_pass_on_an_exception(
    project: tuple[Path, PlanningTree],
) -> None:
    _root, tree = project
    rt = runtime_for(tree.workspace)
    v = await QUERIES["verify-command-paths"](hook_input("1"), rt)
    assert isinstance(v, GateVerdict) and v.outcome == "pass" and v.data["status"] in ("ok", "not_applicable")
    broken = SimpleNamespace(context=SimpleNamespace(workspace=None))
    assert (
        await QUERIES["verify-command-paths"](hook_input("1"), broken)
    ).outcome == "unavailable"  # could not look: never a pass
    assert (await QUERIES["tdd.review-checkpoint"](hook_input(), broken)).outcome == "unavailable"


async def test_the_registry_wires_into_the_capability_loader(project: tuple[Path, PlanningTree]) -> None:
    from gsd_langgraph import capabilities

    assert capabilities.QUERY_MODULE == "gsd_langgraph.planning.gates"
    gate = capabilities._query_gate("verify-failure-directions")
    v = await gate(hook_input("1"), runtime_for(project[1].workspace))
    assert v.outcome in ("pass", "block")


# -- probe gates -----------------------------------------------------------------------------


async def test_command_path_gate_blocks_on_a_blocker_and_is_unavailable_when_it_could_not_look(
    tmp_path: Path,
) -> None:
    write(
        tmp_path,
        f"{P}/01-01-PLAN.md",
        "<task><name>T</name><verify><automated>cd gone && ls</automated></verify></task>",
    )
    tree = PlanningTree(LocalWorkspace(tmp_path))
    v = await check_verify_command_paths(tree, P)
    assert v.outcome == "block" and v.data["counts"]["blocker"] == 1
    assert (await check_verify_command_paths(tree, ".planning/phases/09-none")).outcome == "unavailable"
    assert (await check_verify_command_paths(tree, None)).outcome == "unavailable"
    f = await check_verify_failure_directions(tree, P)
    assert f.outcome == "block" and f.data["counts"]["blocker"] == 1
    assert (await check_verify_failure_directions(tree, ".planning/phases/09-none")).outcome == "unavailable"


# -- coverage gates ---------------------------------------------------------------------------


async def test_requirements_coverage_gate(project: tuple[Path, PlanningTree]) -> None:
    root, tree = project
    v = await check_requirements_coverage(tree, "1", P)
    assert v.outcome == "pass" and v.data["covered"] == ["REQ-01", "REQ-02"]
    write(root, f"{P}/01-02-PLAN.md", plan_text(plan="02", wave=2, reqs="[]"))
    v = await check_requirements_coverage(tree, "1", P)
    assert v.outcome == "block" and v.data["uncovered"] == ["REQ-02"] and "REQ-02" in v.message
    assert (await check_requirements_coverage(tree, "9", P)).outcome == "unavailable"
    write(root, ".planning/ROADMAP.md", "### Phase 1: A\n**Goal**: g\n**Requirements**: TBD\n")
    assert (await check_requirements_coverage(tree, "1", P)).outcome == "skip"


def test_threat_register_ids_come_only_from_register_rows() -> None:
    plan = "<threat_model>\n| T-1-01 | Spoofing | x |\n| T-1-SC | supply chain | y |\n| T-1.2-03 | z | w |\n  | not a row T-1-09 |\n```\n| T-1-77 | fenced |\n```\n</threat_model>\n| T-1-88 | outside |"
    assert extract_threat_register_ids(plan) == ["T-1-01", "T-1.2-03"]


async def test_threat_id_gate_is_a_hard_stop(tmp_path: Path) -> None:
    reg = lambda ids: "<threat_model>\n" + "\n".join(f"| {i} | t | m |" for i in ids) + "\n</threat_model>\n"  # noqa: E731
    write(tmp_path, f"{P}/01-01-PLAN.md", plan_text() + reg(["T-1-01", "T-1-02", "T-1-SC"]))
    write(tmp_path, f"{P}/01-02-PLAN.md", plan_text(plan="02") + reg(["T-1-02", "T-1-03", "T-1-SC"]))
    write(
        tmp_path, f"{P}/01-03-PLAN.md", "---\nstatus: superseded\n---\n" + reg(["T-1-03"])
    )  # superseded plans never hold ids
    tree = PlanningTree(LocalWorkspace(tmp_path))
    assert [(d.id, d.plans) for d in await find_duplicate_threat_ids(tree, P)] == [
        ("T-1-02", ["01-01-PLAN.md", "01-02-PLAN.md"])
    ]
    v = await check_threat_ids(tree, "1", P)
    assert (
        v.outcome == "block"
        and "T-1-02 — claimed by 01-01-PLAN.md, 01-02-PLAN.md" in v.message
        and "EXECUTION BLOCKED (#4683)" in v.message
    )
    write(tmp_path, f"{P}/01-02-PLAN.md", plan_text(plan="02") + reg(["T-1-04"]))
    assert (await check_threat_ids(tree, "1", P)).outcome == "pass"
    assert (await check_threat_ids(tree, "1", None)).outcome == "unavailable"


def test_requirements_md_parsing_and_phase_req_id_ranges() -> None:
    md = "- [ ] **AUTH-01**: sign up\n- [x] **AUTH-02** — login\n\n| Requirement | Phase | Status |\n|---|---|---|\n| AUTH-01 | 1 | Pending |\n| CORE-7 | 2 | Pending |\n"
    assert parse_requirements_md(md) == [("AUTH-01", "sign up"), ("AUTH-02", "login"), ("CORE-7", "")]
    assert normalize_phase_req_ids("[REQ-01..REQ-03, X-9]") == ["REQ-01", "REQ-02", "REQ-03", "X-9"]
    assert (
        normalize_phase_req_ids("REQ-01..REQ-001") == [] or normalize_phase_req_ids("REQ-01..REQ-001") is None
    )
    for empty in (None, "", "TBD", "none", "null", "[ ]"):
        assert normalize_phase_req_ids(empty) is None


async def test_gap_analysis_table_with_word_boundaries(tmp_path: Path) -> None:
    write(
        tmp_path,
        ".planning/REQUIREMENTS.md",
        "- [ ] **REQ-1**: one\n- [ ] **REQ-10**: ten\n- [ ] **REQ-2**: two\n",
    )
    write(
        tmp_path,
        f"{P}/01-CONTEXT.md",
        "<decisions>\n- **D-01:** Use JWT tokens everywhere in the stack\n</decisions>",
    )
    write(tmp_path, f"{P}/01-01-PLAN.md", plan_text(extra="objective: REQ-10 and D-01\n"))
    tree = PlanningTree(LocalWorkspace(tmp_path))
    r = await gap_analysis(tree, P)
    status = {(x.source, x.item): x.status for x in r.rows}
    assert status == {
        ("REQUIREMENTS.md", "REQ-1"): "Not covered",
        ("REQUIREMENTS.md", "REQ-2"): "Not covered",
        ("REQUIREMENTS.md", "REQ-10"): "Covered",
        ("CONTEXT.md", "D-01"): "Covered",
    }  # REQ-1 never matches REQ-10
    assert (
        r.summary == "⚠ 2 of 4 items not covered by any plan"
        and "| REQUIREMENTS.md | REQ-1 | ✗ Not covered |" in r.table
        and "✓ Covered" in r.table
    )
    scoped = await gap_analysis(tree, P, phase_req_ids="REQ-10, REQ-99")
    assert {(x.item, x.status) for x in scoped.rows if x.source == "REQUIREMENTS.md"} == {
        ("REQ-10", "Covered"),
        ("REQ-99", "Missing from REQUIREMENTS.md"),
    }
    off = await gap_analysis(tree, P, enabled=False)
    assert not off.enabled and off.rows == []
    empty = await gap_analysis(tree, P, phase_req_ids="TBD")
    assert [x.item for x in empty.rows] == ["D-01"]


async def test_requirements_coverage_is_case_insensitive(tmp_path: Path) -> None:
    write(tmp_path, f"{P}/01-01-PLAN.md", plan_text(reqs="[req-01]"))
    cov = await requirements_coverage(PlanningTree(LocalWorkspace(tmp_path)), P, ["REQ-01", "REQ-02", "TBD"])
    assert cov.covered == ["REQ-01"] and cov.uncovered == ["REQ-02"] and not cov.complete


# -- drift ---------------------------------------------------------------------------------------

STRUCTURE = "# Structure\n\n- `src/` — code\n- `packages/core/` — core\n- tests/\n"


def test_drift_classification_and_thresholds() -> None:
    assert (
        classify_file("supabase/migrations/001.sql") == "migration"
        and classify_file("src/routes/a.ts") == "route"
    )
    assert classify_file("packages/core/src/index.ts") == "barrel" and classify_file("src/a.ts") is None
    docs = {"STRUCTURE.md": STRUCTURE}
    none = detect_drift(
        added_files=["src/new.ts", "tests/x.ts"],
        modified_files=["src/a.ts"],
        deleted_files=[],
        documents=docs,
    )
    assert not none.action_required and none.elements[0].category == "modified"
    r = detect_drift(
        added_files=["newdir/a.ts", "supabase/migrations/001.sql", "src/routes/r.ts"],
        modified_files=["src/a.ts"],
        deleted_files=["unmapped/z.ts"],
        documents=docs,
        threshold=3,
    )
    assert r.action_required and r.directive == "warn" and not r.spawn_mapper
    assert {(e.category, e.path) for e in r.elements} == {
        ("new_dir", "newdir/a.ts"),
        ("migration", "supabase/migrations/001.sql"),
        ("route", "src/routes/r.ts"),
        ("modified", "src/a.ts"),
    }
    assert (
        r.message.startswith("Codebase drift detected: 4 structural element(s) since last mapping.")
        and "Run /gsd-map-codebase --paths newdir,src,supabase to refresh" in r.message
    )
    auto_ = detect_drift(
        added_files=["a/x", "b/y", "c/z"],
        modified_files=[],
        deleted_files=[],
        documents=docs,
        action="auto-remap",
    )
    assert (
        auto_.spawn_mapper
        and auto_.directive == "auto-remap"
        and "Auto-remap scheduled for paths: a, b, c" in auto_.message
    )


def test_drift_skips_without_structure_md_and_defends_its_output() -> None:
    assert (
        detect_drift(added_files=["a"], modified_files=[], deleted_files=[], documents={}).reason
        == "missing-structure-md"
    )
    assert detect_drift(added_files=["a"], modified_files=[], deleted_files=[], documents=None).skipped
    assert sanitize_paths(["ok/a.ts", "/abs", "../up", "a b", "x;rm", "é.ts", "./x"]) == ["ok/a.ts"]
    assert choose_affected_paths(["packages/core/src/a.ts", "apps/web/x", "src/y", "/abs"]) == [
        "apps/web",
        "packages/core",
        "src",
    ]
    assert display_safe_path("a\x1b[31mb‮c") == "a\\u001b[31mb\\u202ec" and display_safe_path(
        "x" * 300
    ).endswith("…")
    withheld = detect_drift(
        added_files=["ok/a.ts", "bad path/b.ts", "ok2/c.ts"],
        modified_files=[],
        deleted_files=[],
        documents={"STRUCTURE.md": "x"},
        threshold=1,
    )
    assert withheld.withheld_paths == ["bad path/b.ts", "bad path"] or "withheld" in withheld.message
    assert (
        is_path_mapped("src/a.ts", STRUCTURE)
        and not is_path_mapped("srcx/a.ts", STRUCTURE)
        and not is_path_mapped("xsrc/a.ts", STRUCTURE)
    )


def test_mapped_commit_stamp_roundtrip() -> None:
    assert read_mapped_commit("# no frontmatter") is None
    stamped = write_mapped_commit("# Structure\n", "abc1234", "2026-01-01")
    assert read_mapped_commit(stamped) == "abc1234" and stamped.endswith("# Structure\n")
    restamped = write_mapped_commit(stamped, "def5678")
    assert read_mapped_commit(restamped) == "def5678" and "last_mapped_at" in restamped


def git(root: Path, *args: str) -> str:
    import subprocess

    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout.strip()


async def test_the_codebase_drift_gate_over_a_git_repository(tmp_path: Path) -> None:
    from gsd_langgraph.testing import git_init

    ws = git_init(tmp_path / "r", files={"src/a.ts": "x", ".planning/codebase/STRUCTURE.md": STRUCTURE})
    root = tmp_path / "r"
    head = git(root, "rev-parse", "HEAD")
    write(root, ".planning/codebase/STRUCTURE.md", write_mapped_commit(STRUCTURE, head))
    git(root, "add", "-A")
    git(root, "commit", "-qm", "stamp")
    tree = PlanningTree(ws)
    v = await check_codebase_drift(tree, GSDConfig())
    assert v.outcome == "pass" and v.data["last_mapped_commit"] == head and v.data["action_required"] is False
    for name in ("newdir/a.ts", "other/b.ts", "third/c.ts"):
        write(root, name, "x")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "grow")
    v = await check_codebase_drift(tree, GSDConfig())
    assert (
        v.outcome == "block" and v.data["block"] and v.data["affected_paths"] == ["newdir", "other", "third"]
    )
    # .planning artefacts are never drift
    assert all(not e["path"].startswith(".planning/") for e in v.data["elements"])
    skip = await check_codebase_drift(PlanningTree(LocalWorkspace(tmp_path / "empty")), GSDConfig())
    assert skip.outcome == "skip" and skip.data["reason"] == "no-structure-md"
    write(root, ".planning/codebase/STRUCTURE.md", write_mapped_commit(STRUCTURE, "0" * 40))
    assert (
        await check_codebase_drift(tree, GSDConfig())
    ).outcome == "unavailable"  # an unresolvable stamp is not a pass


def test_context_drift_and_schema_drift_pure_parts() -> None:
    assert compute_context_drift(100.0, [("a-RESEARCH.md", 50.0), ("a-PATTERNS.md", 150.0)]) == [
        "a-RESEARCH.md"
    ]
    clean = check_schema_drift(["src/a.ts"], "")
    assert not clean.drift_detected
    drift = check_schema_drift(
        ["prisma/schema.prisma", "supabase/migrations/1.sql"], "ran npx prisma db push"
    )
    assert (
        drift.drift_detected
        and drift.blocking
        and drift.unpushed_orms == ["supabase"]
        and "supabase db push" in drift.message
    )
    assert not check_schema_drift(["prisma/schema.prisma"], "ran npx prisma db push").drift_detected
    skipped = check_schema_drift(["prisma/schema.prisma"], "", skip_check=True)
    assert skipped.skipped and not skipped.blocking and skipped.drift_detected


async def test_the_schema_drift_gate_reads_plans_and_the_execution_log(
    project: tuple[Path, PlanningTree],
) -> None:
    root, tree = project
    rt = runtime_for(tree.workspace)
    write(root, f"{P}/01-01-PLAN.md", plan_text(files="[prisma/schema.prisma]"))
    v = await QUERIES["verify.schema-drift"](hook_input("1"), rt)
    assert v.outcome == "block" and v.data["unpushed_orms"] == ["prisma"]
    write(root, f"{P}/01-01-SUMMARY.md", summary_text(body="ran `npx prisma db push`\n"))
    assert (await QUERIES["verify.schema-drift"](hook_input("1"), rt)).outcome == "pass"


async def test_the_context_drift_gate_compares_artifact_times(tmp_path: Path) -> None:
    from gsd_langgraph.testing import git_init

    ws = git_init(tmp_path / "r")
    root = tmp_path / "r"
    import os
    import subprocess

    write(root, f"{P}/01-RESEARCH.md", "old")
    git(root, "add", "-A")
    env = {
        **os.environ,
        "GIT_COMMITTER_DATE": "2020-01-01T00:00:00",
        "GIT_AUTHOR_DATE": "2020-01-01T00:00:00",
    }
    subprocess.run(["git", "commit", "-qm", "research"], cwd=root, check=True, env=env)
    write(root, f"{P}/01-CONTEXT.md", "<decisions>\n- **D-01:** x y z\n</decisions>")
    tree = PlanningTree(ws)
    rt = runtime_for(ws)
    v = await QUERIES["verify.context-drift"](hook_input("1"), rt)
    assert (
        v.outcome == "advisory"
        and v.data["stale_artifacts"] == ["01-RESEARCH.md"]
        and "Regenerate research: /gsd-plan-phase 1 --research." in v.message
    )
    blocking = GSDConfig.from_mapping({"workflow": {"context_drift_action": "block"}})
    b = await QUERIES["verify.context-drift"](hook_input("1", config=blocking), rt)
    assert b.outcome == "block" and b.data["block"]
    assert (await QUERIES["verify.context-drift"](hook_input("9"), rt)).outcome == "unavailable"
    skip = PlanningTree(LocalWorkspace(tmp_path / "e2"))
    write(tmp_path / "e2", f"{P}/01-PLAN.md", "x")
    assert (
        await QUERIES["verify.context-drift"](hook_input("1"), runtime_for(skip.workspace))
    ).outcome == "skip"
    _ = tree


# -- UI gates ------------------------------------------------------------------------------------


def test_ui_presence_cues_and_the_hint_override() -> None:
    assert check_ui_presence("Build the dashboard page")["hasUI"]
    assert check_ui_presence("The ui is lovely")["matchedToken"] == "ui"
    assert not check_ui_presence("Refactor the guidance layer")["hasUI"]  # whole-word tokens only
    assert not check_ui_presence("**UI hint**: no\nbuild the dashboard")["hasUI"]
    assert check_ui_presence("**UI hint**: yes\nplain backend")["hasUI"]
    assert not check_ui_presence(None)["hasUI"]


async def test_the_ui_plan_gate_blocks_a_frontend_phase_without_a_ui_spec(tmp_path: Path) -> None:
    write(
        tmp_path,
        ".planning/ROADMAP.md",
        "### Phase 1: Dashboard\n**Goal**: A dashboard page for users\n\n### Phase 2: API\n**Goal**: endpoints\n",
    )
    write(tmp_path, "package.json", json.dumps({"dependencies": {"react": "18"}}))
    write(tmp_path, f"{P}/01-01-PLAN.md", plan_text())
    tree = PlanningTree(LocalWorkspace(tmp_path))
    v = await check_ui_plan_gate(tree, "1", P)
    assert (
        v.outcome == "block"
        and v.data["frontend"]
        and v.data["hasFrontendEvidence"]
        and not v.data["hasUiSpec"]
    )
    write(tmp_path, f"{P}/01-UI-SPEC.md", "spec")
    assert (await check_ui_plan_gate(tree, "1", P)).outcome == "pass"
    assert (await check_ui_plan_gate(tree, "2", None)).outcome == "pass"
    (tmp_path / "package.json").unlink()
    (tmp_path / P / "01-UI-SPEC.md").unlink()
    assert (await check_ui_plan_gate(tree, "1", P)).outcome == "pass"  # no static frontend evidence


async def test_the_ui_safety_gate_needs_the_phase_commits(tmp_path: Path) -> None:
    from gsd_langgraph.testing import git_init

    ws = git_init(
        tmp_path / "r",
        files={
            ".planning/ROADMAP.md": "### Phase 1: Dashboard\n**Goal**: a dashboard page\n",
            "package.json": json.dumps({"dependencies": {"react": "18"}}),
        },
    )
    root = tmp_path / "r"
    write(root, "src/components/Dash.tsx", "x")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "ui")
    sha = git(root, "rev-parse", "--short", "HEAD")
    write(root, f"{P}/01-01-PLAN.md", plan_text())
    write(
        root,
        f"{P}/01-01-SUMMARY.md",
        summary_text(body=f"\n## Task Commits\n\n1. **Task 1: UI** - `{sha}`\n"),
    )
    rt = runtime_for(ws)
    v = await QUERIES["ui.safety-gate"](hook_input("1"), rt)
    assert v.outcome == "block" and v.data["hasUiFiles"] and "UI-SPEC.md exists for Phase 1" in v.message
    scope = await phase_evaluation_scope(PlanningTree(ws), P)
    assert scope["status"] == "resolved" and scope["changed_files"] == ["src/components/Dash.tsx"]
    nogit = await QUERIES["ui.safety-gate"](hook_input("1"), runtime_for(LocalWorkspace(tmp_path / "plain")))
    assert nogit.outcome == "unavailable"


# -- TDD gate ----------------------------------------------------------------------------------


async def test_the_tdd_gate_blocks_green_without_valid_red() -> None:
    ok = await check_tdd_red_evidence(
        {
            "command": "node --test",
            "exitCode": 1,
            "output": "TAP version 13\nnot ok 1 - adds\n1..1\n",
            "targetTest": "adds",
        }
    )
    assert (
        ok.outcome == "pass" and ok.data["verdict"] == "RED_EVIDENCE_OK" and "GREEN authorized" in ok.message
    )
    bad = await check_tdd_red_evidence({"command": "x", "exitCode": 0, "output": "", "targetTest": "adds"})
    assert (
        bad.outcome == "block" and bad.data["reason"] == "unexpected_green" and "GREEN blocked" in bad.message
    )
    assert (await check_tdd_red_evidence(None)).data["reason"] == "unreadable_record"


# -- commands: post-merge and regression ----------------------------------------------------------


async def test_command_resolution_order_and_one_shot_normalisation() -> None:
    assert await cmd.resolve_build_command(MemoryWorkspace({"Makefile": "build:\n\tx\n"})) == "make build"
    assert await cmd.resolve_build_command(MemoryWorkspace({"Cargo.toml": ""})) == "cargo build"
    assert (
        await cmd.resolve_build_command(
            MemoryWorkspace({"package.json": json.dumps({"scripts": {"build": "x"}}), "pnpm-lock.yaml": ""})
        )
        == "pnpm run build"
    )
    assert await cmd.resolve_build_command(MemoryWorkspace({}), configured="just ship") == "just ship"
    assert await cmd.resolve_build_command(MemoryWorkspace({"README.md": ""})) is None
    assert (
        await cmd.resolve_test_command(MemoryWorkspace({"Makefile": "test:\n", "package.json": "{}"}))
        == "make test"
    )
    assert (
        await cmd.resolve_test_command(MemoryWorkspace({"package.json": "{}", "yarn.lock": ""}))
        == "yarn test"
    )
    assert (
        await cmd.resolve_test_command(
            MemoryWorkspace({"package.json": json.dumps({"packageManager": "bun@1.1.0"})})
        )
        == "bun run test"
    )
    assert await cmd.resolve_test_command(MemoryWorkspace({"go.mod": ""})) == "go test ./..."
    assert (await cmd.resolve_test_command(MemoryWorkspace({"pyproject.toml": ""}))).startswith(
        "python -m pytest -x -q"
    )
    assert (
        await cmd.resolve_test_command(MemoryWorkspace({"pyproject.toml": ""}), scoped=True) == "true"
    )  # no full-suite fallback in the regression gate
    assert (
        await cmd.resolve_test_command(
            MemoryWorkspace({"pyproject.toml": ""}), scoped=True, regression_files=["tests/a.py", "t b.py"]
        )
        == "python -m pytest -q --tb=short -- tests/a.py 't b.py'"
    )
    assert await cmd.resolve_test_command(MemoryWorkspace({})) == "true"
    n = cmd.normalize_test_command
    assert await n("vitest --watch") == "vitest run" and await n("vitest run") == "vitest run"
    assert (
        await n("jest --watch") == "jest --watchAll=false"
        and await n("jest") == "jest"
        and await n("true") == "true"
        and await n("pytest -q") == "pytest -q"
    )
    ws = MemoryWorkspace({"package.json": json.dumps({"scripts": {"test": "vitest"}})})
    assert await n("npm test", ws) == "CI=true npm test"
    assert (
        await n(
            "npm test", MemoryWorkspace({"package.json": json.dumps({"scripts": {"test": "vitest run"}})})
        )
        == "npm test"
    )
    assert await n("CI=true npm test", ws) == "CI=true npm test"
    assert (
        await cmd.resolve_package_manager_command("bad name!", ws) == ""
        and await cmd.resolve_package_manager_command("test", ws) == "npm test"
    )


async def test_post_merge_gate_runs_build_then_test_and_names_a_timeout() -> None:
    ws = MemoryWorkspace(
        {"Makefile": "build:\n\nxtest:\n", "package.json": "{}"},
        commands={"make build": (0, "built", ""), "npm test": (0, "5 passed", "")},
    )
    v = await check_post_merge(ws, GSDConfig())
    assert (
        v.outcome == "pass"
        and ws.ran == ["make build", "npm test"]
        and "✓ Post-merge build gate passed" in v.message
    )
    failing = MemoryWorkspace({"package.json": "{}"}, commands={"npm test": (2, "", "1 failed")})
    f = await check_post_merge(failing, GSDConfig())
    assert f.outcome == "block" and f.data["failures"] == 1 and "failed (exit code 2)" in f.message
    hung = MemoryWorkspace({"package.json": "{}"}, commands={"npm test": (124, "", "")})
    h = await check_post_merge(hung, GSDConfig())
    assert (
        h.outcome == "advisory" and "TIMED OUT after 600s" in h.message and "watch/dev mode" in h.message
    )  # never silently ignored, never blocking
    nothing = await check_post_merge(MemoryWorkspace({}), GSDConfig())
    assert nothing.outcome == "pass" and "skipping" in nothing.message


async def test_the_test_gate_timeout_and_command_come_from_config() -> None:
    ws = MemoryWorkspace({}, commands={"make mytest": (0, "ok", "")})
    cfg = GSDConfig.from_mapping(
        {"workflow": {"test_command": "make mytest", "test_gate_timeout": 42, "build_command": ""}}
    )
    await check_post_merge(ws, cfg)
    assert ws.ran == ["make mytest"]


async def test_the_regression_gate(tmp_path: Path) -> None:
    write(
        tmp_path,
        ".planning/phases/01-a/01-VERIFICATION.md",
        verification_text("passed", "") + "\nTests: `tests/test_a.py` passed\n",
    )
    write(
        tmp_path,
        ".planning/phases/01-a/01-01-SUMMARY.md",
        summary_text(body="key tests: tests/unit/test_b.py\n"),
    )
    write(tmp_path, ".planning/phases/02-b/02-01-PLAN.md", plan_text())
    write(tmp_path, "pyproject.toml", "")
    cur = ".planning/phases/02-b"
    tree = PlanningTree(
        MemoryWorkspace(
            {k: (tmp_path / k).read_text() for k in ("pyproject.toml",)}
            | {str(p.relative_to(tmp_path)): p.read_text() for p in (tmp_path / ".planning").rglob("*.md")},
            commands={"python -m pytest": (0, ".. passed", "")},
        )
    )
    v = await check_regression(tree, cur, GSDConfig())
    assert v.outcome == "pass" and set(v.data["files"]) == {"tests/test_a.py", "tests/unit/test_b.py"}
    assert tree.workspace.ran == ["python -m pytest -q --tb=short -- tests/test_a.py tests/unit/test_b.py"]  # type: ignore[attr-defined]
    tree.workspace.commands = {"python -m pytest": (1, "FAILED", "")}  # type: ignore[attr-defined]
    assert (await check_regression(tree, cur, GSDConfig())).outcome == "block"
    tree.workspace.commands = {"python -m pytest": (124, "", "")}  # type: ignore[attr-defined]
    aborted = await check_regression(tree, cur, GSDConfig())
    assert (
        aborted.outcome == "block"
        and aborted.data["aborted"]
        and "REGRESSION GATE ABORTED" in aborted.message
    )
    first = PlanningTree(MemoryWorkspace({".planning/phases/01-a/01-01-PLAN.md": plan_text()}))
    assert (await check_regression(first, ".planning/phases/01-a", GSDConfig())).outcome == "skip"


# -- predicates ----------------------------------------------------------------------------------


def test_interpolation() -> None:
    ctx = PredicateContext(phase_number="3", phase_dir=".planning/phases/03-x", phase_req_ids="R-1,R-2")
    assert (
        interpolate("echo ${PHASE_NUMBER} ${PHASE_DIR} ${PHASE_REQ_IDS} ${OTHER}", ctx)
        == "echo 3 .planning/phases/03-x R-1,R-2 ${OTHER}"
    )


async def test_command_exit_zero(tmp_path: Path) -> None:
    ws = LocalWorkspace(tmp_path)
    ok = await evaluate_predicate({"kind": "command-exit-zero", "command": "true"}, PredicateContext(), ws)
    assert not ok.block and ok.message == "command exited 0"
    bad = await evaluate_predicate(
        {"kind": "command-exit-zero", "command": "echo nope >&2; exit 3"}, PredicateContext(), ws
    )
    assert (bad.block and bad.message == "command exited 3: nope\n") or bad.message.startswith(
        "command exited 3: nope"
    )
    slow = await evaluate_predicate(
        {"kind": "command-exit-zero", "command": "sleep 5", "timeout": 0.2}, PredicateContext(), ws
    )
    assert slow.block and slow.details["timedOut"] and "timed out after 0s" in slow.message
    long = await evaluate_predicate(
        {"kind": "command-exit-zero", "command": "python3 -c \"print('x'*5000); import sys; sys.exit(1)\""},
        PredicateContext(),
        ws,
    )
    assert len(long.message) <= 2000
    echoed = await evaluate_predicate(
        {"kind": "command-exit-zero", "command": "test '${PHASE_NUMBER}' = 7"},
        PredicateContext(phase_number="7"),
        ws,
    )
    assert not echoed.block


@pytest.mark.parametrize(
    "predicate",
    [
        None,
        [],
        {},
        {"kind": ""},
        {"kind": "nope"},
        {"kind": "command-exit-zero"},
        {"kind": "command-exit-zero", "command": "x" * 5000},
        {"kind": "command-exit-zero", "command": "true", "timeout": -1},
        {"kind": "command-exit-zero", "command": "true", "timeout": True},
        {"kind": "artifact-frontmatter-equals", "field": "a", "equals": 1},
        {"kind": "artifact-frontmatter-equals", "artifact": "A.md", "equals": 1},
        {"kind": "artifact-frontmatter-equals", "artifact": "A.md", "field": "a"},
    ],
)
async def test_a_malformed_predicate_raises(tmp_path: Path, predicate: object) -> None:
    with pytest.raises(PredicateError):
        await evaluate_predicate(predicate, PredicateContext(), LocalWorkspace(tmp_path))


async def test_artifact_frontmatter_equals(tmp_path: Path) -> None:
    ws = LocalWorkspace(tmp_path)
    write(tmp_path, f"{P}/01-SECURITY.md", "---\nthreats_open: 0\n---\n")
    pred = {
        "kind": "artifact-frontmatter-equals",
        "artifact": "SECURITY.md",
        "field": "threats_open",
        "equals": 0,
    }
    ctx = PredicateContext(phase_dir=P)
    assert not (await evaluate_predicate(pred, ctx, ws)).block
    wrong = await evaluate_predicate({**pred, "equals": 2}, ctx, ws)
    assert wrong.block and wrong.message == 'Frontmatter field "threats_open" in SECURITY.md is 0, expected 2'
    assert (await evaluate_predicate({**pred, "artifact": "NOPE.md"}, ctx, ws)).details[
        "artifactNotFound"
    ]  # not found is a block, never a pass
    write(tmp_path, f"{P}/02-SECURITY.md", "---\nthreats_open: 0\n---\n")
    amb = await evaluate_predicate(pred, ctx, ws)
    assert amb.block and amb.details["ambiguous"] and "remove or rename all but one" in amb.message
    missing_field = await evaluate_predicate(
        {**pred, "field": "other", "equals": "x"}, PredicateContext(phase_dir=P), ws
    )
    assert missing_field.block
    traversal = await evaluate_predicate({**pred, "artifact": "../x.md"}, ctx, ws)
    assert traversal.block and traversal.details.get("artifactNotFound")


async def test_the_registry_entry_maps_errors_to_unavailable(tmp_path: Path) -> None:
    rt = runtime_for(LocalWorkspace(tmp_path))
    v = await evaluate({"kind": "nope"}, hook_input(), rt)
    assert v.outcome == "unavailable" and "Unknown predicate kind" in v.message
    ok = await evaluate({"kind": "command-exit-zero", "command": "true"}, hook_input(), rt)
    assert ok.outcome == "pass"
    blocked = await evaluate({"kind": "command-exit-zero", "command": "false"}, hook_input(), rt)
    assert blocked.outcome == "block" and blocked.data["block"] is True
    with_dir = await evaluate(
        {
            "kind": "artifact-frontmatter-equals",
            "artifact": "SECURITY.md",
            "field": "threats_open",
            "equals": "0",
        },
        hook_input(paths={"phase_dir": P}),
        rt,
    )
    assert with_dir.outcome == "block"  # no artifact on disk


# -- the phase evaluation scope ---------------------------------------------------------------


def test_task_commit_refs_come_only_from_task_rows() -> None:
    from gsd_langgraph.planning.gates import extract_task_commit_refs

    text = (
        "Prose with `deadbee` in it.\n\n## Task Commits\n\n"
        "1. **Task 1: First** - `abc1234` (feat)\n- **Task 2: Second** - `def5678` and `0123456789abcdef`\n"
        "**Task 3: no row prefix** `fedcba9`\n**Plan metadata:** `1111111`\n* **Task** - `2222222`\n\n"
        "## Other\n\n1. **Task 4: Elsewhere** - `3333333`\n"
    )
    assert extract_task_commit_refs(text) == ["abc1234", "def5678", "0123456789abcdef", "fedcba9"]


def _scope_project(tmp_path: Path) -> tuple[Path, str, str]:
    from gsd_langgraph.testing import git_init

    root = tmp_path / "s"
    git_init(root, files={"README.md": "r\n"})
    phase = ".planning/phases/01-foo"
    write(root, "src/a.py", "a = 1\n")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "feat(01-01): a")
    first = git(root, "rev-parse", "HEAD").strip()
    write(root, f"{phase}/01-01-PLAN.md", plan_text())
    write(
        root,
        f"{phase}/01-01-SUMMARY.md",
        summary_text(body=f"\n## Task Commits\n\n1. **Task 1: A** - `{first[:10]}`\n"),
    )
    git(root, "add", "-A")
    git(root, "commit", "-qm", "docs(01-01): summary")
    return root, phase, first


async def test_the_scope_is_the_union_of_the_task_commits(tmp_path: Path) -> None:
    from gsd_langgraph import LocalWorkspace
    from gsd_langgraph.planning.gates import phase_evaluation_scope

    root, phase, first = _scope_project(tmp_path)
    scope = await phase_evaluation_scope(PlanningTree(LocalWorkspace(root)), phase)
    assert (
        scope["status"] == "resolved"
        and scope["commits"] == [first]
        and scope["changed_files"] == ["src/a.py"]
    )


async def test_commits_at_or_before_the_last_review_are_left_out_and_the_scope_widens_to_the_range(
    tmp_path: Path,
) -> None:
    from gsd_langgraph import LocalWorkspace
    from gsd_langgraph.planning.gates import phase_evaluation_scope

    root, phase, _first = _scope_project(tmp_path)
    tree = PlanningTree(LocalWorkspace(root))
    since = git(root, "rev-parse", "HEAD").strip()
    nothing = await phase_evaluation_scope(tree, phase, since=since)
    assert nothing["status"] == "degraded" and nothing["reason"] == "no-task-commits-since"
    assert nothing["changed_files"] == [] and nothing["range_base"] == since
    write(root, "src/b.py", "b = 1\n")
    write(root, f"{phase}/01-REVIEW.md", "x\n")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "feat: b")
    later = await phase_evaluation_scope(tree, phase, since=since)
    assert later["changed_files"] == ["src/b.py"]


async def test_a_phase_without_task_rows_widens_to_the_range_from_its_start(tmp_path: Path) -> None:
    from gsd_langgraph import LocalWorkspace
    from gsd_langgraph.planning.gates import phase_evaluation_scope
    from gsd_langgraph.testing import git_init

    root = tmp_path / "r"
    git_init(root, files={"README.md": "r\n"})
    phase = ".planning/phases/01-foo"
    write(root, f"{phase}/01-01-PLAN.md", plan_text())
    git(root, "add", "-A")
    git(root, "commit", "-qm", "docs(01): plan")
    write(root, "src/a.py", "a = 1\n")
    write(root, f"{phase}/01-01-SUMMARY.md", summary_text())
    git(root, "add", "-A")
    git(root, "commit", "-qm", "feat(01-01): a, no rows in the summary")
    scope = await phase_evaluation_scope(PlanningTree(LocalWorkspace(root)), phase)
    assert scope["status"] == "degraded" and scope["reason"] == "no-task-commit-rows"
    assert scope["changed_files"] == ["src/a.py"]
