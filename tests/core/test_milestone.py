"""The milestone lifecycle: transition, audit, learnings, completion and cleanup.

Models are scripted; the prompts are the carried upstream texts (the real registry), so a test that reads a
system prompt reads the workflow the model would read.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver

from gsd_langgraph import CommandResult, GSDConfig, GSDContext, LocalWorkspace, PromptRegistry
from gsd_langgraph.core.milestone import (
    acknowledge_commands,
    annotate_milestone_entry,
    append_deferred_items,
    build_audit_milestone_graph,
    build_complete_milestone_graph,
    build_extract_learnings_graph,
    build_transition_graph,
    cleanup_plan,
    glued_model,
    render_dry_run,
    tag_message,
)
from gsd_langgraph.testing import (
    ScriptedChatModel,
    git_init,
    make_context,
    returns,
    run_until_interrupt,
    says,
    seed,
    tool_call,
    write_file,
)

ROADMAP = """# Roadmap: Demo

## v1.0 Demo

## Phases

- [x] **Phase 1: Foundation** - base
- [x] **Phase 2: Auth** - login

## Phase Details

### Phase 1: Foundation
**Goal**: Ship the base
**Requirements**: [REQ-01]
**Plans**: 1 plans

### Phase 2: Auth
**Goal**: Login
**Requirements**: [REQ-02]
**Plans**: 1 plans

## Progress

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Foundation | 1/1 | Complete | 2026-01-01 |
| 2. Auth | 1/1 | Complete | 2026-01-02 |
"""
ROADMAP_OPEN = ROADMAP.replace("- [x] **Phase 2", "- [ ] **Phase 2").replace(
    "| 2. Auth | 1/1 | Complete | 2026-01-02 |", "| 2. Auth | 0/1 | In progress | - |"
)
REQUIREMENTS = """# Requirements: Demo

## v1 Requirements

- [x] **REQ-01**: Ship the base
- [x] **REQ-02**: Login

## Traceability

| Requirement | Phase | Status |
|-------------|-------|--------|
| REQ-01 | Phase 1 | Complete |
| REQ-02 | Phase 2 | Complete |
"""
STATE = """---
gsd_state_version: '1.0'
milestone: v1.0
milestone_name: Demo
status: executing
---

# Project State

## Current Position

Phase: 2 of 2 (Auth)
Plan: 1 of 1
Status: Executing Phase 2
Last activity: 2026-01-02 — started

## Session Continuity

Last session: 2026-01-02
Stopped at: Phase 2 executing
"""


def plan(phase: str) -> str:
    return (
        f"---\nphase: {phase}\nplan: '01'\ntype: execute\nwave: 1\ndepends_on: []\nfiles_modified: [a.py]\n"
        "autonomous: true\nrequirements: [REQ-01]\n---\n\n<objective>x</objective>\n"
    )


def summary(phase: str, one_liner: str, provides: str = "[]") -> str:
    return (
        f"---\nphase: {phase}\nplan: '01'\nstatus: complete\none-liner: {one_liner}\nprovides: {provides}\n"
        "requirements-completed: [REQ-01]\n---\n\n# Summary\n\n## Self-Check: PASSED\n"
    )


def verification(status: str = "passed") -> str:
    return f"---\nphase: x\nverified: 2026-01-01T00:00:00Z\nstatus: {status}\nscore: 1/1\n---\n\n# Verification\n"


def planning(phases: Sequence[int] = (1, 2), **extra: str) -> dict[str, str]:
    files = {
        ".planning/ROADMAP.md": ROADMAP,
        ".planning/REQUIREMENTS.md": REQUIREMENTS,
        ".planning/STATE.md": STATE,
        ".planning/PROJECT.md": "# Demo\n\n## What This Is\n\nA demo.\n",
    }
    for n, name in ((1, "foundation"), (2, "auth")):
        if n not in phases:
            continue
        d = f".planning/phases/0{n}-{name}"
        files[f"{d}/0{n}-01-PLAN.md"] = plan(f"0{n}")
        files[f"{d}/0{n}-01-SUMMARY.md"] = summary(
            f"0{n}", f"Built {name}", "[getUser]" if n == 1 else "[login]"
        )
        files[f"{d}/0{n}-VERIFICATION.md"] = verification()
    files.update(extra)
    return files


def real_prompts() -> dict[str, str]:
    registry = PromptRegistry.default()
    return {key: registry.text(key) for key in registry.keys()}


def make(ws: Any, script: Mapping[str, Any] | None = None, **kw: Any) -> GSDContext:
    return make_context(ws, script or {}, prompts=real_prompts(), **kw)


def model(ctx: GSDContext, role: str) -> ScriptedChatModel:
    found = ctx.models.roles[role]
    assert isinstance(found, ScriptedChatModel)
    return found


def system_prompt(m: ScriptedChatModel, call: int = 0) -> str:
    first = m.calls[call][0]
    assert isinstance(first, SystemMessage)
    return str(first.content)


def first_human(m: ScriptedChatModel) -> str:
    return str(next(x for x in m.calls[0] if isinstance(x, HumanMessage)).content)


def done(name: str, key: str, outcome: str, **fields: Any) -> Any:
    outcomes = ("written", "exited") if "written" in outcome or outcome == "exited" else (outcome,)
    cls = glued_model(PromptRegistry.default(), name, key, outcomes, body="body" in fields)
    return returns(cls(outcome=outcome, **fields))


def answers_by(mapping: Mapping[str, Any]) -> Any:
    """Answer questions by the end of their id, or by a word of their text."""

    def answer(q: Mapping[str, Any]) -> Any:
        for key, value in mapping.items():
            if str(q["id"]).endswith(key) or key in str(q["text"]):
                return value
        return None

    return answer


class CLIWorkspace(LocalWorkspace):
    """A local workspace whose ``gsd-tools query audit-open`` answers from a canned report, recording acknowledgements."""

    audit: dict[str, Any] | None = None
    acknowledged: list[str]
    fail_ack: bool = False

    async def run(self, command: str, **kw: Any) -> CommandResult:
        if not hasattr(self, "acknowledged"):
            self.acknowledged = []
        if command == "gsd-tools query audit-open --json":
            if self.audit is None:
                return CommandResult(1, "", "no such verb")
            return CommandResult(0, json.dumps(self.audit), "")
        if command.startswith("gsd-tools query audit-open acknowledge"):
            self.acknowledged.append(command)
            return CommandResult(1 if self.fail_ack else 0, "", "")
        return await super().run(command, **kw)


@pytest.fixture(autouse=True)
def _cli_through_the_fake(monkeypatch: pytest.MonkeyPatch) -> None:
    """The package runs ``gsd-tools`` in process; a :class:`CLIWorkspace` answers those calls from its canned report."""
    import shlex

    from gsd_langgraph.tools import shell

    original = shell._in_process

    async def in_process(argv: list[str], workspace: Any, env: Any) -> CommandResult:
        if isinstance(workspace, CLIWorkspace):
            return await workspace.run(shlex.join(["gsd-tools", *argv]))
        return await original(argv, workspace, env)

    monkeypatch.setattr(shell, "_in_process", in_process)


AUDIT_OPEN = {
    "counts": {"total": 2},
    "acknowledged": {"total": 1},
    "items": {
        "todos": [{"filename": "2026-01-01-fix.md"}],
        "uat_gaps": [{"phase": "02-auth", "file": "02-UAT.md", "status": "partial"}],
    },
}


# -- transition -----------------------------------------------------------------------------------------
def transition_ctx(
    tmp_path: Path, script: Mapping[str, Any], *, files: dict[str, str] | None = None, **kw: Any
) -> GSDContext:
    ws = seed(tmp_path / "p", files or planning((1,), **{".planning/ROADMAP.md": ROADMAP_OPEN}))
    config = GSDConfig.from_mapping({"features": {"graduation_threshold": 1}})
    return make(ws, script, config=config, **kw)


async def test_transition_completes_the_phase_evolves_project_and_asks_graduation_per_cluster(
    tmp_path: Path,
) -> None:
    cluster = 'Cluster: "{}" [patterns, 3 phases] → PATTERNS.md\nAction [P/D/X/A]:'
    script = {
        "transition": [done("TransitionDone", "result_transition", "done")],
        "graduation": [
            tool_call(
                "AskUserQuestion",
                questions=[
                    {
                        "question": cluster.format("Use pytest"),
                        "header": "Graduation",
                        "options": [],
                        "multiSelect": False,
                    }
                ],
            ),
            tool_call(
                "AskUserQuestion",
                questions=[
                    {
                        "question": cluster.format("Small commits"),
                        "header": "Graduation",
                        "options": [],
                        "multiSelect": False,
                    }
                ],
            ),
            done("GraduationDone", "result_graduation", "done"),
        ],
    }
    files = planning(
        (1,),
        **{
            ".planning/ROADMAP.md": ROADMAP_OPEN,
            ".planning/phases/00-setup/00-LEARNINGS.md": "## Patterns\n\n### Use pytest\nbody\n",
        },
    )
    ctx = transition_ctx(tmp_path, script, files=files)
    graph = build_transition_graph(checkpointer=InMemorySaver())
    run = await run_until_interrupt(
        graph,
        {"phase": "1"},
        ctx,
        answers_by({"transition.confirm": "Yes", "Cluster": "P"}),
    )
    out = run.output
    assert out["status"] == "transitioned"
    assert (out["completed_phase"], out["next_phase"], out["is_last_phase"]) == ("1", "2", False)
    assert out["next_step"] == "discuss"
    ids = run.question_ids
    assert ids[0] == "core.lifecycle.transition.confirm"
    assert sum(i.startswith("graduation.tool.") for i in ids) == 2  # one question per cluster
    roadmap = (tmp_path / "p/.planning/ROADMAP.md").read_text()
    assert "[x] **Phase 1" in roadmap
    evolve = model(ctx, "transition")
    prompt = system_prompt(evolve)
    assert '<step name="evolve_project">' in prompt and '<step name="review_accumulated_context">' in prompt
    assert (
        "phase.complete" not in prompt.split('<step name="evolve_project">')[0]
    )  # the update is the graph's
    assert "graduation.md" not in prompt  # the scan is its own role
    assert "Completed phase: 1 (01-foundation)" in first_human(evolve)
    assert '<step name="graduation_scan">' not in prompt and "# graduation.md" in system_prompt(
        model(ctx, "graduation")
    )


async def test_transition_skips_the_graduation_scan_without_enough_learnings(tmp_path: Path) -> None:
    ctx = transition_ctx(tmp_path, {"transition": [done("TransitionDone", "result_transition", "done")]})
    run = await run_until_interrupt(
        build_transition_graph(checkpointer=InMemorySaver()),
        {"phase": "1"},
        ctx,
        answers_by({"confirm": "Yes"}),
    )
    assert run.output["status"] == "transitioned"
    assert "graduation" not in ctx.models.roles or model(ctx, "graduation").calls == []


async def test_transition_in_auto_mode_asks_nothing(tmp_path: Path) -> None:
    ctx = transition_ctx(tmp_path, {"transition": [done("TransitionDone", "result_transition", "done")]})
    run = await run_until_interrupt(
        build_transition_graph(checkpointer=InMemorySaver()), {"phase": 1, "mode": "auto"}, ctx
    )
    assert run.question_ids == [] and run.output["next_step"] == "discuss"


async def test_transition_asks_before_skipping_incomplete_plans_and_stays_on_continue(tmp_path: Path) -> None:
    files = planning(
        (1,),
        **{".planning/ROADMAP.md": ROADMAP_OPEN, ".planning/phases/01-foundation/01-02-PLAN.md": plan("01")},
    )
    ctx = transition_ctx(tmp_path, {}, files=files)
    run = await run_until_interrupt(
        build_transition_graph(checkpointer=InMemorySaver()),
        {"phase": "1", "mode": "auto"},  # auto mode never skips this safety rail
        ctx,
        answers_by({"incomplete": "Continue current phase (execute remaining plans)"}),
    )
    assert run.question_ids == ["core.lifecycle.transition.incomplete"]
    assert run.output["status"] == "continue"
    assert (tmp_path / "p/.planning/ROADMAP.md").read_text() == ROADMAP_OPEN  # nothing was completed
    assert not ctx.models.roles  # no role ran


async def test_transition_is_blocked_unless_verification_passed(tmp_path: Path) -> None:
    files = planning(
        (1,),
        **{
            ".planning/ROADMAP.md": ROADMAP_OPEN,
            ".planning/phases/01-foundation/01-VERIFICATION.md": verification("gaps_found"),
        },
    )
    ctx = transition_ctx(tmp_path, {}, files=files)
    run = await run_until_interrupt(build_transition_graph(checkpointer=InMemorySaver()), {"phase": "1"}, ctx)
    assert run.output["status"] == "blocked"
    assert "Verification incomplete: gaps_found" in run.output["blocked"].message


async def test_transition_after_post_completion_does_not_complete_the_phase_again(tmp_path: Path) -> None:
    ctx = transition_ctx(tmp_path, {"transition": [done("TransitionDone", "result_transition", "done")]})
    before = (tmp_path / "p/.planning/ROADMAP.md").read_text()
    run = await run_until_interrupt(
        build_transition_graph(checkpointer=InMemorySaver()),
        {"phase": "1", "post_completion": True, "mode": "auto"},
        ctx,
    )
    assert run.output["status"] == "transitioned"
    assert (tmp_path / "p/.planning/ROADMAP.md").read_text() == before


# -- audit ----------------------------------------------------------------------------------------------
def audit_text(status: str) -> str:
    return f"---\nmilestone: v1.0\naudited: 2026-01-03T00:00:00Z\nstatus: {status}\n---\n\n# Audit\n"


@pytest.mark.parametrize("status", ["passed", "gaps_found", "tech_debt"])
async def test_audit_reports_the_status_the_role_wrote(tmp_path: Path, status: str) -> None:
    ws = seed(tmp_path / "p", planning())
    script = {
        "gsd-integration-checker": [says("## Integration Report\n\nAll wired.")],
        "audit-milestone": [
            write_file(".planning/v1.0-MILESTONE-AUDIT.md", audit_text(status)),
            done("AuditDone", "result_audit", "written"),
        ],
    }
    ctx = make(ws, script)
    out = await build_audit_milestone_graph(checkpointer=InMemorySaver()).ainvoke(
        {}, {"configurable": {"thread_id": "a"}}, context=ctx, durability="sync"
    )
    assert (out["status"], out["version"], out["audit_path"]) == (
        status,
        "v1.0",
        ".planning/v1.0-MILESTONE-AUDIT.md",
    )
    checker = first_human(model(ctx, "gsd-integration-checker"))
    assert "Check cross-phase integration and E2E flows." in checker
    assert (
        "01-foundation: getUser" in checker and "REQ-02" in checker
    )  # exports and the milestone's requirement ids
    audit_model = model(ctx, "audit-milestone")
    assert "All wired." in first_human(audit_model)  # the role reads the integration report
    prompt = system_prompt(audit_model)
    assert "5d. Status Determination Matrix" in prompt and "## 3. Spawn Integration Checker" not in prompt


async def test_audit_without_a_written_file_is_missing_and_the_integration_check_can_be_replaced(
    tmp_path: Path,
) -> None:
    ws = seed(tmp_path / "p", planning())
    calls: list[Any] = []

    async def stub(state: Mapping[str, Any], runtime: Any) -> dict[str, Any]:
        calls.append(state["version"])
        return {"integration_report": "stubbed report"}

    ctx = make(ws, {"audit-milestone": [done("AuditDone", "result_audit", "exited")]})
    out = await build_audit_milestone_graph(
        checkpointer=InMemorySaver(), overrides={"integration": stub}
    ).ainvoke({"version": "1.0"}, {"configurable": {"thread_id": "a"}}, context=ctx, durability="sync")
    assert out["status"] == "missing" and calls == ["v1.0"]
    assert "gsd-integration-checker" not in ctx.models.roles
    assert "stubbed report" in first_human(model(ctx, "audit-milestone"))


# -- learnings ------------------------------------------------------------------------------------------
async def test_learnings_need_plans_and_summaries_and_the_role_writes_the_file(tmp_path: Path) -> None:
    ws = seed(tmp_path / "p", {**planning(), ".planning/phases/03-empty/.gitkeep": ""})
    ctx = make(
        ws,
        {
            "extract-learnings": [
                write_file(".planning/phases/01-foundation/01-LEARNINGS.md", "---\nphase: 1\n---\n"),
                done("LearningsDone", "result_learnings", "written"),
            ]
        },
    )
    graph = build_extract_learnings_graph(checkpointer=InMemorySaver())
    out = await graph.ainvoke(
        {"phase": "1"}, {"configurable": {"thread_id": "l"}}, context=ctx, durability="sync"
    )
    assert out["status"] == "written" and out["learnings_path"].endswith("01-LEARNINGS.md")
    inputs = first_human(model(ctx, "extract-learnings"))
    assert "PHASE_DIR: .planning/phases/01-foundation" in inputs and "PROJECT_NAME: Demo" in inputs
    assert "<arguments>" not in system_prompt(model(ctx, "extract-learnings"))
    blocked = await graph.ainvoke(
        {"phase": "3"}, {"configurable": {"thread_id": "l2"}}, context=ctx, durability="sync"
    )
    assert blocked["status"] == "blocked"


# -- complete milestone ---------------------------------------------------------------------------------
def git_project(tmp_path: Path, audit: dict[str, Any] | None = None, **extra: str) -> CLIWorkspace:
    git_init(tmp_path / "g", files=planning(**extra))
    ws = CLIWorkspace(tmp_path / "g")
    ws.audit = audit
    ws.acknowledged = []
    return ws


def complete_script() -> dict[str, Any]:
    return {
        "project-md-evolution-review": [
            write_file(
                ".planning/PROJECT.md", "# Demo\n\n## Requirements\n\n### Validated\n\n- ✓ Login — v1.0\n"
            ),
            done("EvolveDone", "result_evolve", "done"),
        ],
        "complete-milestone": [
            write_file(
                ".planning/ROADMAP.md",
                "# Roadmap: Demo\n\n## Milestones\n\n- ✅ **v1.0 Demo** — Phases 1-2\n",
            ),
            tool_call("Bash", command="git rm -q .planning/REQUIREMENTS.md"),
            done("CloseDone", "result_close", "done"),
        ],
    }


def git(root: Path, *args: str) -> str:
    import subprocess

    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout


async def test_complete_milestone_acknowledges_archives_tags_and_cleans_up(tmp_path: Path) -> None:
    ws = git_project(tmp_path, AUDIT_OPEN, **{".planning/quick/260101-abc-fix/260101-abc-SUMMARY.md": "x"})
    ctx = make(ws, complete_script(), config=GSDConfig.from_mapping({}))
    run = await run_until_interrupt(
        build_complete_milestone_graph(checkpointer=InMemorySaver()),
        {},
        ctx,
        answers_by(
            {
                "open_artifacts": "Acknowledge all",
                "confirm_scope": "yes",
                "archive_quick": "Skip",
                "push_tag": "No",
                "cleanup.proceed": "Yes — archive phases and prune stale branches",
                "cleanup.quick": "Yes — archive quick tasks into v1.0",
            }
        ),
    )
    out = run.output
    assert (
        out["status"] == "completed" and out["closeout_type"] == "override_closeout" and out["tag"] == "v1.0"
    )
    assert run.question_ids == [
        "core.lifecycle.complete.open_artifacts",
        "core.lifecycle.complete.confirm_scope",
        "core.lifecycle.complete.archive_quick",
        "core.lifecycle.complete.push_tag",
        "core.lifecycle.cleanup.proceed",
        "core.lifecycle.cleanup.quick",
    ]
    root = tmp_path / "g"
    assert (
        len(ws.acknowledged) == 2
        and "--filename 2026-01-01-fix.md" in ws.acknowledged[0] + ws.acknowledged[1]
    )
    state = (root / ".planning/STATE.md").read_text()
    assert "## Deferred Items" in state and "| todos | 2026-01-01-fix.md | (presence-only) |" in state
    assert "v1.0 milestone complete" in state
    milestones = (root / ".planning/MILESTONES.md").read_text()
    assert "Known verification overrides: 2 newly acknowledged, 1 carried forward" in milestones
    for archived in ("v1.0-ROADMAP.md", "v1.0-REQUIREMENTS.md", "v1.0-phases/01-foundation/01-01-SUMMARY.md"):
        assert (root / ".planning/milestones" / archived).exists()
    assert not list((root / ".planning/phases/01-foundation").rglob("*.md"))
    assert (root / ".planning/milestones/v1.0-quick/260101-abc-fix/260101-abc-SUMMARY.md").exists()
    assert not list((root / ".planning/quick").rglob("*.md"))
    assert not (root / ".planning/REQUIREMENTS.md").exists()
    assert "refs/tags/v1.0" in git(root, "show-ref", "--tags")
    assert "chore: remove REQUIREMENTS.md for v1.0 milestone" in git(root, "log", "--format=%s")
    # the roles ran in upstream's order, each with its own carried text
    evolve = system_prompt(model(ctx, "project-md-evolution-review"))
    assert evolve.startswith('<step name="evolve_project_full_review">')
    close = system_prompt(model(ctx, "complete-milestone"))
    assert "ROADMAP_PATH=.planning/ROADMAP.md" in close and "init.complete-milestone" not in close
    assert 'name="pre_close_artifact_audit"' not in close and 'name="write_retrospective"' in close
    assert "~/.claude/gsd-core/templates/milestone-archive.md" in close
    assert "Closeout type: override_closeout" in first_human(model(ctx, "complete-milestone"))


async def test_complete_milestone_cancels_when_the_person_chooses_resolve(tmp_path: Path) -> None:
    ws = git_project(tmp_path, AUDIT_OPEN)
    ctx = make(ws, {})
    run = await run_until_interrupt(
        build_complete_milestone_graph(checkpointer=InMemorySaver()),
        {},
        ctx,
        answers_by({"open_artifacts": "Resolve"}),
    )
    assert run.output["status"] == "cancelled" and run.question_ids == [
        "core.lifecycle.complete.open_artifacts"
    ]
    root = tmp_path / "g"
    assert (root / ".planning/phases/01-foundation").exists() and (
        root / ".planning/REQUIREMENTS.md"
    ).exists()
    assert not ctx.models.roles and ws.acknowledged == []


async def test_a_failed_acknowledgement_halts_the_close_before_anything_is_archived(tmp_path: Path) -> None:
    ws = git_project(tmp_path, AUDIT_OPEN)
    ws.fail_ack = True
    ctx = make(ws, {})
    run = await run_until_interrupt(
        build_complete_milestone_graph(checkpointer=InMemorySaver()),
        {},
        ctx,
        answers_by({"open_artifacts": "Acknowledge all"}),
    )
    assert (
        run.output["status"] == "blocked"
        and "HALTING before milestone close" in run.output["blocked"].message
    )
    assert (tmp_path / "g/.planning/phases/01-foundation").exists()


async def test_unverified_phases_and_unchecked_requirements_each_ask_and_abort_stops(tmp_path: Path) -> None:
    files = {
        ".planning/phases/02-auth/02-VERIFICATION.md": verification("gaps_found"),
        ".planning/REQUIREMENTS.md": REQUIREMENTS.replace("- [x] **REQ-02**", "- [ ] **REQ-02**"),
    }
    ws = git_project(tmp_path, {"counts": {"total": 0}, "items": {}}, **files)
    ctx = make(ws, {})
    run = await run_until_interrupt(
        build_complete_milestone_graph(checkpointer=InMemorySaver()),
        {},
        ctx,
        answers_by({"phases_unverified": "Proceed anyway", "requirements_incomplete": "Abort"}),
    )
    assert run.question_ids == [
        "core.lifecycle.complete.phases_unverified",
        "core.lifecycle.complete.requirements_incomplete",
    ]
    assert run.output["status"] == "cancelled"
    assert (tmp_path / "g/.planning/REQUIREMENTS.md").exists()


async def test_a_clean_audit_in_auto_mode_asks_nothing_before_the_archive(tmp_path: Path) -> None:
    ws = git_project(tmp_path, {"counts": {"total": 0}, "acknowledged": {"total": 3}, "items": {}})
    ctx = make(ws, complete_script(), config=GSDConfig.from_mapping({"git": {"create_tag": False}}))
    run = await run_until_interrupt(
        build_complete_milestone_graph(checkpointer=InMemorySaver()), {"mode": "auto", "cleanup": False}, ctx
    )
    assert run.output["status"] == "completed" and run.output["closeout_type"] == "verified_closeout"
    assert run.output["tag"] is None and run.question_ids == []
    assert (
        "Known verification overrides: 0 newly acknowledged, 3 carried forward"
        in (tmp_path / "g/.planning/MILESTONES.md").read_text()
    )


async def test_a_phase_without_learnings_is_extracted_before_the_archive(tmp_path: Path) -> None:
    ws = git_project(
        tmp_path, {"counts": {"total": 0}, "items": {}}, **{".planning/phases/02-auth/02-LEARNINGS.md": "x"}
    )
    script = {
        **complete_script(),
        "extract-learnings": [
            write_file(".planning/phases/01-foundation/01-LEARNINGS.md", "---\nphase: 1\n---\n"),
            done("LearningsDone", "result_learnings", "written"),
        ],
    }
    ctx = make(ws, script, config=GSDConfig.from_mapping({"git": {"create_tag": False}}))
    run = await run_until_interrupt(
        build_complete_milestone_graph(checkpointer=InMemorySaver()),
        {"mode": "auto", "cleanup": False, "learnings": True},
        ctx,
    )
    assert run.output["status"] == "completed"
    assert (tmp_path / "g/.planning/milestones/v1.0-phases/01-foundation/01-LEARNINGS.md").exists()
    assert len(model(ctx, "extract-learnings").calls) == 2  # one Send, two model calls


async def test_a_per_repository_release_runs_the_release_map_role_before_and_after_the_archive(
    tmp_path: Path,
) -> None:
    ws = git_project(tmp_path, {"counts": {"total": 0}, "items": {}})
    config = GSDConfig.from_mapping({"git": {"repo_tagging": "per_repo"}, "planning": {"sub_repos": ["api"]}})
    script = {
        **complete_script(),
        "release-map": [
            done("ReleaseMapDone", "result_release_map", "done"),
            done("ReleaseMapDone", "result_release_map", "done"),
        ],
    }
    ctx = make(ws, script, config=config)
    run = await run_until_interrupt(
        build_complete_milestone_graph(checkpointer=InMemorySaver()), {"mode": "auto", "cleanup": False}, ctx
    )
    assert (
        run.output["status"] == "completed" and run.output["tag"] is None
    )  # no v1.0 tag in the current directory
    release = model(ctx, "release-map")
    assert len(release.calls) == 2
    assert "Run: Part 1 only" in first_human(
        release
    ) and "RELEASE_MAP_DIR: .planning/.release-map-v1.0" in first_human(release)
    assert ".planning/.release-map-v[X.Y]" in system_prompt(release) and "TMPDIR" not in system_prompt(
        release
    )
    assert "Run: Part 2 only" in str(release.calls[1][1].content)


# -- pure helpers ---------------------------------------------------------------------------------------
def test_acknowledge_commands_follow_the_elaborations_categories() -> None:
    audit = {
        "items": {
            "debug_sessions": [{"slug": "a"}, {"slug": "bad", "scan_error": True}],
            "todos": [{"filename": "t.md"}, {"_remainder_count": 4}],
            "quick_tasks": [{"slug": "fix", "date": "260101"}],
            "deferred_items": [{"phase": "1", "file": "x.md", "text": "later", "archived_milestone": "v0.9"}],
        }
    }
    commands = dict(acknowledge_commands(audit, "v1.0"))
    assert len(commands) == 4
    assert commands["debug_sessions slug=a"].endswith("--category debug_sessions --slug a")
    assert "--dir 260101-fix" in commands["quick_tasks dir=260101-fix"]
    assert "--text later --archived-milestone v0.9" in commands["deferred_items phase=1 file=x.md"]


def test_text_helpers() -> None:
    state = "# S\n\n## Deferred Items\n\nintro\n\n| a |\n|---|\n| old |\n\n## Next\n"
    assert append_deferred_items(state, ["| new |"]).index("| new |") < append_deferred_items(
        state, ["| new |"]
    ).index("## Next")
    assert "## Deferred Items" in append_deferred_items("# S\n", ["| r |"])
    entry = "# Milestones\n\n## v1.0 Demo (Shipped: 2026-01-01)\n\n**Phases completed:** 2\n\n---\n\n"
    assert "Known Gaps" in annotate_milestone_entry(entry, "v1.0", ["### Known Gaps", "- [ ] REQ-02"])
    assert tag_message("v1.0", "Demo", ["a", "b"]).startswith(
        "v1.0 Demo\n\nDelivered: a\n\nKey accomplishments:\n- a\n- b"
    )


async def test_cleanup_plan_names_phase_directories_per_archived_milestone(tmp_path: Path) -> None:
    files = {
        ".planning/MILESTONES.md": "# Milestones\n\n## v0.9 Old (Shipped: 2025-12-01)\n\n---\n",
        ".planning/milestones/v0.9-ROADMAP.md": "### Phase 1: Foundation\n**Goal**: x\n",
        ".planning/phases/01-foundation/01-01-SUMMARY.md": "x",
        ".planning/phases/05-new/05-01-PLAN.md": "x",
        ".planning/quick/260101-abc-fix/x.md": "x",
    }
    ws = git_init(tmp_path / "c", files=files)
    plan_ = await cleanup_plan(make(ws, {}))
    assert plan_["milestones"] == [{"version": "v0.9", "name": "Old", "phase_dirs": ["01-foundation"]}]
    assert plan_["quick_target"] == "v0.9" and plan_["stale_branches"] == []
    text = render_dry_run(plan_)
    assert "### v0.9 — Old" in text and "- 01-foundation/" in text and "bucket-all into v0.9" in text
    assert "No stale local branches detected." in text


def test_the_carried_texts_have_no_launcher_and_no_orchestration_verbs() -> None:
    registry = PromptRegistry.default()
    keys: Sequence[str] = [
        k
        for k in registry.keys()
        if k.startswith(
            (
                "core/workflows/transition",
                "core/workflows/graduation",
                "core/workflows/audit-milestone",
                "core/workflows/complete-milestone",
                "core/workflows/extract-learnings",
            )
        )
    ]
    assert keys
    for key in keys:
        text = registry.text(key)
        assert (
            "_GSD_SHIM_NAME" not in text
            and "init.milestone-op" not in text
            and "init.complete-milestone" not in text
        ), key
