"""The whole gsd-core flow end to end on its real stages, with a scripted model and the real gsd-tools CLI.

No stage is replaced: from an idea, ``build_project_graph`` runs new-project (questioning, configuration,
requirements, roadmap, instruction file), then for each of the two phases of the roadmap the phase graph
(smart discuss, plan with its checker, execute in a git workspace with the executor's commits, verification,
transition), then the milestone lifecycle (audit, complete with its learnings and archive, cleanup).  Every
model turn is scripted per role; every question is answered by its id, with upstream's recommended option
where the test has no reason to choose another.  The same run is then crashed in the middle and resumed
from its checkpoint, in memory and, when the package is installed, in SQLite, with no completed step
done twice.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from gsd_langgraph import GSDContext, GuardSet, HookRegistry, LocalWorkspace, PromptRegistry
from gsd_langgraph.core import build_project_graph
from gsd_langgraph.core import project as P
from gsd_langgraph.core.capabilities.security import RecordDone, Threat, ThreatRegister
from gsd_langgraph.core.capabilities.ui import UIReviewComplete
from gsd_langgraph.core.discuss import result_models
from gsd_langgraph.core.execute import PlanComplete
from gsd_langgraph.core.milestone import glued_model
from gsd_langgraph.core.plan import CheckerResult, PatternMappingComplete, PlanningComplete
from gsd_langgraph.serde import serializer
from gsd_langgraph.testing import (
    InjectedCrash,
    crash_after,
    returns,
    run_until_interrupt,
    says,
    scripted_models,
    tool_call,
    write_file,
)

IDEA = "A CLI that renames photos by their EXIF date"
PROJECT_MD = (
    "# Photo Renamer\n\n## What This Is\n\nA CLI that renames photos by EXIF date.\n\n## Core Value\n\n"
    "Names are right.\n\n## Requirements\n\n### Validated\n\n(None yet — ship to validate)\n\n### Active\n\n"
    "- [ ] Rename by date\n- [ ] Preview renames\n\n## Key Decisions\n\n| Decision | Rationale | Outcome |\n"
    "|---|---|---|\n"
)
REQUIREMENTS_MD = (
    "# Requirements: Photo Renamer\n\n## v1 Requirements\n\n### Rename\n\n"
    "- [ ] **REN-01**: User can rename files by EXIF date\n- [ ] **REN-02**: User can preview renames\n\n"
    "## Traceability\n\n| Requirement | Phase | Status |\n|-------------|-------|--------|\n"
    "| REN-01 | Phase 1 | Pending |\n| REN-02 | Phase 2 | Pending |\n"
)
ROADMAP_MD = """# Roadmap: Photo Renamer

## Overview

One path.

## Phases

- [ ] **Phase 1: Rename** - rename files
- [ ] **Phase 2: Preview** - preview renames

## Phase Details

### Phase 1: Rename
**Goal**: Files are renamed by date
**Depends on**: Nothing (first phase)
**Requirements**: REN-01
**Success Criteria** (what must be TRUE):
  1. User can rename a folder of photos
**Plans**: 1 plan

Plans:
- [ ] 01-01: Rename

### Phase 2: Preview
**Goal**: Renames can be previewed
**Depends on**: Phase 1
**Requirements**: REN-02
**Success Criteria** (what must be TRUE):
  1. User can see the planned names
**Plans**: 1 plan

Plans:
- [ ] 02-01: Preview

## Progress

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Rename | 0/1 | Not started | - |
| 2. Preview | 0/1 | Not started | - |
"""
STATE_MD = """---
milestone: v1.0
milestone_name: Photo Renamer
status: planning
---

# Project State

## Current Position

Phase: 1 of 2 (Rename)
Plan: 0 of 1
Status: Ready to plan
Last activity: 2026-01-01
Progress: [░░░░░░░░░░] 0%

## Decisions

None yet.

## Blockers

None.

## Session

Last session: 2026-01-01
Stopped At: None
Resume File: None
"""
PHASES = {"1": ("01-rename", "REN-01"), "2": ("02-preview", "REN-02")}


# -- scripted roles ---------------------------------------------------------------------------------------
def _human(messages: list[BaseMessage]) -> str:
    return "\n".join(str(m.content) for m in messages if isinstance(m, HumanMessage))


def _done(messages: list[BaseMessage]) -> int:
    """Tool results since the last human message: how far into its own script a turn is."""
    count = 0
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            break
        count += isinstance(m, ToolMessage)
    return count


def _phase_of(messages: list[BaseMessage]) -> str:
    text = _human(messages)
    for number, (directory, _) in PHASES.items():
        if directory in text:
            return number
    match = re.search(r"[Pp]hase[: ]+0?(\d)\b", text)
    assert match, text[:400]
    return match.group(1)


def steps(
    *turns: Callable[[list[BaseMessage]], AIMessage] | AIMessage,
) -> Callable[[list[BaseMessage]], AIMessage]:
    """One role run as a sequence of turns, chosen by how many tool results the run has seen."""

    def turn(messages: list[BaseMessage]) -> AIMessage:
        chosen = turns[min(_done(messages), len(turns) - 1)]
        return chosen(messages) if callable(chosen) else chosen

    return turn


def per_phase(
    make: Callable[[str], Callable[[list[BaseMessage]], AIMessage]],
) -> Callable[[list[BaseMessage]], AIMessage]:
    def turn(messages: list[BaseMessage]) -> AIMessage:
        return make(_phase_of(messages))(messages)

    return turn


def glued(name: str, key: str, outcome: str) -> AIMessage:
    return returns(glued_model(PromptRegistry.default(), name, key, (outcome,))(outcome=outcome))


def context_md(number: str) -> str:
    return (
        f"# Phase {number} - Context\n\n<domain>\n## Phase Boundary\n\nPhase {number}.\n</domain>\n\n"
        "<decisions>\n## Implementation Decisions\n\nNone.\n</decisions>\n"
    )


def plan_md(number: str) -> str:
    directory, req = PHASES[number]
    padded = number.zfill(2)
    return (
        f'---\nphase: {directory}\nplan: "01"\ntype: execute\nwave: 1\ndepends_on: []\n'
        f"files_modified: [src/p{number}.py]\nautonomous: true\nrequirements: [{req}]\n"
        f'must_haves:\n  truths:\n    - "Part {number} runs"\n  artifacts:\n    - path: src/p{number}.py\n'
        f"      provides: part {number}\n      min_lines: 1\n---\n\n<objective>\nBuild part {number}.\n</objective>\n\n"
        f'<tasks>\n<task type="auto">\n  <name>Task one</name>\n  <files>src/p{number}.py</files>\n  <action>x</action>\n'
        "  <verify>\n    <automated>true</automated>\n    <fails_when>non-zero exit</fails_when>\n  </verify>\n"
        f"  <done>done</done>\n</task>\n</tasks>\n<!-- {padded} -->\n"
    )


def summary_md(number: str) -> str:
    directory, req = PHASES[number]
    padded = number.zfill(2)
    return (
        f"---\nphase: {directory}\nplan: {padded}-01\nstatus: complete\none-liner: Part {number} built\n"
        f"requirements-completed: [{req}]\nkey-files:\n  created:\n    - src/p{number}.py\n---\n\n"
        f"# Phase {number} Plan 01: Summary\n\n**Part {number} built**\n\n## Deviations from Plan\n\nNone.\n\n"
        "## Self-Check: PASSED\n"
    )


def verification_md(number: str) -> str:
    directory, _ = PHASES[number]
    return (
        f"---\nphase: {directory}\nverified: 2026-01-02T00:00:00Z\nstatus: passed\nscore: 1/1 must-haves verified\n"
        "---\n\n# Phase Verification Report\n\n**Status:** passed\n"
    )


def audit_md() -> str:
    return "---\nmilestone: v1.0\naudited: 2026-01-03T00:00:00Z\nstatus: passed\n---\n\n# Audit\n\nAll requirements met.\n"


def roles() -> dict[str, list[Any]]:
    """Every role the whole flow calls, each a repeating turn function of its own run."""

    def planner(number: str) -> Callable[[list[BaseMessage]], AIMessage]:
        directory, _ = PHASES[number]
        path = f".planning/phases/{directory}/{number.zfill(2)}-01-PLAN.md"
        return steps(write_file(path, plan_md(number)), returns(PlanningComplete()))

    def executor(number: str) -> Callable[[list[BaseMessage]], AIMessage]:
        directory, _ = PHASES[number]
        padded = number.zfill(2)
        summary = f".planning/phases/{directory}/{padded}-01-SUMMARY.md"
        return steps(
            write_file(f"src/p{number}.py", f"print('part {number}')\n"),
            tool_call(
                "Bash",
                command=f"git add src/p{number}.py && git commit -q -m 'feat({padded}-01): part {number}'",
            ),
            write_file(summary, summary_md(number)),
            tool_call("Bash", command=f"git add {summary} && git commit -q -m 'docs({padded}-01): summary'"),
            returns(
                PlanComplete(plan=f"{padded}-01", tasks="1/1", summary=summary, commits=[], duration="1 min")
            ),
        )

    def verifier(number: str) -> Callable[[list[BaseMessage]], AIMessage]:
        directory, _ = PHASES[number]
        path = f".planning/phases/{directory}/{number.zfill(2)}-VERIFICATION.md"
        return steps(
            write_file(path, verification_md(number)), says("## Verification Complete\n\nStatus: passed")
        )

    def smart(number: str) -> Callable[[list[BaseMessage]], AIMessage]:
        directory, _ = PHASES[number]
        path = f".planning/phases/{directory}/{number.zfill(2)}-CONTEXT.md"
        return steps(
            write_file(path, context_md(number)), returns(result_models().discuss(outcome="written"))
        )

    def pattern_mapper(number: str) -> Callable[[list[BaseMessage]], AIMessage]:
        directory, _ = PHASES[number]
        path = f".planning/phases/{directory}/{number.zfill(2)}-PATTERNS.md"
        return steps(write_file(path, "# Patterns\n\nNo analogs.\n"), returns(PatternMappingComplete()))

    def security_record(number: str) -> Callable[[list[BaseMessage]], AIMessage]:
        directory, _ = PHASES[number]
        path = f".planning/phases/{directory}/{number.zfill(2)}-SECURITY.md"
        return steps(
            write_file(path, "---\nthreats_open: 0\n---\n# Security\n"), returns(RecordDone(path=path))
        )

    closed = ThreatRegister(
        threats=[
            Threat(
                threat_id="T-01",
                category="Tampering",
                severity="low",
                status="CLOSED",
                files_to_check=["src/p1.py"],
            )
        ],
        register_authored_at_plan_time=True,
    )

    def ui_auditor(number: str) -> Callable[[list[BaseMessage]], AIMessage]:
        directory, _ = PHASES[number]
        path = f".planning/phases/{directory}/{number.zfill(2)}-UI-REVIEW.md"
        return steps(
            write_file(path, "# UI Review\n\nNo frontend.\n"),
            returns(UIReviewComplete(body="## UI REVIEW COMPLETE")),
        )

    def code_reviewer(number: str) -> Callable[[list[BaseMessage]], AIMessage]:
        directory, _ = PHASES[number]
        path = f".planning/phases/{directory}/{number.zfill(2)}-REVIEW.md"
        review = (
            f"---\nstatus: clean\ndepth: standard\nfiles_reviewed: 1\nfiles_reviewed_list:\n  - src/p{number}.py\n"
            "findings:\n  critical: 0\n  warning: 0\n  info: 0\n  total: 0\n---\n\n# Code Review\n\nNo issues.\n"
        )
        return steps(write_file(path, review), says("## REVIEW COMPLETE"))

    return {
        "gsd-code-reviewer": [per_phase(code_reviewer)] * 8,
        "gsd-ui-auditor": [per_phase(ui_auditor)] * 4,
        "gsd-phase-researcher": [per_phase(pattern_mapper)] * 4,
        "secure-phase:discovery": [returns(closed)] * 2,
        "secure-phase:record": [per_phase(security_record)] * 4,
        "new-project:questioning": [
            says("What do you want to build?"),
            write_file(".planning/PROJECT.md", PROJECT_MD),
            returns(P.ProjectWritten(summary="project written")),
        ],
        "new-project:requirements": [
            write_file(".planning/REQUIREMENTS.md", REQUIREMENTS_MD),
            returns(P.RequirementsWritten(summary="ok")),
        ],
        "gsd-roadmapper": [
            steps(
                write_file(".planning/ROADMAP.md", ROADMAP_MD),
                write_file(".planning/STATE.md", STATE_MD),
                returns(P.RoadmapCreated(body="created")),
            )
        ]
        * 3,
        "autonomous-smart-discuss": [per_phase(smart)] * 4,
        "gsd-planner": [per_phase(planner)] * 4,
        "gsd-plan-checker": [returns(CheckerResult(marker="## VERIFICATION PASSED"))] * 2,
        "gsd-executor": [per_phase(executor)] * 10,
        "gsd-verifier": [per_phase(verifier)] * 4,
        "transition": [glued("TransitionDone", "result_transition", "done")] * 2,
        "gsd-integration-checker": [says("## Integration Report\n\nAll wired.")] * 2,
        "audit-milestone": [
            write_file(".planning/v1.0-MILESTONE-AUDIT.md", audit_md()),
            glued("AuditDone", "result_audit", "written"),
        ],
        "extract-learnings": [
            per_phase(
                lambda n: steps(
                    write_file(
                        f".planning/phases/{PHASES[n][0]}/{n.zfill(2)}-LEARNINGS.md",
                        f"---\nphase: {n}\n---\n",
                    ),
                    glued("LearningsDone", "result_learnings", "written"),
                )
            )
        ]
        * 4,
        "project-md-evolution-review": [glued("EvolveDone", "result_evolve", "done")],
        "complete-milestone": [glued("CloseDone", "result_close", "done")],
    }


# -- answers ----------------------------------------------------------------------------------------------
GIVEN = {
    "core.new_project.research_decision": "Skip research",
    "core.new_project.workflow_research": "No",
    "core.new_project.auto.workflow_research": "No",
    "core.plan.research_decision": "Skip research",
    "core.flow.next_milestone": "Done",
    "core.lifecycle.complete.push_tag": "No",
}


def answer(question: Mapping[str, Any]) -> Any:
    qid = str(question["id"])
    if qid in GIVEN:
        return {"choice": GIVEN[qid]}
    if qid.endswith(".conversation"):
        return {"text": IDEA}
    options = question.get("options") or []
    if not options:
        return {"text": "yes"}
    recommended = next((o["label"] for o in options if o.get("recommended")), None)
    return {"choice": recommended or options[0]["label"]}


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout


def context(tmp_path: Path, hooks: HookRegistry | None = None) -> GSDContext:
    root = tmp_path / "app"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.email", "test@example.invalid")
    git(root, "config", "user.name", "test")
    (root / "README.md").write_text("# app\n")
    git(root, "add", "README.md")
    git(root, "commit", "-q", "-m", "init")
    return GSDContext(
        models=scripted_models(roles()),
        workspace=LocalWorkspace(root),
        prompts=PromptRegistry.default(),
        hooks=hooks if hooks is not None else HookRegistry.default(),
        guards=GuardSet.default(),
    )


# Model calls of each role in one run of the flow; a role's run is a model call per turn of its script.
EXPECTED_CALLS = {
    "new-project:questioning": 3,
    "new-project:requirements": 2,
    "gsd-roadmapper": 3,
    "autonomous-smart-discuss": 4,
    "gsd-phase-researcher": 4,  # the pattern mapper runs on the researcher's model, as upstream
    "gsd-planner": 4,
    "gsd-plan-checker": 2,
    "gsd-executor": 10,
    "gsd-code-reviewer": 4,
    "secure-phase:discovery": 2,
    "secure-phase:record": 4,
    "gsd-ui-auditor": 4,
    "gsd-verifier": 4,
    "transition": 2,
    "gsd-integration-checker": 1,
    "audit-milestone": 2,
    "project-md-evolution-review": 1,
    "complete-milestone": 1,
}


def calls(ctx: GSDContext) -> dict[str, int]:
    return {role: len(model.calls) for role, model in ctx.models.roles.items() if model.calls}


def assert_completed(out: Mapping[str, Any], root: Path) -> None:
    assert out["status"] == "complete", out
    assert out["completed"] == ["1", "2"] and out["milestone"] == "v1.0"
    assert (root / ".planning/milestones/v1.0-ROADMAP.md").exists()
    assert (root / ".planning/MILESTONES.md").exists()
    assert (root / "CLAUDE.md").exists()  # the project instruction file of new-project
    for number in PHASES:
        assert (root / f"src/p{number}.py").exists()
    log = git(root, "log", "--format=%s").splitlines()
    for subject in (
        "feat(01-01): part 1",
        "feat(02-01): part 2",
        "docs(01-01): summary",
        "docs(02-01): summary",
    ):
        assert log.count(subject) == 1, (subject, log)  # each commit of an executor was made once
    assert "v1.0" in git(root, "tag")


class JsonStrictSaver(InMemorySaver):
    """Refuses what Postgres refuses: metadata, and inline primitive channel values, that are not strict JSON."""

    def put(self, config: Any, checkpoint: Any, metadata: Any, new_versions: Any) -> Any:
        inline = {
            k: v
            for k, v in checkpoint["channel_values"].items()
            if v is None or isinstance(v, str | int | float | bool)
        }
        json.dumps(inline, allow_nan=False)
        json.dumps(metadata, allow_nan=False, default=str)
        return super().put(config, checkpoint, metadata, new_versions)


async def test_the_whole_flow_runs_from_an_idea_to_a_completed_milestone_on_the_real_stages(
    tmp_path: Path,
) -> None:
    ctx = context(tmp_path)
    graph = build_project_graph(checkpointer=JsonStrictSaver(serde=serializer()))
    run = await run_until_interrupt(graph, {"idea": IDEA}, ctx, answer)
    assert_completed(run.output, tmp_path / "app")
    assert calls(ctx) == EXPECTED_CALLS
    asked = run.question_ids
    assert asked[0] == "new-project.conversation"  # the questioning role spoke to the person in plain text
    assert "core.new_project.roadmap_approval" in asked and asked[-1] == "core.flow.next_milestone"
    assert asked.count("core.plan.research_decision") == 2  # one per phase: upstream asks unless --auto


async def _saver(kind: str, tmp_path: Path) -> Any:
    if kind == "memory":
        return InMemorySaver(serde=serializer()), None
    sqlite = pytest.importorskip("langgraph.checkpoint.sqlite.aio")
    manager = sqlite.AsyncSqliteSaver.from_conn_string(str(tmp_path / "checkpoints.sqlite"))
    saver = await manager.__aenter__()
    saver.serde = serializer()
    return saver, manager


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
async def test_a_run_stopped_in_the_middle_resumes_from_its_checkpoint_with_no_step_done_twice(
    tmp_path: Path, kind: str
) -> None:
    saver, manager = await _saver(kind, tmp_path)
    try:
        ctx = context(tmp_path)
        executor = ctx.models.roles["gsd-executor"]
        crash_after(executor, 7)  # phase 2: its code is written and committed, then the model call dies once
        graph = build_project_graph(checkpointer=saver)
        cfg = {"configurable": {"thread_id": f"e2e-{kind}"}, "recursion_limit": 10_000}
        ctx = ctx.evolve(policy=_Policy())
        with pytest.raises(InjectedCrash):
            await graph.ainvoke({"idea": IDEA}, cfg, context=ctx, durability="sync")
        before = calls(ctx)
        assert before["gsd-executor"] == 8 and "audit-milestone" not in before
        # Resume from the checkpoint: a fresh graph over the same saver, as a new process would build it.
        out = await build_project_graph(checkpointer=saver).ainvoke(None, cfg, context=ctx, durability="sync")
        assert_completed(out, tmp_path / "app")
        after = calls(ctx)
        expected = dict(EXPECTED_CALLS)
        expected["gsd-executor"] += 1  # only the model call that was in flight ran again
        assert after == expected
        for role in ("new-project:questioning", "gsd-roadmapper", "gsd-planner", "gsd-plan-checker"):
            assert after[role] == before[role], role  # completed work before the crash was not redone
    finally:
        if manager is not None:
            await manager.__aexit__(None, None, None)


class _Policy:
    """Answers every question as :func:`answer` does, in the person's place (no interrupt)."""

    async def answer(self, question: Any, *, state: Any, workspace: Any) -> Any:
        from gsd_langgraph.interaction import Answer

        payload = {
            "id": question.id,
            "options": [{"label": o.label, "recommended": o.recommended} for o in question.options],
        }
        value = answer(payload)
        return (
            Answer(choice=value["choice"], by="policy")
            if "choice" in value
            else Answer(text=value["text"], by="policy")
        )


ROADMAP_V11 = """# Roadmap: Photo Renamer

## Milestones

- ✅ **v1.0 Photo Renamer** — Phases 1-2 (shipped 2026-01-03)
- 🚧 **v1.1 Albums** — Phase 3 (in progress)

## Phases

<details>
<summary>✅ v1.0 Photo Renamer (Phases 1-2) — SHIPPED 2026-01-03</summary>

- [x] Phase 1: Rename (1/1 plans) — completed 2026-01-02
- [x] Phase 2: Preview (1/1 plans) — completed 2026-01-02

</details>

### 🚧 v1.1 Albums (In Progress)

- [ ] **Phase 3: Albums** - group photos

## Phase Details

### Phase 3: Albums
**Goal**: Photos are grouped into albums
**Depends on**: Phase 2
**Requirements**: ALB-01
**Success Criteria** (what must be TRUE):
  1. User can group photos by month
**Plans**: 1 plan

Plans:
- [ ] 03-01: Albums

## Progress

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 3. Albums | 0/1 | Not started | - |
"""
REQUIREMENTS_V11 = (
    "# Requirements: Photo Renamer\n\n## v1.1 Requirements\n\n### Albums\n\n"
    "- [ ] **ALB-01**: User can group photos by month\n\n"
    "## Traceability\n\n| Requirement | Phase | Status |\n|-------------|-------|--------|\n"
    "| ALB-01 | Phase 3 | Pending |\n"
)
SECOND = {
    **GIVEN,
    "core.new_milestone.research_enabled": "Skip research for this milestone",
    "core.new_milestone.research_disabled": "Skip research (current default)",
}


def second_milestone_roles(context_seen: list[str], root: Path) -> dict[str, list[Any]]:
    """The roles of new-milestone for v1.1, then of its one phase and its lifecycle (the lifecycle of v1.1)."""
    first = roles()

    def goals(messages: list[BaseMessage]) -> AIMessage:
        context = root / ".planning/MILESTONE-CONTEXT.md"
        context_seen.append(context.read_text(encoding="utf-8") if context.exists() else "")
        return returns(
            P.MilestoneGoals(version="v1.1", name="Albums", goal="Group photos", features=["Albums"])
        )

    per_run = {role: scripts[: max(1, len(scripts) // 2)] for role, scripts in first.items()}
    return {
        **per_run,
        "new-milestone:goals": [goals],
        "new-milestone:project-write": [
            tool_call("Read", file_path=".planning/PROJECT.md"),
            write_file(".planning/PROJECT.md", PROJECT_MD + "\n## Current Milestone: v1.1 Albums\n"),
            says("updated"),
        ],
        "new-milestone:requirements": [
            tool_call("Read", file_path=".planning/REQUIREMENTS.md"),
            write_file(".planning/REQUIREMENTS.md", REQUIREMENTS_V11),
            returns(P.RequirementsWritten(summary="ok")),
        ],
        "new-milestone:link-todos": [says("linked")],
        "gsd-roadmapper": [
            steps(
                tool_call("Read", file_path=".planning/ROADMAP.md"),
                write_file(".planning/ROADMAP.md", ROADMAP_V11),
                returns(P.RoadmapCreated(body="v1.1")),
            )
        ]
        * 3,
        "audit-milestone": [
            write_file(".planning/v1.1-MILESTONE-AUDIT.md", audit_md().replace("v1.0", "v1.1")),
            glued("AuditDone", "result_audit", "written"),
        ],
    }


async def test_a_run_on_an_archived_milestone_with_a_next_milestone_starts_it_and_never_reruns_an_archived_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = context(tmp_path)
    root = tmp_path / "app"
    first = await run_until_interrupt(
        build_project_graph(checkpointer=InMemorySaver(serde=serializer())), {"idea": IDEA}, ctx, answer
    )
    assert_completed(first.output, root)
    (root / "docs").mkdir()
    (root / "docs/v1.1.md").write_text("# v1.1\n\nAlbums by month.\n", encoding="utf-8")
    monkeypatch.setitem(PHASES, "3", ("03-albums", "ALB-01"))
    context_seen: list[str] = []
    second_ctx = ctx.evolve(models=scripted_models(second_milestone_roles(context_seen, root)))

    def second_answer(question: Mapping[str, Any]) -> Any:
        qid = str(question["id"])
        return {"choice": SECOND[qid]} if qid in SECOND else answer(question)

    second = await run_until_interrupt(
        build_project_graph(checkpointer=InMemorySaver(serde=serializer())),
        {"next_milestone": "v1.1", "milestone_documents": ["docs/v1.1.md"]},
        second_ctx,
        second_answer,
    )
    out = second.output
    assert out["status"] == "complete", out
    assert out["milestone"] == "v1.1" and out["completed"] == ["3"]
    assert context_seen == ["# v1.1\n\nAlbums by month.\n"]  # the milestone documents reached new-milestone
    used = calls(second_ctx)
    assert used["new-milestone:goals"] == 1
    for role in ("autonomous-smart-discuss", "gsd-planner", "gsd-executor", "gsd-verifier", "transition"):
        assert used[role] == EXPECTED_CALLS[role] // 2, role  # one phase ran: phase 3, and no archived phase
    log = git(root, "log", "--format=%s").splitlines()
    assert log.count("feat(01-01): part 1") == 1 and log.count("feat(02-01): part 2") == 1
    assert log.count("feat(03-01): part 3") == 1
    assert (root / ".planning/milestones/v1.1-ROADMAP.md").exists()
    assert "## v1.1 Albums (Shipped:" in (root / ".planning/MILESTONES.md").read_text(encoding="utf-8")


async def test_a_run_on_an_archived_milestone_without_a_next_milestone_has_nothing_to_do(
    tmp_path: Path,
) -> None:
    ctx = context(tmp_path)
    root = tmp_path / "app"
    first = await run_until_interrupt(
        build_project_graph(checkpointer=InMemorySaver(serde=serializer())), {"idea": IDEA}, ctx, answer
    )
    assert_completed(first.output, root)
    before = calls(ctx)
    again = await run_until_interrupt(
        build_project_graph(checkpointer=InMemorySaver(serde=serializer())), {}, ctx, answer
    )
    assert again.output["status"] == "nothing_to_do"
    assert again.output["message"] == "All phases complete! Nothing left to do."
    assert calls(ctx) == before and again.question_ids == []
