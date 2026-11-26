"""The project entry (map-codebase, new-project, onboard) and new-milestone, with a scripted model.

Models are scripted per role; the deterministic helper (`gsd-tools`) is served by a fake that records
each call, so these tests need neither the shim of the planning package nor a network.  Git tests use a
temporary repository.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from gsd_langgraph import GSDConfig, StaticPolicy
from gsd_langgraph.core import project as P
from gsd_langgraph.interaction import Answer
from gsd_langgraph.prompts import PromptRegistry
from gsd_langgraph.testing import (
    git_init,
    make_context,
    returns,
    run_until_interrupt,
    says,
    seed,
    tool_calls,
    write_file,
)
from gsd_langgraph.workspace.protocol import CommandResult

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "upstream"

PROJECT_MD = "# Photo Renamer\n\n## What This Is\n\nA CLI that renames photos by EXIF date.\n\n## Core Value\n\nNames are right.\n\n## Requirements\n\n### Validated\n\n(None yet — ship to validate)\n\n### Active\n\n- [ ] Rename by date\n"
REQUIREMENTS_MD = "# Requirements: Photo Renamer\n\n## v1 Requirements\n\n### Rename\n\n- [ ] **REN-01**: User can rename files by EXIF date\n- [ ] **REN-02**: User can preview renames\n"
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
**Requirements**: [REN-01]
**Success Criteria** (what must be TRUE):
  1. User can rename a folder of photos

### Phase 2: Preview
**Goal**: Renames can be previewed
**Depends on**: Phase 1
**Requirements**: [REN-02]
**Success Criteria** (what must be TRUE):
  1. User can see the planned names
"""
SUMMARY_MD = "# Project Research Summary\n\n## Key Findings\n\nx\n\n## Implications for Roadmap\n\ny\n\n## Sources\n\nz\n"


# -- the fake of gsd-tools ----------------------------------------------------------------------------
class FakeTools:
    """Serves the verbs the stage calls; ``calls`` records ``(argv)`` of each."""

    def __init__(self, workspace: Any) -> None:
        self.workspace = workspace
        self.calls: list[list[str]] = []
        self.fail: set[str] = set()

    async def __call__(self, argv: Sequence[str], workspace: Any, **kw: Any) -> CommandResult:
        argv = list(argv)
        self.calls.append(argv)
        verb = argv[0]
        if verb in self.fail:
            return CommandResult(1, "", f"unknown command {verb}")
        if verb == "config-new-project":
            choices = json.loads(argv[1])
            await workspace.write_text(
                ".planning/config.json", json.dumps({"created_by": "fake", **choices}, indent=2)
            )
            return CommandResult(0, '{"created": true}', "")
        if verb == "generate-claude-md":
            await workspace.write_text(argv[2], "# GSD workflow guidance\n")
            return CommandResult(0, "", "")
        if verb == "state.get":
            return CommandResult(0, "v1.0\n", "")
        return CommandResult(0, "", "")

    def verbs(self) -> list[str]:
        return [c[0] for c in self.calls]


@pytest.fixture
def tools(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[[Any], FakeTools]:
    def install(workspace: Any) -> FakeTools:
        fake = FakeTools(workspace)
        monkeypatch.setattr("gsd_langgraph.planning.cli.run_in_process", fake)
        return fake

    return install


def real_ctx(workspace: Any, script: Mapping[str, Any], **kw: Any) -> Any:
    return make_context(workspace, script, **kw).evolve(prompts=PromptRegistry.default())


def graph_run(
    graph_builder: Callable[..., Any], input: Mapping[str, Any], ctx: Any, answers: Any = None, **kw: Any
) -> Any:
    return run_until_interrupt(graph_builder(checkpointer=InMemorySaver()), dict(input), ctx, answers, **kw)


def first_human(model: Any) -> str:
    return next(m.content for m in model.calls[0] if isinstance(m, HumanMessage))


def label_of(q: Mapping[str, Any], prefer: str | None = None) -> Any:
    options = q.get("options") or []
    if prefer:
        return {"choice": prefer}
    rec = next((o["label"] for o in options if o["recommended"]), None)
    return {"choice": rec or options[0]["label"]}


# -- scripted roles -----------------------------------------------------------------------------------
def questioning_script() -> list[Any]:
    return [
        says("What do you want to build?"),
        write_file(".planning/PROJECT.md", PROJECT_MD),
        returns(P.ProjectWritten(summary="project written")),
    ]


def requirements_script() -> list[Any]:
    return [
        write_file(".planning/REQUIREMENTS.md", REQUIREMENTS_MD),
        returns(P.RequirementsWritten(summary="ok")),
    ]


class Order:
    """A shared log that scripted turns append to, to assert the order of agent runs."""

    def __init__(self) -> None:
        self.events: list[str] = []


def researcher_turn(order: Order, *, block_first: set[str] | None = None) -> Callable[[list[Any]], Any]:
    seen: dict[str, int] = {}

    def turn(messages: list[Any]) -> Any:
        prompt = next(m.content for m in messages if isinstance(m, HumanMessage))
        dim = re.search(
            r"(Stack|Features|Architecture|Pitfalls) dimension|Project Research — (\w+) for", prompt
        )
        name = (dim.group(1) or dim.group(2)) if dim else "?"
        done = sum(isinstance(m, ToolMessage) for m in messages)
        if done == 0:
            seen[name] = seen.get(name, 0) + 1
            if block_first and name in block_first and seen[name] == 1:
                order.events.append(f"blocked:{name}")
                return returns(P.ResearchBlocked(body="no sources"))
            return write_file(f".planning/research/{name.upper()}.md", f"# {name}\n")
        order.events.append(f"lane:{name}")
        return returns(P.ResearchComplete(body="done"))

    return turn


def synthesizer_turn(order: Order) -> Callable[[list[Any]], Any]:
    def turn(messages: list[Any]) -> Any:
        if not any(isinstance(m, ToolMessage) for m in messages):
            return write_file(".planning/research/SUMMARY.md", SUMMARY_MD)
        order.events.append("synthesizer")
        return returns(P.SynthesisComplete(body="done"))

    return turn


def roadmapper_turn(prompts: list[str]) -> Callable[[list[Any]], Any]:
    def turn(messages: list[Any]) -> Any:
        prompt = next(m.content for m in messages if isinstance(m, HumanMessage))
        done = sum(isinstance(m, ToolMessage) for m in messages)
        if "<revision>" in prompt:
            if done == 0:
                prompts.append(prompt)
            return returns(P.RoadmapRevised(body="changed"))
        if done == 0:
            prompts.append(prompt)
            return write_file(".planning/ROADMAP.md", ROADMAP_MD)
        if done == 1:
            return write_file(".planning/STATE.md", "# State\n")
        return returns(P.RoadmapCreated(body="created"))

    return turn


def project_script(order: Order, roadmap_prompts: list[str], **kw: Any) -> dict[str, Any]:
    return {
        "new-project:questioning": questioning_script(),
        "new-project:requirements": requirements_script(),
        "gsd-project-researcher": [researcher_turn(order, **kw)] * 40,
        "gsd-research-synthesizer": [synthesizer_turn(order)] * 4,
        "gsd-roadmapper": [roadmapper_turn(roadmap_prompts)] * 12,
    }


def answers_for(**given: Any) -> Callable[[Mapping[str, Any]], Any]:
    """Answer by question id (with a default for conversations); config questions take the recommended option."""

    def answer(q: Mapping[str, Any]) -> Any:
        qid = q["id"]
        if qid in given:
            value = given[qid]
            return value(q) if callable(value) else value
        if qid.endswith(".conversation"):
            return {"text": "A CLI that renames photos by EXIF date"}
        return label_of(q)

    return answer


# -- map-codebase -------------------------------------------------------------------------------------
LANE_DOCS = {
    "tech": ["STACK.md", "INTEGRATIONS.md"],
    "arch": ["ARCHITECTURE.md", "STRUCTURE.md"],
    "quality": ["CONVENTIONS.md", "TESTING.md"],
    "concerns": ["CONCERNS.md"],
}


def mapper_turn(
    extra: Mapping[str, str] | None = None, skip: set[str] | None = None
) -> Callable[[list[Any]], Any]:
    def turn(messages: list[Any]) -> Any:
        first = next(m for m in messages if isinstance(m, HumanMessage)).content
        focus = first.split("\n", 1)[0].removeprefix("Focus: ").strip()
        docs = LANE_DOCS[focus]
        done = sum(isinstance(m, ToolMessage) for m in messages)
        if skip and focus in skip and "Try again" not in first:
            return returns(P.MappingComplete(focus=focus, documents=docs, body="done"))
        if done < len(docs):
            content = (extra or {}).get(docs[done], "line\n" * 25)
            return write_file(f".planning/codebase/{docs[done]}", f"# {docs[done]}\n{content}")
        return returns(P.MappingComplete(focus=focus, documents=docs, body="done"))

    return turn


async def test_map_codebase_runs_four_lanes_checks_stamps_and_commits(tmp_path: Path, tools: Any) -> None:
    ws = git_init(tmp_path / "p", files={"main.py": "print(1)\n"})
    fake = tools(ws)
    ctx = real_ctx(ws, {"gsd-codebase-mapper": [mapper_turn()] * 40})
    run = await graph_run(P.build_map_codebase_graph, {}, ctx)
    assert run.output["status"] == "mapped"
    assert len(run.output["documents"]) == 7
    assert "stamp-codebase-map" in fake.verbs()
    log = await ws.git("log", "--format=%s")
    assert "docs: map existing codebase" in log.stdout
    model = ctx.models.roles["gsd-codebase-mapper"]
    firsts = sorted(
        m.content.split("\n", 1)[0]
        for call in model.calls[:4]
        for m in call[:2]
        if isinstance(m, HumanMessage)
    )
    assert "Focus: tech" in firsts and "Focus: concerns" in firsts
    assert "Scope: (full repo)" in first_human(model)


async def test_map_codebase_scope_and_focus(tmp_path: Path, tools: Any) -> None:
    ws = git_init(tmp_path / "p", files={"a.txt": "x"})
    tools(ws)
    ctx = real_ctx(ws, {"gsd-codebase-mapper": [mapper_turn()] * 10})
    out = (
        await graph_run(
            P.build_map_codebase_graph,
            {"paths": ["apps/accounting", "../etc", "/abs", "a;b"], "focus": "tech"},
            ctx,
        )
    ).output
    assert sorted(Path(d).name for d in out["documents"]) == ["INTEGRATIONS.md", "STACK.md"]
    assert "Scope: --paths apps/accounting " in first_human(ctx.models.roles["gsd-codebase-mapper"])


async def test_map_codebase_existing_map_refresh_update_skip(tmp_path: Path, tools: Any) -> None:
    ws = seed(
        tmp_path / "p", {f".planning/codebase/{d}": "old\n" for lane in LANE_DOCS.values() for d in lane}
    )
    tools(ws)
    ctx = real_ctx(ws, {"gsd-codebase-mapper": [mapper_turn()] * 10})
    skipped = await graph_run(
        P.build_map_codebase_graph, {}, ctx, {"core.map_codebase.existing": {"choice": "Skip"}}
    )
    assert skipped.output["status"] == "skipped" and ctx.models.roles["gsd-codebase-mapper"].calls == []
    assert [o["label"] for o in skipped.interrupts[0]["options"]] == ["Refresh", "Update", "Skip"]
    assert skipped.interrupts[0]["text"].startswith(
        ".planning/codebase/ already exists with these documents:"
    )
    update = await graph_run(
        P.build_map_codebase_graph,
        {},
        ctx,
        {
            "core.map_codebase.existing": {"choice": "Update"},
            "core.map_codebase.update_documents": {"choice": ["TESTING.md"]},
        },
    )
    assert update.output["status"] == "mapped"
    assert "Focus: quality" in first_human(ctx.models.roles["gsd-codebase-mapper"])
    assert len(ctx.models.roles["gsd-codebase-mapper"].calls) == 3  # one lane only: write, write, return


async def test_map_codebase_retries_a_lane_once(tmp_path: Path, tools: Any) -> None:
    ws = git_init(tmp_path / "p", files={"a.txt": "x"})
    tools(ws)
    ctx = real_ctx(ws, {"gsd-codebase-mapper": [mapper_turn(skip={"concerns"})] * 40})
    out = (await graph_run(P.build_map_codebase_graph, {}, ctx)).output
    assert len(out["documents"]) == 7
    prompts = [
        m.content
        for call in ctx.models.roles["gsd-codebase-mapper"].calls
        for m in call[:2]
        if isinstance(m, HumanMessage) and "Focus: concerns" in m.content
    ]
    assert any("Try again" in p for p in prompts)


async def test_map_codebase_secrets_pause_before_the_commit(tmp_path: Path, tools: Any) -> None:
    ws = git_init(tmp_path / "p", files={"a.txt": "x"})
    tools(ws)
    leak = "key = sk-" + "a" * 24 + "\n"
    ctx = real_ctx(ws, {"gsd-codebase-mapper": [mapper_turn(extra={"CONCERNS.md": leak})] * 40})
    run = await graph_run(
        P.build_map_codebase_graph, {}, ctx, {"core.map_codebase.secrets": {"choice": "safe to proceed"}}
    )
    assert run.question_ids == ["core.map_codebase.secrets"]
    assert "SECURITY ALERT" in run.interrupts[0]["text"] and "CONCERNS.md:2:" in run.interrupts[0]["text"]
    assert "docs: map existing codebase" in (await ws.git("log", "--format=%s")).stdout


# -- new-project --------------------------------------------------------------------------------------
async def test_new_project_interactive_flow(tmp_path: Path, tools: Any) -> None:
    ws = git_init(tmp_path / "p", files={"notes.txt": "x"})
    fake = tools(ws)
    seed(
        tmp_path / "p",
        {".claude/skills/spike-findings-x/SKILL.md": "# spikes\n", ".planning/sketches/MANIFEST.md": "m\n"},
    )
    order, prompts = Order(), []
    ctx = real_ctx(ws, project_script(order, prompts))
    run = await graph_run(
        P.build_new_project_graph,
        {"idea": "photo renamer"},
        ctx,
        answers_for(
            **{
                "core.new_project.git_tracking": {"choice": "Yes (Recommended)"},
                "core.new_project.pr_body": {"choice": ["Risks & Dependencies"]},
                "core.new_project.roadmap_approval": {"choice": "Approve"},
            }
        ),
    )
    out = run.output
    assert out["status"] == "complete" and out["project_path"] == ".planning/PROJECT.md"
    assert [p.number for p in out["phases"]] == ["1", "2"]
    ids = run.question_ids
    # steps in upstream's order: questioning, the eleven preferences, research, structure mode, approval
    assert ids[0] == "new-project:questioning.conversation" or ids[0].endswith(".conversation")
    prefs = [
        i
        for i in ids
        if i.startswith("core.new_project.")
        and i
        not in {
            "core.new_project.research_decision",
            "core.new_project.structure_mode",
            "core.new_project.roadmap_approval",
        }
    ]
    assert prefs == [
        "core.new_project.mode",
        "core.new_project.granularity",
        "core.new_project.execution",
        "core.new_project.git_tracking",
        "core.new_project.workflow_research",
        "core.new_project.plan_check",
        "core.new_project.verifier",
        "core.new_project.compact_content",
        "core.new_project.ai_models",
        "core.new_project.pr_body",
    ]
    assert (
        ids.index("core.new_project.research_decision")
        < ids.index("core.new_project.structure_mode")
        < ids.index("core.new_project.roadmap_approval")
    )
    assert "core.new_project.sub_repos" not in ids and "core.new_project.map_offer" not in ids
    # the question text and options are upstream's, with their source
    research = next(q for q in run.interrupts if q["id"] == "core.new_project.research_decision")
    assert research["text"] == "Research the domain ecosystem before defining requirements?"
    assert [o["label"] for o in research["options"]] == ["Research first (Recommended)", "Skip research"]
    assert research["source"].endswith("new-project.md:690-694")
    # step 2b: the findings are surfaced to the questioning role
    first = first_human(ctx.models.roles["new-project:questioning"])
    assert "spike-findings-x/SKILL.md" in first and "Raw sketches in .planning/sketches/" in first
    # four research lanes, then the synthesizer after the join
    assert sorted(e for e in order.events if e.startswith("lane:")) == [
        "lane:Architecture",
        "lane:Features",
        "lane:Pitfalls",
        "lane:Stack",
    ]
    assert order.events.index("synthesizer") > max(
        i for i, e in enumerate(order.events) if e.startswith("lane:")
    )
    # step 7.5: the structure mode reaches the roadmapper
    assert "PROJECT_MODE=mvp" in prompts[0] and "<planning_context>" in prompts[0] and "{{" not in prompts[0]
    # the instruction file comes from config.instruction_file, through gsd-tools
    assert ["generate-claude-md", "--output", "CLAUDE.md"] in fake.calls
    assert (tmp_path / "p" / "CLAUDE.md").is_file()
    subjects = (await ws.git("log", "--format=%s")).stdout
    for subject in (
        "docs: initialize project",
        "chore: add project config",
        "docs: define v1 requirements",
        "docs: create roadmap (2 phases)",
    ):
        assert subject in subjects
    config = json.loads((tmp_path / "p/.planning/config.json").read_text())
    assert (
        config["mode"] == "yolo"
        and config["granularity"] == "coarse"
        and config["workflow"]["nyquist_validation"] is False
    )
    assert [s["enabled"] for s in config["ship"]["pr_body_sections"]] == [False, True, False, False]
    committed = (await ws.git("show", "--stat", "--format=", "HEAD")).stdout
    assert "CLAUDE.md" in committed and "ROADMAP.md" in committed


async def test_instruction_file_none_writes_nothing(tmp_path: Path, tools: Any) -> None:
    ws = git_init(tmp_path / "p", files={"notes.txt": "x"})
    fake = tools(ws)
    order, prompts = Order(), []
    ctx = real_ctx(
        ws, project_script(order, prompts), config=GSDConfig.from_mapping({"instruction_file": None})
    )
    out = (
        await graph_run(
            P.build_new_project_graph,
            {},
            ctx,
            answers_for(**{"core.new_project.roadmap_approval": {"choice": "Approve"}}),
        )
    ).output
    assert out["status"] == "complete"
    assert not any(c[0] == "generate-claude-md" for c in fake.calls)


async def test_sub_repo_question_and_its_effects(tmp_path: Path, tools: Any) -> None:
    ws = git_init(tmp_path / "p", files={"notes.txt": "x"})
    tools(ws)
    seed(tmp_path / "p", {"backend/app.py": "x = 1\n", "frontend/index.js": "1\n", "docs/readme.txt": "x\n"})
    for d in ("backend", "frontend"):
        (tmp_path / "p" / d / ".git").mkdir()
        (tmp_path / "p" / d / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    order, prompts = Order(), []
    ctx = real_ctx(ws, project_script(order, prompts))
    run = await graph_run(
        P.build_new_project_graph,
        {},
        ctx,
        answers_for(
            **{
                "core.new_project.map_offer": {"choice": "Skip mapping"},
                "core.new_project.sub_repos": {"choice": ["backend"]},
                "core.new_project.roadmap_approval": {"choice": "Approve"},
            }
        ),
    )
    question = next(q for q in run.interrupts if q["id"] == "core.new_project.sub_repos")
    assert question["multi_select"] and [o["label"] for o in question["options"]] == ["backend", "frontend"]
    assert (
        question["text"]
        == "I detected separate git repos in this workspace. Which directories contain code that GSD should commit to?"
    )
    config = json.loads((tmp_path / "p/.planning/config.json").read_text())
    assert config["planning"]["sub_repos"] == ["backend"] and config["planning"]["commit_docs"] is False
    assert ".planning/" in (tmp_path / "p/.gitignore").read_text()
    assert (
        "docs: define v1 requirements" not in (await ws.git("log", "--format=%s")).stdout
    )  # commit_docs is false


async def test_commit_docs_no_adds_the_gitignore_entry_and_skips_commits(tmp_path: Path, tools: Any) -> None:
    ws = git_init(tmp_path / "p", files={"notes.txt": "x"})
    tools(ws)
    order, prompts = Order(), []
    ctx = real_ctx(ws, project_script(order, prompts))
    await graph_run(
        P.build_new_project_graph,
        {},
        ctx,
        answers_for(
            **{
                "core.new_project.git_tracking": {"choice": "No"},
                "core.new_project.roadmap_approval": {"choice": "Approve"},
            }
        ),
    )
    assert ".planning/" in (tmp_path / "p/.gitignore").read_text()
    subjects = (await ws.git("log", "--format=%s")).stdout
    assert "chore: add project config" not in subjects and "docs: create roadmap" not in subjects


async def test_standard_tier_asks_the_tier_question_only_then(tmp_path: Path, tools: Any) -> None:
    ws = git_init(tmp_path / "p", files={"notes.txt": "x"})
    tools(ws)
    order, prompts = Order(), []
    ctx = real_ctx(ws, project_script(order, prompts))
    run = await graph_run(
        P.build_new_project_graph,
        {},
        ctx,
        answers_for(
            **{
                "core.new_project.ai_models": {"choice": "Standard tier…"},
                "core.new_project.model_tier": {"choice": "Budget"},
                "core.new_project.roadmap_approval": {"choice": "Approve"},
            }
        ),
    )
    assert "core.new_project.model_tier" in run.question_ids
    assert json.loads((tmp_path / "p/.planning/config.json").read_text())["model_profile"] == "budget"


async def test_a_blocked_lane_is_retried_once(tmp_path: Path, tools: Any) -> None:
    ws = git_init(tmp_path / "p", files={"notes.txt": "x"})
    tools(ws)
    order, prompts = Order(), []
    ctx = real_ctx(ws, project_script(order, prompts, block_first={"Stack"}))
    out = (
        await graph_run(
            P.build_new_project_graph,
            {},
            ctx,
            answers_for(**{"core.new_project.roadmap_approval": {"choice": "Approve"}}),
        )
    ).output
    assert out["status"] == "complete"
    assert order.events.count("blocked:Stack") == 1 and "lane:Stack" in order.events
    stack_prompts = [
        m.content
        for call in ctx.models.roles["gsd-project-researcher"].calls
        for m in call[:2]
        if isinstance(m, HumanMessage) and "Stack dimension" in m.content
    ]
    assert any("Try again" in p for p in stack_prompts)


async def test_a_lane_that_stays_blocked_leaves_a_blocker_note(tmp_path: Path, tools: Any) -> None:
    ws = git_init(tmp_path / "p", files={"notes.txt": "x"})
    tools(ws)
    order, prompts = Order(), []

    def always_blocked(messages: list[Any]) -> Any:
        prompt = next(m.content for m in messages if isinstance(m, HumanMessage))
        if "Pitfalls dimension" in prompt:
            return returns(P.ResearchBlocked(body="nothing"))
        return researcher_turn(order)(messages)

    script = project_script(order, prompts)
    script["gsd-project-researcher"] = [always_blocked] * 40
    ctx = real_ctx(ws, script)
    await graph_run(
        P.build_new_project_graph,
        {},
        ctx,
        answers_for(**{"core.new_project.roadmap_approval": {"choice": "Approve"}}),
    )
    note = (tmp_path / "p/.planning/research/PITFALLS.md").read_text()
    assert "research blocked" in note and "nothing" in note


async def test_skip_research_goes_straight_to_requirements(tmp_path: Path, tools: Any) -> None:
    ws = git_init(tmp_path / "p", files={"notes.txt": "x"})
    tools(ws)
    order, prompts = Order(), []
    ctx = real_ctx(ws, project_script(order, prompts))
    await graph_run(
        P.build_new_project_graph,
        {},
        ctx,
        answers_for(
            **{
                "core.new_project.research_decision": {"choice": "Skip research"},
                "core.new_project.roadmap_approval": {"choice": "Approve"},
            }
        ),
    )
    assert order.events == [] and ctx.models.roles["gsd-project-researcher"].calls == []


async def test_synthesizer_summary_returned_inline_is_persisted(tmp_path: Path, tools: Any) -> None:
    ws = git_init(tmp_path / "p", files={"notes.txt": "x"})
    tools(ws)
    order, prompts = Order(), []
    script = project_script(order, prompts)
    script["gsd-research-synthesizer"] = [returns(P.SynthesisComplete(body=SUMMARY_MD))]
    ctx = real_ctx(ws, script)
    out = (
        await graph_run(
            P.build_new_project_graph,
            {},
            ctx,
            answers_for(**{"core.new_project.roadmap_approval": {"choice": "Approve"}}),
        )
    ).output
    assert out["status"] == "complete"
    assert (tmp_path / "p/.planning/research/SUMMARY.md").read_text() == SUMMARY_MD
    assert "docs: complete project research" in (await ws.git("log", "--format=%s")).stdout


async def test_a_synthesizer_with_no_summary_and_nothing_to_recover_stops(tmp_path: Path, tools: Any) -> None:
    ws = git_init(tmp_path / "p", files={"notes.txt": "x"})
    tools(ws)
    order, prompts = Order(), []
    script = project_script(order, prompts)
    script["gsd-research-synthesizer"] = [returns(P.SynthesisBlocked(body="missing files"))]
    ctx = real_ctx(ws, script)
    out = (await graph_run(P.build_new_project_graph, {}, ctx, answers_for())).output
    assert out["status"] == "blocked" and "no SUMMARY.md" in out["blocked"].message
    assert ctx.models.roles["gsd-roadmapper"].calls == []


async def test_roadmap_revision_loop_is_bounded(tmp_path: Path, tools: Any) -> None:
    ws = git_init(tmp_path / "p", files={"notes.txt": "x"})
    tools(ws)
    order, prompts = Order(), []
    ctx = real_ctx(
        ws,
        project_script(order, prompts),
        limits=__import__("gsd_langgraph").Limits(retry_initial_delay=0.0, roadmap_revisions=2),
    )
    approvals = iter([{"choice": "Adjust phases"}, {"choice": "Adjust phases"}])

    def approval(q: Mapping[str, Any]) -> Any:
        return next(approvals, {"choice": "Approve"})

    run = await graph_run(
        P.build_new_project_graph,
        {},
        ctx,
        answers_for(
            **{
                "core.new_project.roadmap_approval": approval,
                "core.new_project.roadmap_feedback": {"text": "merge phases 1 and 2"},
            }
        ),
    )
    ids = run.question_ids
    assert (
        ids.count("core.new_project.roadmap_feedback") == 2
        and ids.count("core.new_project.roadmap_approval") == 2
    )
    assert "core.new_project.roadmap_revision_limit" in ids  # the third approval is the bound's question
    limit = next(q for q in run.interrupts if q["id"] == "core.new_project.roadmap_revision_limit")
    assert [o["label"] for o in limit["options"]] == ["Approve", "Stop"]
    assert len([p for p in prompts if "<revision>" in p]) == 2 and "merge phases 1 and 2" in prompts[-1]
    assert run.output["status"] == "complete"


async def test_review_full_file_asks_again(tmp_path: Path, tools: Any) -> None:
    ws = git_init(tmp_path / "p", files={"notes.txt": "x"})
    tools(ws)
    order, prompts = Order(), []
    ctx = real_ctx(ws, project_script(order, prompts))
    seen = iter([{"choice": "Review full file"}])
    run = await graph_run(
        P.build_new_project_graph,
        {},
        ctx,
        answers_for(**{"core.new_project.roadmap_approval": lambda q: next(seen, {"choice": "Approve"})}),
    )
    approvals = [q for q in run.interrupts if q["id"] == "core.new_project.roadmap_approval"]
    assert (
        len(approvals) == 2
        and approvals[1]["data"]["review"] is True
        and "Phase 1: Rename" in approvals[0]["data"]["roadmap"]
    )


async def test_roadmap_blocked_goes_to_the_person_and_the_roadmapper_is_spawned_again(
    tmp_path: Path, tools: Any
) -> None:
    ws = git_init(tmp_path / "p", files={"notes.txt": "x"})
    tools(ws)
    order, prompts = Order(), []
    script = project_script(order, prompts)
    good = roadmapper_turn(prompts)
    state = {"n": 0}

    def turn(messages: list[Any]) -> Any:
        if state["n"] == 0:
            state["n"] = 1
            return returns(P.RoadmapBlocked(body="## ROADMAP BLOCKED\n**Blocked by:** no requirements"))
        return good(messages)

    script["gsd-roadmapper"] = [turn] * 12
    ctx = real_ctx(ws, script)
    run = await graph_run(
        P.build_new_project_graph,
        {},
        ctx,
        answers_for(
            **{
                "core.new_project.roadmap_blocked": {"text": "REN-01 is the only one"},
                "core.new_project.roadmap_approval": {"choice": "Approve"},
            }
        ),
    )
    assert "core.new_project.roadmap_blocked" in run.question_ids and run.output["status"] == "complete"
    assert "REN-01 is the only one" in prompts[0]


async def test_auto_mode_uses_upstreams_rules_and_the_document(tmp_path: Path, tools: Any) -> None:
    ws = git_init(tmp_path / "p", files={"notes.txt": "x"})
    seed(tmp_path / "p", {"prd.md": "Build a photo renamer.\n"})
    fake = tools(ws)
    order, prompts = Order(), []
    script = project_script(order, prompts)
    script["new-project:questioning"] = [
        write_file(".planning/PROJECT.md", PROJECT_MD),
        returns(P.ProjectWritten()),
    ]
    ctx = real_ctx(ws, script)
    run = await graph_run(
        P.build_new_project_graph, {"auto": True, "documents": ["prd.md"]}, ctx, answers_for()
    )
    ids = run.question_ids
    assert run.output["status"] == "complete"
    assert "core.new_project.research_decision" not in [
        q["id"] for q in run.interrupts
    ]  # asked through a rule, not interrupted
    assert not any(i.startswith("core.new_project.mode") for i in ids)  # YOLO is implicit: no Mode question
    assert ids[0] == "core.new_project.auto.granularity" and "core.new_project.auto.drift_guard" in ids
    assert "Build a photo renamer." in first_human(ctx.models.roles["new-project:questioning"])
    assert "<mode>\nauto\n</mode>" in first_human(ctx.models.roles["new-project:questioning"])
    by = {a.id: a.by for a in run.output["answers"]}
    assert (
        by["core.new_project.research_decision"] == "rule"
        and by["core.new_project.structure_mode"] == "rule"
        and by["core.new_project.roadmap_approval"] == "rule"
    )
    assert ["config-set", "workflow._auto_chain_active", "true"] in fake.calls
    config = json.loads((tmp_path / "p/.planning/config.json").read_text())
    assert config["mode"] == "yolo" and config["workflow"]["auto_advance"] is True
    assert "PROJECT_MODE=mvp" in prompts[0]


async def test_auto_mode_without_a_document_is_an_error_with_upstreams_text(
    tmp_path: Path, tools: Any
) -> None:
    ws = git_init(tmp_path / "p", files={"notes.txt": "x"})
    tools(ws)
    ctx = real_ctx(ws, {})
    out = (await graph_run(P.build_new_project_graph, {"auto": True}, ctx)).output
    assert out["status"] == "blocked" and out["blocked"].message.startswith(
        "Error: --auto requires an idea document."
    )


async def test_a_policy_answers_in_the_persons_place(tmp_path: Path, tools: Any) -> None:
    ws = git_init(tmp_path / "p", files={"notes.txt": "x"})
    tools(ws)
    order, prompts = Order(), []
    script = project_script(order, prompts)
    script["new-project:questioning"] = [
        write_file(".planning/PROJECT.md", PROJECT_MD),
        returns(P.ProjectWritten()),
    ]
    policy = StaticPolicy(
        {
            "core.new_project.roadmap_approval": Answer(choice="Approve"),
            "core.new_project.research_decision": Answer(choice="Skip research"),
        }
    )
    ctx = real_ctx(ws, script, policy=policy)
    run = await graph_run(P.build_new_project_graph, {}, ctx, answers_for())
    assert "core.new_project.roadmap_approval" not in [q["id"] for q in run.interrupts]
    assert {a.id: a.by for a in run.output["answers"]}["core.new_project.roadmap_approval"] == "policy"


async def test_an_existing_complete_project_is_an_error_and_a_half_initialised_one_resumes(
    tmp_path: Path, tools: Any
) -> None:
    ws = git_init(tmp_path / "p", files={"notes.txt": "x"})
    tools(ws)
    seed(
        tmp_path / "p",
        {
            ".planning/PROJECT.md": PROJECT_MD,
            ".planning/REQUIREMENTS.md": REQUIREMENTS_MD,
            ".planning/ROADMAP.md": ROADMAP_MD,
            ".planning/STATE.md": "s\n",
        },
    )
    out = (await graph_run(P.build_new_project_graph, {}, real_ctx(ws, {}))).output
    assert out["blocked"].message == "Error — project already initialized. Use `/gsd:progress`."
    (tmp_path / "p/.planning/ROADMAP.md").unlink()
    (tmp_path / "p/.planning/STATE.md").unlink()
    order, prompts = Order(), []
    ctx = real_ctx(ws, project_script(order, prompts))
    run = await graph_run(
        P.build_new_project_graph,
        {},
        ctx,
        answers_for(**{"core.new_project.roadmap_approval": {"choice": "Approve"}}),
    )
    assert run.output["status"] == "complete"
    assert ctx.models.roles["new-project:questioning"].calls == []  # PROJECT.md and REQUIREMENTS.md are kept


async def test_brownfield_offer_runs_map_codebase(tmp_path: Path, tools: Any) -> None:
    ws = git_init(tmp_path / "p", files={"main.py": "print(1)\n"})
    tools(ws)
    order, prompts = Order(), []
    script = project_script(order, prompts)
    script["gsd-codebase-mapper"] = [mapper_turn()] * 40
    ctx = real_ctx(ws, script)
    run = await graph_run(
        P.build_new_project_graph,
        {},
        ctx,
        answers_for(**{"core.new_project.roadmap_approval": {"choice": "Approve"}}),
    )
    assert run.question_ids[0] == "core.new_project.map_offer" and run.output["status"] == "complete"
    offer = run.interrupts[0]
    assert (
        offer["text"]
        == "I detected existing code in this directory. Would you like to map the codebase first?"
    )
    assert (tmp_path / "p/.planning/codebase/STACK.md").is_file()
    assert "STACK.md" in first_human(ctx.models.roles["new-project:questioning"])
    skipped = real_ctx(git_init(tmp_path / "q", files={"main.py": "print(1)\n"}), project_script(Order(), []))
    run2 = await graph_run(
        P.build_new_project_graph,
        {},
        skipped,
        answers_for(
            **{
                "core.new_project.map_offer": {"choice": "Skip mapping"},
                "core.new_project.roadmap_approval": {"choice": "Approve"},
            }
        ),
    )
    assert run2.output["status"] == "complete" and not (tmp_path / "q/.planning/codebase").exists()


async def test_agents_ask_through_the_questioning_tool_and_the_flow_resumes(
    tmp_path: Path, tools: Any
) -> None:
    ws = git_init(tmp_path / "p", files={"notes.txt": "x"})
    tools(ws)
    order, prompts = Order(), []
    script = project_script(order, prompts)
    ask = tool_calls(
        (
            "AskUserQuestion",
            {
                "questions": [
                    {
                        "question": "I think I understand what you're after. Ready to create PROJECT.md?",
                        "header": "Ready?",
                        "multiSelect": False,
                        "options": [
                            {"label": "Create PROJECT.md", "description": "Let's move forward"},
                            {"label": "Keep exploring", "description": "I want to share more / ask me more"},
                        ],
                    }
                ]
            },
        )
    )
    script["new-project:questioning"] = [
        ask,
        write_file(".planning/PROJECT.md", PROJECT_MD),
        returns(P.ProjectWritten()),
    ]
    ctx = real_ctx(ws, script)
    run = await graph_run(P.build_new_project_graph, {}, ctx, answers_for(**{}))
    gate = next(q for q in run.interrupts if q["header"] == "Ready?")
    assert gate["text"].startswith("I think I understand") and run.output["status"] == "complete"


async def test_the_questioning_role_gets_the_commands_tools_and_upstreams_texts(
    tmp_path: Path, tools: Any
) -> None:
    ws = git_init(tmp_path / "p", files={"notes.txt": "x"})
    tools(ws)
    order, prompts = Order(), []
    ctx = real_ctx(ws, project_script(order, prompts))
    await graph_run(
        P.build_new_project_graph,
        {},
        ctx,
        answers_for(**{"core.new_project.roadmap_approval": {"choice": "Approve"}}),
    )
    model = ctx.models.roles["new-project:questioning"]
    assert sorted(model.bound_tools) == sorted([*P.NEW_PROJECT_TOOLS, "ProjectWritten"])
    system = model.calls[0][0].content
    assert (
        "You are a thinking partner, not an interviewer." in system
    )  # references/questioning.md, as the command included it
    assert "## 2b. Prior Spike/Sketch Detection" in system and "## 4. Write PROJECT.md" in system
    assert "gsd_run query commit" not in system  # the commit is the graph's
    assert "## 7. Define Requirements" not in system and "## 5. Workflow Preferences" not in system


# -- new-milestone ------------------------------------------------------------------------------------
def goals_script(goals: P.MilestoneGoals) -> list[Any]:
    return [says("What do you want to build next?"), returns(goals)]


def milestone_script(order: Order, prompts: list[str], goals: P.MilestoneGoals) -> dict[str, Any]:
    return {
        "new-milestone:goals": goals_script(goals),
        "new-milestone:project-write": [
            write_file(".planning/PROJECT.md", PROJECT_MD + "\n## Current Milestone: v1.1 Notifications\n"),
            says("updated"),
        ],
        "new-milestone:requirements": requirements_script(),
        "gsd-project-researcher": [researcher_turn(order)] * 40,
        "gsd-research-synthesizer": [synthesizer_turn(order)] * 4,
        "gsd-roadmapper": [roadmapper_turn(prompts)] * 12,
        "new-milestone:link-todos": [says("linked")],
    }


GOALS = P.MilestoneGoals(
    version="v1.1",
    name="Notifications",
    goal="Tell people",
    features=["Email alerts", "Digest"],
    selected_seeds=["SEED-001: digests"],
)


async def test_new_milestone_runs_the_new_project_sequence(tmp_path: Path, tools: Any) -> None:
    ws = git_init(
        tmp_path / "p",
        files={
            ".planning/PROJECT.md": PROJECT_MD,
            ".planning/STATE.md": "s\n",
            ".planning/MILESTONE-CONTEXT.md": "ctx\n",
            ".planning/todos/pending/a.md": "t\n",
        },
    )
    fake = tools(ws)
    order, prompts = Order(), []
    ctx = real_ctx(ws, milestone_script(order, prompts, GOALS))
    run = await graph_run(
        P.build_new_milestone_graph,
        {"milestone": "Notifications"},
        ctx,
        answers_for(**{"core.new_milestone.roadmap_approval": {"choice": "Approve"}}),
    )
    out = run.output
    assert out["status"] == "complete" and [p.number for p in out["phases"]] == ["1", "2"]
    assert (
        fake.verbs().index("state.get")
        < fake.verbs().index("state.milestone-switch")
        < fake.verbs().index("phases.clear")
    )
    assert ["state.milestone-switch", "--milestone", "v1.1", "--name", "Notifications"] in fake.calls
    assert ["phases.clear", "--confirm", "--archive-version", "v1.0"] in fake.calls
    assert not (tmp_path / "p/.planning/MILESTONE-CONTEXT.md").exists()
    ids = run.question_ids
    assert "core.new_milestone.research_enabled" in ids and "core.new_milestone.roadmap_approval" in ids
    research = next(q for q in run.interrupts if q["id"] == "core.new_milestone.research_enabled")
    assert research["text"] == "Research the domain ecosystem for new features before defining requirements?"
    # milestone-aware lanes: the common structure with the dimension fields of upstream's table
    stack = next(
        m.content
        for call in ctx.models.roles["gsd-project-researcher"].calls
        for m in call[:2]
        if isinstance(m, HumanMessage) and "Stack for" in m.content
    )
    assert "SUBSEQUENT MILESTONE — Adding Email alerts, Digest to existing app." in stack
    assert "What stack additions/changes are needed for Email alerts, Digest?" in stack and "{{" not in stack
    assert "v1.1" in prompts[0] and "<planning_context>" in prompts[0]
    # the agent that writes PROJECT.md reads Part A and Part B; the seeds travel to the requirements role
    system = ctx.models.roles["new-milestone:project-write"].calls[0][0].content
    assert "Part A" in system and "Part B" in system and "## Current Milestone: v[X.Y] [Name]" in system
    assert "SEED-001: digests" in first_human(ctx.models.roles["new-milestone:requirements"])
    assert "docs: define milestone v1.1 requirements" in (await ws.git("log", "--format=%s")).stdout
    assert ctx.models.roles["new-milestone:link-todos"].calls  # pending todos are linked


async def test_new_milestone_documents_become_the_milestone_context_the_goals_role_reads(
    tmp_path: Path, tools: Any
) -> None:
    ws = git_init(
        tmp_path / "p",
        files={
            ".planning/PROJECT.md": PROJECT_MD,
            ".planning/STATE.md": "s\n",
            "docs/v1.1.md": "# v1.1\n\nEmail alerts and a daily digest.\n",
        },
    )
    tools(ws)
    seen: list[str] = []

    def read_context(messages: list[Any]) -> Any:
        seen.append((tmp_path / "p/.planning/MILESTONE-CONTEXT.md").read_text(encoding="utf-8"))
        return returns(GOALS)

    script = milestone_script(Order(), [], GOALS)
    script["new-milestone:goals"] = [read_context]
    ctx = real_ctx(ws, script)
    out = (
        await graph_run(
            P.build_new_milestone_graph,
            {"documents": ["docs/v1.1.md", "Digest at 8am."], "auto": True},
            ctx,
            answers_for(**{"core.new_milestone.roadmap_approval": {"choice": "Approve"}}),
        )
    ).output
    assert out["status"] == "complete"
    assert seen == ["# v1.1\n\nEmail alerts and a daily digest.\n\nDigest at 8am.\n"]
    assert not (tmp_path / "p/.planning/MILESTONE-CONTEXT.md").exists()  # consumed by step 6


async def test_new_milestone_without_a_project_is_blocked(tmp_path: Path, tools: Any) -> None:
    ws = git_init(tmp_path / "p", files={"a.txt": "x"})
    tools(ws)
    out = (await graph_run(P.build_new_milestone_graph, {}, real_ctx(ws, {}))).output
    assert out["status"] == "blocked"


async def test_new_milestone_reset_numbers_needs_an_outgoing_milestone(tmp_path: Path, tools: Any) -> None:
    ws = git_init(
        tmp_path / "p",
        files={".planning/PROJECT.md": PROJECT_MD, ".planning/phases/01-a/01-01-PLAN.md": "p\n"},
    )
    fake = tools(ws)
    fake.fail.add("state.get")
    order, prompts = Order(), []
    ctx = real_ctx(ws, milestone_script(order, prompts, GOALS))
    out = (
        await graph_run(P.build_new_milestone_graph, {"reset_phase_numbers": True}, ctx, answers_for())
    ).output
    assert out["status"] == "blocked" and out["blocked"].message.startswith(
        "Stop and explain that reset numbering is unsafe"
    )
    assert "state.milestone-switch" not in fake.verbs()


# -- onboard ------------------------------------------------------------------------------------------
async def test_onboard_maps_then_initialises_then_writes_the_summary(tmp_path: Path, tools: Any) -> None:
    ws = git_init(tmp_path / "p", files={"main.py": "print(1)\n"})
    tools(ws)
    order, prompts = Order(), []
    script = project_script(order, prompts)
    script["gsd-codebase-mapper"] = [mapper_turn()] * 40
    ctx = real_ctx(ws, script)
    run = await graph_run(
        P.build_onboard_graph,
        {},
        ctx,
        answers_for(
            **{
                "core.onboard.map_codebase": {"choice": "Map codebase first"},
                "core.new_project.roadmap_approval": {"choice": "Approve"},
            }
        ),
    )
    assert run.output["status"] == "ready"
    first = run.interrupts[0]
    assert (
        first["id"] == "core.onboard.map_codebase"
        and first["text"]
        == "Existing code was detected, but the required .planning/codebase/ map is missing. Map it first?"
    )
    assert (tmp_path / "p/.planning/onboarding/SUMMARY.md").read_text().startswith("# Onboarding Summary")
    summary = (tmp_path / "p/.planning/onboarding/SUMMARY.md").read_text()
    assert (
        "- PROJECT.md: present" in summary
        and "- Brownfield repo: yes" in summary
        and "- Recommended Next Step\n- /gsd:manager" not in summary
    )
    assert "docs: create onboarding summary" in (await ws.git("log", "--format=%s")).stdout


async def test_onboard_skipping_the_map_with_partial_planning_stops(tmp_path: Path, tools: Any) -> None:
    ws = git_init(tmp_path / "p", files={"main.py": "x = 1\n", ".planning/PROJECT.md": PROJECT_MD})
    tools(ws)
    run = await graph_run(
        P.build_onboard_graph, {}, real_ctx(ws, {}), {"core.onboard.map_codebase": {"choice": "Skip mapping"}}
    )
    assert run.output["status"] == "handoff"


async def test_onboard_projection_next_actions(tmp_path: Path) -> None:
    ws = seed(tmp_path / "a", {})
    assert (await P.onboard_projection(ws)).next_action == "new-project"
    ws = seed(tmp_path / "b", {"main.go": "package main\n"})
    p = await P.onboard_projection(ws)
    assert p.next_action == "map-codebase" and p.is_brownfield
    ws = seed(tmp_path / "c", {"docs/adr/0001-x.md": "adr\n"})
    assert (await P.onboard_projection(ws)).next_action == "ingest-docs"
    full = {f".planning/codebase/{d}": "x\n" for d in P.CODEBASE_DOCUMENTS}
    ws = seed(tmp_path / "d", {"main.go": "x", **full})
    assert (await P.onboard_projection(ws)).next_action == "new-project"
    ws = seed(
        tmp_path / "e",
        {
            "main.go": "x",
            ".planning/codebase/STACK.md": "x\n",
            ".planning/codebase/INTEGRATIONS.md": "x\n",
            ".planning/codebase/ARCHITECTURE.md": "x\n",
            ".planning/codebase/STRUCTURE.md": "x\n",
        },
    )
    assert (await P.onboard_projection(ws)).next_action == "map-codebase"
    assert (await P.onboard_projection(ws, fast=True)).next_action == "complete-map-before-new-project"
    ws = seed(tmp_path / "f", {".planning/PROJECT.md": "x\n"})
    p = await P.onboard_projection(ws)
    assert p.next_action == "partial-planning" and p.missing == ["REQUIREMENTS.md", "ROADMAP.md", "STATE.md"]
    done = {f".planning/{n}": "x\n" for n in ("PROJECT.md", "REQUIREMENTS.md", "ROADMAP.md", "STATE.md")}
    ws = seed(tmp_path / "g", done)
    assert (await P.onboard_projection(ws)).next_action == "write-summary"
    ws = seed(tmp_path / "h", {**done, ".planning/onboarding/SUMMARY.md": "x\n"})
    assert (await P.onboard_projection(ws)).next_action == "ready"


# -- checkpoint and resume ----------------------------------------------------------------------------
async def test_new_project_resumes_after_a_crash_without_repeating_completed_work(
    tmp_path: Path, tools: Any
) -> None:
    from gsd_langgraph.testing import InjectedCrash, crash_after

    ws = git_init(tmp_path / "p", files={"notes.txt": "x"})
    tools(ws)
    order, prompts = Order(), []
    ctx = real_ctx(ws, project_script(order, prompts))
    crash_after(ctx.models.roles["gsd-research-synthesizer"], 0)
    saver = InMemorySaver()
    graph = P.build_new_project_graph(checkpointer=saver)
    cfg = {"configurable": {"thread_id": "t"}, "recursion_limit": 10_000}
    answers = answers_for(**{"core.new_project.roadmap_approval": {"choice": "Approve"}})
    with pytest.raises(InjectedCrash):
        from langgraph.types import Command

        from gsd_langgraph.testing import resume_value

        out = await graph.ainvoke({}, cfg, context=ctx, durability="sync")
        while out.get("__interrupt__"):
            out = await graph.ainvoke(
                Command(resume={i.id: resume_value(i.value, answers) for i in out["__interrupt__"]}),
                cfg,
                context=ctx,
                durability="sync",
            )
    lane_calls = len(ctx.models.roles["gsd-project-researcher"].calls)
    out = await graph.ainvoke(None, cfg, context=ctx, durability="sync")
    while out.get("__interrupt__"):
        from langgraph.types import Command

        from gsd_langgraph.testing import resume_value

        out = await graph.ainvoke(
            Command(resume={i.id: resume_value(i.value, answers) for i in out["__interrupt__"]}),
            cfg,
            context=ctx,
            durability="sync",
        )
    assert out["status"] == "complete"
    assert len(ctx.models.roles["gsd-project-researcher"].calls) == lane_calls  # no lane ran twice
    assert len(ctx.models.roles["new-project:questioning"].calls) == 3  # one conversation, no repeat


# -- the carried text and the data --------------------------------------------------------------------
def _manifest() -> dict[str, Any]:
    return tomllib.loads((ROOT / "prompts/core-project.toml").read_text(encoding="utf-8"))


def _line_text(source: str, a: int, b: int) -> str:
    lines = (
        (
            UPSTREAM / "gsd-core" / "gsd-core" / source.removeprefix("gsd-core/")
            if source.startswith("gsd-core/workflows")
            else UPSTREAM / "gsd-core" / source
        )
        .read_text(encoding="utf-8")
        .splitlines()
    )
    return "\n".join(lines[a - 1 : b])


def test_every_line_of_a_carried_workflow_is_carried_cut_with_a_node_or_accounted_for() -> None:
    manifest = _manifest()
    lines_of: dict[str, set[int]] = {}
    for entry in manifest["file"]:
        src = entry["source"]
        n = len((UPSTREAM / src).read_text(encoding="utf-8").splitlines())
        span = entry.get("extract")
        covered = set(range(span["from_line"], span["to_line"] + 1)) if span else set(range(1, n + 1))
        lines_of.setdefault(src, set()).update(covered)
        for change in entry.get("change", []):
            if "cut" in change:
                lines_of[src].update(range(change["cut"]["from_line"], change["cut"]["to_line"] + 1))
                if change["code"] == "S1":
                    assert change["node"].startswith(
                        ("gsd_langgraph.core.project:", "gsd_langgraph.context:", "gsd_langgraph.prompts.")
                    )
    for item in manifest["coverage"]:
        lines_of.setdefault(item["source"], set()).update(range(item["from_line"], item["to_line"] + 1))
        assert item["reason"].strip() and item["via"].startswith("gsd_langgraph.core.project:")
        target: Any = P
        assert hasattr(target, item["via"].split(":", 1)[1]), item["via"]
    for entry in manifest["file"]:
        src = entry["source"]
        if "/workflows/" not in src or src.endswith(
            ("project-md-milestone-write.md", "elaboration.md", "map-codebase.md", "onboard.md")
        ):
            continue
        total = len((UPSTREAM / src).read_text(encoding="utf-8").splitlines())
        missing = sorted(set(range(1, total + 1)) - lines_of[src])
        assert not missing, (src, missing[:20])


def test_the_steps_files_are_accounted_for_by_the_omit_list_or_carried() -> None:
    omitted = tomllib.loads((ROOT / "prompts/omitted.toml").read_text(encoding="utf-8"))["omit"]
    claimed = {e["path"] for e in omitted} | {e["source"] for e in _manifest()["file"]}
    base = "gsd-core/gsd-core/workflows/"
    for f in (
        "new-project/steps/auto-mode-config.md",
        "new-project/steps/auto-mode-detection.md",
        "new-project/steps/codebase-map-offer.md",
        "new-milestone/steps/project-md-milestone-write.md",
        "new-milestone/steps/reset-phase-safety.md",
    ):
        assert base + f in claimed
    assert base + "new-milestone/steps/project-md-milestone-write.md" not in {e["path"] for e in omitted}


def _split_literals(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"\{\{[^}]*\}\}", text) if len(s.strip()) > 3]


def _source_text(source: str) -> str:
    out = []
    for one in source.split("; "):
        path, _, span = one.partition(":")
        a, _, b = span.partition("-")
        out.append(_line_text(path, int(a), int(b or a)))
    return "\n".join(out)


def test_every_question_notice_and_role_question_is_verbatim_upstream() -> None:
    registry = PromptRegistry.default()
    data = registry.data("core/questions/project")
    checked = 0
    for q in registry.questions().values():
        if not q.id.startswith(
            ("core.new_project", "core.new_milestone", "core.map_codebase", "core.onboard")
        ) or q.source.startswith(("glue", "gsd-core/workflows/new-project.md:1019")):
            continue
        upstream = _source_text(q.source)
        for literal in _split_literals(q.text):
            for part in literal.split("\n"):
                if part.strip():
                    assert part.strip() in upstream, (q.id, part)
        for label, description in q.options:
            assert label in upstream, (q.id, label)
            for literal in _split_literals(description):
                words = re.sub(r"[`*]", "", literal)
                assert words in re.sub(r"[`*]", "", upstream) or q.id.startswith(
                    ("core.map_codebase", "core.new_project.structure_mode")
                ), (q.id, literal)
        checked += 1
    for n in data["notice"]:
        upstream = _source_text(n["source"])
        for literal in _split_literals(n["text"]):
            for part in literal.split("\n"):
                if part.strip():
                    assert part.strip() in upstream, (n["id"], part)
        checked += 1
    for aq in data["agent_question"]:
        source = _source_text(aq["source"]).replace("*", "")
        assert aq["text"].split("[")[0].strip()[:30] in source or aq["header"] in source, aq
    assert checked >= 40


def test_every_askuserquestion_of_the_files_has_an_entry_or_a_recorded_role_question() -> None:
    """Each AskUserQuestion header of the four workflows' questions is a question entry, a role question, or a recorded reason."""
    base = UPSTREAM / "gsd-core/gsd-core/workflows"
    registry = PromptRegistry.default()
    headers = {q.header for q in registry.questions().values() if q.header}
    role_headers = {a["header"] for a in registry.data("core/questions/project")["agent_question"]}
    recorded_reason = {
        "Defaults",
        "Core Settings",
        "Core Select",
        "Agent Settings",
        "Agent Select",
        "Drift Guard",
    }  # the saved-defaults path (file in the person's home)
    found: set[str] = set()
    for f in (
        "new-project.md",
        "new-project/steps/auto-mode-config.md",
        "new-project/steps/codebase-map-offer.md",
        "new-milestone.md",
        "onboard.md",
    ):
        text = (base / f).read_text(encoding="utf-8")
        found.update(re.findall(r'header: "([^"]+)"', text))
        found.update(re.findall(r'- header: "([^"]+)"', text))
    for header in sorted(found):
        assert header in headers | role_headers | recorded_reason, header


def test_the_session_roles_tools_are_the_commands_allowed_tools_without_agent() -> None:
    registry = PromptRegistry.default()
    for key, tools in (
        ("core/commands/new-project", P.NEW_PROJECT_TOOLS),
        ("core/commands/new-milestone", P.NEW_MILESTONE_TOOLS),
    ):
        allowed = registry.role(key).frontmatter["allowed-tools"]
        assert [t for t in allowed if t != "Agent"] == list(tools)


def test_generated_texts_render_and_declare_only_known_placeholders() -> None:
    from gsd_langgraph.prompts.render import declared_placeholders

    registry = PromptRegistry.default()
    known = {
        "project_path",
        "requirements_path",
        "research_dir",
        "config_path",
        "agent_skills_roadmapper",
        "agent_skills_synthesizer",
        "agent_skills_researcher",
        "agent_skills_mapper",
        "domain",
        "milestone_kind",
        "target_features",
        "feedback",
        "roadmap_path",
        "date",
        "codebase_dir",
        "path_scope_hint",
        "spike_skill",
        "sketch_skill",
        "raw_spikes",
        "raw_sketches",
        "dimension",
        "existing_context",
        "question",
        "consumer",
        "gates",
        "file",
        "new_features",
        "milestones_path",
        "milestone_version",
        "project_exists",
        "requirements_exists",
        "roadmap_exists",
        "state_exists",
        "is_brownfield",
        "has_fast_codebase_map",
        "map_readiness",
        "codebase_map_summary_status",
        "doc_candidate_count",
        "manager_command",
        "codebase_map_final_status",
    }
    for key in registry.keys():
        if key.startswith(
            (
                "core/workflows/new-project/",
                "core/workflows/new-milestone/",
                "core/workflows/map-codebase/",
                "core/workflows/onboard/",
            )
        ) and not key.endswith(".toml"):
            if key.endswith(
                (
                    "detail/elaboration",
                    "dimension-fields",
                    "project-write-intro",
                    "project-write-part-b",
                    "steps/project-md-milestone-write",
                    "link-todos",
                    "requirements",
                    "roadmapper-mode",
                )
            ):
                continue
            declared = declared_placeholders(registry.text(key)) - {"else"}  # {{else}} is syntax
            assert declared <= known, (key, declared - known)


def test_the_upstream_literals_kept_in_code_are_upstreams() -> None:
    text = (UPSTREAM / "gsd-core/gsd-core/workflows/map-codebase.md").read_text(encoding="utf-8")
    from gsd_langgraph.core.project import SECRET_PATTERN

    assert (
        SECRET_PATTERN.replace("\\.", ".").replace("(", "").replace(")", "")
        in text.replace("\\.", ".").replace("(", "").replace(")", "")
        or "sk_live_" in text
    )
    pr = (UPSTREAM / "gsd-core/gsd-core/workflows/new-project.md").read_text(encoding="utf-8")
    for section in P.PR_BODY_SECTIONS:
        for value in section.values():
            assert value in pr, value
    assert "".join(P.SUMMARY_MARKERS) and all(m in pr for m in P.SUMMARY_MARKERS)
    assert P.WRITE_CONTINUE in pr


# -- extension points ---------------------------------------------------------------------------------
async def test_hook_points_of_the_project_stages(tmp_path: Path, tools: Any) -> None:
    from gsd_langgraph import Gate, GateVerdict, HookRegistry, Step

    ws = git_init(tmp_path / "p", files={"notes.txt": "x"})
    tools(ws)
    seen: list[tuple[str, str]] = []

    async def after(inp: Any, runtime: Any) -> None:
        seen.append((inp.point, inp.stage))

    order, prompts = Order(), []
    ctx = real_ctx(
        ws,
        project_script(order, prompts),
        hooks=HookRegistry.empty().register("roadmap:post", Step(name="after-roadmap", run=after)),
    )
    out = (
        await graph_run(
            P.build_new_project_graph,
            {},
            ctx,
            answers_for(**{"core.new_project.roadmap_approval": {"choice": "Approve"}}),
        )
    ).output
    assert out["status"] == "complete" and seen == [("roadmap:post", "new-project")]

    async def refuse(inp: Any, runtime: Any) -> Any:
        return GateVerdict("block", "dependency check failed")

    order2, prompts2 = Order(), []
    ws2 = git_init(tmp_path / "q", files={"notes.txt": "x"})
    ctx2 = real_ctx(
        ws2,
        project_script(order2, prompts2),
        hooks=HookRegistry.empty().register("research:post", Gate(name="deps", check=refuse)),
    )
    out2 = (await graph_run(P.build_new_project_graph, {}, ctx2, answers_for())).output
    assert out2["status"] == "blocked" and out2["blocked"].message == "dependency check failed"
    assert ctx2.models.roles["new-project:requirements"].calls == []


async def test_a_replaced_map_codebase_subgraph_is_used(tmp_path: Path, tools: Any) -> None:
    from langgraph.graph import END, START, StateGraph

    ws = git_init(tmp_path / "p", files={"main.py": "print(1)\n"})
    tools(ws)
    called: list[str] = []

    def fake(state: Any) -> dict[str, Any]:
        called.append("custom")
        return {"documents": []}

    custom = StateGraph(
        P.MapCodebaseState, input_schema=P.MapCodebaseInput, output_schema=P.MapCodebaseOutput
    )
    custom.add_node("only", fake)
    custom.add_edge(START, "only")
    custom.add_edge("only", END)
    order, prompts = Order(), []
    ctx = real_ctx(ws, project_script(order, prompts))
    run = await graph_run(
        lambda **kw: P.build_new_project_graph(overrides={"map_codebase": custom.compile()}, **kw),
        {},
        ctx,
        answers_for(**{"core.new_project.roadmap_approval": {"choice": "Approve"}}),
    )
    assert called == ["custom"] and run.output["status"] == "complete"
