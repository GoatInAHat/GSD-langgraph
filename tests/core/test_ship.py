"""The ship stage: the preflight, the body role, the pull request through a ShipWorkspace, the review, the tracking."""

from __future__ import annotations

import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver

from gsd_langgraph import (
    Gate,
    GateVerdict,
    GSDConfig,
    GSDContext,
    HookRegistry,
    LocalWorkspace,
    PromptRegistry,
)
from gsd_langgraph.core.milestone import glued_model
from gsd_langgraph.core.ship import build_ship_graph
from gsd_langgraph.testing import ScriptedChatModel, git_init, make_context, returns, run_until_interrupt

ROADMAP = """# Roadmap: Demo

## Phases

- [x] **Phase 1: Foundation** - base

## Phase Details

### Phase 1: Foundation
**Goal**: Ship the base
**Plans**: 1 plans

## Progress

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Foundation | 1/1 | Complete | 2026-01-01 |
"""
STATE = "# Project State\n\n## Current Position\n\nLast activity: 2026-01-01 — started\n"
FILES = {
    ".planning/ROADMAP.md": ROADMAP,
    ".planning/STATE.md": STATE,
    ".planning/phases/01-foundation/01-01-PLAN.md": "---\nphase: 01\nplan: '01'\n---\n",
    ".planning/phases/01-foundation/01-01-SUMMARY.md": "---\nphase: 01\nplan: '01'\nstatus: complete\n---\n\n## Self-Check: PASSED\n",
    ".planning/phases/01-foundation/01-VERIFICATION.md": "---\nphase: x\nstatus: passed\nscore: 1/1\n---\n",
}


class RecordingShipWorkspace(LocalWorkspace):
    """A ship workspace that records what it was asked to push and open, and answers with a pull request URL."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.pushed: list[str] = []
        self.opened: list[tuple[str, str, str, str, bool]] = []

    async def push(self, branch: str) -> None:
        self.pushed.append(branch)

    async def open_pull_request(self, title: str, body: str, base: str, head: str, draft: bool) -> str:
        self.opened.append((title, body, base, head, draft))
        return "https://example.invalid/acme/demo/pull/7"


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout


def project(tmp_path: Path, *, ship: bool = True, files: Mapping[str, str] | None = None) -> LocalWorkspace:
    root = tmp_path / "repo"
    git_init(root, files={**FILES, **dict(files or {})})
    git(root, "checkout", "-q", "-b", "feature/foundation")
    git(root, "remote", "add", "origin", str(tmp_path / "remote.git"))
    (root / "feature.py").write_text("print('hi')\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "feat(01-01): the feature")
    return RecordingShipWorkspace(root) if ship else LocalWorkspace(root)


def real_prompts() -> dict[str, str]:
    registry = PromptRegistry.default()
    return {key: registry.text(key) for key in registry.keys()}


def make(ws: LocalWorkspace, script: Mapping[str, Any] | None = None, **kw: Any) -> GSDContext:
    return make_context(ws, script or {}, prompts=real_prompts(), **kw)


def body_turn(body: str = "## Summary\n\n**Phase 1: Foundation**") -> Any:
    model = glued_model(PromptRegistry.default(), "PrBodyDone", "result_pr_body", ("written",), body=True)
    return returns(model(outcome="written", body=body))


def graph() -> Any:
    return build_ship_graph(checkpointer=InMemorySaver())


def role(ctx: GSDContext, name: str) -> ScriptedChatModel:
    found = ctx.models.roles[name]
    assert isinstance(found, ScriptedChatModel)
    return found


async def test_a_verified_phase_ships_as_a_pull_request_and_is_tracked(tmp_path: Path) -> None:
    ws = project(tmp_path)
    assert isinstance(ws, RecordingShipWorkspace)
    ctx = make(ws, {"ship": [body_turn()]})
    run = await run_until_interrupt(
        graph(), {"phase": "1", "draft": True}, ctx, {"core.lifecycle.ship.review": "Skip review"}
    )
    out = run.output
    assert (out["status"], out["pr_url"], out["title"]) == (
        "shipped",
        "https://example.invalid/acme/demo/pull/7",
        "Phase 1: Foundation",
    )
    assert out["branch"] == "feature/foundation" and out["base_branch"] == "main"
    title, body, base, head, draft = ws.opened[0]
    assert (title, base, head, draft) == ("Phase 1: Foundation", "main", "feature/foundation", True)
    assert body.startswith("## Summary")
    assert ws.pushed == ["feature/foundation", "feature/foundation"]  # the branch, then the ship note
    assert run.question_ids == ["core.lifecycle.ship.review"]
    state = (tmp_path / "repo/.planning/STATE.md").read_text()
    assert "-- Phase 1 shipped as PR #7" in state
    assert "docs(01): ship phase 1 — PR #7 [ci skip]" in git(tmp_path / "repo", "log", "--format=%s")
    # the role is the carried generate_pr_body step, and it is told what the shell variables held
    model = role(ctx, "ship")
    system = model.calls[0][0]
    assert isinstance(system, SystemMessage) and '<step name="generate_pr_body">' in str(system.content)
    assert '<step name="push_branch">' not in str(system.content) and "gh pr create" not in str(
        system.content
    )
    first = next(m for m in model.calls[0] if isinstance(m, HumanMessage))
    assert "BASE_BRANCH: main" in str(first.content) and "PHASE_NUMBER: 1" in str(first.content)


async def test_without_a_ship_workspace_the_body_is_written_and_the_pull_request_is_left_to_the_caller(
    tmp_path: Path,
) -> None:
    ctx = make(project(tmp_path, ship=False), {"ship": [body_turn("## Summary\n\nbody")]})
    run = await run_until_interrupt(graph(), {"phase": 1}, ctx)
    assert run.output["status"] == "skipped" and run.output["pr_body"] == "## Summary\n\nbody"
    assert run.output["title"] == "Phase 1: Foundation" and run.output.get("pr_url") is None
    assert run.question_ids == []


async def test_the_preflight_blocks_what_upstream_blocks(tmp_path: Path) -> None:
    gaps = {
        ".planning/phases/01-foundation/01-VERIFICATION.md": "---\nphase: x\nstatus: gaps_found\nscore: 0/1\n---\n"
    }
    run = await run_until_interrupt(graph(), {"phase": "1"}, make(project(tmp_path / "a", files=gaps)))
    assert run.output["status"] == "blocked" and run.output["blocked"].message.startswith(
        "PHASE_VERIFICATION_INCOMPLETE"
    )

    open_roadmap = {
        ".planning/ROADMAP.md": ROADMAP.replace("- [x]", "- [ ]").replace("| Complete |", "| In progress |")
    }
    run = await run_until_interrupt(
        graph(), {"phase": "1"}, make(project(tmp_path / "b", files=open_roadmap))
    )
    assert run.output["blocked"].message.startswith("PHASE_NOT_COMPLETE")

    ws = project(tmp_path / "c")
    (tmp_path / "c/repo/dirty.txt").write_text("x")
    run = await run_until_interrupt(graph(), {"phase": "1"}, make(ws))
    assert run.output["blocked"].message.startswith("WORKING_TREE_DIRTY")

    run = await run_until_interrupt(graph(), {"phase": "9"}, make(project(tmp_path / "d")))
    assert run.output["blocked"].message.startswith("PHASE_NOT_FOUND")


async def test_a_blocking_gate_at_ship_pre_stops_the_ship_before_the_body_is_written(tmp_path: Path) -> None:
    async def check(_hook_input: Any, _runtime: Any) -> GateVerdict:
        return GateVerdict(outcome="block", message="threats are open")

    hooks = HookRegistry.empty().register("ship:pre", Gate(name="security", check=check))
    ws = project(tmp_path)
    ctx = make(ws, {}, hooks=hooks)
    run = await run_until_interrupt(graph(), {"phase": "1"}, ctx)
    assert run.output["status"] == "blocked" and "threats are open" in run.output["blocked"].message
    assert not ctx.models.roles and isinstance(ws, RecordingShipWorkspace) and ws.opened == []


async def test_the_external_review_command_gets_the_diff_on_stdin(tmp_path: Path) -> None:
    command = 'sh -c \'cat > .review-input.txt; echo "{\\"verdict\\": \\"REVISE\\"}"\''
    config = GSDConfig.from_mapping({"workflow": {"code_review_command": command}})
    ws = project(tmp_path)
    ctx = make(ws, {"ship": [body_turn()]}, config=config)
    run = await run_until_interrupt(
        graph(), {"phase": "1"}, ctx, {"core.lifecycle.ship.review": "Self-review"}
    )
    assert run.output["status"] == "shipped" and run.output["review"] == "revise"
    sent = (tmp_path / "repo/.review-input.txt").read_text()
    assert (
        sent.startswith("You are reviewing a pull request.")
        and "feature.py" in sent
        and "Respond with JSON" in sent
    )
    assert not (tmp_path / "repo/.planning/.ship-review-prompt.md").exists()  # the prompt file is removed
