"""The worker of ``test_postgres_resume``: runs the execute graph of a three-plan phase over a Postgres checkpointer.

It is a module of its own so that the test can run it as a separate process and kill that process in the
middle of an executor's agent run.  ``run(mode, saver, repo, worktrees, thread)`` is also callable in one
process with any checkpointer (``die="raise"`` injects an exception in place of the kill), which is how the
scenario itself is checked without a database.

Modes:

``crash``   the executor of plan 03 (wave 2) makes its first model call, which commits a file, and its second
            model call kills the process (or raises).  Plans 01 and 02 (wave 1) complete before that.
``resume``  the same thread is resumed with ``None`` as the input.  The scripts of plans 01 and 02 are empty
            (a call to one of their models would raise), and the script of plan 03 starts with the turn that
            was in flight when the process died.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from gsd_langgraph import (
    AgentSpec,
    GitWorktreeFactory,
    GSDConfig,
    GSDContext,
    HookRegistry,
    Limits,
)
from gsd_langgraph.core.execute import (
    ExecuteOverrides,
    ExecutorResult,
    PlanComplete,
    build_execute_graph,
)
from gsd_langgraph.guards.middleware import GuardSet
from gsd_langgraph.testing import InjectedCrash, git_init, returns, scripted_models, tool_call, write_file
from gsd_langgraph.workspace.local import LocalWorkspace

PHASE_DIR = ".planning/phases/01-foundation"

ROADMAP = """# Roadmap: Demo

## Phases

- [ ] **Phase 1: Foundation** - base

## Phase Details

### Phase 1: Foundation
**Goal**: Ship the base
**Depends on**: Nothing (first phase)
**Requirements**: [REQ-01]
**Plans**: 3 plans

## Progress

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Foundation | 0/3 | Planned | - |
"""

STATE = """---
gsd_state_version: '1.0'
status: executing
---

# Project State

## Current Position

Phase: 1 of 1 (Foundation)
Plan: 0 of 3
Status: Ready to execute

## Session Continuity

Last session: 2026-01-01
Stopped at: Phase 1 planned
"""

PLAN = """---
phase: 01-foundation
plan: "{plan}"
type: execute
wave: {wave}
depends_on: {deps}
files_modified: [{file}]
autonomous: true
requirements: [REQ-01]
agent_hint: exec-{plan}
---

<objective>
Do the thing for {plan}
</objective>

<tasks>
<task type="auto">
  <name>Task one</name>
  <files>{file}</files>
  <action>x</action>
  <verify>
    <automated>true</automated>
    <fails_when>non-zero exit</fails_when>
  </verify>
  <done>done</done>
</task>
</tasks>
"""


def make_repo(root: Path) -> LocalWorkspace:
    """A git repository holding the planning tree of a phase: plans 01 and 02 in wave 1, plan 03 in wave 2."""
    plans = {
        "01": PLAN.format(plan="01", wave=1, deps="[]", file="a.txt"),
        "02": PLAN.format(plan="02", wave=1, deps="[]", file="b.txt"),
        "03": PLAN.format(plan="03", wave=2, deps="[01, 02]", file="c.txt"),
    }
    files = {
        ".planning/PROJECT.md": "# Demo\n",
        ".planning/ROADMAP.md": ROADMAP,
        ".planning/STATE.md": STATE,
        ".gitignore": "",
        **{f"{PHASE_DIR}/01-{p}-PLAN.md": text for p, text in plans.items()},
    }
    return git_init(root, files=files)


def summary(plan: str) -> str:
    return (
        f"---\nphase: 01-foundation\nplan: 01-{plan}\nstatus: complete\nkey-files:\n  created: [work_{plan}.txt]\n---\n\n"
        f"# Phase 1 Plan {plan}: Summary\n\n**It was built**\n\n## Deviations from Plan\n\nNone.\n\n## Self-Check: PASSED\n"
    )


def commit_turn(plan: str) -> AIMessage:
    return tool_call(
        "Bash",
        command=f"echo {plan} >> work_{plan}.txt && git add -A && git commit -q -m 'feat(01-{plan}): work {plan}'",
    )


def tail_turns(plan: str) -> list[Any]:
    """The turns of an executor after its task commit: the SUMMARY, its commit, the PLAN COMPLETE return."""
    path = f"{PHASE_DIR}/01-{plan}-SUMMARY.md"
    done = PlanComplete(plan=f"01-{plan}", tasks="1/1", summary=path, commits=["x"], duration="1 min")
    return [
        write_file(path, summary(plan)),
        tool_call("Bash", command=f"git add -A && git commit -q -m 'docs(01-{plan}): complete plan'"),
        returns(done),
    ]


def kill_turn(die: str) -> Any:
    def turn(messages: list[BaseMessage]) -> AIMessage:
        if die == "raise":
            raise InjectedCrash("the worker died in the middle of an agent run")
        os.kill(os.getpid(), signal.SIGKILL)
        raise AssertionError("unreachable")

    return turn


def verify_stub() -> Any:
    class S(TypedDict, total=False):
        phase: Any
        re_verification: bool
        status: str
        verification_path: str
        gaps: list[Any]
        human_items: list[Any]
        next_action: str

    async def node(state: S, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        path = f"{PHASE_DIR}/01-VERIFICATION.md"
        await runtime.context.workspace.write_text(
            path, "---\nphase: 01-foundation\nstatus: passed\nscore: 1/1\n---\n\n# Verification\n"
        )
        return {
            "status": "passed",
            "verification_path": path,
            "gaps": [],
            "human_items": [],
            "next_action": "",
        }

    builder: StateGraph[Any, Any, Any, Any] = StateGraph(S, context_schema=GSDContext)
    builder.add_node("verify", node)
    builder.add_edge(START, "verify")
    builder.add_edge("verify", END)
    return builder.compile()


def scripts(mode: str, die: str) -> dict[str, list[Any]]:
    full = {p: [commit_turn(p), *tail_turns(p)] for p in ("01", "02", "03")}
    if mode == "crash":
        return {
            "exec-01": full["01"],
            "exec-02": full["02"],
            "exec-03": [commit_turn("03"), kill_turn(die), *tail_turns("03")],
        }
    return {"exec-01": [], "exec-02": [], "exec-03": tail_turns("03")}


def context(ws: LocalWorkspace, worktrees: Path, mode: str, die: str) -> GSDContext:
    config = GSDConfig().with_values(
        {
            "workflow.test_command": "true",
            "workflow.build_command": "true",
            "workflow.agent_hint_routing": True,
        }
    )
    specs = {
        f"exec-{p}": AgentSpec(
            role="core/agents/gsd-executor", result=ExecutorResult, model_role=f"exec-{p}", into="executor"
        )
        for p in ("01", "02", "03")
    }
    return GSDContext(
        models=scripted_models(scripts(mode, die)),
        workspace=ws,
        workspaces=GitWorktreeFactory(worktrees_dir=worktrees),
        hooks=HookRegistry.empty(),
        guards=GuardSet.none(),
        limits=Limits(retry_initial_delay=0.0),
        config=config,
        executors=specs,
    )


async def run(
    mode: str, saver: Any, repo: Path, worktrees: Path, thread: str, *, die: str = "kill"
) -> dict[str, Any]:
    """Run (``crash``) or resume (``resume``) the thread; return what the test checks."""
    ws = LocalWorkspace(repo)
    ctx = context(ws, worktrees, mode, die)
    graph = build_execute_graph(checkpointer=saver, overrides=ExecuteOverrides(verify=verify_stub()))
    config = {"configurable": {"thread_id": thread}, "recursion_limit": 1000}
    payload: Mapping[str, Any] | None = {"phase": "1", "transition": False} if mode == "crash" else None
    out = await graph.ainvoke(payload, config, context=ctx, durability="sync")
    roles = ctx.models.roles
    return {
        "status": out.get("status"),
        "results": {pid: r.status for pid, r in (out.get("results") or {}).items()},
        "calls": {role: len(model.calls) for role, model in roles.items()},  # type: ignore[attr-defined]
        "worktree_03": str(GitWorktreeFactory(worktrees_dir=worktrees).path(ws, "01-03")),
    }


def main() -> None:
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["crash", "resume"])
    parser.add_argument("--url", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--worktrees", required=True)
    parser.add_argument("--thread", required=True)
    args = parser.parse_args()

    async def go() -> None:
        async with AsyncPostgresSaver.from_conn_string(args.url) as saver:
            await saver.setup()
            result = await run(args.mode, saver, Path(args.repo), Path(args.worktrees), args.thread)
        sys.stdout.write("RESULT " + json.dumps(result) + "\n")

    asyncio.run(go())


if __name__ == "__main__":
    main()
