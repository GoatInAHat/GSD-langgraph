"""Stub stages and a fixture project for the tests of the autonomous driver.

The driver (``gsd_langgraph.core.flow``) calls the stages of the method as compiled graphs.  These
tests replace each stage by a stub graph that has the stage's input keys, records its calls and does
what the stage does to the planning files (writes CONTEXT.md, a plan, a SUMMARY, a VERIFICATION
report), so that the driver's own routing is what is under test.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from gsd_langgraph.context import GSDContext
from gsd_langgraph.core.flow import PhaseOverrides
from gsd_langgraph.testing import seed

ROADMAP = """# Roadmap: Demo

## v1.0 Demo

## Phases

- [ ] **Phase 1: Foundation** - base
- [ ] **Phase 2: Auth** - login

## Phase Details

### Phase 1: Foundation
**Goal**: Ship the base
**Depends on**: Nothing (first phase)
**Requirements**: [REQ-01]
**Plans**: TBD

### Phase 2: Auth
**Goal**: Login
**Depends on**: Phase 1
**Requirements**: [REQ-02]
**Plans**: TBD

## Progress

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Foundation | 0/0 | Not started | - |
| 2. Auth | 0/0 | Not started | - |
"""

STATE = """---
gsd_state_version: '1.0'
status: executing
---

# Project State

## Current Position

Phase: 1 of 2 (Foundation)

### Blockers/Concerns

None yet.
"""

DIRS = {
    "1": ".planning/phases/01-foundation",
    "2": ".planning/phases/02-auth",
    "3": ".planning/phases/03-billing",
}


def project(root: Path, *, state: str = STATE, extra: Mapping[str, str] | None = None) -> Any:
    """A workspace with PROJECT.md, ROADMAP.md (two phases of milestone v1.0) and STATE.md."""
    files = {".planning/PROJECT.md": "# Demo\n", ".planning/ROADMAP.md": ROADMAP, ".planning/STATE.md": state}
    files.update(extra or {})
    return seed(root, files)


class StubState(TypedDict, total=False):
    """Every input key any stage of the driver is given, so that a stub accepts what the driver passes."""

    phase: Any
    flags: Any
    skip_configured: bool
    transition: bool
    mode: str
    fix: bool
    auto: bool
    reviewers: Any
    max_cycles: int
    version: str
    name: str
    milestone: str
    idea: str
    documents: Any
    status: str


Effect = Callable[..., Any]


class Calls:
    """The calls of every stub, in order: ``(stage, input)``."""

    def __init__(self) -> None:
        self.log: list[tuple[str, dict[str, Any]]] = []

    def of(self, stage: str) -> list[dict[str, Any]]:
        """The inputs of the calls of one stage."""
        return [i for s, i in self.log if s == stage]

    def count(self, stage: str) -> int:
        """How many times a stage was called."""
        return len(self.of(stage))

    @property
    def names(self) -> list[str]:
        """The stage of every call, in order."""
        return [s for s, _ in self.log]


def stage(name: str, calls: Calls, effect: Effect | None = None) -> Any:
    """A compiled stub of a stage: records the call, runs ``effect(state, runtime, n)`` (``n`` counts the calls of this stub), returns its dict."""
    counter = {"n": 0}

    async def run(state: StubState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        counter["n"] += 1
        calls.log.append((name, dict(state)))
        if effect is None:
            return {}
        out = effect(state, runtime, counter["n"])
        if inspect.isawaitable(out):
            out = await out
        return dict(out or {})

    builder: StateGraph[Any, Any, Any, Any] = StateGraph(StubState, context_schema=GSDContext)
    builder.add_node("run", run)
    builder.add_edge(START, "run")
    builder.add_edge("run", END)
    return builder.compile(name=f"stub_{name}")


def number_of(state: Mapping[str, Any]) -> str:
    """The phase number of a stage input."""
    phase = state["phase"]
    return str(getattr(phase, "number", phase))


async def write(runtime: Runtime[GSDContext], path: str, text: str) -> None:
    """Write a file of the project, as a stage's agent would."""
    await runtime.context.workspace.write_text(path, text)


def verification(status: str, *, extra: str = "") -> str:
    """A VERIFICATION report with ``status`` in its frontmatter."""
    return f"---\nstatus: {status}\nscore: 1/2\n{extra}---\n\n# Verification\n"


# -- stubs that do what the stages do ------------------------------------------------------------
def discuss_effect(state: StubState, runtime: Runtime[GSDContext], n: int) -> Any:
    """Write CONTEXT.md."""
    number = number_of(state)
    return write(runtime, f"{DIRS[number]}/{number.zfill(2)}-CONTEXT.md", "<decisions>\n</decisions>\n")


def plan_effect(state: StubState, runtime: Runtime[GSDContext], n: int) -> Any:
    """Write a plan (the first call) or a gap plan (a ``gaps`` call)."""
    number = number_of(state)
    name = f"{number.zfill(2)}-{'02' if state.get('mode') == 'gaps' else '01'}-PLAN.md"
    return write(runtime, f"{DIRS[number]}/{name}", "---\nwave: 1\n---\n\n<tasks></tasks>\n")


def executor(statuses: list[str]) -> Effect:
    """An execute stub: every call writes a SUMMARY and a VERIFICATION report with the next status of ``statuses``."""

    async def effect(state: StubState, runtime: Runtime[GSDContext], n: int) -> dict[str, Any]:
        number = number_of(state)
        status = statuses[min(n - 1, len(statuses) - 1)]
        await write(runtime, f"{DIRS[number]}/{number.zfill(2)}-01-SUMMARY.md", "# Summary\n")
        await write(runtime, f"{DIRS[number]}/{number.zfill(2)}-VERIFICATION.md", verification(status))
        return {"status": status}

    return effect


class Script:
    """Answers questions by id; a list answers a repeated question in order and then repeats its last answer."""

    def __init__(self, answers: Mapping[str, Any]) -> None:
        self.answers = {k: list(v) if isinstance(v, list) else [v] for k, v in answers.items()}
        self.asked: list[Mapping[str, Any]] = []

    def __call__(self, question: Mapping[str, Any]) -> Any:
        self.asked.append(question)
        queue = self.answers.get(str(question["id"]))
        if queue is None:
            return None
        return queue.pop(0) if len(queue) > 1 else queue[0]

    @property
    def ids(self) -> list[str]:
        return [str(q["id"]) for q in self.asked]


def phase_stubs(
    calls: Any,
    *,
    statuses: list[str] | None = None,
    discuss: Callable[..., Any] | None = discuss_effect,
    plan: Callable[..., Any] | None = plan_effect,
    execute: Callable[..., Any] | None = None,
    review: Callable[..., Any] | None = None,
) -> PhaseOverrides:
    return PhaseOverrides(
        discuss=stage("discuss", calls, discuss),
        plan=stage("plan", calls, plan),
        plan_review=stage("plan_review", calls, plan),
        execute=stage("execute", calls, execute or executor(statuses or ["passed"])),
        code_review=stage("code_review", calls, review),
        transition=stage("transition", calls),
    )


# -- the whole flow ------------------------------------------------------------------------------
def audit_effect(status: str | None = "passed") -> Effect:
    """An audit stub: writes ``v1.0-MILESTONE-AUDIT.md`` with ``status`` (nothing when ``None``)."""

    async def effect(state: StubState, runtime: Runtime[GSDContext], n: int) -> None:
        if status is not None:
            version = str(state.get("version") or "v1.0").removeprefix("v")
            await write(
                runtime,
                f".planning/v{version}-MILESTONE-AUDIT.md",
                f"---\nstatus: {status}\n---\n\n# Audit\n",
            )

    return effect


async def complete_effect(state: StubState, runtime: Runtime[GSDContext], n: int) -> None:
    """A complete-milestone stub: archives the roadmap, as the stage does."""
    version = str(state.get("version") or "v1.0").removeprefix("v")
    await write(runtime, f".planning/milestones/v{version}-ROADMAP.md", "# archived\n")
    await runtime.context.workspace.remove(".planning/ROADMAP.md")
