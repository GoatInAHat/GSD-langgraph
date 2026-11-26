"""Fixtures for the planning-library tests: a project tree built from upstream's own templates."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from gsd_langgraph.planning.tree import PlanningTree
from gsd_langgraph.workspace.local import LocalWorkspace

UPSTREAM = Path(__file__).resolve().parents[2] / "upstream"
TEMPLATES = UPSTREAM / "gsd-core" / "gsd-core" / "templates"


def template_block(name: str, index: int = 0) -> str:
    """The ``index``-th fenced ```markdown block of an upstream template (the file template)."""
    text = (TEMPLATES / name).read_text(encoding="utf-8")
    return re.findall(r"```markdown\n(.*?)```", text, re.S)[index]


def write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


PLAN = """---
phase: {phase}
plan: "{plan}"
type: execute
wave: {wave}
depends_on: {deps}
files_modified: {files}
autonomous: {auto}
requirements: {reqs}
{extra}---

<objective>
Do the thing for {plan}
</objective>

<tasks>
<task type="auto">
  <name>Task one</name>
  <files>{first_file}</files>
  <action>x</action>
  <verify>
    <automated>pytest tests/test_{plan}.py</automated>
    <fails_when>non-zero exit</fails_when>
  </verify>
  <done>done</done>
</task>
</tasks>
"""


def plan_text(
    phase: str = "01",
    plan: str = "01",
    wave: int = 1,
    deps: str = "[]",
    files: str = "[a.py]",
    auto: str = "true",
    reqs: str = "[REQ-01]",
    extra: str = "",
) -> str:
    first = files.strip("[]").split(",")[0].strip() or "a.py"
    return PLAN.format(
        phase=phase,
        plan=plan,
        wave=wave,
        deps=deps,
        files=files,
        auto=auto,
        reqs=reqs,
        extra=extra,
        first_file=first,
    )


def summary_text(phase: str = "01", plan: str = "01", status: str = "complete", body: str = "") -> str:
    return f"---\nphase: {phase}\nplan: {plan}\nstatus: {status}\n---\n\n# Summary\n\n**One liner**\n\n## Self-Check: PASSED\n{body}"


def verification_text(status: str = "passed", extra: str = "") -> str:
    return f"---\nphase: 01-foundation\nverified: 2026-01-01T00:00:00Z\nstatus: {status}\nscore: 1/1 must-haves verified\n{extra}---\n\n# Phase 1 Verification Report\n"


ROADMAP = """# Roadmap: Demo

## Phases

- [ ] **Phase 1: Foundation** - base
- [ ] **Phase 2: Auth** - login
- [ ] **Phase 3: Billing** - pay

## Phase Details

### Phase 1: Foundation
**Goal**: Ship the base
**Depends on**: Nothing (first phase)
**Requirements**: [REQ-01, REQ-02]
**Success Criteria** (what must be TRUE):
  1. It runs
  2. It tests
**Plans**: 2 plans

Plans:
- [ ] 01-01: first plan
- [ ] 01-02: second plan

### Phase 2: Auth
**Goal**: Login
**Depends on**: Phase 1
**Mode:** mvp
**Requirements**: [REQ-03]
**Plans**: TBD

### Phase 3: Billing
**Goal**: Pay
**Depends on**: Phase 2
**Requirements**: [REQ-04]
**Plans**: TBD

## Progress

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Foundation | 0/2 | Not started | - |
| 2. Auth | 0/0 | Not started | - |
| 3. Billing | 0/0 | Not started | - |
"""

REQUIREMENTS = """# Requirements: Demo

## v1 Requirements

- [ ] **REQ-01**: One
- [ ] **REQ-02**: Two
- [ ] **REQ-03**: Three
- [ ] **REQ-04**: Four

## Traceability

| Requirement | Phase | Status |
|-------------|-------|--------|
| REQ-01 | Phase 1 | Pending |
| REQ-02 | Phase 1 | Pending |
| REQ-03 | Phase 2 | Pending |
| REQ-04 | Phase 3 | Pending |
"""

STATE = """---
gsd_state_version: '1.0'
status: executing
---

# Project State

## Current Position

Phase: 1 of 3 (Foundation)
Plan: 2 of 2
Status: Executing Phase 1
Last activity: 2026-01-01 — started

Progress: [░░░░░░░░░░] 0%

## Session Continuity

Last session: 2026-01-01
Stopped at: Phase 1 executing
"""


@pytest.fixture
def project(tmp_path: Path) -> tuple[Path, PlanningTree]:
    """A two-plan phase 1, with ROADMAP, REQUIREMENTS and STATE."""
    root = tmp_path / "proj"
    write(root, ".planning/ROADMAP.md", ROADMAP)
    write(root, ".planning/REQUIREMENTS.md", REQUIREMENTS)
    write(root, ".planning/STATE.md", STATE)
    write(root, ".planning/phases/01-foundation/01-01-PLAN.md", plan_text("01", "01"))
    write(
        root,
        ".planning/phases/01-foundation/01-02-PLAN.md",
        plan_text("01", "02", wave=2, deps="[01-01]", files="[b.py]", reqs="[REQ-02]"),
    )
    ws = LocalWorkspace(root)
    return root, PlanningTree(ws)


class MemoryWorkspace:
    """A workspace over a dict, with scripted command results: for tests that need a case-sensitive tree or a recorded ``run``."""

    def __init__(
        self,
        files: dict[str, str] | None = None,
        commands: dict[str, tuple[int, str, str]] | None = None,
        root: str | None = None,
    ) -> None:
        self.files = dict(files or {})
        self.commands = commands or {}
        self.ran: list[str] = []
        self.root = root

    @property
    def id(self) -> str:
        return "memory"

    async def read_text(self, path: str) -> str:
        if path in self.files:
            return self.files[path]
        if any(k.startswith(path.rstrip("/") + "/") for k in self.files):
            raise IsADirectoryError(path)
        raise FileNotFoundError(path)

    async def write_text(self, path: str, content: str) -> None:
        self.files[path] = content

    async def exists(self, path: str) -> bool:
        return path in self.files or any(k.startswith(path.rstrip("/") + "/") for k in self.files)

    async def glob(self, pattern: str) -> list[str]:
        import fnmatch

        regex = re.compile(fnmatch.translate(pattern.replace("**/", "\0")).replace("\0", ".*"))
        return sorted(k for k in self.files if regex.match(k))

    async def remove(self, path: str) -> None:
        self.files.pop(path, None)

    async def run(self, command: str, *, timeout: float | None = None, env=None):  # type: ignore[no-untyped-def]
        from gsd_langgraph.workspace.protocol import CommandResult

        self.ran.append(command)
        for prefix, (code, out, err) in self.commands.items():
            if command.startswith(prefix):
                return CommandResult(code, out, err, timed_out=code == 124)
        return CommandResult(127, "", "not scripted")
