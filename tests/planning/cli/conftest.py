"""Fixtures for the gsd-tools CLI tests: a small project with planning files, optionally a git repository."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest

from gsd_langgraph import LocalWorkspace
from gsd_langgraph.planning.cli import run_in_process
from gsd_langgraph.testing import git_init, seed

ROADMAP = """# Roadmap

## Milestone v1.0 Demo

- [ ] **Phase 1: Foundation**
- [ ] **Phase 2: Features**

### Phase 1: Foundation
**Goal**: Build the base
**Depends on**: Nothing
**Requirements**: REQ-01
**Plans**: 1 plan

Plans:
- [ ] 01-01: Base

### Phase 2: Features
**Goal**: Add features
**Depends on**: Phase 1
**Requirements**: REQ-02
**Plans**: 0 plans

Plans:
- [ ] TBD

## Progress

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Foundation | 0/1 | Planned | - |
| 2. Features | 0/0 | Not started | - |
"""

STATE = """# Project State

## Current Position

Phase: 1 of 2 (Foundation)
Plan: 1 of 1
Status: Ready to execute
Last activity: 2026-01-01
Progress: [░░░░░░░░░░] 0%

## Performance Metrics

| Plan | Duration | Tasks | Files |
|------|----------|-------|-------|

## Decisions

None yet.

## Blockers

None.

## Session

Last session: 2026-01-01
Stopped At: None
Resume File: None
"""

REQUIREMENTS = """# Requirements

- [ ] **REQ-01**: First
- [ ] **REQ-02**: Second

## Traceability

| Requirement | Phase | Status |
|-------------|-------|--------|
| REQ-01 | Phase 1 | Pending |
| REQ-02 | Phase 2 | Pending |
"""

PLAN = """---
phase: 01-foundation
plan: "01"
type: execute
wave: 1
depends_on: []
files_modified: [src/a.py]
autonomous: true
requirements: [REQ-01]
must_haves:
  truths:
    - "The base exists"
  artifacts:
    - path: src/a.py
      provides: base
      min_lines: 1
---

<objective>
Build the base
</objective>

<tasks>
<task type="auto">
  <name>Task one</name>
  <files>src/a.py</files>
  <action>write it</action>
  <verify><automated>pytest -q</automated></verify>
  <done>it exists</done>
</task>
</tasks>
"""

SUMMARY = """---
phase: 01-foundation
plan: "01"
one-liner: Base built
key-decisions:
  - "Use A: because it is simple"
requirements-completed: [REQ-01]
---

# Summary

**Base built**

## Self-Check: PASSED
"""

VERIFICATION = """---
status: passed
---

# Verification
"""

FILES = {
    ".planning/config.json": json.dumps({"commit_docs": True}),
    ".planning/PROJECT.md": "# Demo\n\n## What This Is\n\nA demo project.\n\n## Core Value\n\nIt works.\n",
    ".planning/ROADMAP.md": ROADMAP,
    ".planning/STATE.md": STATE,
    ".planning/REQUIREMENTS.md": REQUIREMENTS,
    ".planning/phases/01-foundation/01-01-PLAN.md": PLAN,
    "src/a.py": "x = 1\n",
}


@pytest.fixture
def project(tmp_path: Path) -> LocalWorkspace:
    """A project with a roadmap of two phases, state, requirements and one plan (no git)."""
    return seed(tmp_path / "proj", FILES)


@pytest.fixture
def repo(tmp_path: Path) -> LocalWorkspace:
    """The same project inside a git repository with one commit."""
    return git_init(tmp_path / "repo", files=FILES)


Call = Callable[..., Awaitable[Any]]


@pytest.fixture
def gsd() -> Call:
    """``await gsd(ws, "state", "load")``: the CommandResult of one invocation."""

    async def call(workspace: LocalWorkspace, *argv: str, env: dict[str, str] | None = None) -> Any:
        return await run_in_process(list(argv), workspace, env=env)

    return call


def parsed(result: Any) -> Any:
    """The JSON of a result's stdout."""
    return json.loads(result.stdout)
