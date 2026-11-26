"""Fixtures of the capability tests: a git project with one executed phase, and scripted contexts over the real prompts."""

from __future__ import annotations

import dataclasses
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from gsd_langgraph import GSDContext, LocalWorkspace
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.testing import ScriptedChatModel, git_init, make_context

PHASE_DIR = ".planning/phases/01-foo"
PLAN = "---\nphase: 01\nplan: '01'\nwave: 1\n---\n<objective>x</objective>\n<threat_model>\n| T-01 | Tampering | api | high | mitigate | validate input |\n</threat_model>\n"
SUMMARY = "---\nphase: 01\nplan: '01'\nkey_files:\n  created:\n    - src/app.py\n---\n# Summary\n\n## Threat Flags\n\nnone\n"
ROADMAP = "# Roadmap\n\n### Phase 1: Foo\n\n**Goal:** Build the foo.\n"


@pytest.fixture
def project(tmp_path: Path) -> LocalWorkspace:
    """A git project whose phase 01 is planned and executed."""
    return git_init(
        tmp_path / "project",
        files={
            "src/app.py": "x = 1\n",
            f"{PHASE_DIR}/01-01-PLAN.md": PLAN,
            f"{PHASE_DIR}/01-01-SUMMARY.md": SUMMARY,
            f"{PHASE_DIR}/01-CONTEXT.md": "# context\n",
            ".planning/ROADMAP.md": ROADMAP,
            ".planning/STATE.md": "# State\n",
        },
    )


@pytest.fixture
def make(project: LocalWorkspace) -> Any:
    """``make(script, **kw)``: a scripted context over the real carried prompts."""

    def build(script: Mapping[str, Sequence[Any]] | None = None, **kw: Any) -> GSDContext:
        ctx = make_context(project, script or {}, **kw)
        return dataclasses.replace(ctx, prompts=PromptRegistry.default())

    return build


@pytest.fixture
def saver() -> InMemorySaver:
    return InMemorySaver()


class Helpers:
    """Assertions over scripted models and the git history (a fixture: conftest cannot be imported by the tests)."""

    @staticmethod
    def runs(ctx: GSDContext, role: str) -> int:
        """How many times the role's agent ran (a run is a first model call: its last message is the task)."""
        model = ctx.models.roles[role]
        assert isinstance(model, ScriptedChatModel)
        return sum(1 for messages in model.calls if isinstance(messages[-1], HumanMessage))

    @staticmethod
    def tasks(ctx: GSDContext, role: str) -> list[str]:
        """The first human message of every run of the role."""
        model = ctx.models.roles[role]
        assert isinstance(model, ScriptedChatModel)
        return [str(m[-1].content) for m in model.calls if isinstance(m[-1], HumanMessage)]

    @staticmethod
    def system_prompt(ctx: GSDContext, role: str) -> str:
        """The system prompt of the first call of the role."""
        model = ctx.models.roles[role]
        assert isinstance(model, ScriptedChatModel)
        return str(model.calls[0][0].content)

    @staticmethod
    def git_log(ws: LocalWorkspace) -> list[str]:
        out = subprocess.run(
            ["git", "log", "--format=%s"], cwd=ws.root, capture_output=True, text=True, check=True
        )
        return out.stdout.splitlines()


@pytest.fixture
def h() -> type[Helpers]:
    return Helpers
