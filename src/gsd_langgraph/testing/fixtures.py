"""Workspace fixtures for tests: seeded temporary projects and git repositories."""

from __future__ import annotations

import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from gsd_langgraph.workspace.local import LocalWorkspace

UPSTREAM_ROOT_ENV = "GSD_LANGGRAPH_UPSTREAM"


def seed(root: str | Path, files: Mapping[str, str]) -> LocalWorkspace:
    """Write ``files`` (relative path -> text) under ``root`` and return a workspace over it."""
    base = Path(root)
    for rel, text in files.items():
        target = base / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return LocalWorkspace(base)


def git_init(
    root: str | Path, *, branch: str = "main", files: Mapping[str, str] | None = None
) -> LocalWorkspace:
    """Create a git repository at ``root`` with one commit (``files``, or a README) and return a workspace."""
    base = Path(root)
    base.mkdir(parents=True, exist_ok=True)

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=base, check=True, capture_output=True)

    git("init", "-q", "-b", branch)
    git("config", "user.email", "tests@example.invalid")
    git("config", "user.name", "gsd-langgraph tests")
    git("config", "commit.gpgsign", "false")
    seed(base, files or {"README.md": "# fixture\n"})
    git("add", "-A")
    git("commit", "-q", "-m", "initial")
    return LocalWorkspace(base)


def upstream_root() -> Path:
    """The ``upstream/`` directory of the repository (for tests that read the verbatim copies)."""
    return Path(__file__).resolve().parents[3] / "upstream"


TOY_ROLE = """---
name: gsd-toy
description: A toy role for tests.
tools: Read, Write, Edit, Bash, AskUserQuestion
---
You are a toy agent used by the tests.
"""
"""A minimal agent definition, registered as ``core/agents/gsd-toy`` by :func:`make_context`."""


def make_context(
    workspace: Any,
    script: Mapping[str, Sequence[Any]] | None = None,
    *,
    prompts: Mapping[str, str] | None = None,
    **overrides: Any,
) -> Any:
    """A :class:`~gsd_langgraph.context.GSDContext` for tests.

    Scripted models (one per role of ``script``), a prompt registry of ``prompts`` plus the toy role,
    no hooks, no guards, and retry back-off of zero.  ``overrides`` replace any field.
    """
    from gsd_langgraph.context import GSDContext, Limits
    from gsd_langgraph.guards.middleware import GuardSet
    from gsd_langgraph.hooks import HookRegistry
    from gsd_langgraph.prompts.registry import PromptRegistry
    from gsd_langgraph.testing.scripted import scripted_models

    texts = {"core/agents/gsd-toy": TOY_ROLE, **dict(prompts or {})}
    fields: dict[str, Any] = {
        "models": scripted_models(script or {}),
        "workspace": workspace,
        "prompts": PromptRegistry(texts),
        "hooks": HookRegistry.empty(),
        "guards": GuardSet.none(),
        "limits": Limits(retry_initial_delay=0.0),
    }
    fields.update(overrides)
    return GSDContext(**fields)
