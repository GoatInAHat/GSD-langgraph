"""The post-unit commit of the gsd-pi loop (``autoCommitUnit`` and its commit-hook remediation)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from gsd_langgraph import LocalWorkspace
from gsd_langgraph.hooks import HookRegistry, Step
from gsd_langgraph.pi.auto import (
    MAX_GIT_COMMIT_REMEDIATION_RETRIES,
    commit_unit,
    infer_commit_type,
    task_commit_message,
)
from gsd_langgraph.pi.state import PiRows, UnitRequest, apply_ops, patch
from gsd_langgraph.prompts import PromptRegistry

SUMMARY = """---
id: T01
key_files:
  - src/greet.py
---

# T01: Add the greeter

**Added a greeter that prints hi**

## What Happened

Wrote it.
"""


def _repo(tmp_path: Path) -> LocalWorkspace:
    root = tmp_path / "repo"
    root.mkdir()
    for args in (["init", "-q"], ["config", "user.email", "t@example.com"], ["config", "user.name", "t"]):
        subprocess.run(["git", *args], cwd=root, check=True)
    (root / "README.md").write_text("x\n")
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, check=True)
    return LocalWorkspace(root)


def _runtime(ws: Any, hooks: HookRegistry | None = None) -> Any:
    events: list[Any] = []

    async def gsd_config() -> Any:
        from gsd_langgraph.config import GSDConfig

        return GSDConfig()

    context = SimpleNamespace(
        prompts=PromptRegistry.default(),
        workspace=ws,
        hooks=hooks or HookRegistry.empty(),
        gsd_config=gsd_config,
    )
    return SimpleNamespace(context=context, stream_writer=events.append, events=events)


def _rows(rows_with: Any) -> PiRows:
    rows = rows_with(tasks=1, task_done=[True])
    return apply_ops(rows, [patch("tasks", "M001/S01/T01", full_summary_md=SUMMARY)])


UNIT = UnitRequest(
    unit_type="execute-task", unit_id="M001/S01/T01", milestone="M001", slice="S01", task="T01"
)


def test_the_task_message_is_built_from_the_summary(rows_with: Any) -> None:
    message = task_commit_message(PromptRegistry.default(), _rows(rows_with), "M001", "S01", "T01")
    assert message is not None
    subject, _, body = message.partition("\n\n")
    assert subject == "feat: Added a greeter that prints hi"
    assert "- src/greet.py" in body
    assert (
        "GSD context:\n- Milestone: M001 - Hello\n- Slice: S01 - Greeter\n- Task: T01 - Add the greeter"
        in body
    )
    assert body.endswith("GSD-Task: S01/T01")
    assert infer_commit_type("Fix the parser") == "fix" and infer_commit_type("Add docs") == "docs"


async def test_a_task_is_committed_without_the_planning_projection(tmp_path: Path, rows_with: Any) -> None:
    ws = _repo(tmp_path)
    (ws.root / "src").mkdir()
    (ws.root / "src" / "greet.py").write_text("print('hi')\n")
    (ws.root / ".gsd").mkdir()
    (ws.root / ".gsd" / "STATE.md").write_text("state\n")
    runtime = _runtime(ws)
    out = await commit_unit({"unit": UNIT, "rows": _rows(rows_with)}, runtime)
    assert "stop" not in (out.get("unit_outcome") or {})
    log = subprocess.run(
        ["git", "log", "-1", "--format=%s"], cwd=ws.root, capture_output=True, text=True
    ).stdout
    assert log.strip() == "feat: Added a greeter that prints hi"
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ws.root, capture_output=True, text=True
    ).stdout
    assert ".gsd/" in status and "greet.py" not in status


async def test_a_refused_commit_retries_the_task_twice_then_stops(tmp_path: Path, rows_with: Any) -> None:
    ws = _repo(tmp_path)
    hook = ws.root / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\necho 'lint failed: trailing space' >&2\nexit 1\n")
    hook.chmod(0o755)
    (ws.root / "a.py").write_text("x = 1 \n")
    rows = _rows(rows_with)
    runtime = _runtime(ws)
    for attempt in range(1, MAX_GIT_COMMIT_REMEDIATION_RETRIES + 1):
        out = await commit_unit({"unit": UNIT, "rows": rows}, runtime)
        rows = apply_ops(rows, out["rows"])
        assert rows.counters[f"git_commit_retries:{UNIT.unit_id}"] == attempt
        assert rows.tasks["M001/S01/T01"].status == "pending"
        retry = rows.meta["retry/verification/M001/S01/T01"]
        assert retry["attempt"] == attempt
        assert retry["failureContext"].startswith(
            "Git commit failed after task verification. The commit hook rejected the staged task changes; "
            "fix the reported issue and complete the task again so GSD can retry the commit.\n\n"
        )
        assert "lint failed" in retry["failureContext"]
    out = await commit_unit({"unit": UNIT, "rows": rows}, runtime)
    stop = out["unit_outcome"]["stop"]
    assert stop["reason"].startswith("Git commit failed after 2 remediation attempts:")
    assert stop["reason"].endswith(". Pausing auto-mode.")


async def test_lifecycle_units_are_not_committed(tmp_path: Path, rows_with: Any) -> None:
    ws = _repo(tmp_path)
    (ws.root / "b.txt").write_text("b\n")
    unit = UnitRequest(unit_type="plan-slice", unit_id="M001/S01", milestone="M001", slice="S01")
    assert await commit_unit({"unit": unit, "rows": _rows(rows_with)}, _runtime(ws)) == {}


async def test_a_caller_that_commits_itself_replaces_the_step(tmp_path: Path, rows_with: Any) -> None:
    from gsd_langgraph.core.nodes import replaceable

    ws = _repo(tmp_path)
    (ws.root / "c.txt").write_text("c\n")
    hooks = HookRegistry.empty().register(
        "unit:execute-task:post", Step("mine", lambda *_: None, replaces="pi_commit")
    )
    node = replaceable("pi_commit", commit_unit)
    out = await node({"unit": UNIT, "rows": _rows(rows_with)}, _runtime(ws, hooks))
    assert out["hook_reports"][0].outcome == "skip"
    log = subprocess.run(["git", "log", "--format=%s"], cwd=ws.root, capture_output=True, text=True).stdout
    assert log.strip() == "init"
