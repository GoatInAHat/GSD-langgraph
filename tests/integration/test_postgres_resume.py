"""A run killed in the middle of an executor's agent run resumes from Postgres in a new process.

Runs only when ``GSD_TEST_POSTGRES_URL`` is set (a database the test may write its checkpoint tables to) and is
not part of CI.  It runs the execute graph of a three-plan phase with ``AsyncPostgresSaver`` and
``durability="sync"``; the worker process is killed (``SIGKILL``) on the second model call of the executor of
plan 03, after wave 1 completed and after that executor made its first call; a new process resumes the thread.
It checks the statements of the design:

* the completed Send tasks are not run again (their scripted models, empty in the new process, are never called);
* the interrupted agent's earlier model call is not repeated (its commit is on its branch once), and only the
  step in flight runs again;
* ``isolate`` returns the same worktree (the commit made before the kill is in the worktree the resumed run uses).

``test_the_scenario_without_a_database`` runs the same scripts in one process with an in-memory saver and an
injected exception in place of the kill, so that the scenario itself is checked on every run of the suite.
"""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

HERE = Path(__file__).resolve().parent
POSTGRES_URL = os.environ.get("GSD_TEST_POSTGRES_URL")


def _worker() -> Any:
    spec = importlib.util.spec_from_file_location("_gsd_pg_worker", HERE / "pg_worker.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _git_log(repo: Path, branch: str) -> list[str]:
    done = subprocess.run(
        ["git", "log", "--format=%s", branch], cwd=repo, capture_output=True, text=True, check=True
    )
    return done.stdout.splitlines()


def _spawn(mode: str, repo: Path, worktrees: Path, thread: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(HERE / "pg_worker.py"),
            mode,
            "--url",
            str(POSTGRES_URL),
            "--repo",
            str(repo),
            "--worktrees",
            str(worktrees),
            "--thread",
            thread,
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )


def _result(done: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    lines = [line for line in done.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, f"no result: {done.stdout[-2000:]} {done.stderr[-2000:]}"
    parsed: dict[str, Any] = json.loads(lines[-1][len("RESULT ") :])
    return parsed


def _check_resumed(result: dict[str, Any], repo: Path) -> None:
    assert result["results"] == {"01-01": "complete", "01-02": "complete", "01-03": "complete"}
    # the completed plans of wave 1 were not run again: their scripts were empty in the resumed run
    assert result["calls"]["exec-01"] == 0 and result["calls"]["exec-02"] == 0
    # plan 03: only the turn in flight and the two after it ran; its first call was not repeated
    assert result["calls"]["exec-03"] == 3
    log = _git_log(repo, "gsd/01-03")
    assert log.count("feat(01-03): work 03") == 1  # the commit made before the kill, once
    assert log.count("docs(01-03): complete plan") == 1


@pytest.mark.skipif(not POSTGRES_URL, reason="GSD_TEST_POSTGRES_URL is not set")
def test_a_killed_run_resumes_from_postgres_in_a_new_process(tmp_path: Path) -> None:
    pytest.importorskip("langgraph.checkpoint.postgres.aio", exc_type=ImportError)
    worker = _worker()
    repo = tmp_path / "repo"
    worker.make_repo(repo)
    worktrees = tmp_path / "wt"
    thread = f"gsd-{uuid.uuid4().hex}"

    killed = _spawn("crash", repo, worktrees, thread)
    assert killed.returncode == -signal.SIGKILL, (killed.stdout[-2000:], killed.stderr[-2000:])
    marker = repo.parent / "wt" / "01-03"
    assert marker.exists()  # the worktree of the interrupted plan exists when the new process starts

    resumed = _spawn("resume", repo, worktrees, thread)
    assert resumed.returncode == 0, (resumed.stdout[-2000:], resumed.stderr[-2000:])
    result = _result(resumed)
    _check_resumed(result, repo)
    assert Path(result["worktree_03"]) == marker  # isolate returned the same worktree


async def test_the_scenario_without_a_database(tmp_path: Path) -> None:
    worker = _worker()
    repo = tmp_path / "repo"
    worker.make_repo(repo)
    worktrees = tmp_path / "wt"
    saver = InMemorySaver()

    from gsd_langgraph.testing import InjectedCrash

    with pytest.raises(InjectedCrash):
        await worker.run("crash", saver, repo, worktrees, "t", die="raise")
    result = await worker.run("resume", saver, repo, worktrees, "t", die="raise")
    _check_resumed(result, repo)
