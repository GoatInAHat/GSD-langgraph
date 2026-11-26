"""commit, check-commit, commit-to-subrepo and base-branch: through GitWorkspace.commit."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from gsd_langgraph import LocalWorkspace
from gsd_langgraph.planning.cli import run_in_process
from gsd_langgraph.testing import git_init

from .conftest import FILES, parsed


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout.strip()


async def test_commit_stages_planning_and_reports_hash(repo, gsd) -> None:
    repo.resolve(".planning/STATE.md").write_text(repo.resolve(".planning/STATE.md").read_text() + "\nnote\n")
    out = parsed(await gsd(repo, "commit", "docs: update state", "--files", ".planning/STATE.md"))
    assert out["committed"] is True and out["reason"] == "committed" and out["hash"]
    assert _git(repo.root, "log", "-1", "--format=%s") == "docs: update state"
    nothing = parsed(await gsd(repo, "commit", "docs: again", "--files", ".planning/STATE.md"))
    assert nothing["committed"] is False and nothing["reason"] == "nothing_to_commit"


async def test_commit_skips_missing_files_and_reports_them(repo, gsd) -> None:
    out = parsed(await gsd(repo, "commit", "docs: x", "--files", ".planning/NOPE.md"))
    assert out["committed"] is False and out["skipped_files"] == [".planning/NOPE.md"]


async def test_commit_honours_commit_docs_and_phase_override(repo, gsd) -> None:
    repo.resolve(".planning/config.json").write_text(json.dumps({"commit_docs": False}))
    repo.resolve(".planning/STATE.md").write_text("changed\n")
    skipped = parsed(await gsd(repo, "commit", "docs: x", "--files", ".planning/STATE.md"))
    assert skipped == {
        "committed": False,
        "skipped": True,
        "hash": None,
        "reason": "skipped_commit_docs_false",
    }
    assert (
        await gsd(repo, "commit", "docs: x", "--files", ".planning/STATE.md", "--raw")
    ).stdout == "skipped"
    repo.resolve(".planning/config.json").write_text(
        json.dumps({"commit_docs": False, "phase_commit_docs": {"1": True}})
    )
    done = parsed(
        await gsd(
            repo,
            "commit",
            "docs(01): x",
            "--files",
            ".planning/phases/01-foundation/01-01-PLAN.md",
            ".planning/STATE.md",
        )
    )
    assert done["committed"] is True


async def test_commit_requires_message_and_a_repository(repo, project, gsd) -> None:
    assert (await gsd(repo, "commit")).exit_code == 1
    refused = await gsd(project, "commit", "msg")
    assert refused.exit_code == 1 and "not inside a git repository" in refused.stderr


class SpyWorkspace(LocalWorkspace):
    """A git workspace that records what the CLI asks it to commit."""

    commits: list[tuple[str, tuple[str, ...]]]

    async def commit(self, message, paths):  # type: ignore[no-untyped-def]
        self.commits.append((message, tuple(paths)))
        return await super().commit(message, paths)


async def test_commit_goes_through_git_workspace_commit(tmp_path) -> None:
    base = git_init(tmp_path / "r", files=FILES)
    ws = SpyWorkspace(base.root)
    ws.commits = []
    ws.resolve(".planning/STATE.md").write_text("changed\n")
    out = await run_in_process(["commit", "docs: spy", "--files", ".planning/STATE.md"], ws)
    assert json.loads(out.stdout)["committed"] is True
    assert ws.commits == [("docs: spy", (".planning/STATE.md",))]


async def test_commit_to_subrepo_commits_in_the_sub_repository(tmp_path, gsd) -> None:
    root = tmp_path / "multi"
    git_init(root / "api", files={"a.txt": "1\n"})
    git_init(root / "web", files={"b.txt": "1\n"})
    ws = LocalWorkspace(root)
    ws.resolve(".planning").mkdir(exist_ok=True)
    ws.resolve(".planning/config.json").write_text(json.dumps({"planning": {"sub_repos": ["api", "web"]}}))
    (root / "api" / "a.txt").write_text("2\n")
    out = parsed(await gsd(ws, "commit-to-subrepo", "feat: api", "--files", "api/a.txt", "other/x.txt"))
    assert (
        out["committed"] is True
        and out["repos"]["api"]["committed"] is True
        and out["unmatched"] == ["other/x.txt"]
    )
    assert _git(root / "api", "log", "-1", "--format=%s") == "feat: api"
    assert (await gsd(ws, "commit-to-subrepo", "m")).exit_code == 1


async def test_base_branch_and_protection(repo, gsd) -> None:
    assert (await gsd(repo, "git", "base-branch")).stdout == "main\n"
    assert (await gsd(repo, "git.base-branch", "--is-protected", "main")).stdout == "true\n"
    assert (await gsd(repo, "git.base-branch", "--is-protected", "feature/x")).stdout == "false\n"
    assert (await gsd(repo, "git", "base-branch", "--bogus")).exit_code == 1


async def test_check_commit_refuses_staged_planning_when_commit_docs_false(repo, gsd) -> None:
    repo.resolve(".planning/config.json").write_text(json.dumps({"commit_docs": False}))
    repo.resolve(".planning/STATE.md").write_text("x\n")
    subprocess.run(["git", "add", ".planning/STATE.md"], cwd=repo.root, check=True)
    refused = await gsd(repo, "check-commit")
    assert refused.exit_code == 1 and "commit_docs is false" in refused.stderr
    repo.resolve(".planning/config.json").write_text(json.dumps({"commit_docs": True}))
    assert parsed(await gsd(repo, "check-commit"))["allowed"] is True


async def test_select_revert_commits_by_declared_scope(repo, gsd) -> None:
    for scope in ("03-01", "03-02", "04-01"):
        (repo.root / f"{scope}.txt").write_text(scope)
        subprocess.run(["git", "add", "-A"], cwd=repo.root, check=True)
        subprocess.run(["git", "commit", "-q", "-m", f"feat({scope}): do it"], cwd=repo.root, check=True)
    out = parsed(await gsd(repo, "select-revert-commits", "--phase", "3", "--range", "HEAD~3..HEAD"))
    assert [c["subject"] for c in out["selected"]] == ["feat(03-02): do it", "feat(03-01): do it"]
    plan = parsed(await gsd(repo, "select-revert-commits", "--plan", "03-01", "--range", "HEAD~3..HEAD"))
    assert len(plan["selected"]) == 1
    assert (
        await gsd(repo, "select-revert-commits", "--phase", "3", "--plan", "03-01", "--range", "HEAD~3..HEAD")
    ).exit_code == 1
