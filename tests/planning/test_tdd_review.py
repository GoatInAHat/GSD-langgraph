"""The TDD review checkpoint (``tdd.review-checkpoint``): skip, pass, advisory with ``block``, unavailable."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from gsd_langgraph.config import GSDConfig
from gsd_langgraph.hooks import HookInput
from gsd_langgraph.planning.gates import QUERIES
from gsd_langgraph.planning.tdd_review import plan_subject_pattern, tdd_review_checkpoint
from gsd_langgraph.planning.tree import PlanningTree
from gsd_langgraph.testing import git_init, seed

PHASE_DIR = ".planning/phases/01-foundation"


def plan(kind: str, depends: str = "[]") -> str:
    return f"---\nphase: 01\nplan: 01\ntype: {kind}\nwave: 1\ndepends_on: {depends}\n---\n\n<objective>x</objective>\n"


class Repo:
    def __init__(self, root: Path, plans: dict[str, str]) -> None:
        files = {f"{PHASE_DIR}/{name}-PLAN.md": text for name, text in plans.items()}
        self.workspace = git_init(root, files=files)
        self.tree = PlanningTree(self.workspace)
        self.counter = 0

    def commit(self, subject: str) -> str:
        self.counter += 1
        path = self.workspace.resolve(f"src/f{self.counter}.py")
        path.parent.mkdir(exist_ok=True)
        path.write_text(f"x = {self.counter}\n")
        for args in (["add", "-A"], ["commit", "-q", "-m", subject]):
            subprocess.run(["git", *args], cwd=self.workspace.root, check=True, capture_output=True)
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=self.workspace.root, check=True, capture_output=True, text=True
        ).stdout.strip()

    async def review(self, **kw):  # type: ignore[no-untyped-def]
        return await tdd_review_checkpoint(self.tree, "1", PHASE_DIR, **kw)


@pytest.fixture
def repo_of(tmp_path: Path):  # type: ignore[no-untyped-def]
    def build(plans: dict[str, str]) -> Repo:
        return Repo(tmp_path / f"r{len(list(tmp_path.iterdir()))}", plans)

    return build


async def test_a_phase_without_a_tdd_plan_is_skipped(repo_of) -> None:  # type: ignore[no-untyped-def]
    review = await repo_of({"01-01": plan("execute")}).review()
    assert review.outcome == "skip" and review.block is False and review.tdd_plans == 0
    assert review.message == "No type:tdd plans found in phase 1. TDD review skipped."


async def test_red_then_green_passes(repo_of) -> None:  # type: ignore[no-untyped-def]
    repo = repo_of({"01-01": plan("tdd")})
    repo.commit("test(01-01): failing test")
    repo.commit("feat(01-01): make it pass")
    repo.commit("refactor(01-01): tidy")
    review = await repo.review()
    assert review.outcome == "pass" and review.block is False and review.violations == 0
    row = review.rows[0]
    assert (row.red, row.green, row.refactor, row.status) == (True, True, True, "Pass")
    assert "| 01-01 |  ✓  |   ✓   |    ✓     | Pass   |" in review.table
    assert "Gate violations: 0" in review.table and "advisory" not in review.table


async def test_zero_padding_of_the_commit_subject_is_tolerated(repo_of) -> None:  # type: ignore[no-untyped-def]
    repo = repo_of({"01-01": plan("tdd")})
    repo.commit("test(1-1): red")
    repo.commit("feat(1-1)!: green")
    repo.commit("feat(01-010): another plan's commit")
    assert (await repo.review()).outcome == "pass"


async def test_a_missing_red_commit_is_a_violation(repo_of) -> None:  # type: ignore[no-untyped-def]
    repo = repo_of({"01-01": plan("tdd")})
    repo.commit("feat(01-01): green only")
    review = await repo.review()
    assert review.outcome == "advisory" and review.block is True and review.violations == 1
    assert review.rows[0].missing == ["RED"] and review.rows[0].reason is None
    assert "Plan 01-01 missing: RED gate commit(s)." in review.table
    assert "Expected commit pattern: test(01-01): ... → feat(01-01): ..." in review.table
    assert "⚠ Gate violations are advisory — review before advancing." in review.table


async def test_a_missing_green_commit_is_a_violation(repo_of) -> None:  # type: ignore[no-untyped-def]
    repo = repo_of({"01-01": plan("tdd")})
    repo.commit("test(01-01): red only")
    review = await repo.review()
    assert review.outcome == "advisory" and review.rows[0].missing == ["GREEN"]
    assert review.rows[0].status == "FAIL"


async def test_a_plan_with_no_commits_misses_both(repo_of) -> None:  # type: ignore[no-untyped-def]
    review = await repo_of({"01-01": plan("tdd")}).review()
    assert review.outcome == "advisory" and review.rows[0].missing == ["RED", "GREEN"]
    assert "missing: RED, GREEN" in review.table


async def test_green_before_red_is_a_violation_by_ancestry(repo_of) -> None:  # type: ignore[no-untyped-def]
    repo = repo_of({"01-01": plan("tdd")})
    repo.commit("feat(01-01): green first")
    repo.commit("test(01-01): red later")
    review = await repo.review()
    row = review.rows[0]
    assert review.outcome == "advisory" and row.missing == [] and row.reason == "green_before_red"
    assert (
        "Plan 01-01 GREEN precedes RED: no feat(...) commit descends from a test(...) commit." in review.table
    )
    assert review.payload()["rows"][0]["reason"] == "green_before_red"


async def test_a_dependent_plans_green_supplies_the_green(repo_of) -> None:  # type: ignore[no-untyped-def]
    repo = repo_of({"01-01": plan("tdd"), "01-02": plan("execute", "[01-01]")})
    repo.commit("test(01-01): red")
    repo.commit("feat(01-02): the implementation lands in the dependent plan")
    review = await repo.review()
    row = review.rows[0]
    assert review.outcome == "pass" and row.green is True and row.green_from == ["01-02"]
    assert "Plan 01-01 GREEN is supplied by dependent plan 01-02." in review.table


async def test_a_transitive_dependent_counts_and_an_independent_plan_does_not(repo_of) -> None:  # type: ignore[no-untyped-def]
    repo = repo_of(
        {
            "01-01": plan("tdd"),
            "01-02": plan("execute", "[01-01]"),
            "01-03": plan("execute", "[01-02]"),
            "01-04": plan("execute"),
        }
    )
    repo.commit("test(01-01): red")
    repo.commit("feat(01-04): unrelated")
    assert (await repo.review()).outcome == "advisory"
    repo.commit("feat(01-03): lands two plans away")
    review = await repo.review()
    assert review.outcome == "pass" and review.rows[0].green_from == ["01-03"]


async def test_each_plan_is_judged_on_its_own_commits(repo_of) -> None:  # type: ignore[no-untyped-def]
    repo = repo_of({"01-01": plan("tdd"), "01-02": plan("tdd")})
    repo.commit("test(01-01): red")
    repo.commit("feat(01-01): green")
    repo.commit("test(01-02): red")
    review = await repo.review()
    assert review.violations == 1 and [r.status for r in review.rows] == ["Pass", "FAIL"]
    assert "TDD Plans: 2 | Gate violations: 1" in review.table


async def test_a_configured_project_code_is_optional_in_the_subject() -> None:
    pattern = plan_subject_pattern("PRJ-01-01", "PRJ")
    assert pattern is not None
    import re

    assert re.search(pattern, "feat(PRJ-01-01): x") and re.search(pattern, "feat(01-01): x")
    assert plan_subject_pattern("AUTH-01-02", "PRJ") == r"^[a-z]+\(AUTH-01-02\)!?:"
    assert plan_subject_pattern("") is None and plan_subject_pattern("a b") is None


async def test_a_workspace_that_is_not_a_repository_reviews_as_missing_commits(tmp_path: Path) -> None:
    ws = seed(tmp_path / "plain", {f"{PHASE_DIR}/01-01-PLAN.md": plan("tdd")})
    review = await tdd_review_checkpoint(PlanningTree(ws), "1", PHASE_DIR)
    assert review.outcome == "advisory" and review.rows[0].missing == ["RED", "GREEN"]


async def test_sub_repositories_are_unreadable_not_passed(repo_of) -> None:  # type: ignore[no-untyped-def]
    review = await repo_of({"01-01": plan("tdd")}).review(sub_repos=["api"])
    assert review.outcome == "unreadable" and review.passed is False and "was not reviewed" in review.message


async def test_the_query_maps_each_outcome_to_a_gate_verdict(repo_of) -> None:  # type: ignore[no-untyped-def]
    repo = repo_of({"01-01": plan("tdd")})
    runtime = SimpleNamespace(context=SimpleNamespace(workspace=repo.workspace))
    hook_input = HookInput(
        point="execute:post",
        stage="verify",
        phase="1",
        paths={"phase_dir": PHASE_DIR},
        state={},
        config=GSDConfig(),
    )
    verdict = await QUERIES["tdd.review-checkpoint"](hook_input, runtime)
    assert verdict.outcome == "advisory" and verdict.data["block"] is True and verdict.data["violations"] == 1
    repo.commit("test(01-01): red")
    repo.commit("feat(01-01): green")
    assert (await QUERIES["tdd.review-checkpoint"](hook_input, runtime)).outcome == "pass"
    config = GSDConfig.from_mapping({"planning": {"sub_repos": ["api"]}})
    unavailable = await QUERIES["tdd.review-checkpoint"](
        HookInput(
            point="execute:post",
            stage="verify",
            phase="1",
            paths={"phase_dir": PHASE_DIR},
            state={},
            config=config,
        ),
        runtime,
    )
    assert unavailable.outcome == "unavailable"
    other = SimpleNamespace(
        context=SimpleNamespace(workspace=seed(repo.workspace.root.parent / "e", {"README.md": "x\n"}))
    )
    skipped = await QUERIES["tdd.review-checkpoint"](
        HookInput(point="execute:post", stage="verify", phase="9", paths={}, state={}, config=GSDConfig()),
        other,
    )
    assert skipped.outcome == "skip"
