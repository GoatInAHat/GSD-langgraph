"""The reviews of one autonomous phase on the real stages: where ``autonomous.md`` runs the code review, and how often.

Upstream runs the review twice around the verification of a phase: once inside it (``verify-phase-goal.md``,
step ``code_review_gate``, before the verifier) and once after execute (step 3c.5, which then chains the fix
with ``--fix --auto``).  A review of a phase that already has one only looks at what changed since the commit
of the last REVIEW.md (``code-review.md``, ``compute_file_scope``): with nothing changed the second review is
skipped (``check_empty_scope``), and the fix of 3c.5 goes straight to the fixer on the existing REVIEW.md.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage
from langgraph.checkpoint.memory import InMemorySaver

from gsd_langgraph import GSDContext, GuardSet, HookRegistry, LocalWorkspace, PromptRegistry
from gsd_langgraph.capabilities import carried_manifests, register_manifest
from gsd_langgraph.core.flow import build_phase_graph
from gsd_langgraph.core.plan import CheckerResult
from gsd_langgraph.testing import returns, run_until_interrupt, says, scripted_models, seed, write_file


def _load(name: str) -> Any:
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_gsd_tests_{name}", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


e2e = _load("test_flow_e2e")

PHASE_DIR = ".planning/phases/01-rename"
REVIEW = f"{PHASE_DIR}/01-REVIEW.md"
FIX_REPORT = f"{PHASE_DIR}/01-REVIEW-FIX.md"
Turn = Callable[[list[BaseMessage]], AIMessage]


def review_md(status: str, findings: int) -> str:
    body = (
        "## Warnings\n\n### WR-01: Unchecked input\n**File:** src/p1.py:1\n" if findings else "No issues.\n"
    )
    return (
        f"---\nstatus: {status}\ndepth: standard\nfiles_reviewed: 1\nfiles_reviewed_list:\n  - src/p1.py\n"
        f"findings:\n  critical: 0\n  warning: {findings}\n  info: 0\n  total: {findings}\n---\n\n# Code Review\n\n{body}"
    )


def fix_md() -> str:
    return (
        "---\nstatus: all_fixed\nfindings_in_scope: 1\nfixed: 1\nskipped: 0\niteration: 1\n---\n\n# Fix\n\n"
        "## Fixed Issues\n\n### WR-01: Unchecked input\n"
    )


class Run:
    def __init__(self, tmp_path: Path, reviews: list[str], fixes: bool) -> None:
        self.order: list[str] = []
        root = tmp_path / "app"
        root.mkdir()
        for args in (
            ["init", "-q", "-b", "main"],
            ["config", "user.email", "test@example.invalid"],
            ["config", "user.name", "test"],
        ):
            subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
        seed(
            root,
            {
                "README.md": "# app\n",
                ".planning/config.json": '{"workflow": {"research": false, "nyquist_validation": false}}',
                ".planning/PROJECT.md": e2e.PROJECT_MD,
                ".planning/REQUIREMENTS.md": e2e.REQUIREMENTS_MD,
                ".planning/ROADMAP.md": e2e.ROADMAP_MD,
                ".planning/STATE.md": e2e.STATE_MD,
                f"{PHASE_DIR}/01-CONTEXT.md": e2e.context_md("1"),
            },
        )
        for args in (["add", "README.md"], ["commit", "-q", "-m", "init"]):
            subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
        self.root = root
        roles = e2e.roles()
        planner, executor = roles["gsd-planner"][0], roles["gsd-executor"][0]
        reviewer_turns = [
            turn
            for text in reviews
            for turn in [self._tracked("review", write_file(REVIEW, text), says("## REVIEW COMPLETE"))] * 2
        ]
        self.ctx = GSDContext(
            models=scripted_models(
                {
                    "gsd-planner": [planner] * 2,
                    "gsd-plan-checker": [returns(CheckerResult(marker="## VERIFICATION PASSED"))],
                    "gsd-executor": [self._tracked_turn("execute", executor)] * 5,
                    "gsd-verifier": [self._tracked_turn("verify", roles["gsd-verifier"][0])] * 2,
                    "gsd-code-reviewer": reviewer_turns,
                    "gsd-code-fixer": [self._tracked("fix", write_file(FIX_REPORT, fix_md()), says("fixed"))]
                    * 2
                    if fixes
                    else [],
                    "transition": roles["transition"][:1],
                }
            ),
            workspace=LocalWorkspace(root),
            prompts=PromptRegistry.default(),
            hooks=self._hooks(),
            guards=GuardSet.default(),
        )

    @staticmethod
    def _hooks() -> HookRegistry:
        prompts = PromptRegistry.default()
        registry = HookRegistry.empty()
        for manifest in carried_manifests(prompts):
            if manifest["id"] == "code-review":
                registry = register_manifest(registry, manifest, prompts)
        return registry

    def _tracked_turn(self, name: str, inner: Turn) -> Turn:
        def turn(messages: list[BaseMessage]) -> AIMessage:
            if e2e._done(messages) == 0:
                self.order.append(name)
            return inner(messages)

        return turn

    def _tracked(self, name: str, *turns: Any) -> Turn:
        return self._tracked_turn(name, e2e.steps(*turns))

    async def run(self) -> Any:
        graph = build_phase_graph(checkpointer=InMemorySaver())
        return await run_until_interrupt(graph, {"phase": "1"}, self.ctx, e2e.answer)

    def calls(self, role: str) -> int:
        return len(self.ctx.models.roles[role].calls)

    def git(self, *args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=self.root, check=True, capture_output=True, text=True
        ).stdout


async def test_a_clean_review_inside_the_verification_is_not_repeated_after_execute(tmp_path: Path) -> None:
    run = Run(tmp_path, [review_md("clean", 0), review_md("clean", 0)], fixes=False)
    out = (await run.run()).output
    assert out["outcome"] == "passed"
    assert run.order == ["execute", "review", "verify"]


async def test_findings_are_reviewed_in_the_verification_and_fixed_after_execute_with_one_re_review(
    tmp_path: Path,
) -> None:
    run = Run(
        tmp_path, [review_md("issues_found", 1), review_md("clean", 0), review_md("clean", 0)], fixes=True
    )
    out = (await run.run()).output
    assert out["outcome"] == "passed"
    assert run.order == ["execute", "review", "verify", "fix", "review"]
    assert "status: clean" in (run.root / REVIEW).read_text()
    assert (run.root / FIX_REPORT).exists()
