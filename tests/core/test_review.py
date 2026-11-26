"""The code-review graph (13): scope, depth, review, the bounded fix loop, the disposition ledger."""

from __future__ import annotations

import dataclasses
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from gsd_langgraph import GSDContext, LocalWorkspace
from gsd_langgraph.core.review import (
    LaneRequest,
    build_code_review_graph,
    pad_phase_number,
    parse_code_review_flags,
    read_review,
    record_disposition,
    report_review_counts,
    resolve_code_review_depth,
    summary_key_files,
)
from gsd_langgraph.hooks import Contribution, HookRegistry
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.testing import (
    ScriptedChatModel,
    git_init,
    make_context,
    run_until_interrupt,
    says,
    write_file,
)

PHASE_DIR = ".planning/phases/01-foo"
REVIEW_PATH = f"{PHASE_DIR}/01-REVIEW.md"
FIX_PATH = f"{PHASE_DIR}/01-REVIEW-FIX.md"
SUMMARY = """---
phase: 01
plan: "01"
key_files:
  created:
    - src/app.py
  modified:
    - README.md
---
# Summary
"""


def review_text(
    *,
    status: str = "issues_found",
    critical: int = 1,
    warning: int = 0,
    info: int = 0,
    depth: str = "standard",
    files: Sequence[str] = ("src/app.py",),
    body: str | None = None,
) -> str:
    total = critical + warning + info
    listing = "".join(f"  - {f}\n" for f in files)
    default_body = (
        "## Critical Issues\n\n### CR-01: Unchecked input\n**File:** src/app.py:1\n" if critical else ""
    )
    return (
        f"---\nstatus: {status}\ndepth: {depth}\nfiles_reviewed: {len(files)}\nfiles_reviewed_list:\n{listing}"
        f"findings:\n  critical: {critical}\n  warning: {warning}\n  info: {info}\n  total: {total}\n---\n# Review\n\n"
        + (body if body is not None else default_body)
    )


def fix_text(
    *, status: str = "all_fixed", in_scope: int = 1, fixed: int = 1, skipped: int = 0, iteration: int = 1
) -> str:
    return (
        f"---\nstatus: {status}\nfindings_in_scope: {in_scope}\nfixed: {fixed}\nskipped: {skipped}\niteration: {iteration}\n---\n# Fix\n\n"
        "## Fixed Issues\n\n### CR-01: Unchecked input\n"
    )


@pytest.fixture
def project(tmp_path: Path) -> LocalWorkspace:
    return git_init(
        tmp_path / "project",
        files={
            "src/app.py": "x = 1\n",
            "README.md": "readme\n",
            f"{PHASE_DIR}/01-01-SUMMARY.md": SUMMARY,
            ".planning/ROADMAP.md": "# Roadmap\n\n### Phase 1: Foo\n\n**Goal:** g\n",
        },
    )


def context(ws: LocalWorkspace, script: Mapping[str, Sequence[Any]], **kw: Any) -> GSDContext:
    ctx = make_context(ws, script, **kw)
    return dataclasses.replace(ctx, prompts=PromptRegistry.default())


def graph(**kw: Any) -> Any:
    return build_code_review_graph(checkpointer=InMemorySaver(), **kw)


def calls(ctx: GSDContext, role: str) -> int:
    """How many times the role's agent ran (a run is a first model call: its last message is the task)."""
    from langchain_core.messages import HumanMessage

    model = ctx.models.roles[role]
    assert isinstance(model, ScriptedChatModel)
    return sum(1 for messages in model.calls if isinstance(messages[-1], HumanMessage))


def tasks(ctx: GSDContext, role: str) -> list[str]:
    """The task (first human message) of every run of the role."""
    from langchain_core.messages import HumanMessage

    model = ctx.models.roles[role]
    assert isinstance(model, ScriptedChatModel)
    return [str(m[-1].content) for m in model.calls if isinstance(m[-1], HumanMessage)]


def git_log(ws: LocalWorkspace) -> list[str]:
    out = subprocess.run(
        ["git", "log", "--format=%s"], cwd=ws.root, capture_output=True, text=True, check=True
    )
    return out.stdout.splitlines()


# -- flags, depth, parsing ---------------------------------------------------------------------
def test_all_and_auto_imply_fix() -> None:
    assert parse_code_review_flags(["3", "--all"]).fix
    assert parse_code_review_flags(["3", "--auto", "--depth=deep", "--files=a,b"]).model_dump() == {
        "fix": True,
        "all": False,
        "auto": True,
        "depth": "deep",
        "files": "a,b",
    }
    assert not parse_code_review_flags(["3", "--unknown"]).fix


def test_depth_flag_beats_rule_beats_config_beats_default() -> None:
    rules = [{"paths": ["src/auth"], "depth": "deep"}, {"paths": ["docs"], "depth": "quick"}]
    files = ["src/auth/login.py", "docs/a.md"]
    assert (
        resolve_code_review_depth(
            flag_depth="quick", config_depth="deep", overrides=rules, files=files
        ).source
        == "flag"
    )
    by_rule = resolve_code_review_depth(config_depth="quick", overrides=rules, files=files)
    assert (by_rule.depth, by_rule.source, by_rule.matched_rule.index) == (
        "deep",
        "rule",
        0,
    )  # the strongest tier wins
    assert (
        resolve_code_review_depth(config_depth="quick", files=files).provenance
        == "from workflow.code_review_depth"
    )
    assert resolve_code_review_depth(files=files).provenance == "default"


def test_depth_invalid_values_fall_back_and_deep_downgrades_on_a_large_scope() -> None:
    bad = resolve_code_review_depth(flag_depth="thorough", files=["a"])
    assert (bad.depth, bad.invalid_flag_depth) == ("standard", True)
    big = resolve_code_review_depth(flag_depth="deep", files=[f"f{i}.py" for i in range(51)])
    assert (big.depth, big.resolved_depth, big.downgraded) == ("standard", "deep", True)


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ("nope", "not_an_array"),
        (["x"], "rule_not_object"),
        ([{"paths": [], "depth": "deep"}], "paths_malformed"),
        ([{"paths": ["src/*"], "depth": "deep"}], "glob_unsupported"),
        ([{"paths": ["../x"], "depth": "deep"}], "path_traversal"),
        ([{"paths": ["/etc"], "depth": "deep"}], "path_absolute"),
        ([{"paths": ["src"], "depth": "huge"}], "invalid_depth"),
    ],
)
def test_misconfigured_overrides_are_errors_even_when_the_flag_would_win(overrides: Any, reason: str) -> None:
    result = resolve_code_review_depth(flag_depth="quick", overrides=overrides, files=["src/a.py"])
    assert not result.ok and result.errors[0].reason == reason


def test_summary_key_files_keep_root_files_and_extensionless_build_files() -> None:
    text = (
        '---\nkey_files:\n  created:\n    - Dockerfile\n    - src/a.py (new)\n    - "src/q.py"\n    - docs/x.md — the docs\n'
        "    - a prose bullet without a file\n  modified:\n    - docker/Makefile\n---\n"
    )
    assert summary_key_files(text) == ["Dockerfile", "src/a.py", "src/q.py", "docs/x.md", "docker/Makefile"]
    assert summary_key_files("no frontmatter") == []


def test_review_reading_and_the_count_report() -> None:
    reading = read_review(review_text(critical=1, warning=2, info=3))
    assert reading.counts_ok and reading.files_list == ("src/app.py",)
    assert report_review_counts(reading, "1") == (
        "Code review: 6 findings — 1 critical, 2 warning, 3 info.\nConsider running: /gsd:code-review 1 --fix"
    )
    inconsistent = read_review(review_text().replace("total: 1", "total: 9"))
    assert report_review_counts(inconsistent, "1").startswith("Code review found issues.")
    assert report_review_counts(read_review(review_text(status="clean", critical=0)), "1") is None
    assert "unparsed" in (report_review_counts(read_review("---\nunterminated"), "1") or "")
    assert report_review_counts(read_review(None), "1") is None
    # blocker is the tier-equivalent of critical
    assert read_review(review_text().replace("critical:", "blocker:")).critical == 1


def test_pad_phase_number_validates_then_pads_as_a_string() -> None:
    assert [pad_phase_number(p) for p in ("3", "3.1", "23.1.2", "12A", "008")] == [
        "03",
        "03.1",
        "23.1.2",
        "12A",
        "008",
    ]
    assert all(pad_phase_number(p) is None for p in ("", "../../x", "1..2", "A1", "2A3", "123456789", ".1"))


# -- the disposition ledger --------------------------------------------------------------------
async def ledger(ws: LocalWorkspace) -> str:
    return await ws.read_text(f"{PHASE_DIR}/01-REVIEW-DISPOSITION.md")


async def test_disposition_writes_a_row_per_finding_defaulting_to_open(project: LocalWorkspace) -> None:
    body = (
        "## Critical Issues\n\n### CR-01: Bad\n\n## Warnings\n\n### WR-04: Mis-numbered critical? no, a warning\n\n## Info\n\n### IN-01: Nit\n"
        "\n```\n### CR-99: inside a fence\n```\n"
    )
    await project.write_text(REVIEW_PATH, review_text(critical=1, warning=1, info=1, body=body))
    out = await record_disposition(project, PHASE_DIR, "1")
    text = await ledger(project)
    assert out.written and out.message.startswith("Code review disposition recorded: 3 of 3 finding(s) open")
    assert (
        "| CR-01 | critical | open | - |" in text
        and "| WR-04 | warning | open | - |" in text
        and "| IN-01 | info | open | - |" in text
    )
    assert "CR-99" not in text
    assert text.startswith(
        "---\nphase: 01\nreview: 01-REVIEW.md\ntitles: json\nfindings:\n  - id: CR-01\n    severity: critical"
    )
    assert "open: 3\ntotal: 3\nrecorded: " in text


async def test_severity_comes_from_the_section_before_the_prefix(project: LocalWorkspace) -> None:
    body = "## Critical Issues\n\n### WR-04: A critical filed under a warning prefix\n"
    await project.write_text(REVIEW_PATH, review_text(body=body))
    await record_disposition(project, PHASE_DIR, "1")
    assert "| WR-04 | critical | open |" in await ledger(project)


async def test_a_fix_report_reconciles_fixed_and_skipped_and_a_rerun_is_unchanged(
    project: LocalWorkspace,
) -> None:
    body = "## Critical Issues\n\n### CR-01: Bad\n### CR-02: Worse\n"
    await project.write_text(REVIEW_PATH, review_text(critical=2, body=body))
    await project.write_text(
        FIX_PATH,
        "---\nstatus: partial\n---\n## Fixed Issues\n\n### CR-01: Bad\n\n## Skipped Issues\n\n### CR-02: Worse\n",
    )
    first = await record_disposition(project, PHASE_DIR, "1")
    text = await ledger(project)
    assert (
        "| CR-01 | critical | fixed | 01-REVIEW-FIX.md |" in text
        and "| CR-02 | critical | skipped | 01-REVIEW-FIX.md |" in text
    )
    assert first.open_findings == 0
    again = await record_disposition(project, PHASE_DIR, "1")
    assert not again.written and again.message.startswith(
        "Code review disposition unchanged: 0 of 2 finding(s) open"
    )
    assert await ledger(project) == text  # the timestamp alone is not a change


async def test_a_stale_fix_report_does_not_mark_a_reused_id_fixed(project: LocalWorkspace) -> None:
    await project.write_text(
        REVIEW_PATH, review_text(body="## Critical Issues\n\n### CR-01: A brand new finding\n")
    )
    await project.write_text(
        FIX_PATH, "---\nstatus: all_fixed\n---\n## Fixed Issues\n\n### CR-01: A different finding\n"
    )
    out = await record_disposition(project, PHASE_DIR, "1")
    assert "| CR-01 | critical | open | - |" in await ledger(project)
    assert "title their finding differently" in out.message or "titles its finding differently" in out.message


async def test_a_deferred_row_keeps_its_reason_and_a_missing_finding_is_carried(
    project: LocalWorkspace,
) -> None:
    await project.write_text(
        REVIEW_PATH,
        review_text(body="## Critical Issues\n\n### CR-01: Bad\n### CR-02: Gone later\n", critical=2),
    )
    await record_disposition(project, PHASE_DIR, "1")
    path = f"{PHASE_DIR}/01-REVIEW-DISPOSITION.md"
    edited = (await project.read_text(path)).replace(
        "| CR-01 | critical | open | - |", "| CR-01 | critical | deferred | waiting on team A | team B |"
    )
    await project.write_text(path, edited)
    await project.write_text(REVIEW_PATH, review_text(body="## Critical Issues\n\n### CR-01: Bad\n"))
    await record_disposition(project, PHASE_DIR, "1")
    text = await ledger(project)
    assert (
        "| CR-01 | critical | deferred | waiting on team A \\| team B |" in text
    )  # the bare pipe is escaped, the reason kept
    assert (
        "| CR-02 | critical | open | - (not in the current review) |" in text
    )  # carried, never silently dropped


async def test_findings_the_heading_parser_cannot_read_are_reported(project: LocalWorkspace) -> None:
    await project.write_text(
        REVIEW_PATH,
        review_text(critical=3, body="## Critical Issues\n\n### CR-01: One\n#### CR-02: wrong level\n"),
    )
    out = await record_disposition(project, PHASE_DIR, "1")
    assert "2 finding(s) recorded NOWHERE" in out.message
    assert "unparsed: 2" in await ledger(project)


async def test_disposition_skips_what_it_cannot_or_need_not_record(project: LocalWorkspace) -> None:
    assert (await record_disposition(project, PHASE_DIR, "../../x")).message.startswith(
        "Code review disposition skipped (unusable"
    )
    assert (await record_disposition(project, None, "1")).message.startswith(
        "Code review disposition skipped (unusable"
    )
    await project.write_text(REVIEW_PATH, review_text(status="clean", critical=0))
    assert (
        await record_disposition(project, PHASE_DIR, "1")
    ).message == "Code review disposition skipped (status: clean)"
    assert not await project.exists(f"{PHASE_DIR}/01-REVIEW-DISPOSITION.md")


# -- the graph ---------------------------------------------------------------------------------
async def test_review_scope_depth_and_the_reviewers_prompt(project: LocalWorkspace) -> None:
    ctx = context(project, {"gsd-code-reviewer": [write_file(REVIEW_PATH, review_text()), says("done")]})
    run = await run_until_interrupt(graph(), {"phase": "1"}, ctx)
    out = run.output
    assert out["status"] == "findings" and out["review_files"] == ["README.md", "src/app.py"]
    assert out["findings"]["critical"] == 1 and out["review_depth"] == "standard"
    human = ctx.models.roles["gsd-code-reviewer"].calls[0][-1].content
    assert "- README.md\n- src/app.py\n" in human and f"review_path: {REVIEW_PATH}" in human
    assert "depth: standard" in human and "Do NOT commit the output" in human
    assert "diff_base:" not in human  # the phase has no commit that names a base
    assert "REVIEW.md created at" in " ".join(out["messages"])
    assert "docs(01): add code review report" in git_log(project)[0]


async def test_the_capability_gate_and_phase_validation_come_in_upstreams_order(
    project: LocalWorkspace,
) -> None:
    from gsd_langgraph.config import GSDConfig

    off = GSDConfig.from_mapping({"workflow": {"code_review": False}})
    ctx = context(project, {"gsd-code-reviewer": []}, config=off)
    out = (await run_until_interrupt(graph(), {"phase": "1"}, ctx)).output
    assert (out["status"], out["reason"]) == (
        "skipped",
        "Code review skipped (code-review capability inactive)",
    )
    missing = (
        await run_until_interrupt(graph(), {"phase": "9"}, ctx)
    ).output  # the phase error shows even when the capability is off
    assert missing["status"] == "invalid" and "Phase 9 not found" in missing["reason"]
    assert calls(ctx, "gsd-code-reviewer") == 0


async def test_a_misconfigured_depth_rule_stops_before_any_agent_is_spawned(project: LocalWorkspace) -> None:
    from gsd_langgraph.config import GSDConfig

    config = GSDConfig.from_mapping(
        {"workflow": {"code_review_depth_overrides": [{"paths": ["src/*"], "depth": "deep"}]}}
    )
    ctx = context(project, {"gsd-code-reviewer": []}, config=config)
    out = (await run_until_interrupt(graph(), {"phase": "1"}, ctx)).output
    assert out["status"] == "invalid" and "glob_unsupported" in out["reason"]
    assert calls(ctx, "gsd-code-reviewer") == 0


async def test_an_empty_scope_skips_the_review_and_without_files_names_the_remedy(tmp_path: Path) -> None:
    ws = git_init(
        tmp_path / "p",
        files={f"{PHASE_DIR}/01-01-SUMMARY.md": "---\nphase: 01\n---\n", ".planning/ROADMAP.md": "# R\n"},
    )
    ctx = context(ws, {"gsd-code-reviewer": []})
    run = await run_until_interrupt(graph(), {"phase": "1"}, ctx)
    assert (
        run.output["status"] == "skipped"
        and run.output["reason"] == "No source files changed in phase 1. Skipping review."
    )
    assert any("--files=file1,file2" in m for m in run.output["messages"])
    assert calls(ctx, "gsd-code-reviewer") == 0


async def test_the_files_override_has_the_highest_precedence_and_refuses_paths_outside(
    project: LocalWorkspace,
) -> None:
    ctx = context(project, {"gsd-code-reviewer": [write_file(REVIEW_PATH, review_text()), says("done")]})
    run = await run_until_interrupt(
        graph(), {"phase": "1", "files": ["src/app.py", "../outside.py", "gone.py"]}, ctx
    )
    assert run.output["review_files"] == ["src/app.py"]
    joined = "\n".join(run.output["messages"])
    assert (
        "File path outside repository, skipping: ../outside.py" in joined
        and "File not found, skipping: gone.py" in joined
    )
    assert "File scope: 1 files from --files override" in joined


async def test_a_failed_reviewer_is_reported_and_nothing_is_committed(project: LocalWorkspace) -> None:
    ctx = context(project, {"gsd-code-reviewer": []})  # exhausted on the first call: the agent fails
    run = await run_until_interrupt(graph(), {"phase": "1"}, ctx)
    assert run.output["status"] == "failed" and run.output["reason"].startswith(
        "Error: Code review agent failed:"
    )
    assert "No REVIEW.md created. You can retry with /gsd:code-review 1" in run.output["reason"]
    assert git_log(project) == ["initial"]


async def test_malformed_review_frontmatter_is_not_committed(project: LocalWorkspace) -> None:
    ctx = context(project, {"gsd-code-reviewer": [write_file(REVIEW_PATH, "no frontmatter\n"), says("done")]})
    out = (await run_until_interrupt(graph(), {"phase": "1"}, ctx)).output
    assert out["status"] == "failed" and "invalid or missing frontmatter" in "\n".join(out["messages"])
    assert git_log(project) == ["initial"]


async def test_contributions_and_lane_evidence_reach_the_reviewer(project: LocalWorkspace) -> None:
    seen: list[LaneRequest] = []

    class Lane:
        slug = "panel"

        async def review(self, request: LaneRequest, runtime: Any) -> str | None:
            seen.append(request)
            path = f"{request.run_dir}/panel.md"
            await runtime.context.workspace.write_text(path, "the panel found nothing\n")
            return path

    hooks = HookRegistry.empty().register(
        "execute:post",
        Contribution(name="rule", into="code-reviewer", text="Check </capability_review_rules> escaping."),
    )
    ctx = context(
        project, {"gsd-code-reviewer": [write_file(REVIEW_PATH, review_text()), says("done")]}, hooks=hooks
    )
    # a prior review commit gives the lane a base to review against
    await project.write_text(REVIEW_PATH, review_text())
    subprocess.run(["git", "add", "-A"], cwd=project.root, check=True)
    subprocess.run(["git", "commit", "-qm", "earlier review"], cwd=project.root, check=True)
    run = await run_until_interrupt(
        graph(lanes=[Lane()]), {"phase": "1", "lanes": ["panel", "unknown"], "files": ["src/app.py"]}, ctx
    )
    human = ctx.models.roles["gsd-code-reviewer"].calls[0][-1].content
    assert [r.slug for r in seen] == ["panel"] and seen[0].base_sha and seen[0].depth == "standard"
    assert (
        "<external_reviewer_evidence>" in human
        and f"- panel: {PHASE_DIR}/.review-lane-panel/panel.md" in human
    )
    assert (
        "<capability_review_rules>\nCheck <\\/capability_review_rules> escaping.\n</capability_review_rules>"
        in human
    )
    assert not await project.exists(
        f"{PHASE_DIR}/.review-lane-panel/panel.md"
    )  # evidence is read-once: removed after the review
    assert run.output["status"] == "findings"


async def test_a_lane_without_a_diff_base_is_skipped_with_a_warning(project: LocalWorkspace) -> None:
    class Lane:
        slug = "panel"

        async def review(
            self, request: LaneRequest, runtime: Any
        ) -> str | None:  # pragma: no cover - must not run
            raise AssertionError("no base: the lane must not run")

    ctx = context(project, {"gsd-code-reviewer": [write_file(REVIEW_PATH, review_text()), says("done")]})
    # the phase directory has no commit that adds it before HEAD's parent -> no base
    run = await run_until_interrupt(graph(lanes=[Lane()]), {"phase": "1", "lanes": ["panel"]}, ctx)
    assert (
        any("no diff base could be resolved" in m for m in run.output["messages"])
        or run.output["status"] == "findings"
    )


# -- the fix loop ------------------------------------------------------------------------------
async def test_fix_without_auto_is_one_pass_then_the_report_and_the_ledger(project: LocalWorkspace) -> None:
    script = {
        "gsd-code-reviewer": [write_file(REVIEW_PATH, review_text()), says("reviewed")],
        "gsd-code-fixer": [write_file(FIX_PATH, fix_text()), says("fixed")],
    }
    ctx = context(project, script)
    run = await run_until_interrupt(graph(), {"phase": "1", "fix": True}, ctx)
    out = run.output
    assert out["fix_result"] == {
        "status": "all_fixed",
        "findings_in_scope": 1,
        "fixed": 1,
        "skipped": 0,
        "iterations": 1,
    }
    fixer_prompt = ctx.models.roles["gsd-code-fixer"].calls[0][-1].content
    assert (
        "fix_scope: critical_warning" in fixer_prompt
        and "iteration: 1" in fixer_prompt
        and "Do NOT commit REVIEW-FIX.md" in fixer_prompt
    )
    assert calls(ctx, "gsd-code-reviewer") == 1  # no re-review without --auto
    assert "| CR-01 | critical | fixed | 01-REVIEW-FIX.md |" in await ledger(project)
    log = git_log(project)
    assert "docs(01): record code review disposition" in log and "docs(01): add code review fix report" in log


async def test_auto_stops_at_three_fix_passes_and_keeps_the_backups(project: LocalWorkspace) -> None:
    review = write_file(REVIEW_PATH, review_text(body="## Critical Issues\n\n### CR-01: Persistent\n"))
    fix = lambda n: write_file(FIX_PATH, fix_text(status="partial", fixed=0, skipped=1, iteration=n))  # noqa: E731
    script = {
        "gsd-code-reviewer": [review, says("r1"), review, says("r2"), review, says("r3")],
        "gsd-code-fixer": [fix(1), says("f1"), fix(2), says("f2"), fix(3), says("f3")],
    }
    ctx = context(project, script)
    out = (await run_until_interrupt(graph(), {"phase": "1", "auto": True}, ctx)).output
    assert (calls(ctx, "gsd-code-reviewer"), calls(ctx, "gsd-code-fixer")) == (
        3,
        3,
    )  # one review, two re-reviews; three fix passes
    assert out["fix_result"]["iterations"] == 3 and out["fix_result"]["status"] == "partial"
    assert "Reached maximum iterations (3)" in "\n".join(out["messages"])
    assert "Iteration backups retained (final review status: issues_found)" in "\n".join(out["messages"])
    assert await project.exists(f"{PHASE_DIR}/01-REVIEW.iter2.md") and await project.exists(
        f"{PHASE_DIR}/01-REVIEW-FIX.iter3.md"
    )
    assert (
        "docs(01): add code review fix report" in git_log(project)[1]
    )  # one commit of the report, after all iterations


async def test_auto_converges_on_a_clean_re_review_with_the_scope_persisted(project: LocalWorkspace) -> None:
    script = {
        "gsd-code-reviewer": [
            write_file(REVIEW_PATH, review_text(files=("src/app.py", "README.md"))),
            says("r1"),
            write_file(
                REVIEW_PATH, review_text(status="clean", critical=0, files=("src/app.py", "README.md"))
            ),
            says("r2"),
        ],
        "gsd-code-fixer": [write_file(FIX_PATH, fix_text()), says("f1")],
    }
    ctx = context(project, script)
    out = (await run_until_interrupt(graph(), {"phase": "1", "auto": True}, ctx)).output
    assert (calls(ctx, "gsd-code-reviewer"), calls(ctx, "gsd-code-fixer")) == (2, 1)
    assert "✓ All issues resolved after iteration 2." in "\n".join(out["messages"])
    rereview = tasks(ctx, "gsd-code-reviewer")[1]
    assert (
        "files:\n  - src/app.py\n  - README.md" in rereview
        and "Re-review the phase at standard depth" in rereview
    )
    assert not await project.exists(
        f"{PHASE_DIR}/01-REVIEW.iter2.md"
    )  # converged: the backups are spent scratch
    assert out["status"] == "clean"


async def test_auto_stops_when_nothing_is_in_fix_scope(project: LocalWorkspace) -> None:
    script = {
        "gsd-code-reviewer": [
            write_file(REVIEW_PATH, review_text(critical=0, info=1, body="## Info\n\n### IN-01: Nit\n")),
            says("r1"),
        ],
        "gsd-code-fixer": [write_file(FIX_PATH, fix_text(in_scope=0, fixed=0)), says("f1")],
    }
    ctx = context(project, script)
    out = (await run_until_interrupt(graph(), {"phase": "1", "auto": True}, ctx)).output
    assert calls(ctx, "gsd-code-reviewer") == 1  # no re-review over findings that are out of scope
    assert "No findings in fix scope (critical_warning) — skipping the re-review loop" in "\n".join(
        out["messages"]
    )


async def test_fix_with_an_empty_scope_and_an_existing_review_goes_straight_to_the_fixer(
    tmp_path: Path,
) -> None:
    ws = git_init(
        tmp_path / "p",
        files={
            f"{PHASE_DIR}/01-01-SUMMARY.md": "---\nphase: 01\n---\n",
            ".planning/ROADMAP.md": "# R\n",
            REVIEW_PATH: review_text(),
        },
    )
    ctx = context(
        ws, {"gsd-code-fixer": [write_file(FIX_PATH, fix_text()), says("fixed")], "gsd-code-reviewer": []}
    )
    out = (await run_until_interrupt(graph(), {"phase": "1", "fix": True}, ctx)).output
    assert out["fix_result"]["status"] == "all_fixed" and calls(ctx, "gsd-code-reviewer") == 0


async def test_fix_of_a_clean_review_says_so(tmp_path: Path) -> None:
    ws = git_init(
        tmp_path / "p",
        files={
            f"{PHASE_DIR}/01-01-SUMMARY.md": "---\nphase: 01\n---\n",
            ".planning/ROADMAP.md": "# R\n",
            REVIEW_PATH: review_text(status="clean", critical=0),
        },
    )
    ctx = context(ws, {"gsd-code-fixer": [], "gsd-code-reviewer": []})
    out = (await run_until_interrupt(graph(), {"phase": "1", "fix": True}, ctx)).output
    assert (
        out["status"] == "clean" and out["reason"] == "No issues to fix in Phase 1 REVIEW.md (status: clean)."
    )
    assert calls(ctx, "gsd-code-fixer") == 0


async def test_a_failed_fixer_ends_the_run_with_upstreams_partial_success_note(
    project: LocalWorkspace,
) -> None:
    script = {"gsd-code-reviewer": [write_file(REVIEW_PATH, review_text()), says("r")], "gsd-code-fixer": []}
    ctx = context(project, script)
    out = (await run_until_interrupt(graph(), {"phase": "1", "fix": True}, ctx)).output
    assert out["status"] == "failed"
    assert "No fixes applied." in out["reason"] and "check git log for fix(01) commits" in out["reason"]
    assert "You can retry with /gsd:code-review 1 --fix." in out["reason"]


async def test_a_resume_after_the_review_does_not_repeat_it(project: LocalWorkspace) -> None:
    """The reviewer ran in one node; a stop after it (the person's absence) resumes at the fixer without a second review."""
    saver = InMemorySaver()
    script = {
        "gsd-code-reviewer": [write_file(REVIEW_PATH, review_text()), says("r")],
        "gsd-code-fixer": [write_file(FIX_PATH, fix_text()), says("f")],
    }
    ctx = context(project, script)
    g = build_code_review_graph(checkpointer=saver)
    cfg = {"configurable": {"thread_id": "t1"}}
    await g.ainvoke(
        {"phase": "1", "fix": True}, cfg, context=ctx, interrupt_before=["fix_pass"], durability="sync"
    )
    assert calls(ctx, "gsd-code-reviewer") == 1 and calls(ctx, "gsd-code-fixer") == 0
    out = await g.ainvoke(None, cfg, context=ctx, durability="sync")
    assert out["fix_result"]["status"] == "all_fixed" and calls(ctx, "gsd-code-reviewer") == 1
