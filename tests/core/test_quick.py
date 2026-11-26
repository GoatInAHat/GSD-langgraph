"""The quick paths: quick (flags, the checker loop, verification, STATE.md), fast and quick-batch (DAG waves by Send)."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from gsd_langgraph import (
    GitWorktreeFactory,
    GSDConfig,
    GSDContext,
    HookRegistry,
    LocalWorkspace,
    PromptRegistry,
)
from gsd_langgraph.core.execute import PlanComplete
from gsd_langgraph.core.milestone import glued_model
from gsd_langgraph.core.plan import (
    CheckerResult,
    ConflictEntry,
    PlanningComplete,
    ResearchComplete,
    RevisionComplete,
    RevisionConflict,
)
from gsd_langgraph.core.quick import (
    BatchError,
    BatchItem,
    append_quick_row,
    build_fast_graph,
    build_quick_batch_graph,
    build_quick_graph,
    compute_waves,
    create_batch,
    effective_concurrency,
    load_batch,
    normalise_flags,
    parse_task_list,
    quick_id_at,
    quick_row,
)
from gsd_langgraph.core.state import Issue
from gsd_langgraph.hooks import Step
from gsd_langgraph.testing import (
    ScriptedChatModel,
    git_init,
    make_context,
    returns,
    run_until_interrupt,
    says,
    tool_call,
    write_file,
)

ROADMAP = "# Roadmap: Demo\n\n## Phases\n\n- [ ] **Phase 1: Foundation**\n"
STATE = "# Project State\n\n## Current Position\n\nLast activity: 2026-01-01 — started\n\n### Blockers/Concerns\n\nNone\n\n## Session Continuity\n\nLast session: x\n"
PLAN = "---\nphase: quick\nplan: '01'\nwave: 1\ndepends_on: []\nfiles_modified: [typo.txt]\nautonomous: true\n---\n\n<tasks>\n<task type=\"auto\"><name>x</name></task>\n</tasks>\n"
ID = "260101-abc"
DIR = f".planning/quick/{ID}-fix-typo"
PASS = "---\nphase: quick\nstatus: passed\nscore: 1/1\n---\n"


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout


def project(tmp_path: Path, **extra: str) -> LocalWorkspace:
    files = {
        ".planning/ROADMAP.md": ROADMAP,
        ".planning/STATE.md": STATE,
        ".planning/PROJECT.md": "# Demo\n",
        **extra,
    }
    return git_init(tmp_path / "repo", files=files)


def real_prompts() -> dict[str, str]:
    registry = PromptRegistry.default()
    return {key: registry.text(key) for key in registry.keys()}


def make(ws: LocalWorkspace, script: Mapping[str, Any] | None = None, **kw: Any) -> GSDContext:
    return make_context(ws, script or {}, prompts=real_prompts(), **kw)


def role(ctx: GSDContext, name: str) -> ScriptedChatModel:
    found = ctx.models.roles[name]
    assert isinstance(found, ScriptedChatModel)
    return found


def human(model: ScriptedChatModel, call: int = 0) -> str:
    return str(next(m for m in model.calls[call] if isinstance(m, HumanMessage)).content)


def system(model: ScriptedChatModel, call: int = 0) -> str:
    first = model.calls[call][0]
    assert isinstance(first, SystemMessage)
    return str(first.content)


def issues(*severities: str) -> CheckerResult:
    return CheckerResult(
        marker="## ISSUES FOUND",
        issues=[
            Issue(severity=s, dimension="scope", description=f"{s} problem", required_property="p")
            for s in severities
        ],  # type: ignore[arg-type]
    )


PASSED = CheckerResult(marker="## VERIFICATION PASSED")


def plan_turns() -> list[Any]:
    return [write_file(f"{DIR}/{ID}-PLAN.md", PLAN), returns(PlanningComplete(body="planned"))]


def executor_turns() -> list[Any]:
    return [
        tool_call(
            "Bash",
            command=f"echo x > typo.txt && git add typo.txt && git commit -q -m 'fix(quick-{ID}): typo'",
        ),
        write_file(f"{DIR}/{ID}-SUMMARY.md", "---\nstatus: complete\n---\n\n# Summary\n"),
        returns(PlanComplete(plan=ID, summary="done")),
    ]


def verifier_turns(status: str = "passed") -> list[Any]:
    return [write_file(f"{DIR}/{ID}-VERIFICATION.md", PASS.replace("passed", status)), says("verified")]


def graph() -> Any:
    return build_quick_graph(checkpointer=InMemorySaver())


INPUT = {"description": "Fix typo", "quick_id": ID}


# -- quick ----------------------------------------------------------------------------------------------
async def test_the_default_path_plans_executes_records_and_commits(tmp_path: Path) -> None:
    ctx = make(project(tmp_path), {"gsd-planner": plan_turns(), "gsd-executor": executor_turns()})
    run = await run_until_interrupt(graph(), INPUT, ctx)
    out = run.output
    assert (out["status"], out["quick_id"], out["quick_dir"]) == ("complete", ID, DIR)
    assert run.question_ids == [] and not {"gsd-plan-checker", "gsd-verifier", "gsd-phase-researcher"} & set(
        ctx.models.roles
    )
    state = (tmp_path / "repo/.planning/STATE.md").read_text()
    assert (
        "### Quick Tasks Completed" in state
        and f"| {ID} | Fix typo |" in state
        and f"[{ID}-fix-typo](./quick/{ID}-fix-typo/)" in state
    )
    assert "| # | Description | Date | Commit | Directory |" in state  # no Status column without validate
    assert f"Completed quick task {ID}: Fix typo" in state
    assert f"docs(quick-{ID}): Fix typo" in git(tmp_path / "repo", "log", "--format=%s")
    planner = human(role(ctx, "gsd-planner"))
    assert "**Mode:** quick\n" in planner and "Create a SINGLE plan with 1-3 focused tasks" in planner
    assert "Target ~30% context usage" in planner and "No research phase" in planner
    assert f"Write plan to: {DIR}/{ID}-PLAN.md" in planner
    executor = human(role(ctx, "gsd-executor"))
    assert f"Execute quick task {ID}." in executor and "<sequential_execution>" in executor
    assert (
        "worktree_branch_check" not in executor and "`git add`" in executor
    )  # escapes of the JS string removed


async def test_validate_runs_the_checker_loop_and_the_verifier(tmp_path: Path) -> None:
    script = {
        "gsd-planner": [
            *plan_turns(),
            write_file(f"{DIR}/{ID}-PLAN.md", PLAN + "\n"),
            returns(RevisionComplete(body="fixed")),
        ],
        "gsd-plan-checker": [returns(issues("blocker", "info")), returns(PASSED)],
        "gsd-executor": executor_turns(),
        "gsd-verifier": verifier_turns(),
    }
    ctx = make(project(tmp_path), script)
    run = await run_until_interrupt(graph(), {**INPUT, "validate": True}, ctx)
    assert run.output["status"] == "complete" and run.output["verification_status"] == "Verified"
    checker = role(ctx, "gsd-plan-checker")
    assert len(checker.calls) >= 2 and "**Mode:** quick-full" in human(checker)
    assert "verify_command_path_probe" in human(checker) and '"status"' in human(checker)
    assert "Skip: context compliance (no CONTEXT.md)" in human(checker)
    revision = human(role(ctx, "gsd-planner"), call=len(role(ctx, "gsd-planner").calls) - 1)
    assert "<revision_context>" in human(role(ctx, "gsd-planner"), 2) and "blocker problem" in human(
        role(ctx, "gsd-planner"), 2
    )
    assert revision
    planner_first = human(role(ctx, "gsd-planner"))
    assert "**Mode:** quick-full" in planner_first and "MUST generate `must_haves`" in planner_first
    state = (tmp_path / "repo/.planning/STATE.md").read_text()
    assert "| # | Description | Date | Commit | Status | Directory |" in state and "| Verified |" in state


async def test_the_checker_loop_is_capped_at_two_runs_and_force_proceed_or_abort_is_the_persons(
    tmp_path: Path,
) -> None:
    def script() -> dict[str, Any]:
        return {
            "gsd-planner": [
                *plan_turns(),
                write_file(f"{DIR}/{ID}-PLAN.md", PLAN),
                returns(RevisionComplete(body="again")),
            ],
            "gsd-plan-checker": [returns(issues("blocker")), returns(issues("warning"))],
            "gsd-executor": executor_turns(),
            "gsd-verifier": verifier_turns(),
        }

    ctx = make(project(tmp_path / "a"), script())
    run = await run_until_interrupt(
        graph(), {**INPUT, "validate": True}, ctx, {"core.lifecycle.quick.max_iterations": "Force proceed"}
    )
    assert run.question_ids == ["core.lifecycle.quick.max_iterations"] and run.output["status"] == "complete"
    assert len(role(ctx, "gsd-plan-checker").calls) == 2  # 1 + 1 revision: never a third run

    ctx = make(project(tmp_path / "b"), script())
    run = await run_until_interrupt(
        graph(), {**INPUT, "validate": True}, ctx, {"core.lifecycle.quick.max_iterations": "Abort"}
    )
    assert run.output["status"] == "aborted" and "gsd-executor" not in {
        k for k, m in ctx.models.roles.items() if getattr(m, "calls", [])
    }


async def test_a_revision_conflict_spends_no_iteration_and_asks_which_resolution(tmp_path: Path) -> None:
    conflict = RevisionConflict(
        conflicts=[ConflictEntry(required_property="p", conflicts_with="D-01", alternatives="use B")]
    )
    script = {
        "gsd-planner": [
            *plan_turns(),
            returns(conflict),
            write_file(f"{DIR}/{ID}-PLAN.md", PLAN),
            returns(RevisionComplete(body="used the alternative")),
        ],
        "gsd-plan-checker": [returns(issues("blocker")), returns(PASSED)],
        "gsd-executor": executor_turns(),
        "gsd-verifier": verifier_turns(),
    }
    ctx = make(project(tmp_path), script)
    run = await run_until_interrupt(
        graph(),
        {**INPUT, "validate": True},
        ctx,
        {"core.lifecycle.quick.conflict": "Adopt a named alternative"},
    )
    assert run.question_ids == ["core.lifecycle.quick.conflict"] and run.output["status"] == "complete"
    assert len(role(ctx, "gsd-plan-checker").calls) == 2
    last = human(role(ctx, "gsd-planner"), 3)
    assert "Conflict resolution chosen by the person: Adopt a named alternative" in last


async def test_gaps_found_asks_and_accept_as_is_is_recorded_in_the_state_row(tmp_path: Path) -> None:
    script = {
        "gsd-planner": plan_turns(),
        "gsd-plan-checker": [returns(PASSED)],
        "gsd-executor": executor_turns(),
        "gsd-verifier": verifier_turns("gaps_found"),
    }
    ctx = make(project(tmp_path), script)
    run = await run_until_interrupt(
        graph(), {**INPUT, "validate": True}, ctx, {"core.lifecycle.quick.verify_gaps": "Accept as-is"}
    )
    assert run.question_ids == ["core.lifecycle.quick.verify_gaps"]
    assert (
        run.output["verification_status"] == "Gaps"
        and "| Gaps |" in (tmp_path / "repo/.planning/STATE.md").read_text()
    )


async def test_discuss_and_research_run_in_the_order_the_config_sets(tmp_path: Path) -> None:
    order: list[str] = []

    def first(tag: str, turn: Any) -> Any:
        def fn(_messages: list[BaseMessage]) -> AIMessage:
            order.append(tag)
            return turn

        return fn

    def script() -> dict[str, Any]:
        return {
            "gsd-phase-researcher": [
                first("research", write_file(f"{DIR}/{ID}-RESEARCH.md", "r")),
                returns(ResearchComplete(body="r")),
            ],
            "discussion-phase": [
                first("discussion", write_file(f"{DIR}/{ID}-CONTEXT.md", "<decisions>x</decisions>")),
                returns(
                    glued_model(
                        PromptRegistry.default(),
                        "QuickDiscussionDone",
                        "result_quick_discussion",
                        ("written", "skipped"),
                    )(outcome="written")
                ),
            ],
            "gsd-planner": plan_turns(),
            "gsd-executor": executor_turns(),
        }

    for before, expected in ((False, ["discussion", "research"]), (True, ["research", "discussion"])):
        order.clear()
        config = GSDConfig.from_mapping({"workflow": {"research_before_questions": before}})
        ctx = make(project(tmp_path / str(before)), script(), config=config)
        run = await run_until_interrupt(graph(), {**INPUT, "discuss": True, "research": True}, ctx)
        assert run.output["status"] == "complete" and order == expected
        planner = human(role(ctx, "gsd-planner"))
        assert (
            f"{DIR}/{ID}-CONTEXT.md (User decisions" in planner
            and f"{DIR}/{ID}-RESEARCH.md (Research findings" in planner
        )
        assert "Research findings are available" in planner
        assert "Step 4.5: Discussion phase" in system(role(ctx, "discussion-phase"))


async def test_full_mode_reviews_the_executors_files_only_when_the_capability_is_active(
    tmp_path: Path,
) -> None:
    async def noop(_hook_input: Any, _runtime: Any) -> None:
        return None

    def script() -> dict[str, Any]:
        return {
            "gsd-phase-researcher": [
                write_file(f"{DIR}/{ID}-RESEARCH.md", "r"),
                returns(ResearchComplete(body="r")),
            ],
            "discussion-phase": [
                write_file(f"{DIR}/{ID}-CONTEXT.md", "x"),
                returns(
                    glued_model(
                        PromptRegistry.default(),
                        "QuickDiscussionDone",
                        "result_quick_discussion",
                        ("written", "skipped"),
                    )(outcome="written")
                ),
            ],
            "gsd-planner": plan_turns(),
            "gsd-plan-checker": [returns(PASSED)],
            "gsd-executor": executor_turns(),
            "gsd-code-reviewer": [says("reviewed")],
            "gsd-verifier": verifier_turns(),
        }

    ctx = make(project(tmp_path / "off"), script())
    await run_until_interrupt(graph(), {**INPUT, "full": True}, ctx)
    assert not role(ctx, "gsd-code-reviewer").calls  # "Code review skipped (code-review capability inactive)"

    hooks = HookRegistry.empty().register(
        "execute:post", Step(name="code-review", run=noop, capability="code-review")
    )
    ctx = make(project(tmp_path / "on"), script(), hooks=hooks)
    run = await run_until_interrupt(graph(), {**INPUT, "full": True}, ctx)
    assert run.output["status"] == "complete"
    reviewer = human(role(ctx, "gsd-code-reviewer"))
    assert (
        "Files: typo.txt" in reviewer
        and f"Output: {DIR}/{ID}-REVIEW.md" in reviewer
        and "Depth: quick" in reviewer
    )


async def test_quick_needs_a_roadmap_and_asks_for_a_missing_description(tmp_path: Path) -> None:
    ws = git_init(tmp_path / "bare", files={"README.md": "x"})
    run = await run_until_interrupt(graph(), INPUT, make(ws))
    assert (
        run.output["status"] == "blocked"
        and "requires an active project with ROADMAP.md" in run.output["blocked"].message
    )

    ctx = make(project(tmp_path), {"gsd-planner": plan_turns(), "gsd-executor": executor_turns()})
    run = await run_until_interrupt(
        graph(), {"quick_id": ID}, ctx, {"core.lifecycle.quick.description": "Fix typo"}
    )
    assert run.question_ids == ["core.lifecycle.quick.description"] and run.output["status"] == "complete"


async def test_an_executor_checkpoint_ends_the_task_as_checkpoint(tmp_path: Path) -> None:
    from gsd_langgraph.core.execute import CheckpointReached

    ctx = make(
        project(tmp_path),
        {
            "gsd-planner": plan_turns(),
            "gsd-executor": [returns(CheckpointReached(awaiting="approve the change"))],
        },
    )
    run = await run_until_interrupt(graph(), INPUT, ctx)
    assert run.output["status"] == "checkpoint" and "approve the change" in run.output["blocked"].message


# -- pure helpers ---------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("flags", "expect"),
    [
        ({"full": True}, (True, True, True, True)),
        ({"discuss": True, "research": True, "validate": True}, (True, True, True, True)),
        ({"validate": True}, (False, False, False, True)),
        ({"discuss": True, "research": True}, (False, True, True, False)),
        ({}, (False, False, False, False)),
    ],
)
def test_flags_normalise_as_step_one_says(
    flags: dict[str, bool], expect: tuple[bool, bool, bool, bool]
) -> None:
    out = normalise_flags(flags)
    assert (out["full_mode"], out["discuss_mode"], out["research_mode"], out["validate_mode"]) == expect


def test_ids_rows_and_the_state_table() -> None:
    assert (
        quick_id_at(datetime(2026, 1, 1, 0, 0, 6, tzinfo=UTC)) == "260101-003"
        and quick_id_at(datetime(2026, 1, 1, tzinfo=UTC), 36) == "260101-010"
    )
    row = quick_row("260101-abc", "x", "a | b\nc", "2026-01-01", "abc123", None)
    assert row == "| 260101-abc | a \\| b c | 2026-01-01 | abc123 | [260101-abc-x](./quick/260101-abc-x/) |"
    state = append_quick_row("# S\n\n### Blockers/Concerns\n\nNone\n\n## Next\n", row, False)
    assert state.index("### Quick Tasks Completed") < state.index("## Next") and state.count(row) == 1
    twice = append_quick_row(state, row.replace("abc", "abd"), False)
    assert twice.count("| 260101-ab") == 2 and twice.index("abd") > twice.index("abc")


def test_a_task_list_needs_two_items_and_the_waves_follow_dependencies_and_files() -> None:
    assert parse_task_list("- one\n2. two\n* three\nprose") == ["one", "two", "three"]
    with pytest.raises(BatchError, match="at least 2"):
        parse_task_list("- only one")
    a, b, c, d = (BatchItem(quick_id=q, description=q) for q in "abcd")
    a.planned_files, b.planned_files, c.planned_files, d.planned_files = ["x"], ["x"], ["y"], ["z"]
    c.depends_on = ["a"]
    assert compute_waves([a, b, c, d]) == [
        ["a", "d"],
        ["b"],
        ["c"],
    ]  # layer 0 split by the shared file; c after a
    d.depends_on = ["d"]
    with pytest.raises(BatchError, match="not another item"):
        compute_waves([a, d])
    a.depends_on, c.depends_on = ["c"], ["a"]
    with pytest.raises(BatchError, match="cycle"):
        compute_waves([a, c])


def test_effective_concurrency() -> None:
    assert effective_concurrency("auto", 3, mutating=False, parallel=True) == 3
    assert effective_concurrency(2, 3, mutating=True, parallel=True) == 2
    assert (
        effective_concurrency(8, 3, mutating=True, parallel=False) == 1
    )  # isolation none forces a mutating wave to 1
    assert effective_concurrency(8, 3, mutating=False, parallel=False) == 3  # a research wave is unaffected


async def test_a_batch_is_created_on_disk_and_a_diverged_base_is_refused(tmp_path: Path) -> None:
    ws = project(tmp_path)
    manifest = await create_batch(ws, ["one", "two"], now=datetime(2026, 1, 1, tzinfo=UTC))
    assert [i.quick_id for i in manifest.items] == [
        "260101-000",
        "260101-001",
    ] and manifest.batch_id == "batch-260101-000"
    assert (await load_batch(ws, manifest.batch_id)).items[1].description == "two"
    with pytest.raises(BatchError, match="unknown batch id"):
        await load_batch(ws, "batch-nope")
    manifest.base_revision = "0" * 40
    await ws.write_text(manifest.path(), manifest.model_dump_json())
    with pytest.raises(BatchError, match="diverged"):
        await load_batch(ws, manifest.batch_id)


# -- fast -----------------------------------------------------------------------------------------------
def fast_done(outcome: str) -> Any:
    return returns(
        glued_model(PromptRegistry.default(), "FastDone", "result_fast", ("done", "redirected"))(
            outcome=outcome
        )
    )


async def test_fast_does_the_task_inline_in_one_role(tmp_path: Path) -> None:
    ctx = make(project(tmp_path), {"fast": [fast_done("done")]})
    run = await run_until_interrupt(
        build_fast_graph(checkpointer=InMemorySaver()), {"task": "Fix the typo"}, ctx
    )
    assert run.output == {"status": "done", "task": "Fix the typo"} and run.question_ids == []
    model = role(ctx, "fast")
    assert "Execute a trivial task inline without subagent overhead" in system(
        model
    ) and "NEVER spawn a Task/subagent" in system(model)
    assert "<arguments>Fix the typo</arguments>" in human(model) and "TASK: Fix the typo" in human(model)
    assert "<execution_context>" not in human(model)  # the workflow is the system prompt

    ctx = make(project(tmp_path / "2"), {"fast": [fast_done("redirected")]})
    run = await run_until_interrupt(
        build_fast_graph(checkpointer=InMemorySaver()),
        {},
        ctx,
        {"core.lifecycle.fast.task": "Rewrite everything"},
    )
    assert run.question_ids == ["core.lifecycle.fast.task"] and run.output["status"] == "redirected"


# -- quick batch ----------------------------------------------------------------------------------------
def last_human(messages: list[BaseMessage]) -> str:
    return str(next(m for m in messages if isinstance(m, HumanMessage)).content)


def after_tool(messages: list[BaseMessage]) -> bool:
    return any(isinstance(m, ToolMessage) for m in messages)


class Trace:
    """What the leaves did, in order, with their calls interleaved as the graph runs them."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.ids: dict[str, str] = {}


def batch_script(
    trace: Trace, *, depends: Mapping[str, str], files: Mapping[str, str], count: int = 12
) -> dict[str, Any]:
    """Scripted leaves that read their item from the prompt: each writes its file, then returns its result."""

    def catalog(text: str) -> dict[str, str]:
        return {m.group(2): m.group(1) for m in re.finditer(r"\| (\d{6}-\w{3}) \| ([^|]+?) \|", text)}

    def planner(messages: list[BaseMessage]) -> AIMessage:
        text = last_human(messages)
        qid = re.search(r"Item quick id:\*\*\s*(\S+)", text).group(1)  # type: ignore[union-attr]
        directory = re.search(r"Output directory:\*\*\s*(\S+)", text).group(1)  # type: ignore[union-attr]
        by_desc = catalog(text)
        desc = next(d for d, q in by_desc.items() if q == qid)
        trace.ids[desc] = qid
        if not after_tool(messages):
            dep = [by_desc[depends[desc]]] if desc in depends else []
            body = f"---\nphase: quick\nplan: '01'\ndepends_on: {json.dumps(dep)}\nfiles_modified: [{files[desc]}]\n---\n\n<tasks></tasks>\n"
            return write_file(f"{directory}/{qid}-PLAN.md", body)
        trace.events.append(f"plan:{desc}")
        return returns(PlanningComplete(body="ok"))

    def executor(messages: list[BaseMessage]) -> AIMessage:
        text = last_human(messages)
        qid = re.search(r"Execute quick-batch item (\S+?)\.", text).group(1)  # type: ignore[union-attr]
        directory = re.search(r"- (\S+)/\S+-PLAN\.md", text).group(1)  # type: ignore[union-attr]
        desc = next(d for d, q in trace.ids.items() if q == qid)
        if not after_tool(messages):
            trace.events.append(f"exec:{desc}")
            return write_file(f"{directory}/{qid}-SUMMARY.md", "---\nstatus: complete\n---\n\n# Summary\n")
        return returns(PlanComplete(plan=qid, summary="done"))

    return {"gsd-planner": [planner] * count, "gsd-executor": [executor] * count}


async def test_a_batch_plans_by_layer_and_executes_by_wave_with_workspace_keys(tmp_path: Path) -> None:
    ws = project(tmp_path)
    trace = Trace()
    ctx = make(
        ws,
        batch_script(
            trace, depends={"third": "first"}, files={"first": "a.py", "second": "b.py", "third": "c.py"}
        ),
    )
    run = await run_until_interrupt(
        build_quick_batch_graph(checkpointer=InMemorySaver()), {"tasks": "- first\n- second\n- third"}, ctx
    )
    out = run.output
    assert out["status"] == "complete" and out["batch_id"].startswith("batch-")
    by_desc = {i["description"]: i for i in out["items"]}
    assert {i["status"] for i in out["items"]} == {"complete"}
    assert (by_desc["first"]["wave"], by_desc["second"]["wave"], by_desc["third"]["wave"]) == (0, 0, 1)
    assert trace.events.index("exec:first") < trace.events.index(
        "exec:third"
    )  # a dependency runs in an earlier wave
    assert max(trace.events.index(f"plan:{d}") for d in by_desc) < min(
        trace.events.index(f"exec:{d}") for d in by_desc
    )
    manifest = json.loads(
        (tmp_path / "repo/.planning/quick-batches" / out["batch_id"] / "BATCH.json").read_text()
    )
    assert [i["status"] for i in manifest["items"]] == ["complete"] * 3 and manifest["items"][2][
        "depends_on"
    ] == [manifest["items"][0]["quick_id"]]
    state = (tmp_path / "repo/.planning/STATE.md").read_text()
    assert state.count("[26") == 3 and "Completed quick task" in state
    prompt = human(role(ctx, "gsd-planner"))
    assert (
        "DATA_START" in prompt
        and "Create a SINGLE plan with 1-3 focused tasks for THIS item only" in prompt
        and "| first |" in prompt
    )
    executor_prompt = human(role(ctx, "gsd-executor"))
    assert "NEVER invoke /gsd:quick" in executor_prompt and "SUBMODULE_PATHS=" in executor_prompt


async def test_batch_items_run_in_isolated_workspaces_by_key_and_merge_in_wave_order(tmp_path: Path) -> None:
    ws = project(tmp_path)
    factory = GitWorktreeFactory()
    isolated: list[str] = []
    integrated: list[list[str]] = []
    isolate, integrate = factory.isolate, factory.integrate

    async def spy_isolate(base: Any, key: str) -> Any:
        isolated.append(key)
        return await isolate(base, key)

    async def spy_integrate(base: Any, keys: Sequence[str]) -> Any:
        integrated.append(list(keys))
        return await integrate(base, keys)

    factory.isolate, factory.integrate = spy_isolate, spy_integrate  # type: ignore[method-assign]
    trace = Trace()
    planner = batch_script(trace, depends={"beta": "alpha"}, files={"alpha": "a.py", "beta": "b.py"})[
        "gsd-planner"
    ]

    def executor(messages: list[BaseMessage]) -> AIMessage:
        text = last_human(messages)
        qid = re.search(r"Execute quick-batch item (\S+?)\.", text).group(1)  # type: ignore[union-attr]
        directory = re.search(r"- (\S+)/\S+-PLAN\.md", text).group(1)  # type: ignore[union-attr]
        done_tools = sum(isinstance(m, ToolMessage) for m in messages)
        if done_tools == 0:
            return write_file(f"{directory}/{qid}-SUMMARY.md", "---\nstatus: complete\n---\n")
        if done_tools == 1:
            return tool_call(
                "Bash",
                command=f"echo {qid} > {qid}.txt && git add {qid}.txt && git commit -q -m 'feat(quick-{qid}): item'",
            )
        return returns(PlanComplete(plan=qid, summary="done"))

    ctx = make(ws, {"gsd-planner": planner, "gsd-executor": [executor] * 12}, workspaces=factory)
    run = await run_until_interrupt(
        build_quick_batch_graph(checkpointer=InMemorySaver()), {"tasks": ["alpha", "beta"]}, ctx
    )
    assert run.output["status"] == "complete"
    ids = [i["quick_id"] for i in run.output["items"]]
    assert sorted(set(isolated)) == sorted(ids)  # one isolation per item, by key: a Send carries only the key
    assert integrated == [[ids[0]], [ids[1]]]  # each wave integrated in its order, the dependent one later
    for qid in ids:  # the commits reached the base through integrate, and the SUMMARY through the coordinator
        assert (tmp_path / "repo" / f"{qid}.txt").exists()
        assert list((tmp_path / "repo/.planning/quick").glob(f"{qid}-*/{qid}-SUMMARY.md"))
