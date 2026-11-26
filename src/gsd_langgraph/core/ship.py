"""The ship stage of the gsd-core edition (graph 16, ``build_ship_graph``): from a verified phase to a pull request.

Upstream's ``ship.md`` bridges local completion to a merged PR.  Its steps, in order:

1. ``init`` and ``preflight`` (code): the verification status through its one owner, the roadmap's record of the
   phase, a clean working tree, the branch, the remote;
2. the ``ship:pre`` hook point (capability gates and steps: the security threats, broken windows ...);
3. ``pr_body`` (a session-model role, the carried ``generate_pr_body`` step): the title and the body of the
   pull request from the planning artifacts;
4. ``push_and_open`` (code, :class:`~gsd_langgraph.workspace.protocol.ShipWorkspace`): push the branch and open
   the pull request;
5. ``external_review`` (``workflow.code_review_command``) and the review question (Skip review / Self-review /
   Request review);
6. ``track_shipping`` (STATE.md, its commit and push) and the ``ship:post`` hook point.

A workspace that is not a :class:`ShipWorkspace` cannot push or open a pull request: the graph then ends with
status ``skipped``, after the body is written, and the output carries ``pr_body`` and ``title`` so that the caller
opens the pull request itself.  Opening a pull request is the one step that cannot be repeated, so a crash
between ``open_pull_request`` and its checkpoint repeats the call: a :class:`ShipWorkspace` should answer a
second call for the same head with the existing pull request's URL.

Departures from the original, each recorded here: the polling of the pull request's merge state with
``sleep`` (upstream's recovery from a ``[ci skip]`` wedge, #2783) is one check without a wait, since the package
keeps no sleeps; the offer to create a branch when the branch is protected is a warning on the custom stream.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from gsd_langgraph.agents import AgentLimitReached, AgentSpec
from gsd_langgraph.context import GSDContext
from gsd_langgraph.core.milestone import (
    ORCHESTRATOR,
    Overrides,
    add_any,
    glued_model,
    question,
    quote_args,
    render_inputs,
    run_command,
)
from gsd_langgraph.core.nodes import add_code_node, add_hook_point, agent_node, ask_node, emit, replaceable
from gsd_langgraph.core.state import PhaseRef, StageState
from gsd_langgraph.hooks import BlockedInfo
from gsd_langgraph.interaction import Answer, Question
from gsd_langgraph.planning import PlanningTree, analyze_roadmap
from gsd_langgraph.planning.phase import find_phase
from gsd_langgraph.planning.phase_id import phase_key
from gsd_langgraph.planning.roadmap import phase_display_name
from gsd_langgraph.planning.state import state_replace_field_with_fallback
from gsd_langgraph.planning.verification import VerificationStatusError, read_verification_status
from gsd_langgraph.workspace.protocol import GitWorkspace, ShipWorkspace, WorkspaceError

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

_Q = "core.lifecycle"
_PR_NUMBER = re.compile(r"/pull/(\d+)")
_DEFAULT_PROTECTED = ("main", "master", "develop", "trunk", "next")


class ShipInput(TypedDict, total=False):
    """Input of :func:`build_ship_graph`."""

    phase: str | int | PhaseRef
    draft: bool
    """Open the pull request as a draft (upstream's ``--draft``)."""


class ShipOutput(TypedDict, total=False):
    """Output of :func:`build_ship_graph`."""

    status: Literal["shipped", "skipped", "blocked"]
    pr_url: str | None
    pr_body: str | None
    title: str | None
    branch: str | None
    base_branch: str | None
    review: str | None
    """``approved``, ``revise``, ``invalid`` or ``failed`` when an external review command ran."""
    blocked: BlockedInfo | None


class ShipState(StageState, total=False):
    """State of :func:`build_ship_graph`."""

    draft: bool
    facts: dict[str, Any]
    pr_result: Any
    pr_body: str | None
    title: str | None
    pr_url: str | None
    review: str | None
    review_choice: str
    _reviewer: str
    status: str
    branch: str | None
    base_branch: str | None


async def _git_text(ctx: GSDContext, command: str) -> str:
    if not isinstance(ctx.workspace, GitWorkspace):
        return ""
    code, out = await run_command(ctx.workspace, command)
    return out if code == 0 else ""


def _blocked(code: str, message: str, **data: Any) -> dict[str, Any]:
    return {
        "status": "blocked",
        "blocked": BlockedInfo(message=f"{code}: {message}", data={"code": code, **data}),
    }


async def init_ship(state: ShipState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step ``initialize``: the phase, the current branch and the base branch for PRs and merges."""
    ctx = runtime.context
    tree = PlanningTree(ctx.workspace)
    number = state["phase"].number if isinstance(state["phase"], PhaseRef) else str(state["phase"])
    info = await find_phase(tree, number)
    if not info.found or info.directory is None:
        return _blocked("PHASE_NOT_FOUND", f"Phase {number} not found")
    config = await ctx.gsd_config()
    roadmap = await tree.read_planning("ROADMAP.md")
    name = phase_display_name(roadmap, number) or (info.phase_slug or "").replace("-", " ").title()
    branch = (await _git_text(ctx, "git branch --show-current")).strip() or None
    base = config.git.base_branch
    if not base:
        head = (await _git_text(ctx, "git symbolic-ref --quiet --short refs/remotes/origin/HEAD")).strip()
        base = head.removeprefix("origin/") if head else "main"
    padded = (info.phase_name or "").split("-", 1)[0] or number
    facts = {
        "phase_number": number,
        "phase_name": name,
        "phase_dir": info.directory,
        "padded_phase": padded,
        "commit_docs": config.effective_commit_docs,
        "branching_strategy": str(config.git.branching_strategy),
    }
    return {"facts": facts, "branch": branch, "base_branch": base, "title": f"Phase {number}: {name}"}


async def preflight(state: ShipState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step ``preflight_checks``: verification, the roadmap's record, a clean tree, the branch, the remote."""
    ctx = runtime.context
    tree = PlanningTree(ctx.workspace)
    facts = state["facts"]
    number = facts["phase_number"]
    try:
        read = await read_verification_status(tree, facts["phase_dir"], phase_number=number)
    except VerificationStatusError as error:
        return _blocked(
            "VERIFICATION_STATUS_REFUSED", f"verification.status refused this phase's report: {error}"
        )
    if read.status != "passed":
        return _blocked(
            "PHASE_VERIFICATION_INCOMPLETE",
            f"{read.next_action}" + (f"\nNext: {read.next_command}" if read.next_command else ""),
            status=read.status,
        )
    analysis = await analyze_roadmap(tree)
    if (
        analysis.error != "ROADMAP.md not found"
    ):  # a missing ROADMAP.md skips the check; fail closed otherwise
        record = analysis.roadmap_record
        if record is None:
            return _blocked(
                "ROADMAP_TABLE_UNREADABLE",
                "the ROADMAP.md progress table does not parse (e.g. a row with the wrong cell count); fix it, then re-run /gsd:ship",
            )
        key = phase_key(number)
        folded = {phase_key(k): v for k, v in record.items()}
        if key not in folded:
            return _blocked(
                "PHASE_NOT_RECORDED",
                f"ROADMAP.md has no checklist entry or progress-table row for phase {number}; add one, run /gsd:verify-work {number}, then re-run /gsd:ship",
            )
        if not folded[key]:
            return _blocked(
                "PHASE_NOT_COMPLETE",
                f"Run /gsd:verify-work {number} (completes the phase), then re-run /gsd:ship",
            )
    if isinstance(ctx.workspace, GitWorkspace):
        if (await _git_text(ctx, "git status --short")).strip():
            return _blocked("WORKING_TREE_DIRTY", "uncommitted changes exist: commit or stash first")
        config = await ctx.gsd_config()
        protected = tuple(config.git.protected_branches or (state.get("base_branch"), *_DEFAULT_PROTECTED))
        if state.get("branch") in protected:
            emit(
                runtime,
                "warning",
                stage="ship",
                message=f"Current branch '{state.get('branch')}' is a protected branch; shipping should happen from a feature branch.",
            )
        if isinstance(ctx.workspace, ShipWorkspace) and not (await _git_text(ctx, "git remote -v")).strip():
            return _blocked("NO_REMOTE", "no remote is configured: can't create a PR")
    return {}


def _pr_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    facts = state["facts"]
    return render_inputs(
        runtime.context.prompts,
        {
            "PHASE_NUMBER": facts["phase_number"],
            "phase_name": facts["phase_name"],
            "PHASE_DIR": facts["phase_dir"],
            "padded_phase": facts["padded_phase"],
            "BASE_BRANCH": state.get("base_branch"),
            "CURRENT_BRANCH": state.get("branch"),
            "Title": state.get("title"),
            "Today": datetime.now(UTC).date().isoformat(),
        },
    )


def _pr_spec(_state: Mapping[str, Any], ctx: GSDContext) -> AgentSpec:
    result = glued_model(ctx.prompts, "PrBodyDone", "result_pr_body", ("written",), body=True)
    return AgentSpec(
        role="core/workflows/ship",
        result=result,
        tools=("Read", "Bash", "Grep", "Glob", "Write"),
        into=ORCHESTRATOR,
        phase_type="completion",
    )


def _pr_update(_state: Mapping[str, Any], result: Any) -> dict[str, Any]:
    if isinstance(result, AgentLimitReached) or not getattr(result, "body", "").strip():
        return {"pr_result": result, **_blocked("PR_BODY_MISSING", "the pr_body role returned no body")}
    return {"pr_result": result, "pr_body": result.body}


async def push_and_open(state: ShipState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Steps ``push_branch`` and ``create_pr``: :meth:`ShipWorkspace.push` and ``open_pull_request``."""
    ws = runtime.context.workspace
    branch = state.get("branch")
    if not isinstance(ws, ShipWorkspace) or not branch:
        reason = (
            "the workspace cannot push or open a pull request"
            if not isinstance(ws, ShipWorkspace)
            else "no branch is checked out"
        )
        emit(
            runtime,
            "ship_skipped",
            stage="ship",
            message=f"Pull request not opened: {reason}",
            title=state.get("title"),
        )
        return {"status": "skipped"}
    try:
        await ws.push(branch)
        url = await ws.open_pull_request(
            str(state["title"]),
            str(state["pr_body"]),
            str(state["base_branch"]),
            branch,
            bool(state.get("draft")),
        )
    except WorkspaceError as error:
        return _blocked("PUSH_OR_PR_FAILED", str(error))
    emit(runtime, "pull_request", stage="ship", message=f"PR created: {url}", url=url)
    return {"pr_url": url}


async def external_review(state: ShipState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The external review sub-step: ``workflow.code_review_command`` gets the diff on stdin, with a 120 s timeout."""
    ctx = runtime.context
    config = await ctx.gsd_config()
    command = (config.workflow.code_review_command or "").strip()
    if not command or command == "null" or not isinstance(ctx.workspace, GitWorkspace):
        return {}
    base = state["base_branch"]
    stats = await _git_text(ctx, quote_args("git", "diff", "--stat", f"{base}...HEAD"))
    diff = await _git_text(ctx, quote_args("git", "diff", f"{base}...HEAD"))
    state_md = (
        await ctx.workspace.read_text(".planning/STATE.md")
        if await ctx.workspace.exists(".planning/STATE.md")
        else ""
    )
    prompt = ctx.prompts.render(
        "core/workflows/ship/review-prompt",
        {"diff_stats": stats, "state_status": "\n".join(state_md.splitlines()[:20]), "diff": diff},
    )
    path = ".planning/.ship-review-prompt.md"
    await ctx.workspace.write_text(path, prompt)
    try:
        result = await ctx.workspace.run(f"{command} < {quote_args(path)}", timeout=120)
    finally:
        await ctx.workspace.remove(path)
    if not result.ok:
        emit(
            runtime,
            "warning",
            stage="ship",
            message=f"External review command failed (exit {result.exit_code}). stderr: {result.stderr.strip()} Continuing with manual review flow...",
        )
        return {"review": "failed"}
    try:
        verdict = json.loads(result.stdout)
        review = {"APPROVED": "approved", "REVISE": "revise"}.get(str(verdict.get("verdict")), "invalid")
    except (json.JSONDecodeError, AttributeError):
        emit(
            runtime,
            "warning",
            stage="ship",
            message=f"External review returned invalid JSON. stderr: {result.stderr.strip()}",
        )
        return {"review": "invalid"}
    emit(runtime, "external_review", stage="ship", message=review, result=verdict)
    return {"review": review}


def _review_question(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Question:
    return question(runtime.context, f"{_Q}.ship.review", stage="ship")


def _after_review(state: Mapping[str, Any], qs: list[Question], answers: list[Answer]) -> dict[str, Any]:
    a = answers[0]
    for option, choice in zip(qs[0].options, ("skip", "self", "request"), strict=True):
        if a.chose(option.label):
            return {"review_choice": choice, "_reviewer": (a.text or "").strip()}
    return {"review_choice": "skip"}


async def apply_review(state: ShipState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Self-review reports the diff URL; Request review adds the reviewer the person named."""
    url = state.get("pr_url") or ""
    choice = state.get("review_choice")
    if choice == "self":
        emit(runtime, "review", stage="ship", message=f"Review the diff at {url}/files")
    elif choice == "request":
        reviewer = str(state.get("_reviewer") or "").strip()
        number = _PR_NUMBER.search(url)
        if not reviewer or not number:
            emit(
                runtime,
                "warning",
                stage="ship",
                message="Request review: name the reviewer in the answer's text",
            )
        else:
            code, out = await run_command(
                runtime.context.workspace,
                quote_args("gh", "pr", "edit", number.group(1), "--add-reviewer", reviewer),
            )
            emit(
                runtime, "review_requested" if code == 0 else "warning", stage="ship", message=out or reviewer
            )
    return {}


async def track_shipping(state: ShipState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step ``track_shipping``: the activity line in STATE.md, its commit and its push, the ``[ci skip]`` recovery."""
    ctx = runtime.context
    ws = ctx.workspace
    facts = state["facts"]
    tree = PlanningTree(ws)
    url = state.get("pr_url") or ""
    number = _PR_NUMBER.search(url)
    pr = f"#{number.group(1)}" if number else url
    state_md = await tree.read_planning("STATE.md")
    if state_md is not None:
        line = f"{datetime.now(UTC).date().isoformat()} -- Phase {facts['phase_number']} shipped as PR {pr}"
        updated = state_replace_field_with_fallback(state_md, "Last Activity", "Last activity", line)
        await tree.write(tree.path("STATE.md"), updated)
    if not facts.get("commit_docs") or not isinstance(ws, ShipWorkspace) or state_md is None:
        return {}
    branch = state.get("branch") or ""
    message = f"docs({facts['padded_phase']}): ship phase {facts['phase_number']} — PR {pr} [ci skip]"
    sha = await ws.commit(message, [".planning/STATE.md"])
    try:
        await ws.push(branch)
    except WorkspaceError as error:
        emit(
            runtime,
            "warning",
            stage="ship",
            message=f"track_shipping: ship-note push failed — it is local-only; rerun: git push origin {branch} ({error})",
        )
        return {}
    if sha and number:
        code, out = await run_command(
            ws,
            quote_args(
                "gh", "pr", "view", number.group(1), "--json", "headRefOid,mergeStateStatus,statusCheckRollup"
            ),
        )
        try:
            view = json.loads(out) if code == 0 else {}
        except json.JSONDecodeError:
            view = {}
        status = view.get("mergeStateStatus", "UNKNOWN") if view.get("headRefOid") == sha else "UNKNOWN"
        if status == "BLOCKED" and not view.get("statusCheckRollup"):
            await run_command(
                ws,
                quote_args(
                    "git",
                    "commit",
                    "--allow-empty",
                    "-m",
                    "chore: trigger CI (recover from ship-note skip-token)",
                ),
            )
            try:
                await ws.push(branch)
            except WorkspaceError as error:
                emit(
                    runtime,
                    "warning",
                    stage="ship",
                    message=f"track_shipping: recovery push failed — rerun: git push origin {branch} ({error})",
                )
        elif status == "UNKNOWN":
            emit(
                runtime,
                "warning",
                stage="ship",
                message="track_shipping: PR mergeStateStatus is UNKNOWN; PR may require manual check re-trigger.",
            )
    return {}


async def finish_ship(state: ShipState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The report: an event with what the original printed (phase, PR, branch, verification)."""
    facts = state["facts"]
    emit(
        runtime,
        "shipped",
        stage="ship",
        phase=facts["phase_number"],
        message=f"Phase {facts['phase_number']}: {facts['phase_name']} — Shipped",
        pr=state.get("pr_url"),
        branch=f"{state.get('branch')} → {state.get('base_branch')}",
    )
    return {"status": "shipped"}


def build_ship_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    overrides: Overrides | None = None,
    name: str = "gsd_ship",
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """The ship stage (``/gsd:ship``): a verified phase becomes a pull request.

    Input ``{phase, draft?}``; output ``{status, pr_url, pr_body, title, branch, base_branch, review}``.
    ``status`` is ``shipped``; ``skipped`` when the workspace is not a ``ShipWorkspace`` (the body is still
    written and returned); or ``blocked`` (the preflight failed, a blocking ``ship:pre`` gate blocked, or the
    push failed).  Flow: ``init`` → ``preflight`` → ``ship:pre`` → ``pr_body`` → ``push_and_open`` →
    ``external_review`` → ``review`` (a question) → ``track`` → ``ship:post``.  ``overrides={"pr_body": ...}``
    replaces the role that writes the body.
    """
    ov = dict(overrides or {})
    body = ov.get(
        "pr_body", agent_node(_pr_spec, _pr_task, output_key="pr_result", stage="ship", update=_pr_update)
    )

    def route(next_node: str) -> Any:
        return lambda s: (
            "blocked"
            if s.get("status") == "blocked"
            else ("done" if s.get("status") == "skipped" else next_node)
        )

    async def blocked(state: ShipState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        info = state.get("blocked")
        emit(runtime, "blocked", stage="ship", message=info.message if info else "")
        return {"status": "blocked"}

    async def skipped(state: ShipState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        return {"status": "skipped"}

    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        ShipState, context_schema=GSDContext, input_schema=ShipInput, output_schema=ShipOutput
    )
    add_code_node(builder, "init", init_ship)
    add_code_node(builder, "preflight", preflight)
    add_any(builder, "pre", lambda state: {})
    add_any(builder, "pr_body", replaceable("pr_body", body), retry_policy=None)
    add_code_node(builder, "push_and_open", push_and_open)
    add_code_node(builder, "external_review", external_review)
    add_any(builder, "review", ask_node(_review_question, then=_after_review))
    add_code_node(builder, "apply_review", apply_review)
    add_code_node(builder, "track", track_shipping)
    add_code_node(builder, "finish", finish_ship)
    add_any(builder, "blocked", blocked)
    add_any(builder, "done", skipped)
    builder.add_edge(START, "init")
    builder.add_conditional_edges("init", route("preflight"), ["preflight", "blocked", "done"])
    builder.add_conditional_edges("preflight", route("pre"), ["pre", "blocked", "done"])
    add_hook_point(builder, "ship:pre", stage="ship", source="pre", next_node="pr_body")
    builder.add_conditional_edges("pr_body", route("push_and_open"), ["push_and_open", "blocked", "done"])
    builder.add_conditional_edges(
        "push_and_open", route("external_review"), ["external_review", "blocked", "done"]
    )
    builder.add_edge("external_review", "review")
    builder.add_edge("review", "apply_review")
    builder.add_edge("apply_review", "track")
    builder.add_edge("track", "finish")
    add_hook_point(builder, "ship:post", stage="ship", source="finish", next_node=END, blocked_node=None)
    builder.add_edge("blocked", END)
    builder.add_edge("done", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


__all__ = ["ShipInput", "ShipOutput", "ShipState", "build_ship_graph"]
