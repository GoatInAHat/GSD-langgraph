"""The verify graph: the verification sequence of a phase, in the order of ``verify-phase-goal.md``.

Upstream writes the sequence once, whole and in this order (#5118), and two workflows run it: the
``verify:post`` hook dispatch with the security threats-open gate (step ``verify_post_security_gate``,
which runs before the verifier writes and fingerprints the report, so it takes no
``--after-fingerprint`` filter), the code-review gate, the ``execute:post`` gates, the gap-closure
parent artifacts, the regression gate, the verifier and the owner's status read.  Here each is a node:

``verify_init`` -> ``verify:post`` -> ``code_review_gate`` -> ``execute_post_gates`` ->
``close_parent_artifacts`` -> ``regression_run`` (-> ``regression_ask``) -> ``verifier`` ->
``read_status`` -> ``verify:verdict`` -> END

* ``verify:post`` runs every active hook of the point (the security capability's step, registered
  there by :mod:`gsd_langgraph.capabilities`, among them); a blocking gate or a halting step ends
  the graph with ``blocked`` set, before the verifier runs.  Contributions made at the point reach
  the verifier.  ``verify:pre`` is not part of this sequence: upstream dispatches it only in
  ``verify-work.md`` (the UAT graph of :mod:`gsd_langgraph.core.uat`).  The second dispatch of
  ``verify:post`` with the after-fingerprint filter (``execute-phase.md`` 3d.5) belongs to the phase
  driver (:func:`gsd_langgraph.core.flow.build_phase_graph`).
* ``code_review_gate`` runs the step hooks of ``execute:post`` (the code-review capability's step
  among them), then records the review disposition.  It is advisory: an error is reported on the
  custom stream and never blocks.  A caller replaces it with ``Step(replaces="code_review_gate")``.
* ``execute_post_gates`` runs the gate hooks of ``execute:post``.  The TDD review checkpoint is
  advisory by its manifest and becomes blocking when ``workflow.tdd_mode`` is on (the one documented
  exception of ``verify-phase-goal.md``).
* ``regression_run`` runs the tests of earlier phases (:func:`planning.gates.check_regression`); an
  aborted run (a test runner that did not exit) halts, a failing run asks upstream's three-way
  question (``core.verify.regression``).
* ``verifier`` is one ``gsd-verifier`` agent run.  ``read_status`` then reads the verdict from the
  report through :func:`planning.verification.read_verification_status`: a status outside the closed
  set ``passed | gaps_found | human_needed``, a stale report, or a read error is reported with the
  report's ``next_action`` and is never read as "no results".
* ``verify:verdict`` is the package's own point (not upstream's), run when the report has a status of
  the closed set.  Its hooks see the status (``hook_input.state["status"]``) and the report's path
  (``hook_input.paths["verification"]``).  A verdict that stops the point (a blocking gate that
  blocks, an unavailable gate or a step that halts) does not end the stage: the gaps of the verdict
  (``data["gaps"]``, in the verifier's gap schema, else one gap stating the message) are appended
  to the report's frontmatter ``gaps`` and its status becomes ``gaps_found``, so the owner's gap
  route runs.  A verdict lowers a status and never raises one.

The graph's output carries the status, the report's path, its gaps and human-verification items, and
the ``next_action`` and ``next_command`` of the verification owner.  ``Step(replaces=...)`` can replace
``code_review_gate``.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypedDict

import yaml
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.pregel import Pregel
from langgraph.runtime import Runtime

from gsd_langgraph.agents import AgentSpec, add_agent_node
from gsd_langgraph.context import GSDContext
from gsd_langgraph.core.nodes import (
    add_code_node,
    agent_node,
    ask_node,
    blocked_router,
    emit,
    hook_point,
    phase_number,
    replaceable,
)
from gsd_langgraph.core.state import PhaseRef, StageState
from gsd_langgraph.hooks import (
    BlockedInfo,
    Gate,
    GateVerdict,
    HookInput,
    HookRegistry,
    Step,
    point_router,
    run_point,
)
from gsd_langgraph.interaction import Answer, Question
from gsd_langgraph.planning.frontmatter import splice_frontmatter_field
from gsd_langgraph.planning.gates import check_regression
from gsd_langgraph.planning.phase import find_phase
from gsd_langgraph.planning.roadmap import parse_roadmap
from gsd_langgraph.planning.tree import PlanningTree
from gsd_langgraph.planning.uat import parse_gaps
from gsd_langgraph.planning.verification import (
    VERIFIER_STATUSES,
    VerificationStatusError,
    read_verification_status,
)
from gsd_langgraph.workspace.protocol import GitWorkspace, Workspace, WorkspaceError

VERIFIER_ROLE = "core/agents/gsd-verifier"
VERDICT_POINT = "verify:verdict"
GAP_STATUSES = ("failed", "partial")
"""The ``status`` of a gap in the verifier's gap schema (``gsd-verifier.md``, step 10)."""
VERIFIER_PROMPT = "core/workflows/execute-phase/steps/verify-phase-goal/verifier"
_FM_RE = re.compile(r"\A﻿?---\r?\n(.*?)\r?\n---", re.S)

Disposition = Callable[[Workspace, str, str], Awaitable[Any]]
"""``(workspace, phase_dir, phase_number) -> path | object with .path | None``: writes ``NN-REVIEW-DISPOSITION.md``."""
"""``(tree, phase_dir, phase_number) -> path`` of the written ``NN-REVIEW-DISPOSITION.md`` (or ``None``)."""


class VerifyInput(TypedDict, total=False):
    """Input of :func:`build_verify_graph`: the phase (a :class:`PhaseRef`, a mapping or its number)."""

    phase: PhaseRef | Mapping[str, Any] | str
    re_verification: bool


class VerifyOutput(TypedDict, total=False):
    """Output of :func:`build_verify_graph`.

    ``status`` is ``passed``, ``gaps_found`` or ``human_needed`` when the verifier's report says so;
    otherwise the owner's other states (``stale``, ``missing``, ``unparseable``,
    ``phase_dir_not_found``), ``invalid`` (a status outside the closed set) or ``blocked`` (a gate or
    a halting step stopped the sequence before the verifier).  ``next_action`` and ``next_command``
    are the verification owner's; ``blocked`` is set when the sequence was stopped.
    """

    status: str
    verification_path: str | None
    gaps: list[dict[str, Any]]
    human_items: list[dict[str, Any]]
    next_action: str
    next_command: str
    route: str
    blocked: BlockedInfo | None


class VerifyState(StageState, total=False):
    """State of the verify graph."""

    re_verification: bool
    phase_dir: str
    phase_number: str
    phase_goal: str
    phase_req_ids: list[str]
    requirements_path: str
    status: str
    verification_path: str | None
    gaps: list[dict[str, Any]]
    human_items: list[dict[str, Any]]
    next_action: str
    next_command: str
    route: str
    code_review: dict[str, Any]
    regression: dict[str, Any]
    verifier_result: Any


@dataclass(frozen=True)
class VerifyOverrides:
    """Replaceable parts of the verify graph.

    ``verifier`` replaces the ``gsd-verifier`` agent (an :class:`AgentSpec`, or a compiled graph that
    receives ``{"phase", "phase_dir", "task"}`` and must write the report).  ``disposition`` replaces
    the writer of ``NN-REVIEW-DISPOSITION.md`` (default: ``core.review.record_disposition`` when the
    review stage provides it).
    """

    verifier: AgentSpec | Pregel[Any, Any, Any, Any] | None = None
    disposition: Disposition | None = None


# -- shared helpers (also used by the UAT and debug graphs) -----------------------------------------
def frontmatter_yaml(text: str | None) -> dict[str, Any]:
    """The YAML of a document's frontmatter as plain data (lists of mappings stay mappings); ``{}`` when absent or invalid."""
    if not text:
        return {}
    match = _FM_RE.match(text)
    if not match:
        return {}
    try:
        data = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        return {}
    return data if isinstance(data, dict) else {}


def tree_of(runtime: Runtime[GSDContext]) -> PlanningTree:
    """The planning tree of the run's workspace."""
    return PlanningTree(runtime.context.workspace)


async def commit_paths(
    runtime: Runtime[GSDContext], message: str, paths: Sequence[str], *, stage: str = ""
) -> str | None:
    """Commit ``paths`` through ``GitWorkspace.commit`` when ``commit_docs`` holds and the workspace has git.

    Returns the commit id, or ``None`` when nothing was committed (an event says why).  Idempotent:
    with nothing to commit it records no commit.
    """
    ctx = runtime.context
    if not (await ctx.gsd_config()).effective_commit_docs:
        emit(runtime, "commit_skipped", stage=stage, message="commit_docs is false", paths=list(paths))
        return None
    workspace = ctx.workspace
    if not isinstance(workspace, GitWorkspace):
        emit(runtime, "commit_skipped", stage=stage, message="the workspace has no git", paths=list(paths))
        return None
    existing = [p for p in paths if await workspace.exists(p)]
    if not existing:
        return None
    try:
        await workspace.head()
    except WorkspaceError:  # a local workspace outside a repository: nothing to commit to
        emit(
            runtime,
            "commit_skipped",
            stage=stage,
            message="the workspace is not a git repository",
            paths=existing,
        )
        return None
    sha = await workspace.commit(message, existing)
    emit(runtime, "commit", stage=stage, message=message, sha=sha, paths=existing)
    return sha


def add_point(
    builder: StateGraph[Any, Any, Any, Any],
    point: str,
    *,
    stage: str,
    source: str,
    next_node: str,
    halt_node: str = "halt",
    paths: Callable[[Mapping[str, Any]], Mapping[str, str]] | None = None,
) -> str:
    """Wire a loop point after ``source``: an empty point costs no superstep and a state already blocked goes to ``halt_node``.

    Like :func:`gsd_langgraph.core.nodes.add_hook_point`, but the router checks ``blocked`` first,
    because the node before the point may itself have stopped the stage.  Returns the hook node's name.
    """
    node_name = f"hooks_{point.replace(':', '_')}"
    hook_node: Any = hook_point(point, stage=stage, paths=paths)
    builder.add_node(node_name, hook_node)
    router = point_router(point, node_name, next_node)

    async def route(state: Mapping[str, Any]) -> str:
        if state.get("blocked") is not None:
            return halt_node
        return await router(state)

    route.__name__ = f"route_{point.replace(':', '_')}"
    builder.add_conditional_edges(source, route, [node_name, next_node, halt_node])
    builder.add_conditional_edges(node_name, blocked_router(next_node, halt_node), [next_node, halt_node])
    return node_name


def _glue(runtime: Runtime[GSDContext], key: str) -> str:
    return str(runtime.context.prompts.data("glue/verify")[key]["text"])


def _paths(state: Mapping[str, Any]) -> dict[str, str]:
    out = {"phase_dir": str(state.get("phase_dir") or "")}
    if state.get("phase_number"):
        out["phase"] = str(state["phase_number"])
    return out


# -- nodes --------------------------------------------------------------------------------------------
async def verify_init(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Resolve the phase: its directory and number, its goal and requirement ids (the inputs of the step)."""
    tree = tree_of(runtime)
    number = phase_number(state)
    ref = state.get("phase")
    directory = (
        ref.dir if isinstance(ref, PhaseRef) else (ref.get("dir") if isinstance(ref, Mapping) else None)
    )
    info = await find_phase(tree, number) if number else None
    if directory and await tree.files(str(directory)):
        found_dir = str(directory).rstrip("/")
        token = number or ""
        name = ref.name if isinstance(ref, PhaseRef) else ""
    elif info is not None and info.found and info.directory:
        found_dir = info.directory
        token = info.phase_number or number or ""
        name = info.phase_name or ""
    else:
        message = (
            f"Usage error: phase directory not found for phase {number}" if number else "no phase was given"
        )
        return {
            "status": "phase_dir_not_found",
            "next_action": message,
            "blocked": BlockedInfo(hook="verify_init", message=message),
        }
    roadmap_text = await tree.read_planning("ROADMAP.md")
    goal = ""
    requirements: list[str] = []
    if roadmap_text:
        parsed = parse_roadmap(roadmap_text)
        roadmap_phase = parsed.phase(token) or parsed.phase(number or "")
        if roadmap_phase is not None:
            goal = roadmap_phase.goal or ""
            requirements = list(roadmap_phase.requirements)
    return {
        "phase": PhaseRef(number=token, name=name, dir=found_dir),
        "phase_dir": found_dir,
        "phase_number": token,
        "phase_goal": goal,
        "phase_req_ids": requirements,
        "requirements_path": tree.path("REQUIREMENTS.md"),
    }


def _context_with(runtime: Runtime[GSDContext], hooks: HookRegistry) -> Runtime[GSDContext]:
    return dataclasses.replace(runtime, context=runtime.context.evolve(hooks=hooks))


def _hook_input(point: str, state: Mapping[str, Any], config: Any) -> HookInput:
    return HookInput(
        point=point,
        stage="verify",
        phase=phase_number(state),
        paths=_paths(state),
        state=dict(state),
        config=config,
    )


async def _default_disposition() -> Disposition | None:
    try:
        from gsd_langgraph.core import review
    except ImportError:
        return None
    fn = getattr(review, "record_disposition", None)
    return fn if callable(fn) else None


def build_code_review_gate(
    overrides: VerifyOverrides | None = None,
) -> Callable[..., Awaitable[dict[str, Any]]]:
    """The code-review gate node: advisory, and replaceable through ``Step(replaces="code_review_gate")``."""

    async def code_review_gate(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
        ctx = runtime.context
        config = await ctx.gsd_config()
        steps = [h for h in ctx.hooks.active("execute:post", config) if isinstance(h, Step)]
        if not steps:
            emit(
                runtime,
                "code_review_skipped",
                stage="verify",
                message="Code review skipped (code-review capability inactive)",
            )
            return {"code_review": {"ran": False, "reports": []}}
        registry = HookRegistry([("execute:post", s) for s in steps])
        try:
            result = await run_point(
                "execute:post", _hook_input("execute:post", state, config), _context_with(runtime, registry)
            )
        except Exception as error:  # review failures must never block execution
            emit(
                runtime,
                "code_review_error",
                stage="verify",
                message=f"Code review encountered an error (non-blocking): {error}",
            )
            return {"code_review": {"ran": False, "reports": [], "error": str(error)}}
        reviewed = any(r.outcome == "ran" and r.capability == "code-review" for r in result.reports)
        disposition_path: str | None = None
        if reviewed:
            writer = (overrides.disposition if overrides else None) or await _default_disposition()
            if writer is not None:
                try:
                    outcome = await writer(
                        runtime.context.workspace,
                        str(state.get("phase_dir") or ""),
                        str(state.get("phase_number") or ""),
                    )
                    disposition_path = outcome if isinstance(outcome, str) else getattr(outcome, "path", None)
                except Exception as error:
                    emit(
                        runtime,
                        "review_disposition_error",
                        stage="verify",
                        message=f"Review disposition encountered an error (non-blocking): {error}",
                    )
        update: dict[str, Any] = {
            "contributions": {k: list(v) for k, v in result.contributions.items()},
            "hook_reports": result.reports,
            "code_review": {
                "ran": reviewed,
                "reports": [r.model_dump() for r in result.reports],
                "disposition": disposition_path,
            },
        }
        if result.blocked is not None:  # a halting step of a caller; the capability's own step skips on error
            update["blocked"] = result.blocked
        return update

    code_review_gate.__name__ = "code_review_gate"
    return code_review_gate


code_review_gate = build_code_review_gate()
"""The code-review gate with no overrides (the node of the default graph)."""


def _blocking_under_tdd(gate: Gate) -> Gate:
    """The TDD review gate under ``workflow.tdd_mode``: its advisory verdict with ``block`` true is a block (``verify-phase-goal.md``)."""

    async def check(hook_input: Any, runtime: Runtime[GSDContext]) -> GateVerdict:
        verdict = await gate.check(hook_input, runtime)
        if verdict.outcome == "advisory" and verdict.data.get("block") is True:
            return GateVerdict("block", verdict.message, verdict.data)
        return verdict

    return dataclasses.replace(gate, check=check, blocking=True)


async def execute_post_gates(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Run the gate hooks of ``execute:post``; the TDD review checkpoint is blocking under ``workflow.tdd_mode``."""
    ctx = runtime.context
    config = await ctx.gsd_config()
    tdd = bool(config.get("workflow.tdd_mode", False))
    gates: list[Gate] = []
    for hook in ctx.hooks.active("execute:post", config):
        if isinstance(hook, Gate):
            gates.append(_blocking_under_tdd(hook) if tdd and hook.capability == "tdd" else hook)
    if not gates:
        return {}
    registry = HookRegistry([("execute:post", g) for g in gates])
    result = await run_point(
        "execute:post", _hook_input("execute:post", state, config), _context_with(runtime, registry)
    )
    update: dict[str, Any] = {"hook_reports": result.reports}
    blocked = result.blocked
    if blocked is not None:
        if tdd and blocked.hook and blocked.hook.startswith("tdd."):
            data = blocked.data
            count = data.get("violations") or data.get("plans") or data.get("failures")
            n = (
                len(count)
                if isinstance(count, list)
                else (count if isinstance(count, int) else "one or more")
            )
            blocked = BlockedInfo(
                point=blocked.point,
                hook=blocked.hook,
                message=_glue(runtime, "tdd_blocked").format(count=n, phase=state.get("phase_number") or ""),
                data=dict(blocked.data),
            )
        update["blocked"] = blocked
    return update


async def close_parent_artifacts(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Gap-closure parent artifacts: a decimal phase resolves its parent's UAT gaps and debug sessions.

    Port of ``gap-closure-artifacts.md``.  Skipped for a phase without a decimal; a no-op when the
    parent has no UAT file.
    """
    number = str(state.get("phase_number") or "")
    if "." not in number:
        return {}
    tree = tree_of(runtime)
    parent = number.split(".", 1)[0]
    info = await find_phase(tree, parent)
    if not info.found or not info.directory:
        return {}
    uat_name = next((f for f in await tree.files(info.directory) if f.endswith("-UAT.md")), None)
    if uat_name is None:
        return {}
    uat_path = f"{info.directory}/{uat_name}"
    text = await tree.read(uat_path)
    if text is None:
        return {}
    gaps = parse_gaps(text)
    if not gaps:
        return {}
    new_text = _resolve_failed_gaps(text)
    changed_paths: list[str] = []
    if new_text != text:
        remaining = parse_gaps(new_text)
        if remaining and all(str(g.get("status", "")).strip().lower() == "resolved" for g in remaining):
            fm_status = str(frontmatter_yaml(new_text).get("status", ""))
            if fm_status == "diagnosed":
                new_text = splice_frontmatter_field(new_text, "status", "resolved")
                new_text = _touch_updated(new_text)
        await tree.write(uat_path, new_text)
        changed_paths.append(uat_path)
    for gap in gaps:
        session = str(gap.get("debug_session") or "").strip()
        if not session or "/resolved/" in session:
            continue
        source = (
            session if session.startswith(".planning/") else tree.path("debug", session.rsplit("/", 1)[-1])
        )
        body = await tree.read(source)
        if body is None:
            continue
        try:
            body = splice_frontmatter_field(body, "status", "resolved")
            body = _touch_updated(body)
        except ValueError:
            continue
        target = tree.path("debug", "resolved", source.rsplit("/", 1)[-1])
        await tree.write(target, body)
        await runtime.context.workspace.remove(source)
        changed_paths.append(target)
    if changed_paths:
        await commit_paths(
            runtime,
            f"docs(phase-{parent}): resolve UAT gaps and debug sessions after {number} gap closure",
            changed_paths,
            stage="verify",
        )
    return {}


def _resolve_failed_gaps(text: str) -> str:
    match = re.search(r"^## Gaps[ \t]*$", text, re.M)
    if not match:
        return text
    nxt = re.search(r"^## \S", text[match.end() :], re.M)
    end = match.end() + nxt.start() if nxt else len(text)
    body = re.sub(
        r"^(\s*(?:- )?status:[ \t]*)failed[ \t]*$", r"\1resolved", text[match.end() : end], flags=re.M
    )
    return text[: match.end()] + body + text[end:]


def _touch_updated(text: str) -> str:
    from datetime import UTC, datetime

    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        return splice_frontmatter_field(text, "updated", stamp)
    except ValueError:
        return text


async def regression_run(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Run prior phases' tests (:func:`planning.gates.check_regression`); an aborted run halts the sequence."""
    config = await runtime.context.gsd_config()
    verdict = await check_regression(tree_of(runtime), str(state.get("phase_dir") or ""), config)
    data = dict(verdict.data)
    summary = {
        "outcome": verdict.outcome,
        "message": verdict.message,
        "aborted": bool(data.get("aborted")),
        "passed": bool(data.get("passed", verdict.outcome in ("pass", "skip"))),
    }
    if verdict.outcome == "skip":
        emit(runtime, "regression_skipped", stage="verify", message=verdict.message)
    elif verdict.outcome == "pass":
        emit(runtime, "regression_passed", stage="verify", message=verdict.message)
    update: dict[str, Any] = {"regression": summary}
    if summary["aborted"]:
        update["blocked"] = BlockedInfo(hook="regression_gate", message=verdict.message, data=data)
    return update


def _regression_route(state: Mapping[str, Any]) -> str:
    if state.get("blocked") is not None:
        return "halt"
    regression = state.get("regression") or {}
    return "regression_ask" if regression.get("outcome") == "block" else "verifier"


def _regression_question(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Any:
    regression = state.get("regression") or {}
    if regression.get("outcome") != "block":
        return []
    spec = runtime.context.prompts.question("core.verify.regression")
    return spec.to_question(
        {"phase": state.get("phase_number", ""), "detail": regression.get("message", "")},
        phase=state.get("phase_number"),
        stage="verify",
    )


def _regression_then(
    state: Mapping[str, Any], questions: list[Question], answers: list[Answer]
) -> dict[str, Any]:
    if not answers:
        return {}
    answer = answers[0]
    if answer.chose("Continue to verification anyway"):
        return {}
    label = (
        "Abort phase — roll back and re-plan"
        if answer.chose("Abort phase")
        else "Fix regressions before verification"
    )
    message = f"Regression gate: {label}"
    return {"blocked": BlockedInfo(hook="regression_gate", message=message, data={"answer": answer.value})}


async def verifier_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    """The spawn prompt of the verifier (the carried prompt, rendered)."""
    ctx = runtime.context
    values = {
        "phase_number": state.get("phase_number", ""),
        "phase_dir": state.get("phase_dir", ""),
        "phase_goal": state.get("phase_goal", ""),
        "phase_req_ids": ", ".join(state.get("phase_req_ids") or []),
        "requirements_path": state.get("requirements_path", ""),
        "response_language": await ctx.response_language() or "",
        "large_context": "true" if ctx.limits.context_window >= 500_000 else "",
        "verifier_skills": "",
    }
    return ctx.prompts.render(VERIFIER_PROMPT, values)


def _verifier_update(state: Mapping[str, Any], result: Any) -> dict[str, Any]:
    return {"verifier_result": result.model_dump() if hasattr(result, "model_dump") else result}


async def read_status(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Read the verdict from the report through its owner: never "no results" (#5118).

    A status outside ``passed | gaps_found | human_needed`` (a report whose frontmatter says
    something else, or one that could not be read) is reported with its ``next_action``; a report
    still ``stale`` after the verifier ran stops here, with the owner's remedy.
    """
    tree = tree_of(runtime)
    phase_dir = str(state.get("phase_dir") or "")
    try:
        read = await read_verification_status(
            tree, phase_dir, phase_number=str(state.get("phase_number") or "")
        )
    except VerificationStatusError as error:
        return {
            "status": "invalid",
            "next_action": str(error),
            "next_command": "",
            "route": "",
            "gaps": [],
            "human_items": [],
        }
    text = await tree.read(read.file) if read.file else None
    meta = frontmatter_yaml(text)
    gaps = [g for g in (meta.get("gaps") or []) if isinstance(g, dict)]
    human = meta.get("human_verification") or []
    human_items = [h if isinstance(h, dict) else {"description": str(h)} for h in human]
    status = read.status or "invalid"
    emit(
        runtime,
        "verification_status",
        stage="verify",
        phase=str(state.get("phase_number") or ""),
        message=status,
        next_action=read.next_action,
    )
    update: dict[str, Any] = {
        "status": status,
        "verification_path": read.file,
        "gaps": gaps,
        "human_items": human_items,
        "next_action": read.next_action,
        "next_command": read.next_command,
        "route": read.route,
    }
    if status not in VERIFIER_STATUSES:
        update["next_action"] = read.message or read.next_action
    return update


def _text_list(value: Any) -> list[str]:
    items = value if isinstance(value, list | tuple) else [value] if value else []
    return [str(i).strip() for i in items if str(i).strip()]


def _artifacts(value: Any) -> list[dict[str, str]]:
    items = value if isinstance(value, list | tuple) else [value] if value else []
    out: list[dict[str, str]] = []
    for item in items:
        if isinstance(item, Mapping) and str(item.get("path") or "").strip():
            entry = {"path": str(item["path"]).strip()}
            if str(item.get("issue") or "").strip():
                entry["issue"] = str(item["issue"]).strip()
            out.append(entry)
        elif isinstance(item, str) and item.strip():
            out.append({"path": item.strip()})
    return out


def verdict_gaps(blocked: BlockedInfo) -> list[dict[str, Any]]:
    """The gaps of a verdict, in the verifier's gap schema (``truth``, ``status``, ``reason``, ``artifacts``, ``missing``).

    The entries of ``data["gaps"]`` that state a ``truth`` are kept, with ``status`` ``failed`` unless
    they say ``partial`` and ``reason`` the verdict's message unless they give one; a verdict with
    none is one failed gap whose truth is its message.
    """
    message = blocked.message.strip() or f"{blocked.hook or VERDICT_POINT} did not accept the phase"
    raw = blocked.data.get("gaps")
    gaps: list[dict[str, Any]] = []
    for item in raw if isinstance(raw, list | tuple) else []:
        if not isinstance(item, Mapping) or not str(item.get("truth") or "").strip():
            continue
        status = str(item.get("status") or "").strip().lower()
        gap: dict[str, Any] = {
            "truth": str(item["truth"]).strip(),
            "status": status if status in GAP_STATUSES else "failed",
            "reason": str(item.get("reason") or "").strip() or message,
        }
        artifacts = _artifacts(item.get("artifacts"))
        if artifacts:
            gap["artifacts"] = artifacts
        missing = _text_list(item.get("missing"))
        if missing:
            gap["missing"] = missing
        gaps.append(gap)
    return gaps or [{"truth": message, "status": "failed", "reason": message}]


_verdict_point_router = point_router(VERDICT_POINT, "hooks_verify_verdict", END)


async def _verdict_route(state: Mapping[str, Any]) -> str:
    if state.get("status") not in VERIFIER_STATUSES or not state.get("verification_path"):
        return END
    return await _verdict_point_router(state)


async def verdict(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The ``verify:verdict`` point: a verdict that stops it becomes gaps of the report and the status ``gaps_found``."""
    config = await runtime.context.gsd_config()
    path = str(state.get("verification_path") or "")
    hook_input = HookInput(
        point=VERDICT_POINT,
        stage="verify",
        phase=phase_number(state),
        paths={**_paths(state), "verification": path},
        state=dict(state),
        config=config,
    )
    result = await run_point(VERDICT_POINT, hook_input, runtime)
    update: dict[str, Any] = {
        "hook_reports": result.reports,
        "hook_outputs": {k: dict(v) for k, v in result.outputs.items()},
    }
    blocked = result.blocked
    if blocked is None:
        return update
    tree = tree_of(runtime)
    text = await tree.read(path)
    if text is None:
        raise WorkspaceError(f"the verification report {path} could not be read for the verdict")
    existing = [g for g in (frontmatter_yaml(text).get("gaps") or []) if isinstance(g, dict)]
    text = splice_frontmatter_field(text, "gaps", [*existing, *verdict_gaps(blocked)])
    text = splice_frontmatter_field(text, "status", "gaps_found")
    await tree.write(path, text)
    emit(
        runtime,
        "verification_verdict",
        stage="verify",
        phase=str(state.get("phase_number") or ""),
        message=blocked.message,
        hook=blocked.hook,
        previous=state.get("status"),
        status="gaps_found",
    )
    return {**update, **await read_status(state, runtime)}


async def halt(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The exit of a stopped sequence: the status is ``blocked`` unless an earlier node set a more exact one."""
    blocked = state.get("blocked")
    update: dict[str, Any] = {}
    if not state.get("status"):
        update["status"] = "blocked"
    if not state.get("next_action") and isinstance(blocked, BlockedInfo):
        update["next_action"] = blocked.message
    emit(
        runtime,
        "verify_blocked",
        stage="verify",
        phase=str(state.get("phase_number") or ""),
        message=blocked.message if isinstance(blocked, BlockedInfo) else "",
    )
    return update


def _verifier_node(overrides: VerifyOverrides | None) -> tuple[Callable[..., Any], bool]:
    replacement = overrides.verifier if overrides else None
    if isinstance(replacement, Pregel):
        graph: Any = replacement

        async def run_graph(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
            task = await verifier_task(state, runtime)
            out = await graph.ainvoke(
                {"phase": state.get("phase"), "phase_dir": state.get("phase_dir"), "task": task},
                context=runtime.context,
            )
            return {"verifier_result": dict(out) if isinstance(out, Mapping) else out}

        return run_graph, False
    spec = (
        replacement
        if isinstance(replacement, AgentSpec)
        else AgentSpec(role=VERIFIER_ROLE, result=None, into="verifier")
    )
    return agent_node(
        spec, verifier_task, stage="verify", update=_verifier_update, output_key="verifier_result"
    ), True


def build_verify_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    overrides: VerifyOverrides | None = None,
    name: str = "gsd_verify",
) -> CompiledStateGraph[VerifyState, GSDContext, VerifyInput, VerifyOutput]:
    """Build the verify graph (see the module docstring for its nodes and their order).

    ``checkpointer`` follows LangGraph's semantics (``None`` inherits the parent's when mounted);
    ``store`` is passed to ``compile``.  ``overrides`` replaces the verifier or the disposition writer.
    """
    builder: StateGraph[VerifyState, GSDContext, VerifyInput, VerifyOutput] = StateGraph(
        VerifyState, context_schema=GSDContext, input_schema=VerifyInput, output_schema=VerifyOutput
    )
    add_code_node(builder, "verify_init", verify_init)
    add_point(
        builder,
        "verify:post",
        stage="verify",
        source="verify_init",
        next_node="code_review_gate",
        paths=_paths,
    )
    review_node: Any = replaceable("code_review_gate", build_code_review_gate(overrides))
    builder.add_node("code_review_gate", review_node)
    builder.add_conditional_edges(
        "code_review_gate", blocked_router("execute_post_gates", "halt"), ["execute_post_gates", "halt"]
    )
    add_code_node(builder, "execute_post_gates", execute_post_gates)
    builder.add_conditional_edges(
        "execute_post_gates",
        blocked_router("close_parent_artifacts", "halt"),
        ["close_parent_artifacts", "halt"],
    )
    add_code_node(builder, "close_parent_artifacts", close_parent_artifacts)
    builder.add_edge("close_parent_artifacts", "regression_run")
    add_code_node(builder, "regression_run", regression_run)
    builder.add_conditional_edges("regression_run", _regression_route, ["regression_ask", "verifier", "halt"])
    regression_ask: Any = ask_node(_regression_question, then=_regression_then)
    builder.add_node("regression_ask", regression_ask)
    builder.add_conditional_edges("regression_ask", blocked_router("verifier", "halt"), ["verifier", "halt"])
    node, is_agent = _verifier_node(overrides)
    if is_agent:
        add_agent_node(builder, "verifier", node)
    else:
        builder.add_node("verifier", node)
    builder.add_edge("verifier", "read_status")
    add_code_node(builder, "read_status", read_status)
    builder.add_conditional_edges("read_status", _verdict_route, ["hooks_verify_verdict", END])
    add_code_node(builder, "hooks_verify_verdict", verdict)
    builder.add_edge("hooks_verify_verdict", END)
    builder.add_node("halt", halt)
    builder.add_edge(START, "verify_init")
    builder.add_edge("halt", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


__all__ = [
    "VerifyInput",
    "VerifyOutput",
    "VerifyOverrides",
    "VerifyState",
    "build_verify_graph",
    "close_parent_artifacts",
    "code_review_gate",
    "execute_post_gates",
    "read_status",
    "regression_gate",
    "verdict",
    "verdict_gaps",
    "verifier_task",
    "verify_init",
]

regression_gate = regression_run
"""The regression gate node (named as the cuts of ``verify-phase-goal.md`` name it)."""
