"""Diagnosis and the debug session: ``diagnose-issues`` and ``debug``.

**Diagnosis** (:func:`build_diagnose_graph`) finds the root cause of each failed gap of a UAT file:
one ``gsd-debugger`` per gap, with the goal ``find_root_cause_only`` and the symptoms pre-filled from the
UAT, fanned out by ``Send``.  Upstream spawns the debuggers in parallel only when each one is isolated
and one at a time otherwise (the fan-out rule of ``diagnose-issues.md``); the graph does the same, the
workspace factory's ``parallel`` flag being the isolation decision.  The root causes are written back to
the gaps of the UAT file (status ``diagnosed``) and committed.  A gap whose debugger fails is marked for
manual review and the others go on; a diagnosis in which every debugger failed is reported.

**Debug** (:func:`build_debug_graph`) is the ``debug`` command: the subcommands ``list``, ``status`` and
``continue`` are answered from the debug files before any agent runs; a new session gathers the five
symptoms (values supplied in the arguments are confirmed, not asked again), creates
``.planning/debug/{slug}.md`` and hands the loop to one ``gsd-debug-session-manager`` agent, which has the
``Agent`` tool (it runs ``gsd-debugger``) and the ``AskUserQuestion`` tool (it asks the person itself).

The manager's return is classified exhaustively (#2257): ``DEBUG SESSION COMPLETE`` (``complete``, or
``abandoned`` when its summary carries the ``Status: ABANDONED`` line) is terminal; **anything else** (the
``## CONTINUE_REQUIRED`` marker, a malformed summary, a plain-text return, a limit) resumes the session:
the manager is run again with the same parameters plus ``resume: true``, ``resume_status`` and
``resume_next_action`` read from the debug file (#3448), without returning to the person.  Two stops
bound the resumes, whichever trips first (the anti-loop guard of ``debug.md``): two consecutive resumes
whose ``next_action`` is unchanged (``updated`` is never compared: the debugger rewrites it at every
checkpoint), or three resumes in all.  Either stops with a blocker report on the custom stream.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime, get_runtime
from langgraph.types import Send
from pydantic import BaseModel, ConfigDict, Field

from gsd_langgraph.agents import AgentLimitReached, AgentReply, AgentResult, AgentSpec, add_agent_node
from gsd_langgraph.context import GSDContext
from gsd_langgraph.core.nodes import add_code_node, agent_node, emit, phase_number
from gsd_langgraph.core.state import PhaseRef, StageState, merge_dicts
from gsd_langgraph.core.uat import (
    _glue_text,
    _section,
    set_field,
    set_gaps,
)
from gsd_langgraph.core.verify import commit_paths, frontmatter_yaml, tree_of
from gsd_langgraph.hooks import BlockedInfo
from gsd_langgraph.interaction import Question, ask, ask_many, record
from gsd_langgraph.planning.phase import find_phase
from gsd_langgraph.planning.uat import parse_gaps, parse_tests

DEBUG_DIR = ".planning/debug"
DEBUGGER_ROLE = "core/agents/gsd-debugger"
MANAGER_ROLE = "core/agents/gsd-debug-session-manager"
DEBUGGER_PROMPT = "core/workflows/diagnose-issues/debugger"
READING_PROMPT = "core/workflows/diagnose-issues/required-reading"
MANAGER_PROMPT = "core/workflows/debug/session-manager"
INCONCLUSIVE = "Investigation inconclusive - manual review needed"
MAX_RESUMES = 3
"""Upstream's hard cap on auto-resumes of one session within one invocation."""
MAX_UNCHANGED = 2
"""Two consecutive resumes with ``next_action`` unchanged stop the loop."""
SLUG_LIMIT = 30
SYMPTOM_FIELDS = ("expected", "actual", "errors", "timeline", "reproduction")
_LABELS = {
    "expected behavior": "expected",
    "expected": "expected",
    "actual behavior": "actual",
    "actual": "actual",
    "error messages": "errors",
    "errors": "errors",
    "error": "errors",
    "timeline": "timeline",
    "when": "timeline",
    "started": "timeline",
    "reproduction": "reproduction",
    "repro": "reproduction",
    "steps to reproduce": "reproduction",
}
_LABEL_RE = re.compile(
    r"(?:^|(?<=;))\s*(" + "|".join(sorted(map(re.escape, _LABELS), key=len, reverse=True)) + r")\s*:",
    re.I,
)
_SLUG_OK = re.compile(r"^[a-z0-9][a-z0-9-]*$")


def _described(key: str) -> ConfigDict:
    return ConfigDict(json_schema_extra={"description": _glue_text(key)})


# -- result models ---------------------------------------------------------------------------------------------
class FileIssue(BaseModel):
    """A file the root cause involves and what is wrong in it."""

    path: str
    issue: str = ""


class RootCauseFound(AgentResult):
    """The debugger's return for ``goal: find_root_cause_only``."""

    model_config = _described("diagnosis_found")
    marker: Literal["## ROOT CAUSE FOUND"] = "## ROOT CAUSE FOUND"
    debug_session: str = ""
    root_cause: str = ""
    evidence_summary: list[str] = Field(default_factory=list)
    files_involved: list[FileIssue] = Field(default_factory=list)
    suggested_fix_direction: str = ""
    specialist_hint: str = ""


class InvestigationInconclusive(AgentResult):
    """The debugger's return when it cannot find the root cause."""

    model_config = _described("diagnosis_inconclusive")
    marker: Literal["## INVESTIGATION INCONCLUSIVE"] = "## INVESTIGATION INCONCLUSIVE"
    debug_session: str = ""
    what_was_checked: list[str] = Field(default_factory=list)
    hypotheses_eliminated: list[str] = Field(default_factory=list)
    remaining_possibilities: list[str] = Field(default_factory=list)
    recommendation: str = ""


DiagnosisReturn = RootCauseFound | InvestigationInconclusive


class DebugSessionComplete(AgentResult):
    """The session manager's terminal summary."""

    model_config = _described("session_complete")
    marker: Literal["## DEBUG SESSION COMPLETE"] = "## DEBUG SESSION COMPLETE"
    abandoned: bool = False
    session: str = ""
    root_cause: str = ""
    fix: str = ""


class ContinueRequired(AgentResult):
    """The session manager's non-terminal marker."""

    model_config = _described("session_continue")
    marker: Literal["## CONTINUE_REQUIRED"] = "## CONTINUE_REQUIRED"
    session: str = ""
    status: str = ""
    next_action: str = ""
    reason: str = ""


DebugSessionReturn = DebugSessionComplete | ContinueRequired


def classify_return(result: Any) -> Literal["complete", "abandoned", "resume"]:
    """The exhaustive classification of the manager's return (#2257): two terminal shapes, everything else resumes."""
    if isinstance(result, DebugSessionComplete):
        return "abandoned" if result.abandoned else "complete"
    return "resume"


# -- slugs, arguments, the debug file ---------------------------------------------------------------------------
def slugify(text: str, limit: int = SLUG_LIMIT) -> str:
    """The slug of a description: lowercase, runs of anything else become one hyphen, at most ``limit`` characters."""
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower().replace(".", "").replace(":", "")).strip("-")
    slug = slug[:limit].strip("-")
    return slug or "debug-session"


def valid_slug(slug: str) -> bool:
    """The sanitising rule of ``list``, ``status`` and ``continue``: ``^[a-z0-9][a-z0-9-]*$``, at most 30 characters, no path parts."""
    slug = slug.strip()
    return (
        bool(slug)
        and len(slug) <= SLUG_LIMIT
        and bool(_SLUG_OK.match(slug))
        and not re.search(r"\.\.|[/\\]", slug)
    )


def parse_debug_arguments(arguments: str) -> dict[str, Any]:
    """The subcommand and flags of the ``<arguments>`` block, by the rules of the command (``commands/gsd/debug.md``)."""
    text = arguments.strip()
    out: dict[str, Any] = {"subcommand": "debug", "slug": None, "issue": "", "diagnose_only": False}
    if text.startswith("list"):
        out["subcommand"] = "list"
    elif text.startswith("status "):
        out.update(subcommand="status", slug=text[len("status ") :].strip())
    elif text.startswith("continue "):
        out.update(subcommand="continue", slug=text[len("continue ") :].strip())
    else:
        if "--diagnose" in text:
            out["diagnose_only"] = True
            text = " ".join(text.replace("--diagnose", "").split())
        out["issue"] = text
    return out


def supplied_symptoms(arguments: str) -> dict[str, str]:
    """Values given inline as ``label: value`` pairs, split only on a semicolon that precedes the next recognised label (#5012).

    A label with an empty or whitespace-only value counts as not supplied.
    """
    matches = list(_LABEL_RE.finditer(arguments))
    found: dict[str, str] = {}
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(arguments)
        value = arguments[match.end() : end].strip().rstrip(";").strip()
        if value:
            found.setdefault(_LABELS[match.group(1).lower()], value)
    return found


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_session_text(
    *, trigger: str, symptoms: Mapping[str, str], goal: str, tdd_mode: bool, now: str
) -> str:
    """The initial debug file (the template of ``templates/DEBUG.md``): status ``investigating``, next action ``gather initial evidence``."""
    quoted = trigger.replace("\\", "\\\\").replace('"', '\\"')
    return (
        f'---\nstatus: investigating\ntrigger: "{quoted}"\ncreated: {now}\nupdated: {now}\n---\n\n'
        "## Current Focus\n<!-- OVERWRITE on each update - always reflects NOW -->\n\n"
        "hypothesis: \ntest: \nexpecting: \nnext_action: gather initial evidence\n"
        "bug_class: null\nreasoning_checkpoint: null\ntdd_checkpoint: null\n\n"
        "## Session Loop\n<!-- Read and written only by the checkpoint loop that drives gsd-debugger; "
        "gsd-debugger never edits it. OVERWRITE on each dispatch and each wait -->\n\n"
        f"goal: {goal}\ntdd_mode: {'true' if tdd_mode else 'false'}\ntdd_phase: none\nresume_count: 0\n"
        "awaiting: none\nquestion: none\nlast_next_action: \n\n"
        "## Symptoms\n<!-- Written during gathering, then immutable -->\n\n"
        f"expected: {symptoms.get('expected', '')}\nactual: {symptoms.get('actual', '')}\n"
        f"errors: {symptoms.get('errors', '')}\nreproduction: {symptoms.get('reproduction', '')}\n"
        f"started: {symptoms.get('timeline', '')}\n\n"
        "## Eliminated\n<!-- APPEND only - prevents re-investigating after /clear -->\n\n"
        "## Evidence\n<!-- APPEND only - facts discovered during investigation -->\n\n"
        "## Resolution\n<!-- OVERWRITE as understanding evolves -->\n\n"
        "root_cause: \nfix: \nverification: \noracle_type: \nfiles_changed: []\n"
    )


def _focus_field(text: str, name: str) -> str:
    span = _section(text, "Current Focus")
    body = text[span[1] : span[2]] if span else ""
    match = re.search(rf"^{re.escape(name)}:[ \t]*(.*)$", body, re.M)
    return match.group(1).strip() if match else ""


def read_session(text: str) -> dict[str, Any]:
    """The fields of a debug file that the loop reads: ``status``, ``trigger``, ``updated``, ``hypothesis``, ``next_action``, counts."""
    meta = frontmatter_yaml(text)
    return {
        "status": str(meta.get("status") or ""),
        "trigger": str(meta.get("trigger") or ""),
        "updated": str(meta.get("updated") or ""),
        "hypothesis": _focus_field(text, "hypothesis"),
        "next_action": _focus_field(text, "next_action"),
        "evidence": len(re.findall(r"^- timestamp:", text, re.M)),
        "eliminated": len(re.findall(r"^- hypothesis:", text, re.M)),
    }


def set_session_loop(text: str, **fields: Any) -> str:
    """OVERWRITE fields of the ``## Session Loop`` section (``resume_count``, ``last_next_action``, ``awaiting``, ...)."""
    span = _section(text, "Session Loop")
    if span is None:
        return text
    body = text[span[1] : span[2]]
    for key, value in fields.items():
        line = f"{key}: {value}"
        if re.search(rf"^{re.escape(key)}:.*$", body, re.M):
            body = re.sub(rf"^{re.escape(key)}:.*$", line.replace("\\", "\\\\"), body, count=1, flags=re.M)
        else:
            body = body.rstrip("\n") + f"\n{line}\n\n"
    return text[: span[1]] + body + text[span[2] :]


async def _session_files(tree: Any) -> list[str]:
    files = await tree.workspace.glob(f"{DEBUG_DIR}/*.md")
    return sorted(
        f for f in files if "/" not in f[len(DEBUG_DIR) + 1 :] and not f.endswith("/knowledge-base.md")
    )


async def _locate(tree: Any, slug: str) -> str | None:
    for candidate in (f"{DEBUG_DIR}/{slug}.md", f"{DEBUG_DIR}/resolved/{slug}.md"):
        if await tree.exists(candidate):
            return candidate
    return None


# -- diagnosis -------------------------------------------------------------------------------------------------
class GapRecord(BaseModel):
    """A failed gap of the UAT file, with what the debugger's prompt needs."""

    slug: str
    gap_id: str = ""
    truth: str
    expected: str
    actual: str
    errors: str = "None reported"
    reproduction: str
    timeline: str = "Discovered during UAT"
    severity: str = "major"
    test: int | None = None


class DiagnosisItem(BaseModel):
    """What one debugger returned for one gap."""

    slug: str
    status: Literal["root_cause", "inconclusive", "failed"]
    root_cause: str
    files: list[FileIssue] = Field(default_factory=list)
    debug_session: str = ""
    fix_hint: str = ""
    remaining: list[str] = Field(default_factory=list)


class DiagnoseInput(TypedDict, total=False):
    """Input of :func:`build_diagnose_graph`: the phase and the UAT file (found in the phase directory when omitted)."""

    phase: PhaseRef | Mapping[str, Any] | str
    uat_path: str | None


class DiagnoseOutput(TypedDict, total=False):
    """Output of :func:`build_diagnose_graph`: ``diagnosed`` (every gap has a root cause), ``partial``
    (some gaps need manual review), ``failed`` (every debugger failed), ``no_gaps`` or ``blocked``."""

    status: str
    uat_path: str | None
    diagnoses: list[dict[str, Any]]
    blocked: BlockedInfo | None


class DiagnoseState(StageState, total=False):
    """State of the diagnose graph."""

    phase_dir: str
    phase_number: str
    uat_path: str | None
    state_path: str
    gaps: list[GapRecord]
    results: Annotated[dict[str, Any], merge_dicts]
    status: str
    diagnoses: list[dict[str, Any]]


_ERRORISH = re.compile(
    r"\b(error|exception|traceback|TypeError|ReferenceError|stack trace|\d{3} (?:error|internal))", re.I
)


async def load_gaps(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """``parse_gaps``: the failed gaps of the UAT file with their tests; gaps already diagnosed or resolved are left out."""
    tree = tree_of(runtime)
    number = phase_number(state)
    info = await find_phase(tree, number) if number else None
    if info is None or not info.found or not info.directory:
        message = f"Phase directory not found for phase {number}" if number else "no phase was given"
        return {"status": "blocked", "blocked": BlockedInfo(hook="load_gaps", message=message)}
    uat_path = state.get("uat_path")
    if not uat_path:
        name = next((f for f in await tree.files(info.directory) if f.endswith("-UAT.md")), None)
        uat_path = f"{info.directory}/{name}" if name else None
    text = await tree.read(str(uat_path)) if uat_path else None
    if text is None:
        message = f"No UAT file in {info.directory}"
        return {"status": "blocked", "blocked": BlockedInfo(hook="load_gaps", message=message)}
    tests = {t.number: t for t in parse_tests(text)}
    records: list[GapRecord] = []
    used: set[str] = set()
    for gap in parse_gaps(text):
        if str(gap.get("status", "")).strip().lower() != "failed" or str(gap.get("root_cause") or "").strip():
            continue
        truth = str(gap.get("truth", "")).strip()
        n = int(gap["test"]) if str(gap.get("test", "")).isdigit() else None
        test = tests.get(n) if n is not None else None
        slug = slugify(truth)
        if slug in used:
            slug = slugify(f"{slug}-t{n}" if n is not None else f"{slug}-{len(used)}")
        used.add(slug)
        reason = str(gap.get("reason", "")).strip()
        records.append(
            GapRecord(
                slug=slug,
                gap_id=str(gap.get("gap_id", "")),
                truth=truth,
                expected=(test.expected if test and test.expected else truth),
                actual=reason or (test.reported if test and test.reported else ""),
                errors=reason if _ERRORISH.search(reason) else "None reported",
                reproduction=f"Test {n} in UAT",
                severity=str(gap.get("severity", "major")),
                test=n,
            )
        )
    update: dict[str, Any] = {
        "phase": PhaseRef(
            number=info.phase_number or number or "", name=info.phase_name or "", dir=info.directory
        ),
        "phase_dir": info.directory,
        "phase_number": info.phase_number or number or "",
        "uat_path": uat_path,
        "state_path": tree.path("STATE.md"),
        "gaps": records,
    }
    if not records:
        update["status"] = "no_gaps"
    return update


def _after_load(state: Mapping[str, Any]) -> str:
    return END if state.get("status") in ("blocked", "no_gaps") else "report_plan"


async def report_plan(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The diagnosis plan, as a progress event (a table of each gap and its severity)."""
    gaps: list[GapRecord] = list(state.get("gaps") or [])
    rows = "\n".join(f"| {g.truth} | {g.severity} |" for g in gaps)
    emit(
        runtime,
        "diagnosis_plan",
        stage="diagnose",
        message=(
            f"## Diagnosing {len(gaps)} Gaps\n\nSpawning parallel debug agents to investigate root causes:\n\n"
            f"| Gap (Truth) | Severity |\n|-------------|----------|\n{rows}\n\n"
            "Each agent will:\n1. Create .planning/debug/{slug}.md with symptoms pre-filled\n"
            "2. Investigate autonomously (read code, form hypotheses, test)\n3. Return root cause"
        ),
    )
    return {}


async def fan_out(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The join of each round of debuggers (no work of its own); :func:`route_gaps` decides the next round."""
    return {}


async def route_gaps(state: Mapping[str, Any]) -> Any:
    """Send the pending gaps to ``diagnose_gap``: all at once when the factory runs children in parallel, else one at a time."""
    ctx = get_runtime(GSDContext).context
    done = set(state.get("results") or {})
    pending = [g for g in state.get("gaps") or [] if g.slug not in done]
    if not pending:
        return "collect_diagnosis"
    chosen = pending if getattr(ctx.workspaces, "parallel", False) else pending[:1]
    return [
        Send(
            "diagnose_gap",
            {
                "gap": g,
                "phase_dir": state.get("phase_dir"),
                "phase_number": state.get("phase_number"),
                "state_path": state.get("state_path"),
                "uat_path": state.get("uat_path"),
            },
        )
        for g in chosen
    ]


async def diagnose_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    """The spawn prompt of one debugger: the filled debugger prompt, then its required reading."""
    gap: GapRecord = state["gap"]
    registry = runtime.context.prompts
    values = {
        "slug": gap.slug,
        "truth": gap.truth,
        "expected": gap.expected,
        "actual": gap.actual,
        "errors": gap.errors,
        "reproduction": gap.reproduction,
        "timeline": gap.timeline,
    }
    reading = {
        "phase_dir": str(state.get("phase_dir", "")),
        "phase_num": str(state.get("phase_number", "")),
        "state_path": str(state.get("state_path", "")),
        "debugger_skills": "",
    }
    return (
        registry.render(DEBUGGER_PROMPT, values).rstrip("\n")
        + "\n\n"
        + registry.render(READING_PROMPT, reading)
    )


def diagnosis_item(slug: str, result: Any) -> DiagnosisItem:
    """What a debugger's return means for its gap (``collect_results``)."""
    if isinstance(result, RootCauseFound):
        return DiagnosisItem(
            slug=slug,
            status="root_cause",
            root_cause=result.root_cause or INCONCLUSIVE,
            files=result.files_involved,
            debug_session=result.debug_session,
            fix_hint=result.suggested_fix_direction,
        )
    if isinstance(result, InvestigationInconclusive):
        return DiagnosisItem(
            slug=slug,
            status="inconclusive",
            root_cause=INCONCLUSIVE,
            debug_session=result.debug_session,
            remaining=result.remaining_possibilities,
        )
    return DiagnosisItem(slug=slug, status="failed", root_cause=INCONCLUSIVE)


def _store_diagnosis(state: Mapping[str, Any], result: Any) -> dict[str, Any]:
    gap: GapRecord = state["gap"]
    item = diagnosis_item(gap.slug, result)
    if isinstance(result, AgentLimitReached | AgentReply):
        item = item.model_copy(update={"status": "failed"})
    return {"results": {gap.slug: item.model_dump()}}


DEBUGGER_SPEC = AgentSpec(role=DEBUGGER_ROLE, result=DiagnosisReturn, phase_type="debug")
diagnose_gap = agent_node(DEBUGGER_SPEC, diagnose_task, stage="diagnose", update=_store_diagnosis)
"""One debugger run for one gap (a ``Send`` task of the diagnose graph)."""


async def collect_diagnosis(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """``update_uat``: write each root cause into its gap (artifacts, missing, debug session), set ``diagnosed`` and commit."""
    tree = tree_of(runtime)
    path = str(state["uat_path"])
    text = await tree.read(path) or ""
    results = {slug: DiagnosisItem.model_validate(v) for slug, v in (state.get("results") or {}).items()}
    by_slug = {g.slug: g for g in state.get("gaps") or []}
    gaps = parse_gaps(text)
    for gap in gaps:
        match = next(
            (
                slug
                for slug, record in by_slug.items()
                if (record.gap_id and record.gap_id == str(gap.get("gap_id", "")))
                or record.truth == str(gap.get("truth", "")).strip()
            ),
            None,
        )
        item = results.get(match) if match else None
        if item is None:
            continue
        gap["root_cause"] = item.root_cause
        gap["artifacts"] = [f.model_dump() for f in item.files]
        gap["missing"] = [item.fix_hint] if item.fix_hint else list(item.remaining)
        gap["debug_session"] = item.debug_session or f"{DEBUG_DIR}/{item.slug}.md"
    new = set_field(set_gaps(text, gaps), "status", "diagnosed")
    await tree.write(path, new)
    await commit_paths(
        runtime,
        f"docs({state.get('phase_number')}): add root causes from diagnosis",
        [path],
        stage="diagnose",
    )
    items = list(results.values())
    if not items:
        status = "no_gaps"
    elif all(i.status == "failed" for i in items):
        status = "failed"
        emit(
            runtime,
            "diagnosis_failed",
            stage="diagnose",
            message="Every debugger failed: something systemic (permissions, git, ...); report for manual investigation. Gap planning falls back to no root causes (less precise).",
        )
    elif all(i.status == "root_cause" for i in items):
        status = "diagnosed"
    else:
        status = "partial"
    return {"status": status, "diagnoses": [i.model_dump() for i in items]}


async def report_diagnosis(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The diagnosis report: gap, root cause and files, as a progress event; control returns to the caller."""
    rows = "\n".join(
        f"| {g.truth} | {state['results'][g.slug]['root_cause']} | {', '.join(f['path'] for f in state['results'][g.slug].get('files', []))} |"
        for g in state.get("gaps") or []
        if g.slug in (state.get("results") or {})
    )
    emit(
        runtime,
        "diagnosis_complete",
        stage="diagnose",
        message=(
            "GSD ► DIAGNOSIS COMPLETE\n\n| Gap (Truth) | Root Cause | Files |\n|-------------|------------|-------|\n"
            f"{rows}\n\nDebug sessions: {DEBUG_DIR}/\n\nProceeding to plan fixes..."
        ),
    )
    return {}


def build_diagnose_graph(
    *, checkpointer: Any = None, store: Any = None, name: str = "gsd_diagnose"
) -> CompiledStateGraph[DiagnoseState, GSDContext, DiagnoseInput, DiagnoseOutput]:
    """Build the diagnose graph: ``load_gaps`` -> ``report_plan`` -> debuggers by ``Send`` per gap -> ``collect_diagnosis``.

    ``checkpointer`` follows LangGraph's semantics (``None`` inherits the parent's when mounted); ``store``
    is passed to ``compile``.  The debuggers run in parallel when ``GSDContext.workspaces.parallel`` is true
    and one at a time otherwise.
    """
    builder: StateGraph[DiagnoseState, GSDContext, DiagnoseInput, DiagnoseOutput] = StateGraph(
        DiagnoseState, context_schema=GSDContext, input_schema=DiagnoseInput, output_schema=DiagnoseOutput
    )
    add_code_node(builder, "load_gaps", load_gaps)
    builder.add_conditional_edges("load_gaps", _after_load, ["report_plan", END])
    add_code_node(builder, "report_plan", report_plan)
    builder.add_edge("report_plan", "fan_out")
    fan_out_node: Any = fan_out
    builder.add_node("fan_out", fan_out_node)
    builder.add_conditional_edges("fan_out", route_gaps, ["diagnose_gap", "collect_diagnosis"])
    add_agent_node(builder, "diagnose_gap", diagnose_gap)
    builder.add_edge("diagnose_gap", "fan_out")
    add_code_node(builder, "collect_diagnosis", collect_diagnosis)
    builder.add_edge("collect_diagnosis", "report_diagnosis")
    add_code_node(builder, "report_diagnosis", report_diagnosis)
    builder.add_edge("report_diagnosis", END)
    builder.add_edge(START, "load_gaps")
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


# -- the debug command -------------------------------------------------------------------------------------------
class DebugInput(TypedDict, total=False):
    """Input of :func:`build_debug_graph`.

    Either typed fields (``issue``, ``subcommand``, ``slug``, ``diagnose_only``) or the ``arguments`` string
    of the command, which is parsed by the command's own rules.
    """

    issue: str
    subcommand: Literal["list", "status", "continue", "debug"]
    slug: str
    arguments: str
    diagnose_only: bool


class DebugOutput(TypedDict, total=False):
    """Output of :func:`build_debug_graph`.

    ``status`` is ``complete``, ``abandoned``, ``stopped_no_progress`` or ``stopped_cap``; the
    subcommands answer ``listed``, ``status`` or ``not_found``.  ``report`` is the text the command shows.
    """

    status: str
    slug: str | None
    debug_path: str | None
    report: str
    sessions: list[dict[str, Any]]
    resumes: int


class DebugState(StageState, total=False):
    """State of the debug graph."""

    subcommand: str
    slug: str | None
    issue: str
    arguments: str
    diagnose_only: bool
    supplied: dict[str, str]
    symptoms: dict[str, str]
    debug_path: str | None
    status: str
    report: str
    sessions: list[dict[str, Any]]
    resumes: int
    last_next_action: str | None
    unchanged: int
    resume_status: str
    resume_next_action: str
    manager_result: Any
    goal: str
    session_marker: str
    tdd_mode: bool


async def _table(tree: Any, files: Sequence[str]) -> tuple[list[dict[str, Any]], str]:
    sessions: list[dict[str, Any]] = []
    for path in files:
        info = read_session(await tree.read(path) or "")
        sessions.append({"slug": path.rsplit("/", 1)[-1][:-3], "path": path, **info})
    lines = ["Active Debug Sessions", "", "---", "  #  Slug                    Status         Updated"]
    for i, s in enumerate(sessions, 1):
        lines.append(f"  {i}  {s['slug']:<23} {s['status']:<14} {s['updated'][:10]}")
        lines.append(f"     hypothesis: {s['hypothesis']}")
        lines.append(f"     next: {s['next_action']}")
        lines.append("")
    lines += ["---", "Run `/gsd:debug continue <slug>` to resume a session."]
    return sessions, "\n".join(lines)


async def list_sessions(tree: Any) -> dict[str, Any]:
    """The ``list`` subcommand, answered from the debug files before any agent: a table, or the message for no sessions."""
    files = await _session_files(tree)
    if not files:
        return {
            "status": "listed",
            "sessions": [],
            "report": "No active debug sessions. Run `/gsd:debug <issue description>` to start one.",
        }
    sessions, report = await _table(tree, files)
    return {"status": "listed", "sessions": sessions, "report": report}


async def session_status(tree: Any, slug: str | None) -> dict[str, Any]:
    """The ``status`` subcommand: the slug is sanitised first; the summary comes from the file (active or resolved)."""
    if not slug or not valid_slug(slug):
        return {"status": "not_found", "report": f"No debug session found with slug: {slug or ''}"}
    path = await _locate(tree, slug)
    if path is None:
        return {"status": "not_found", "report": f"No debug session found with slug: {slug}"}
    info = read_session(await tree.read(path) or "")
    report = "\n".join(
        [
            f"Status: {info['status']}",
            f"Trigger: {info['trigger']}",
            f"Updated: {info['updated']}",
            f"Hypothesis: {info['hypothesis']}",
            f"Next action: {info['next_action']}",
            f"Evidence entries: {info['evidence']}",
            f"Eliminated: {info['eliminated']}",
        ]
    )
    return {"status": "status", "debug_path": path, "report": report}


async def continue_session(tree: Any, runtime: Runtime[GSDContext], slug: str | None) -> dict[str, Any]:
    """The ``continue`` subcommand: load the session (the existing file is the context) and go to the manager."""
    if not slug or not valid_slug(slug) or not await tree.exists(f"{DEBUG_DIR}/{slug}.md"):
        return {
            "status": "not_found",
            "report": f"No active debug session found with slug: {slug or ''}. Check `/gsd:debug list` for active sessions.",
        }
    path = f"{DEBUG_DIR}/{slug}.md"
    info = read_session(await tree.read(path) or "")
    emit(
        runtime,
        "debug_continue",
        stage="debug",
        message=(
            f"Resuming: {slug}\nStatus: {info['status']}\nHypothesis: {info['hypothesis']}\n"
            f"Next action: {info['next_action']}\nEvidence entries: {info['evidence']}\nEliminated: {info['eliminated']}"
        ),
    )
    return {"debug_path": path, "goal": "find_and_fix"}


async def start(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Initialise: parse the arguments, then answer ``list`` and ``status`` from the files, load ``continue``'s session.

    Subcommands are handled before any agent.  For a new issue it also lists the active sessions (1d); when
    there are some and no description was given, the person picks a number to resume or describes a new issue.
    """
    tree = tree_of(runtime)
    config = await runtime.context.gsd_config()
    parsed: dict[str, Any] = (
        parse_debug_arguments(str(state["arguments"]))
        if state.get("arguments") is not None
        else {
            "subcommand": state.get("subcommand") or "debug",
            "slug": state.get("slug"),
            "issue": state.get("issue") or "",
            "diagnose_only": bool(state.get("diagnose_only")),
        }
    )
    if (
        not state.get("subcommand")
        and state.get("arguments") is None
        and state.get("slug")
        and not parsed["issue"]
    ):
        parsed["subcommand"] = "continue"
    sub = str(parsed["subcommand"])
    slug = (parsed.get("slug") or "").strip() or None
    update: dict[str, Any] = {
        "subcommand": sub,
        "slug": slug,
        "issue": parsed["issue"],
        "diagnose_only": parsed["diagnose_only"],
        "goal": "find_root_cause_only" if parsed["diagnose_only"] else "find_and_fix",
        "resumes": 0,
        "unchanged": 0,
        "last_next_action": None,
        "tdd_mode": bool(config.get("workflow.tdd_mode", False)),
    }
    if sub == "list":
        return {**update, **await list_sessions(tree)}
    if sub == "status":
        return {**update, **await session_status(tree, slug)}
    if sub == "continue":
        return {**update, **await continue_session(tree, runtime, slug)}
    update["arguments"] = str(state.get("arguments") or parsed["issue"])
    update["supplied"] = supplied_symptoms(update["arguments"])
    files = await _session_files(tree)
    if files and not parsed["issue"]:
        sessions, report = await _table(tree, files)
        question = runtime.context.prompts.question("core.debug.active_sessions").to_question(
            {"table": report}, data={"sessions": sessions}, stage="debug"
        )
        answer = await ask(question, runtime, state)
        text = answer.value.strip()
        if text.isdigit() and 1 <= int(text) <= len(sessions):
            chosen = sessions[int(text) - 1]
            return {
                **update,
                "subcommand": "continue",
                "slug": chosen["slug"],
                "debug_path": chosen["path"],
                "goal": "find_and_fix",
                "sessions": sessions,
            }
        update["issue"] = text
        update["arguments"] = text
        update["supplied"] = supplied_symptoms(text)
    return update


def _route_start(state: Mapping[str, Any]) -> str:
    if state.get("status") in ("listed", "status", "not_found"):
        return END
    if state.get("subcommand") == "continue":
        return "manager"
    return "gather_symptoms"


def _symptom_questions(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> list[Question]:
    supplied = state.get("supplied") or {}
    registry = runtime.context.prompts
    out: list[Question] = []
    for name in SYMPTOM_FIELDS:
        if name in supplied:
            out.append(
                registry.question(f"core.debug.symptom_confirm.{name}").to_question(
                    {"field": name, "value": supplied[name]},
                    stage="debug",
                    data={"field": name, "value": supplied[name]},
                )
            )
        else:
            out.append(
                registry.question(f"core.debug.symptom.{name}").to_question(
                    stage="debug", data={"field": name}
                )
            )
    return out


async def gather_symptoms(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Gather the five symptoms in one question call (a confirmation for each value supplied in the arguments).

    The slug is generated from the description by the rule of ``debug.md`` (lowercase, hyphens, no path
    characters, at most 30 characters).
    """
    questions = _symptom_questions(state, runtime)
    answers = await ask_many(questions, runtime, state)
    supplied = state.get("supplied") or {}
    symptoms: dict[str, str] = {}
    for name, answer in zip(SYMPTOM_FIELDS, answers, strict=True):
        if name in supplied and answer.chose("Accept as-is") and not answer.text:
            symptoms[name] = supplied[name]
        else:
            symptoms[name] = (answer.text if answer.text is not None else answer.value).strip()
    description = (
        str(state.get("issue") or "").strip()
        or symptoms.get("actual")
        or symptoms.get("expected")
        or "debug session"
    )
    return {"symptoms": symptoms, "issue": description, "answers": record(questions, answers)}


async def create_session(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Create ``.planning/debug/{slug}.md`` with its initial state, before the session manager runs."""
    tree = tree_of(runtime)
    base = slugify(str(state.get("issue") or "debug session"))
    slug, n = base, 1
    while await _locate(tree, slug) is not None:
        n += 1
        suffix = f"-{n}"
        slug = base[: SLUG_LIMIT - len(suffix)].rstrip("-") + suffix
    config = await runtime.context.gsd_config()
    path = f"{DEBUG_DIR}/{slug}.md"
    await tree.write(
        path,
        new_session_text(
            trigger=str(state.get("issue") or ""),
            symptoms=state.get("symptoms") or {},
            goal=str(state.get("goal") or "find_and_fix"),
            tdd_mode=bool(config.get("workflow.tdd_mode", False)),
            now=_now(),
        ),
    )
    emit(
        runtime,
        "debug_session",
        stage="debug",
        message=f"[debug] Session: {path}\n[debug] Status: investigating\n[debug] Delegating loop to session manager...",
    )
    return {"slug": slug, "debug_path": path}


async def manager_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    """The spawn prompt of the session manager; on a resume it carries ``resume: true``, ``resume_status`` and ``resume_next_action``."""
    config = await runtime.context.gsd_config()
    resuming = int(state.get("resumes", 0)) > 0
    values = {
        "slug": str(state.get("slug") or ""),
        "debug_dir": DEBUG_DIR,
        "tdd_mode": "true" if config.get("workflow.tdd_mode", False) else "false",
        "goal": str(state.get("goal") or "find_and_fix"),
        "resume": "true" if resuming else "",
        "resume_status": str(state.get("resume_status") or ""),
        "resume_next_action": str(state.get("resume_next_action") or ""),
    }
    return runtime.context.prompts.render(MANAGER_PROMPT, values)


def _store_manager(state: Mapping[str, Any], result: Any) -> dict[str, Any]:
    kind = classify_return(result)
    return {
        "manager_result": result.model_dump() if hasattr(result, "model_dump") else None,
        "session_marker": kind,
    }


MANAGER_SPEC = AgentSpec(role=MANAGER_ROLE, result=DebugSessionReturn, phase_type="debug")
manager = agent_node(MANAGER_SPEC, manager_task, stage="debug", update=_store_manager)
"""One run of ``gsd-debug-session-manager``: a cold start, or a resume with the resume parameters."""


def blocker_report(path: str, status: str, next_action: str, resumes: int, *, no_progress: bool) -> str:
    """The blocker report printed when the loop stops: the checkpoint path, status, next_action and why."""
    why = (
        f"{resumes} auto-resumes made no progress"
        if no_progress
        else f"{resumes} auto-resumes made; the hard cap is {MAX_RESUMES}"
    )
    return (
        f"Debug session blocked: {why}.\n\nCheckpoint: {path}\nStatus: {status}\nNext action: {next_action}\n\n"
        f"Resume with `/gsd:debug continue {path.rsplit('/', 1)[-1][:-3]}`."
    )


async def resume_check(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Classify the manager's return; resume it unless a terminal shape or a stop applies.

    Terminal: ``DEBUG SESSION COMPLETE`` (``complete``, or ``abandoned`` with its ``Status: ABANDONED``
    line).  Anything else resumes without a question to the person: ``status`` and ``next_action`` are read
    from the debug file and the manager is re-run with the resume parameters.  Stops: two consecutive
    resumes with ``next_action`` unchanged, or three resumes in all (the no-progress check comes first).
    """
    kind = state.get("session_marker") or "resume"
    path = str(state.get("debug_path") or f"{DEBUG_DIR}/{state.get('slug')}.md")
    if kind in ("complete", "abandoned"):
        return {"status": kind}
    tree = tree_of(runtime)
    located = path if await tree.exists(path) else await _locate(tree, str(state.get("slug") or ""))
    info = read_session(await tree.read(located) or "") if located else {"status": "", "next_action": ""}
    next_action = str(info["next_action"])
    status = str(info["status"])
    resumes = int(state.get("resumes", 0))
    unchanged = int(state.get("unchanged", 0))
    if resumes >= 1:  # this return came from a resumed run: compare next_action alone, never `updated`
        unchanged = unchanged + 1 if next_action == (state.get("last_next_action") or "") else 0
        if unchanged >= MAX_UNCHANGED:
            report = blocker_report(path, status, next_action, resumes, no_progress=True)
            emit(runtime, "blocker", stage="debug", message=report)
            return {"status": "stopped_no_progress", "report": report, "unchanged": unchanged}
    if resumes >= MAX_RESUMES:
        report = blocker_report(path, status, next_action, resumes, no_progress=False)
        emit(runtime, "blocker", stage="debug", message=report)
        return {"status": "stopped_cap", "report": report, "unchanged": unchanged}
    if located:
        text = await tree.read(located) or ""
        await tree.write(
            located, set_session_loop(text, resume_count=resumes + 1, last_next_action=next_action)
        )
    emit(
        runtime,
        "debug_resume",
        stage="debug",
        message=f"[debug] Non-terminal return: resuming the session manager ({resumes + 1}/{MAX_RESUMES}) from status {status}, next action {next_action}",
    )
    return {
        "resumes": resumes + 1,
        "unchanged": unchanged,
        "last_next_action": next_action,
        "resume_status": status,
        "resume_next_action": next_action,
        "session_marker": "",
    }


def _after_resume_check(state: Mapping[str, Any]) -> str:
    return (
        END
        if state.get("status") in ("complete", "abandoned", "stopped_no_progress", "stopped_cap")
        else "manager"
    )


async def finish(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The compact summary of a finished session, as an event."""
    emit(
        runtime,
        "debug_done",
        stage="debug",
        message=f"debug session {state.get('slug')}: {state.get('status')}",
    )
    return {}


def build_debug_graph(
    *, checkpointer: Any = None, store: Any = None, name: str = "gsd_debug"
) -> CompiledStateGraph[DebugState, GSDContext, DebugInput, DebugOutput]:
    """Build the debug graph (see the module docstring).

    ``start`` -> ``gather_symptoms`` -> ``create_session`` -> ``manager`` -> ``resume_check`` (-> ``manager``
    again, without asking the person, until a terminal return or a stop).  ``checkpointer`` follows
    LangGraph's semantics (``None`` inherits the parent's when mounted); ``store`` is passed to ``compile``.
    """
    builder: StateGraph[DebugState, GSDContext, DebugInput, DebugOutput] = StateGraph(
        DebugState, context_schema=GSDContext, input_schema=DebugInput, output_schema=DebugOutput
    )
    start_node: Any = start
    builder.add_node("start", start_node)
    builder.add_conditional_edges("start", _route_start, ["gather_symptoms", "manager", END])
    gather_node: Any = gather_symptoms
    builder.add_node("gather_symptoms", gather_node)
    builder.add_edge("gather_symptoms", "create_session")
    add_code_node(builder, "create_session", create_session)
    builder.add_edge("create_session", "manager")
    add_agent_node(builder, "manager", manager)
    builder.add_edge("manager", "resume_check")
    add_code_node(builder, "resume_check", resume_check)
    builder.add_conditional_edges("resume_check", _after_resume_check, ["manager", END])
    builder.add_edge(START, "start")
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


__all__ = [
    "ContinueRequired",
    "DebugInput",
    "DebugOutput",
    "DebugSessionComplete",
    "DebugSessionReturn",
    "DiagnoseInput",
    "DiagnoseOutput",
    "DiagnosisItem",
    "DiagnosisReturn",
    "GapRecord",
    "InvestigationInconclusive",
    "RootCauseFound",
    "build_debug_graph",
    "build_diagnose_graph",
    "classify_return",
    "diagnosis_item",
    "parse_debug_arguments",
    "read_session",
    "slugify",
    "supplied_symptoms",
    "valid_slug",
]
