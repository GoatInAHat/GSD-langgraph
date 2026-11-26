"""The discuss, spec and MVP stages of the gsd-core edition (graphs 4 and 5 of the design, section 3.11).

``discuss-phase`` extracts the implementation decisions that research and planning need and writes
``NN-CONTEXT.md``; ``spec-phase`` locks what a phase delivers in ``NN-SPEC.md`` before the discussion;
``mvp-phase`` turns a phase into a vertical MVP slice.  Each is performed by the model with the person: a
*session-model role* run as a conversation loop (:func:`gsd_langgraph.agents.conversation_graph`), whose
system prompt is the carried upstream workflow and whose first message is the carried command with the
facts the workflow's ``init`` step computed.  The graphs around it do what upstream's orchestration did in
shell: resolve the flags, run the ``discuss:pre`` and ``discuss:post`` hooks, check the result, commit.

Flags (:func:`resolve_mode`).  The input is a set of flags, resolved by upstream's routing table
(``discuss-phase.md``) and its combination rules (the "Combination rules" of each mode file):

* ``power`` wins over ``auto`` (power mode is incompatible with autonomous selection);
* the overlays apply in the fixed order ``analyze``, ``batch``, ``text``; ``text`` and ``batch`` are no-ops
  under ``auto`` (there is no one to render them for); ``analyze`` still applies under ``auto``;
* ``all`` selects every gray area and is **not** an advance trigger; ``advance`` is true for ``auto``,
  ``chain`` and the config keys ``workflow.auto_advance`` and ``workflow._auto_chain_active``, and the caller
  then goes on to plan-phase (upstream's ``auto_advance`` step, which the graph does not run);
* ``advisor`` applies when the flag is given or ``.planning/USER-PROFILE.md`` exists (upstream looks in the
  user's home directory, which no workspace contains; the profiler that writes the file is not carried);
* the assumptions workflow applies when ``workflow.discuss_mode`` is ``assumptions``;
* ``smart`` (the autonomous driver's classified discussion, ``references/autonomous-smart-discuss.md``) is
  given only by the phase graph and wins over ``assumptions``, as it does in the autonomous driver.

A discussion is a single pass: the graph never re-enters the role of its own accord.  When CONTEXT.md is
missing afterwards, the stage ends as ``blocked`` and asks nothing: upstream has no such question in the
discussion, and in the autonomous driver a missing CONTEXT.md goes to the one blocker of the phase graph,
whose retries are counted against its ceiling.  A caller that runs the stage alone and wants a retry offered
sets ``retry_on_missing_context`` in the input: the person is then asked ``core.discuss.no_context`` (Fix
and retry / Stop) once, and a second failure ends the stage as ``blocked``.  The switch has no effect under
``auto`` or ``smart``, where a discussion must be single-pass.  ``workflow.max_discuss_passes`` stays in the config as the unused key it is
upstream.

The edge-completeness probe of ``spec-phase`` is the ``edge_probe`` tool (:func:`edge_probe_tool`), which
replaces the compiled engine that the workflow ran in shell.  Extension points: ``Step`` and ``Gate`` hooks at
``discuss:pre`` and ``discuss:post`` (what contributions they make into the role ``orchestrator`` is
appended to the discussion's system prompt), ``PromptRegistry`` overrides of any carried text, and the
context's ``policy``, which may answer the discussion's questions in the person's place.
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from langchain_core.tools import BaseTool
from langgraph.config import get_config
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict

from gsd_langgraph.agents import AgentSpec, conversation_graph
from gsd_langgraph.config import parse_frontmatter
from gsd_langgraph.context import GSDContext
from gsd_langgraph.core.nodes import add_code_node, add_hook_point, ask_node, commit_node, emit
from gsd_langgraph.core.state import PhaseRef, StageState
from gsd_langgraph.hooks import BlockedInfo
from gsd_langgraph.interaction import Answer, Question
from gsd_langgraph.planning import PlanningTree, analyze_roadmap
from gsd_langgraph.planning.edge_probe import ProbeError, Requirement, analyze_coverage
from gsd_langgraph.planning.phase import find_phase
from gsd_langgraph.planning.phase_id import generate_slug, normalize_phase_name, phase_directory_name
from gsd_langgraph.planning.roadmap import parse_roadmap
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.tools.env import make_tool
from gsd_langgraph.workspace.protocol import WorkspaceError

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph


DiscussFlag = Literal["auto", "chain", "all", "text", "batch", "analyze", "power", "advisor", "smart"]
"""The flags of ``build_discuss_graph`` (upstream's, plus ``advisor`` and ``smart``, which upstream derives)."""

DISCUSS_FLAGS: tuple[str, ...] = (
    "power",
    "auto",
    "chain",
    "all",
    "analyze",
    "batch",
    "text",
    "advisor",
    "smart",
)
"""Every flag, in the order the arguments are rendered."""

USER_PROFILE_PATH = ".planning/USER-PROFILE.md"
"""Where the advisor mode looks for the user's profile (see the module docstring)."""

ORCHESTRATOR = "orchestrator"
"""The role that the discuss loop-host declares (``agent-roles: orchestrator``): hook contributions into it reach the discussion."""

_MODE_DIR = "core/workflows/discuss-phase/modes"
_WATCH = "_watch"  # the conversation's input carries what its completion check watches, under this key

_WORKFLOWS = {
    "standard": "core/workflows/discuss-phase",
    "power": "core/workflows/discuss-phase-power",
    "assumptions": "core/workflows/discuss-phase-assumptions",
    "smart": "core/references/autonomous-smart-discuss",
}
_COMMAND = "core/commands/discuss-phase"
_SPEC_WORKFLOW, _SPEC_COMMAND = "core/workflows/spec-phase", "core/commands/spec-phase"
_MVP_WORKFLOW, _MVP_COMMAND = "core/workflows/mvp-phase", "core/commands/mvp-phase"
_MINIMAL_CONTEXT = "core/workflows/autonomous/templates/minimal-context"


# -- flags --------------------------------------------------------------------------------------------------
class DiscussMode(BaseModel):
    """The resolved mode of one discussion (:func:`resolve_mode`)."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["standard", "power", "assumptions", "smart"]
    auto: bool = False
    chain: bool = False
    all_areas: bool = False
    analyze: bool = False
    batch: bool = False
    text: bool = False
    advisor: bool = False
    advance: bool = False
    texts: tuple[str, ...] = ()
    """Registry keys of the mode texts appended to the role's system prompt, in order."""
    arguments: str = ""
    """The typed input as the text a person would have typed after the command name."""

    @property
    def workflow(self) -> str:
        """The registry key of the workflow that is the role's system prompt."""
        return _WORKFLOWS[self.kind]


def render_arguments(phase: str, flags: Sequence[str] | frozenset[str], batch_size: int | None = None) -> str:
    """The phase and its flags as upstream's ``$ARGUMENTS`` (``smart`` is the phase graph's, not an argument)."""
    out = [phase]
    for flag in DISCUSS_FLAGS:
        if flag in flags and flag != "smart":
            out.append(f"--batch={batch_size}" if flag == "batch" and batch_size else f"--{flag}")
    return " ".join(out)


def resolve_mode(
    phase: str,
    flags: Sequence[str] | frozenset[str] = frozenset(),
    *,
    discuss_mode: str = "discuss",
    text_mode: bool = False,
    auto_advance: bool = False,
    advisor_profile: bool = False,
    batch_size: int | None = None,
) -> DiscussMode:
    """Resolve flags and config into a mode: upstream's routing table and combination rules (module docstring).

    ``advisor_profile`` is whether a user profile exists; ``text_mode`` is ``workflow.text_mode``;
    ``auto_advance`` is ``workflow.auto_advance`` or the persisted chain flag.  The texts follow the order of
    the table: the mode body (``auto`` or ``advisor`` or ``default``), then ``all``, ``chain`` (under ``auto``
    too), and the overlays ``analyze``, ``batch``, ``text``.
    """
    f = frozenset(str(x) for x in flags)
    if "power" in f:
        kind: Literal["standard", "power", "assumptions", "smart"] = "power"
    elif "smart" in f:
        kind = "smart"
    elif discuss_mode == "assumptions":
        kind = "assumptions"
    else:
        kind = "standard"
    auto = "auto" in f and kind != "power"
    chain = "chain" in f
    text = ("text" in f or text_mode) and not auto
    batch = "batch" in f and not auto
    analyze = "analyze" in f
    all_areas = "all" in f
    advisor = ("advisor" in f or advisor_profile) and kind == "standard"
    advance = auto or chain or auto_advance
    texts: list[str] = []
    if kind == "standard":
        if advisor:
            texts.append("advisor")
        if auto:
            texts.append("auto")
        if not advisor and not auto:
            texts.append("default")
        if all_areas:
            texts.append("all")
        if chain or auto:
            texts.append("chain")
        if analyze:
            texts.append("analyze")
        if batch:
            texts.append("batch")
        if text:
            texts.append("text")
    elif kind == "power":
        texts.append("power")
        if chain:
            texts.append("chain")
    elif kind == "assumptions":
        if text:
            texts.append("text")
    elif text:
        texts.append("text")
    return DiscussMode(
        kind=kind,
        auto=auto,
        chain=chain,
        all_areas=all_areas,
        analyze=analyze,
        batch=batch,
        text=text,
        advisor=advisor,
        advance=advance,
        texts=tuple(f"{_MODE_DIR}/{name}" for name in texts),
        arguments=render_arguments(phase, f, batch_size),
    )


# -- facts the init step computed ---------------------------------------------------------------------------
_PLAIN_SPEC = re.compile(r"(^|-)SPEC\.md$")
_OTHER_SPEC = re.compile(r"-(AI|UI)-SPEC\.md$")


async def phase_facts(ctx: GSDContext, phase: str) -> dict[str, Any]:
    """What ``init phase-op`` reports to the discussion, spec and MVP workflows, computed from the workspace.

    ``phase_found`` (the roadmap or a phase directory has the phase), ``phase_number``, ``phase_name``,
    ``phase_slug``, ``padded_phase``, ``phase_dir`` (the existing directory, else ``None``),
    ``expected_phase_dir``, ``has_research``, ``has_context``, ``has_plans``, ``has_verification``,
    ``plan_count``, ``roadmap_exists``, ``planning_exists``, ``has_spec``, ``spec_path`` (a plain
    ``*-SPEC.md``, never ``*-AI-SPEC.md`` or ``*-UI-SPEC.md``), ``commit_docs``, ``text_mode``,
    ``response_language``, the paths of STATE, REQUIREMENTS and ROADMAP, and the roadmap's ``goal`` and
    ``mode`` of the phase.
    """
    tree = PlanningTree(ctx.workspace)
    config = await ctx.gsd_config()
    roadmap_text = await tree.read_planning("ROADMAP.md")
    entry = parse_roadmap(roadmap_text).phase(phase) if roadmap_text else None
    info = await find_phase(tree, phase)
    padded = normalize_phase_name(info.phase_number or phase)
    name = entry.name if entry else (info.phase_slug or None)
    slug = generate_slug(entry.name) if entry else info.phase_slug
    expected = f"{tree.phases}/{phase_directory_name(padded, slug or '')}"
    directory = info.directory
    files = await tree.files(directory) if directory else []
    spec = next((f for f in files if _PLAIN_SPEC.search(f) and not _OTHER_SPEC.search(f)), None)
    return {
        "phase_found": bool(entry or info.found),
        "phase_number": info.phase_number or phase,
        "phase_name": name,
        "phase_slug": slug,
        "padded_phase": padded,
        "phase_dir": directory,
        "expected_phase_dir": expected,
        "has_research": info.has_research,
        "has_context": info.has_context,
        "has_plans": bool(info.plans),
        "has_verification": info.has_verification,
        "plan_count": len(info.plans),
        "roadmap_exists": roadmap_text is not None,
        "planning_exists": await ctx.workspace.exists(tree.path("ROADMAP.md"))
        or await ctx.workspace.exists(tree.path("PROJECT.md"))
        or bool(directory),
        "has_spec": spec is not None,
        "spec_path": f"{directory}/{spec}" if directory and spec else None,
        "state_path": tree.path("STATE.md"),
        "requirements_path": tree.path("REQUIREMENTS.md"),
        "roadmap_path": tree.path("ROADMAP.md"),
        "planning_path": tree.planning,
        "commit_docs": config.effective_commit_docs,
        "text_mode": bool(config.workflow.text_mode),
        "response_language": await ctx.response_language(),
        "goal": entry.goal if entry else None,
        "mode": entry.mode if entry else None,
    }


def context_path(facts: Mapping[str, Any]) -> str:
    """``<phase dir>/<padded>-CONTEXT.md`` (the directory the role writes to: the existing one, else the expected one)."""
    return f"{facts.get('phase_dir') or facts['expected_phase_dir']}/{facts['padded_phase']}-CONTEXT.md"


def spec_file(facts: Mapping[str, Any]) -> str:
    """``<phase dir>/<padded>-SPEC.md``."""
    return f"{facts.get('phase_dir') or facts['expected_phase_dir']}/{facts['padded_phase']}-SPEC.md"


async def mvp_status(ctx: GSDContext, phase: str) -> tuple[str, str]:
    """``(DISK_STATUS, STATUS)`` as step 2 of ``mvp-phase.md`` derives them.

    The disk status alone decides completion (ADR-3180 section 7.4: a roadmap checkbox carries no machine
    authority): ``complete`` is ``completed``; ``planned``, ``partial`` and ``executed`` are ``in_progress``;
    anything else is ``not_started``.
    """
    analysis = await analyze_roadmap(PlanningTree(ctx.workspace))
    key = normalize_phase_name(phase)
    disk = next((p.disk_status for p in analysis.phases if normalize_phase_name(p.number) == key), "")
    if disk == "complete":
        return disk, "completed"
    if disk in ("planned", "partial", "executed"):
        return disk, "in_progress"
    return disk, "not_started"


async def write_minimal_context(ctx: GSDContext, facts: Mapping[str, Any]) -> str:
    """Write the minimal CONTEXT.md of ``workflow.skip_discuss`` (the carried template) and return its path."""
    goal = facts.get("goal") or ""
    text = ctx.prompts.render(
        _MINIMAL_CONTEXT,
        {
            "phase_num": facts["phase_number"],
            "phase_name": facts.get("phase_name") or "",
            "date": datetime.now(UTC).date().isoformat(),
            "goal": goal,
        },
    )
    path = context_path(facts)
    await ctx.workspace.write_text(path, text)
    return path


# -- result models: the description of the result tool is glue ----------------------------------------------
def result_models() -> SimpleNamespace:
    """The result models of the three roles (:mod:`gsd_langgraph.results`), whose tool descriptions are glue.

    ``discuss``/``spec`` end with ``outcome`` ``written`` or ``exited``; ``mvp`` with ``applied`` or ``exited``.
    The descriptions are read from the run's registry when the agent is built.
    """
    from gsd_langgraph.results import DiscussionDone, MvpDone, SpecDone

    return SimpleNamespace(discuss=DiscussionDone, spec=SpecDone, mvp=MvpDone)


# -- the edge_probe tool --------------------------------------------------------------------------------------
def edge_probe_tool(prompts: PromptRegistry | None = None) -> BaseTool:
    """The ``edge_probe`` tool of the spec role: the coverage report of the requirements of a SPEC.

    It replaces the compiled ``edge-probe.cjs`` engine that ``spec-phase.md`` ran in shell (the port is
    :mod:`gsd_langgraph.planning.edge_probe`).  It refuses, as the workflow's guards did, an empty array, a
    requirement that still holds the ``<replace: …>`` placeholder, and (failing closed) an invalid shape or
    bad input, with the reason as the tool's error; it returns the report as JSON.  ``prompts`` is the
    run's registry (``GSDContext.prompts``), whose glue gives the tool's descriptions.
    """
    glue = (prompts or PromptRegistry.default()).data("glue/discuss")

    async def run(requirements: list[dict[str, Any]]) -> str:
        from langchain_core.tools import ToolException

        if not isinstance(requirements, list) or not requirements:
            raise ToolException(
                "edge-probe requirements are empty or invalid — populate them from the SPEC Requirements"
            )
        for item in requirements:
            text = item.get("text") if isinstance(item, dict) else None
            if not isinstance(text, str) or not text.strip() or "<replace:" in text:
                raise ToolException(
                    "edge-probe requirements JSON is empty/invalid or still holds the <replace: …> placeholder — "
                    "populate the requirements from the SPEC Requirements before Step 5.5 runs"
                )
        try:
            report = analyze_coverage([Requirement.model_validate(r) for r in requirements])
        except (ProbeError, ValueError) as error:
            raise ToolException(
                f"edge-probe engine failed (invalid shapes or bad input): {error} — fix the requirement(s) "
                "and run again; never proceed with empty coverage"
            ) from error
        return json.dumps(report.as_upstream(), ensure_ascii=False, indent=2)

    schema = {
        "type": "object",
        "properties": {
            "requirements": {
                "type": "array",
                "description": glue["edge_probe_requirements"]["text"],
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "text": {"type": "string"},
                        "text_en": {"type": "string"},
                        "shapes": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["id", "text"],
                },
            }
        },
        "required": ["requirements"],
    }
    return make_tool("edge_probe", glue["edge_probe_tool"]["text"], schema, run)


# -- assembling a role's first message -----------------------------------------------------------------------
def _sha(text: str | None) -> str:
    return hashlib.sha256((text or "").encode()).hexdigest()


def render_inputs(prompts: PromptRegistry, blocks: Mapping[str, Any]) -> str:
    """Glue: the line that introduces the labelled inputs, then each block (JSON values fenced)."""
    out = [prompts.data("glue/discuss")["inputs_intro"]["text"], ""]
    for label, value in blocks.items():
        if isinstance(value, Mapping | list):
            out.append(f"{label}:\n```json\n{json.dumps(value, ensure_ascii=False, indent=2)}\n```")
        elif value is None or value == "":
            out.append(f"{label}: (empty)")
        else:
            out.append(f"{label}: {value}")
    return "\n".join(out) + "\n"


def _first_message(
    prompts: PromptRegistry, command: str | None, arguments: str, blocks: Mapping[str, Any]
) -> str:
    parts: list[str] = []
    if command is not None:
        parts.append(prompts.expand_includes(prompts.render(command, {"arguments": arguments})).strip())
    parts.append(render_inputs(prompts, blocks))
    return "\n\n".join(parts)


@functools.cache
def _allowed_tools(command: str) -> tuple[str, ...]:
    meta, _ = parse_frontmatter(PromptRegistry.default().text(command))
    return tuple(str(t) for t in meta.get("allowed-tools", ()))


async def _watched_done(state: Mapping[str, Any], ctx: GSDContext) -> bool:
    """The completion check: the watched file exists, differs from what it was at the start, and has its anchor."""
    watch = (state.get("contributions") or {}).get(_WATCH) or []
    if len(watch) < 3:
        return False
    path, baseline, anchor = watch[0], watch[1], watch[2]
    try:
        text = await ctx.workspace.read_text(path)
    except (FileNotFoundError, IsADirectoryError):
        return False
    return _sha(text) != baseline and (not anchor or anchor in text)


def _conversation(
    workflow: str,
    text_overlay: bool,
    result: type[BaseModel],
    tools: Sequence[str],
    extra: Callable[[PromptRegistry], Sequence[BaseTool]] | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """The conversation loop of one session-model role; with the text overlay the role has no AskUserQuestion.

    ``extra`` builds the role's extra tools from the run's registry.
    """
    spec = AgentSpec(
        role=workflow,
        result=result,
        tools=tuple(tools),
        phase_type="discuss",
        exclude_tools=("AskUserQuestion",) if text_overlay else (),
    )
    return conversation_graph(
        spec,
        done=_watched_done,
        extra_tools=(lambda _state, runtime: list(extra(runtime.context.prompts))) if extra else None,
        contributions_key="discuss",
        name=f"conversation:{workflow.rsplit('/', 1)[-1]}{':text' if text_overlay else ''}",
    )


# -- the discuss graph ----------------------------------------------------------------------------------------
class DiscussInput(TypedDict, total=False):
    """Input of :func:`build_discuss_graph`."""

    phase: str | int | PhaseRef
    flags: Sequence[str]
    batch_size: int | None
    skip_configured: bool
    retry_on_missing_context: bool
    """Opt-in: ask ``core.discuss.no_context`` once when CONTEXT.md is missing (never under auto or smart)."""


class DiscussOutput(TypedDict, total=False):
    """Output of :func:`build_discuss_graph`."""

    context_path: str | None
    status: Literal["written", "skipped", "blocked"]
    advance: bool


class DiscussState(StageState, total=False):
    """State of :func:`build_discuss_graph`."""

    flags: Sequence[str]
    batch_size: int | None
    skip_configured: bool
    retry_on_missing_context: bool
    facts: dict[str, Any]
    mode_info: DiscussMode
    conv_status: str
    outcome: str | None
    retries: int
    context_path: str | None
    status: Literal["written", "skipped", "blocked"]
    advance: bool


def _phase_text(state: Mapping[str, Any]) -> str:
    phase = state.get("phase")
    if isinstance(phase, PhaseRef):
        return phase.number
    if isinstance(phase, Mapping):
        return str(phase.get("number"))
    return str(phase)


def build_discuss_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    name: str = "gsd_discuss",
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """The discuss stage (``/gsd:discuss-phase``): flags in, CONTEXT.md out, in a single pass.

    Input ``{phase, flags, batch_size?, skip_configured?, retry_on_missing_context?}``; output
    ``{context_path, status, advance}`` with ``status`` ``written``, ``skipped`` (the person chose Skip or
    Cancel, or ``workflow.skip_discuss`` wrote the minimal context) or ``blocked`` (the phase is missing, a
    blocking gate blocked, or CONTEXT.md is missing; the caller's blocker decides what follows).  ``advance`` tells the caller to go on to plan-phase.
    ``skip_configured`` (or the ``smart`` flag) makes the stage honour ``workflow.skip_discuss``, as the
    autonomous driver does.  Flow: ``load`` → ``resolve_mode`` → ``discuss:pre`` → ``discuss`` (a
    conversation loop) → ``check`` → ``discuss:post`` → ``finish`` (commit and session record).
    ``checkpointer`` follows LangGraph's semantics: ``None`` inherits the parent's when mounted.
    """
    tools = _allowed_tools(_COMMAND)
    models = result_models()
    conversations = {
        (kind, text): _conversation(workflow, text, models.discuss, tools)
        for kind, workflow in _WORKFLOWS.items()
        for text in ((False, True) if kind != "power" else (False,))
    }

    async def load(state: DiscussState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        ctx = runtime.context
        phase = _phase_text(state)
        facts = await phase_facts(ctx, phase)
        ref = PhaseRef(
            number=str(facts["phase_number"]),
            padded=facts["padded_phase"],
            name=facts.get("phase_name") or "",
            slug=facts.get("phase_slug") or "",
            dir=facts.get("phase_dir") or facts["expected_phase_dir"],
        )
        update: dict[str, Any] = {"phase": ref, "facts": facts, "retries": 0}
        if not facts["phase_found"]:
            emit(
                runtime,
                "phase_not_found",
                stage="discuss",
                phase=phase,
                message=f"Phase {phase} not found in roadmap.",
            )
            return {
                **update,
                "status": "blocked",
                "advance": False,
                "context_path": None,
                "blocked": BlockedInfo(point="discuss:pre", message=f"Phase {phase} not found in roadmap."),
            }
        config = await ctx.gsd_config()
        flags = frozenset(state.get("flags") or ())
        if config.workflow.skip_discuss and ("smart" in flags or state.get("skip_configured")):
            path = await write_minimal_context(ctx, facts)
            emit(runtime, "skipped", stage="discuss", phase=phase, message="workflow.skip_discuss", path=path)
            return {**update, "status": "skipped", "advance": False, "context_path": path}
        return update

    async def resolve(state: DiscussState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        ctx = runtime.context
        config = await ctx.gsd_config()
        facts = state["facts"]
        mode = resolve_mode(
            facts["phase_number"],
            state.get("flags") or (),
            discuss_mode=str(config.workflow.discuss_mode),
            text_mode=bool(config.workflow.text_mode),
            auto_advance=bool(config.workflow.auto_advance or config.workflow.auto_chain_active),
            advisor_profile=await ctx.workspace.exists(USER_PROFILE_PATH),
            batch_size=state.get("batch_size"),
        )
        emit(
            runtime,
            "mode",
            stage="discuss",
            phase=_phase_text(state),
            message=mode.kind,
            texts=list(mode.texts),
        )
        return {"mode_info": mode, "advance": mode.advance, "context_path": context_path(facts)}

    async def discuss(state: DiscussState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        ctx = runtime.context
        mode: DiscussMode = state["mode_info"]
        facts = state["facts"]
        path = context_path(facts)
        baseline = (
            _sha(await ctx.workspace.read_text(path)) if await ctx.workspace.exists(path) else _sha(None)
        )
        blocks: dict[str, Any] = {}
        if mode.kind == "smart":
            blocks = {"PHASE_NUM": facts["phase_number"], "PHASE_STATE": facts}
            command = None
        else:
            blocks = {
                "PHASE": facts["phase_number"],
                "GSD_WS": "",
                "ADVISOR_MODE": "true" if mode.advisor else "false",
                "INIT": facts,
            }
            command = _COMMAND
        task = _first_message(ctx.prompts, command, mode.arguments, blocks)
        compact = await ctx.compact()
        mode_texts = [ctx.prompts.text(key, compact=compact).strip() for key in mode.texts]
        fragments = list((state.get("contributions") or {}).get(ORCHESTRATOR, ()))
        conv = conversations[(mode.kind, mode.text and mode.kind != "power")]
        out = await conv.ainvoke(
            {
                "task": task,
                "contributions": {
                    "discuss": [*mode_texts, *fragments],
                    _WATCH: [path, baseline, "<decisions>"],
                },
            },
            get_config(),
        )
        result = out.get("result")
        return {
            "conv_status": out.get("status", ""),
            "outcome": getattr(result, "outcome", None),
            "answers": list(out.get("answers") or []),
        }

    async def check(state: DiscussState, runtime: Runtime[GSDContext]) -> Command[Any]:
        ctx = runtime.context
        facts = state["facts"]
        tree = PlanningTree(ctx.workspace)
        info = await find_phase(tree, str(facts["phase_number"]))
        path = (
            f"{info.directory}/{facts['padded_phase']}-CONTEXT.md" if info.directory else context_path(facts)
        )
        exists = await ctx.workspace.exists(path)
        if state.get("outcome") == "exited":
            # the person chose Skip or Cancel (or the role found nothing to do): upstream exits the workflow
            return Command(
                goto=END,
                update={"status": "skipped", "context_path": path if exists else None, "advance": False},
            )
        if exists and "<decisions>" in await ctx.workspace.read_text(path):
            return Command(goto="checked", update={"context_path": path})
        mode: DiscussMode = state["mode_info"]
        may_retry = (
            bool(state.get("retry_on_missing_context"))
            and not mode.auto
            and mode.kind != "smart"
            and state.get("retries", 0) < 1
        )
        if may_retry:
            return Command(goto="no_context")
        message = (
            "Discuss did not produce CONTEXT.md after a retry."
            if state.get("retries", 0)
            else f"Discuss for phase {facts['phase_number']} did not produce CONTEXT.md."
        )
        return Command(goto="blocked", update={"blocked": BlockedInfo(point="discuss:post", message=message)})

    def no_context_question(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Question:
        facts = state["facts"]
        return runtime.context.prompts.question("core.discuss.no_context").to_question(
            {"phase": facts["phase_number"], "name": facts.get("phase_name") or ""},
            phase=str(facts["phase_number"]),
            stage="discuss",
        )

    def after_no_context(
        state: Mapping[str, Any], questions: list[Question], answers: list[Answer]
    ) -> Command[Any]:
        if answers[0].chose("Stop"):
            return Command(
                goto="blocked",
                update={
                    "blocked": BlockedInfo(point="discuss:post", message="The person stopped: no CONTEXT.md.")
                },
            )
        return Command(goto="discuss", update={"retries": state.get("retries", 0) + 1})

    async def checked(state: DiscussState) -> dict[str, Any]:
        return {}

    async def finish(state: DiscussState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        ctx = runtime.context
        mode: DiscussMode = state["mode_info"]
        facts = state["facts"]
        path = str(state["context_path"])
        if mode.kind in ("standard", "assumptions"):
            suffix = " (assumptions mode)" if mode.kind == "assumptions" else ""
            await commit_context(state, runtime, suffix)
            await record_session(ctx, facts, path, suffix)
            await _commit(
                state,
                runtime,
                f"docs(state): record phase {facts['phase_number']} context session",
                [str(facts["state_path"])],
            )
        return {"status": "written", "advance": mode.advance, "context_path": path}

    async def blocked(state: DiscussState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        path = state.get("context_path")
        present = bool(path) and await runtime.context.workspace.exists(str(path))
        return {"status": "blocked", "advance": False, "context_path": path if present else None}

    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        DiscussState, context_schema=GSDContext, input_schema=DiscussInput, output_schema=DiscussOutput
    )
    add_code_node(builder, "load", load)
    add_code_node(builder, "resolve_mode", resolve)
    builder.add_node("discuss", discuss, retry_policy=None)
    builder.add_node("check", check, destinations=("checked", "no_context", "blocked", END))
    no_context_node: Any = ask_node(no_context_question, then=after_no_context)
    builder.add_node("no_context", no_context_node, destinations=("discuss", "blocked"))
    builder.add_node("checked", checked)
    add_code_node(builder, "finish", finish)
    builder.add_node("blocked", blocked)
    builder.add_edge(START, "load")
    builder.add_conditional_edges(
        "load",
        lambda s: END if s.get("status") in ("blocked", "skipped") else "resolve_mode",
        [END, "resolve_mode"],
    )
    paths = lambda s: {"context": str(context_path(s["facts"]))}  # noqa: E731
    add_hook_point(
        builder, "discuss:pre", stage="discuss", source="resolve_mode", next_node="discuss", paths=paths
    )
    builder.add_edge("discuss", "check")
    add_hook_point(
        builder, "discuss:post", stage="discuss", source="checked", next_node="finish", paths=paths
    )
    builder.add_edge("finish", END)
    builder.add_edge("blocked", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


async def _commit(
    state: Mapping[str, Any], runtime: Runtime[GSDContext], message: str, paths: Sequence[str]
) -> None:
    """``GitWorkspace.commit`` of ``paths``; a workspace that is not in a repository has nothing to commit to."""
    try:
        await commit_node(message, list(paths))(state, runtime)
    except WorkspaceError as error:
        emit(runtime, "commit_skipped", stage="discuss", message=str(error), paths=list(paths))


async def commit_context(state: Mapping[str, Any], runtime: Runtime[GSDContext], suffix: str = "") -> None:
    """Commit CONTEXT.md and DISCUSSION-LOG.md as the ``git_commit`` step of the workflow does.

    Runs after the ``discuss:post`` hooks, through ``GitWorkspace.commit`` and only when ``commit_docs``
    holds; with nothing to commit it records nothing.  ``suffix`` is `` (assumptions mode)`` for that workflow.
    """
    facts = state["facts"]
    path = str(state["context_path"])
    log = path.removesuffix("-CONTEXT.md") + "-DISCUSSION-LOG.md"
    await _commit(
        state, runtime, f"docs({facts['padded_phase']}): capture phase context{suffix}", [path, log]
    )


async def record_session(ctx: GSDContext, facts: Mapping[str, Any], path: str, suffix: str = "") -> None:
    """``state record-session`` of the ``update_state`` step: STATE.md gets the stop point and the resume file.

    Runs the ported verb of :mod:`gsd_langgraph.planning.cli` in the workspace; a project without a STATE.md
    is left as it is (upstream's verb reports it and changes nothing).
    """
    from gsd_langgraph.planning.cli import run_in_process

    await run_in_process(
        [
            "state",
            "record-session",
            "--stopped-at",
            f"Phase {facts['phase_number']} context gathered{suffix}",
            "--resume-file",
            path,
        ],
        ctx.workspace,
    )


# -- the spec graph ---------------------------------------------------------------------------------------------
class SpecInput(TypedDict, total=False):
    """Input of :func:`build_spec_graph`."""

    phase: str | int | PhaseRef
    auto: bool
    text: bool


class SpecOutput(TypedDict, total=False):
    """Output of :func:`build_spec_graph`."""

    spec_path: str | None
    status: Literal["written", "skipped", "blocked"]


class SpecState(StageState, total=False):
    """State of :func:`build_spec_graph`."""

    auto: bool
    text: bool
    facts: dict[str, Any]
    outcome: str | None
    conv_status: str
    baseline: str
    spec_path: str | None
    status: Literal["written", "skipped", "blocked"]


def build_spec_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    name: str = "gsd_spec",
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """The spec stage (``/gsd:spec-phase``): a Socratic interview with ambiguity scoring writes ``NN-SPEC.md``.

    Input ``{phase, auto?, text?}``; output ``{spec_path, status}`` with ``status`` ``written``, ``skipped``
    (the person chose Skip or Abandon, or ``--auto`` found a SPEC) or ``blocked`` (the phase is missing).  The
    role has the ``edge_probe`` tool for the edge-completeness probe of step 5.5 and commits SPEC.md itself,
    as step 7 of the workflow says.
    """
    models = result_models()
    tools = _allowed_tools(_SPEC_COMMAND)
    conversations = {
        text: _conversation(
            _SPEC_WORKFLOW, text, models.spec, tools, extra=lambda prompts: [edge_probe_tool(prompts)]
        )
        for text in (False, True)
    }

    async def load(state: SpecState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        facts = await phase_facts(runtime.context, _phase_text(state))
        ref = PhaseRef(
            number=str(facts["phase_number"]),
            padded=facts["padded_phase"],
            name=facts.get("phase_name") or "",
            slug=facts.get("phase_slug") or "",
            dir=facts.get("phase_dir") or facts["expected_phase_dir"],
        )
        update: dict[str, Any] = {"phase": ref, "facts": facts}
        if not facts["phase_found"]:
            return {**update, "status": "blocked", "spec_path": None}
        return update

    async def spec(state: SpecState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        ctx = runtime.context
        facts = state["facts"]
        flags = [f for f, on in (("auto", state.get("auto")), ("text", state.get("text"))) if on]
        text_overlay = bool(state.get("text") or facts["text_mode"])
        arguments = render_arguments(str(facts["phase_number"]), flags)
        path = spec_file(facts)
        existing = await ctx.workspace.read_text(path) if await ctx.workspace.exists(path) else None
        task = _first_message(
            ctx.prompts, _SPEC_COMMAND, arguments, {"PHASE": facts["phase_number"], "INIT": facts}
        )
        out = await conversations[text_overlay].ainvoke(
            {"task": task, "contributions": {_WATCH: [path, _sha(existing), ""]}}, get_config()
        )
        result = out.get("result")
        return {
            "conv_status": out.get("status", ""),
            "outcome": getattr(result, "outcome", None),
            "answers": list(out.get("answers") or []),
            "baseline": _sha(existing),
        }

    async def check(state: SpecState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        ws = runtime.context.workspace
        path = spec_file(state["facts"])
        exists = await ws.exists(path)
        changed = exists and _sha(await ws.read_text(path)) != state.get("baseline")
        if changed and state.get("outcome") != "exited":
            return {"status": "written", "spec_path": path}
        return {"status": "skipped", "spec_path": path if exists else None}

    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        SpecState, context_schema=GSDContext, input_schema=SpecInput, output_schema=SpecOutput
    )
    add_code_node(builder, "load", load)
    builder.add_node("spec", spec, retry_policy=None)
    add_code_node(builder, "check", check)
    builder.add_edge(START, "load")
    builder.add_conditional_edges(
        "load", lambda s: END if s.get("status") == "blocked" else "spec", [END, "spec"]
    )
    builder.add_edge("spec", "check")
    builder.add_edge("check", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


# -- the MVP graph ----------------------------------------------------------------------------------------------
class MvpInput(TypedDict, total=False):
    """Input of :func:`build_mvp_graph`."""

    phase: str | int | PhaseRef
    force: bool
    text: bool


class MvpOutput(TypedDict, total=False):
    """Output of :func:`build_mvp_graph`."""

    status: Literal["applied", "exited", "blocked"]
    roadmap_mode: str | None
    goal: str | None
    plan_phase: bool


class MvpState(StageState, total=False):
    """State of :func:`build_mvp_graph`."""

    force: bool
    text: bool
    facts: dict[str, Any]
    outcome: str | None
    conv_status: str
    status: Literal["applied", "exited", "blocked"]
    roadmap_mode: str | None
    goal: str | None
    plan_phase: bool


def build_mvp_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    name: str = "gsd_mvp",
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """The MVP stage (``/gsd:mvp-phase``): a user story and a SPIDR check turn a phase into a vertical MVP slice.

    Input ``{phase, force?, text?}``; output ``{status, mode, goal, plan_phase}``.  The graph computes the facts
    that step 2 of the workflow derived in shell (found, name, goal, mode, disk status and status) and gives
    them to the role, which asks the three story questions, runs the SPIDR check, writes ``**Goal:**`` and
    ``**Mode:** mvp`` to the phase's ROADMAP section after the person confirms and verifies the write.  Afterwards
    the graph reads the roadmap: ``status`` is ``applied`` when the phase's mode is ``mvp``, and ``plan_phase``
    is then true, which tells the caller to run plan-phase (it detects the ``**Mode:** mvp`` line).
    """
    models = result_models()
    tools = _allowed_tools(_MVP_COMMAND)
    conversations = {text: _conversation(_MVP_WORKFLOW, text, models.mvp, tools) for text in (False, True)}

    async def load(state: MvpState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        ctx = runtime.context
        phase = _phase_text(state)
        facts = await phase_facts(ctx, phase)
        disk, status = await mvp_status(ctx, phase)
        facts = {**facts, "disk_status": disk, "status": status}
        ref = PhaseRef(
            number=str(facts["phase_number"]),
            padded=facts["padded_phase"],
            name=facts.get("phase_name") or "",
            slug=facts.get("phase_slug") or "",
            dir=facts.get("phase_dir") or facts["expected_phase_dir"],
        )
        update: dict[str, Any] = {"phase": ref, "facts": facts}
        if not facts["phase_found"]:
            return {**update, "status": "blocked", "roadmap_mode": None, "goal": None, "plan_phase": False}
        return update

    async def mvp(state: MvpState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        ctx = runtime.context
        facts = state["facts"]
        flags = [f for f, on in (("text", state.get("text")),) if on]
        arguments = render_arguments(str(facts["phase_number"]), flags)
        if state.get("force"):
            arguments += " --force"
        roadmap = await ctx.workspace.read_text(facts["roadmap_path"]) if facts["roadmap_exists"] else None
        blocks = {
            "PHASE": facts["phase_number"],
            "PHASE_FOUND": "true" if facts["phase_found"] else "false",
            "PHASE_NAME": facts.get("phase_name"),
            "PHASE_GOAL": facts.get("goal"),
            "PHASE_MODE": facts.get("mode") or "",
            "DISK_STATUS": facts.get("disk_status"),
            "STATUS": facts.get("status"),
            "RESPONSE_LANGUAGE": facts.get("response_language") or "",
            "INIT": facts,
        }
        task = _first_message(ctx.prompts, _MVP_COMMAND, arguments, blocks)
        text_overlay = bool(state.get("text") or facts["text_mode"])
        out = await conversations[text_overlay].ainvoke(
            {
                "task": task,
                "contributions": {_WATCH: [facts["roadmap_path"], _sha(roadmap), "**Mode:** mvp"]},
            },
            get_config(),
        )
        result = out.get("result")
        return {
            "conv_status": out.get("status", ""),
            "outcome": getattr(result, "outcome", None),
            "answers": list(out.get("answers") or []),
        }

    async def verify(state: MvpState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        facts = state["facts"]
        text = await PlanningTree(runtime.context.workspace).read_planning("ROADMAP.md")
        entry = parse_roadmap(text).phase(str(facts["phase_number"])) if text else None
        mode = entry.mode if entry else None
        applied = mode == "mvp" and (facts.get("mode") != "mvp" or state.get("outcome") == "applied")
        return {
            "status": "applied" if applied else "exited",
            "roadmap_mode": mode,
            "goal": entry.goal if entry else None,
            "plan_phase": applied,
        }

    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        MvpState, context_schema=GSDContext, input_schema=MvpInput, output_schema=MvpOutput
    )
    add_code_node(builder, "load", load)
    builder.add_node("mvp", mvp, retry_policy=None)
    add_code_node(builder, "verify", verify)
    builder.add_edge(START, "load")
    builder.add_conditional_edges(
        "load", lambda s: END if s.get("status") == "blocked" else "mvp", [END, "mvp"]
    )
    builder.add_edge("mvp", "verify")
    builder.add_edge("verify", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


__all__ = [
    "DISCUSS_FLAGS",
    "ORCHESTRATOR",
    "USER_PROFILE_PATH",
    "DiscussFlag",
    "DiscussInput",
    "DiscussMode",
    "DiscussOutput",
    "DiscussState",
    "MvpInput",
    "MvpOutput",
    "SpecInput",
    "SpecOutput",
    "build_discuss_graph",
    "build_mvp_graph",
    "build_spec_graph",
    "commit_context",
    "context_path",
    "edge_probe_tool",
    "mvp_status",
    "phase_facts",
    "record_session",
    "render_arguments",
    "render_inputs",
    "resolve_mode",
    "result_models",
    "spec_file",
    "write_minimal_context",
]
