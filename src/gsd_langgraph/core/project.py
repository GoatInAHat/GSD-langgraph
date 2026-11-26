"""Project entry and new milestone: map-codebase, new-project, onboard and new-milestone.

Four factories, each returning a compiled graph that can run alone or be mounted in a larger one:

* :func:`build_map_codebase_graph` (upstream ``map-codebase``): four ``gsd-codebase-mapper`` lanes
  in parallel (``Send``), a check of the seven documents, the drift stamp, a scan for secrets and the
  commit.
* :func:`build_new_project_graph` (``new-project``): setup, the brownfield offer, prior spike and sketch
  findings (step 2b), questioning (a conversation with the person that ends on a result tool), the
  workflow preferences (one question per node), sub-repo detection (step 5.1), the research decision,
  four research lanes and the synthesizer, requirements, the structure mode (step 7.5), the roadmap with
  its approve and revise loop (bounded by ``Limits.roadmap_revisions``), the project instruction file and
  the commit.
* :func:`build_onboard_graph` (``onboard``): derives the next action from the planning files (the port of
  ``init onboard``), maps the codebase and starts the project, then writes the onboarding summary.
* :func:`build_new_milestone_graph` (``new-milestone``): the new-project sequence for the next version of
  an existing project.

Where upstream asks a person, the stage asks through :func:`gsd_langgraph.interaction.ask` with the
upstream text and options of ``core/questions/project.toml``; a policy in the context may answer.
The text the models read is upstream's, generated into package data from ``prompts/core-project.toml``.
Every node does one thing: one agent run, or one question, per node.  Deterministic work that
upstream does with ``gsd-tools`` goes through :func:`gsd_langgraph.planning.cli.run_in_process`.
"""

from __future__ import annotations

import datetime
import itertools
import json
import re
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, TypedDict

from langgraph.config import get_config
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Checkpointer, Command, Send
from pydantic import BaseModel, Field

from gsd_langgraph.agents import (
    AgentLimitReached,
    AgentResult,
    AgentSpec,
    add_agent_node,
    conversation_graph,
    run_agent,
)
from gsd_langgraph.context import GSDContext
from gsd_langgraph.core.nodes import DEFAULT_CODE_RETRY, add_hook_point, emit
from gsd_langgraph.core.state import BlockedInfo, PhaseRef, StageState, merge_dicts
from gsd_langgraph.interaction import Answer, Option, Question, Rule, ask, record
from gsd_langgraph.workspace.protocol import GitWorkspace, Workspace, WorkspaceError

PLANNING = ".planning"
PROJECT_PATH = f"{PLANNING}/PROJECT.md"
REQUIREMENTS_PATH = f"{PLANNING}/REQUIREMENTS.md"
ROADMAP_PATH = f"{PLANNING}/ROADMAP.md"
STATE_PATH = f"{PLANNING}/STATE.md"
CONFIG_PATH = f"{PLANNING}/config.json"
RESEARCH_DIR = f"{PLANNING}/research"
CODEBASE_DIR = f"{PLANNING}/codebase"
MILESTONES_PATH = f"{PLANNING}/MILESTONES.md"

# -- upstream constants (ported from onboard-projection.cts and map-codebase.md) -----------------------
CODEBASE_DOCUMENTS = (
    "STACK.md",
    "ARCHITECTURE.md",
    "STRUCTURE.md",
    "CONVENTIONS.md",
    "TESTING.md",
    "INTEGRATIONS.md",
    "CONCERNS.md",
)
FAST_CODEBASE_DOCUMENTS = ("STACK.md", "INTEGRATIONS.md", "ARCHITECTURE.md", "STRUCTURE.md")
MAPPER_LANES: Mapping[str, tuple[str, ...]] = {
    "tech": ("STACK.md", "INTEGRATIONS.md"),
    "arch": ("ARCHITECTURE.md", "STRUCTURE.md"),
    "quality": ("CONVENTIONS.md", "TESTING.md"),
    "concerns": ("CONCERNS.md",),
}
RESEARCH_DIMENSIONS: Mapping[str, str] = {
    "Stack": "STACK.md",
    "Features": "FEATURES.md",
    "Architecture": "ARCHITECTURE.md",
    "Pitfalls": "PITFALLS.md",
}
CODE_EXTENSIONS = frozenset(
    ".ts .tsx .js .jsx .mjs .cjs .py .go .rs .swift .java .kt .kts .c .cpp .cc .h .hpp .cs .rb .php .dart "
    ".m .mm .scala .groovy .lua .r .R .zig .ex .exs .clj".split()
)
CODE_SCAN_SKIP_DIRS = frozenset(
    "node_modules .git .planning .claude .codex __pycache__ target dist build .next .nuxt .svelte-kit coverage "
    "vendor .venv venv".split()
)
PACKAGE_FILES = (
    "package.json requirements.txt pyproject.toml Cargo.toml go.mod Package.swift build.gradle build.gradle.kts "
    "pom.xml Gemfile composer.json pubspec.yaml CMakeLists.txt Makefile build.zig mix.exs project.clj"
).split()
SECRET_PATTERN = (
    r"(sk-[a-zA-Z0-9]{20,}|sk_live_[a-zA-Z0-9]+|sk_test_[a-zA-Z0-9]+|ghp_[a-zA-Z0-9]{36}|gho_[a-zA-Z0-9]{36}|"
    r"glpat-[a-zA-Z0-9_-]+|AKIA[A-Z0-9]{16}|xox[baprs]-[a-zA-Z0-9-]+|-----BEGIN.*PRIVATE KEY|"
    r"eyJ[a-zA-Z0-9_-]+\.eyJ[a-zA-Z0-9_-]+\.)"
)
"""The pattern of ``map-codebase.md`` step ``scan_for_secrets`` (line 412), as a Python regular expression."""
SUMMARY_MARKERS = (
    "# Project Research Summary",
    "## Key Findings",
    "## Implications for Roadmap",
    "## Sources",
)
"""The top-level markers that identify a full SUMMARY.md document (new-project.md step 6, self-heal #222)."""
WRITE_CONTINUE = "<!-- gsd:write-continue -->"
MAX_SECRET_ROUNDS = 3

# The four sections upstream seeds for ship.pr_body_sections (new-project.md:625, auto-mode-config.md:158).
PR_BODY_SECTIONS: tuple[Mapping[str, str], ...] = (
    {
        "heading": "User Stories & Acceptance Criteria",
        "source": "REQUIREMENTS.md ## User Stories || REQUIREMENTS.md ## Acceptance Criteria",
        "fallback": "- Acceptance criteria are covered by the linked requirements and verification evidence.",
    },
    {
        "heading": "Risks & Dependencies",
        "source": "PLAN.md ## Risks || PLAN.md ## Dependencies",
        "fallback": "- No known high-risk rollout dependencies.",
    },
    {
        "heading": "Success Metrics & Release Criteria",
        "source": "REQUIREMENTS.md ## Definition of Done || VERIFICATION.md ## Release Criteria",
        "fallback": "- Release when automated verification and required manual checks pass.",
    },
    {
        "heading": "Stakeholder Review & Approval",
        "template": "- Product owner approval pending for {phase_name}.",
    },
)

# The tools of the session roles: the `allowed-tools` of the command, without `Agent` (the graph spawns the roles).
NEW_PROJECT_TOOLS = ("Read", "Bash", "Grep", "Write", "AskUserQuestion")
NEW_MILESTONE_TOOLS = ("Read", "Write", "Bash", "Grep", "AskUserQuestion")


# -- structured results --------------------------------------------------------------------------------
class MappingComplete(AgentResult):
    """The return of a codebase mapper lane: its focus and the documents it wrote."""

    marker: Literal["## Mapping Complete"] = "## Mapping Complete"
    focus: str = ""
    documents: list[str] = Field(default_factory=list)


class ResearchComplete(AgentResult):
    """The return of a project researcher that finished its file."""

    marker: Literal["## RESEARCH COMPLETE"] = "## RESEARCH COMPLETE"


class ResearchBlocked(AgentResult):
    """The return of a project researcher that could not proceed."""

    marker: Literal["## RESEARCH BLOCKED"] = "## RESEARCH BLOCKED"


class SynthesisComplete(AgentResult):
    """The return of the research synthesizer after writing SUMMARY.md."""

    marker: Literal["## SYNTHESIS COMPLETE"] = "## SYNTHESIS COMPLETE"


class SynthesisBlocked(AgentResult):
    """The return of the research synthesizer when it could not proceed."""

    marker: Literal["## SYNTHESIS BLOCKED"] = "## SYNTHESIS BLOCKED"


class RoadmapCreated(AgentResult):
    """The return of the roadmapper after writing ROADMAP.md and STATE.md."""

    marker: Literal["## ROADMAP CREATED"] = "## ROADMAP CREATED"


class RoadmapRevised(AgentResult):
    """The return of the roadmapper after a revision."""

    marker: Literal["## ROADMAP REVISED"] = "## ROADMAP REVISED"


class RoadmapBlocked(AgentResult):
    """The return of the roadmapper when it could not proceed."""

    marker: Literal["## ROADMAP BLOCKED"] = "## ROADMAP BLOCKED"


class ProjectWritten(BaseModel):
    """Ends the questioning role: PROJECT.md is written."""

    summary: str = ""


class RequirementsWritten(BaseModel):
    """Ends the requirements role: REQUIREMENTS.md is written and the person confirmed the list."""

    summary: str = ""


class MilestoneGoals(BaseModel):
    """Ends the goals role of a new milestone: what the person confirmed."""

    version: str
    name: str
    goal: str = ""
    features: list[str] = Field(default_factory=list)
    context: str = ""
    selected_seeds: list[str] = Field(default_factory=list)


MAPPER = AgentSpec(role="core/agents/gsd-codebase-mapper", result=MappingComplete)
RESEARCHER = AgentSpec(role="core/agents/gsd-project-researcher", result=ResearchComplete | ResearchBlocked)
SYNTHESIZER = AgentSpec(
    role="core/agents/gsd-research-synthesizer", result=SynthesisComplete | SynthesisBlocked
)
ROADMAPPER = AgentSpec(
    role="core/agents/gsd-roadmapper", result=RoadmapCreated | RoadmapRevised | RoadmapBlocked
)
QUESTIONING = AgentSpec(
    role="core/commands/new-project",
    result=ProjectWritten,
    tools=NEW_PROJECT_TOOLS,
    model_role="new-project:questioning",
)
REQUIREMENTS = AgentSpec(
    role="core/commands/new-project",
    result=RequirementsWritten,
    tools=NEW_PROJECT_TOOLS,
    model_role="new-project:requirements",
)
GOALS = AgentSpec(
    role="core/commands/new-milestone",
    result=MilestoneGoals,
    tools=NEW_MILESTONE_TOOLS,
    model_role="new-milestone:goals",
)
MILESTONE_REQUIREMENTS = AgentSpec(
    role="core/commands/new-milestone",
    result=RequirementsWritten,
    tools=NEW_MILESTONE_TOOLS,
    model_role="new-milestone:requirements",
)
PROJECT_WRITE = AgentSpec(
    role="core/commands/new-milestone", tools=NEW_MILESTONE_TOOLS, model_role="new-milestone:project-write"
)
LINK_TODOS = AgentSpec(
    role="core/commands/new-milestone", tools=NEW_MILESTONE_TOOLS, model_role="new-milestone:link-todos"
)


# -- states -------------------------------------------------------------------------------------------
class MapCodebaseInput(TypedDict, total=False):
    """Input of :func:`build_map_codebase_graph`: ``paths`` scope an incremental remap, ``focus`` restricts the lanes."""

    paths: list[str]
    focus: str


class MapCodebaseOutput(TypedDict, total=False):
    """Output of :func:`build_map_codebase_graph`: the documents present, and what was asked."""

    documents: list[str]
    status: str
    answers: list[Any]


class MapCodebaseState(StageState, total=False):
    """State of :func:`build_map_codebase_graph`."""

    paths: list[str]
    focus: str
    date: str
    lanes: list[str]
    updated_docs: list[str]
    lane_results: Annotated[dict[str, Any], merge_dicts]
    lanes_retried: bool
    documents: list[str]
    secret_matches: str
    secret_rounds: int
    status: str
    commit_docs: bool | None


class NewProjectInput(TypedDict, total=False):
    """Input of :func:`build_new_project_graph`: an idea and/or documents (workspace paths or text); ``auto`` skips the questions it can answer."""

    idea: str
    documents: list[str]
    auto: bool


class NewProjectOutput(TypedDict, total=False):
    """Output of :func:`build_new_project_graph`."""

    project_path: str
    roadmap_path: str
    phases: list[PhaseRef]
    status: str
    blocked: BlockedInfo | None
    answers: list[Any]


class ProjectState(StageState, total=False):
    """State of :func:`build_new_project_graph` and :func:`build_new_milestone_graph`."""

    # input
    idea: str
    documents: list[str]
    auto: bool
    milestone: str
    reset_phase_numbers: bool
    # setup
    idea_text: str
    project_exists: bool
    needs_codebase_map: bool
    resume_from: str | None
    commit_docs: bool | None
    instruction_file: str | None
    prior_findings: str
    choices: Annotated[dict[str, Any], merge_dicts]
    # research
    research: bool
    brief: dict[str, str]
    lane_results: Annotated[dict[str, Any], merge_dicts]
    lanes_retried: bool
    # roadmap
    project_mode: str
    feedback: str
    roadmap_notes: str
    revisions: int
    review: bool
    roadmap_marker: str
    roadmap_body: str
    synthesis: dict[str, Any]
    # milestone
    goals: dict[str, Any]
    outgoing: str
    seeds: list[str]
    # output
    status: str
    project_path: str
    roadmap_path: str
    phases: list[PhaseRef]


class NewMilestoneInput(TypedDict, total=False):
    """Input of :func:`build_new_milestone_graph`.

    An optional milestone name, ``reset_phase_numbers``, ``auto`` (selects all matching seeds) and
    ``documents`` (workspace paths or the text itself): the milestone's goals, which become
    ``.planning/MILESTONE-CONTEXT.md``, the file from which upstream's step 2 takes them.
    """

    milestone: str
    reset_phase_numbers: bool
    auto: bool
    documents: list[str]


class OnboardInput(TypedDict, total=False):
    """Input of :func:`build_onboard_graph`: ``fast`` accepts the fast map for lightweight onboarding."""

    fast: bool


class OnboardOutput(TypedDict, total=False):
    """Output of :func:`build_onboard_graph`: ``status`` is ``ready``, ``handoff`` or ``blocked``."""

    status: str
    next_action: str
    summary_path: str
    answers: list[Any]


class OnboardState(StageState, total=False):
    """State of :func:`build_onboard_graph`."""

    fast: bool
    projection: dict[str, Any]
    next_action: str
    rounds: int
    status: str
    summary_path: str


# -- helpers ------------------------------------------------------------------------------------------
def _glue(ctx: GSDContext, key: str, **values: object) -> str:
    entry = ctx.prompts.data("glue/project")[key]["text"]
    from gsd_langgraph.prompts.render import render

    return render(entry, values, name=f"glue/project:{key}") if values or "{{" in entry else entry


def _notice(ctx: GSDContext, nid: str, **values: object) -> str:
    from gsd_langgraph.prompts.render import render

    for item in ctx.prompts.data("core/questions/project")["notice"]:
        if item["id"] == nid:
            return render(item["text"], values, name=nid)
    raise KeyError(nid)


def _question(
    ctx: GSDContext,
    qid: str,
    values: Mapping[str, object] | None = None,
    *,
    options: Sequence[tuple[str, str]] | None = None,
    data: Mapping[str, Any] | None = None,
    stage: str = "project",
) -> Question:
    return ctx.prompts.question(qid).to_question(values, data=data, stage=stage, options=options)


async def _ask(
    runtime: Runtime[GSDContext],
    state: Mapping[str, Any],
    question: Question,
    *,
    rules: Sequence[Rule] = (),
) -> tuple[Answer, list[Any]]:
    answer = await ask(question, runtime, state, rules=rules)
    return answer, record([question], [answer])


def _recommended_when_auto(*ids: str) -> Rule:
    """Upstream's auto-mode rule: the recommended option is taken without asking."""

    def rule(question: Question, state: Mapping[str, Any]) -> Answer | None:
        if state.get("auto") and question.id in ids and question.recommended:
            return Answer(choice=question.recommended)
        return None

    return rule


def _label(answer: Answer) -> str:
    return answer.value.strip()


async def _tools(ctx: GSDContext, argv: Sequence[str]) -> Any:
    """Run ``gsd-tools <argv>`` in the workspace (the deterministic helper that upstream's text calls)."""
    from gsd_langgraph.planning import cli

    return await cli.run_in_process(list(argv), ctx.workspace)


async def _read(ws: Workspace, path: str) -> str | None:
    try:
        return await ws.read_text(path)
    except (FileNotFoundError, IsADirectoryError):
        return None


async def _nonempty(ws: Workspace, path: str) -> bool:
    text = await _read(ws, path)
    return bool(text and text.strip())


async def _agent_skills(ctx: GSDContext, agent: str) -> str:
    """``${AGENT_SKILLS_<ROLE>}``: the output of ``gsd_run query agent-skills <agent>`` (empty when there is none)."""
    try:
        result = await _tools(ctx, ["agent-skills", agent])
    except Exception:  # an absent verb never blocks a spawn
        return ""
    return str(result.stdout).strip() if result.exit_code == 0 else ""


def _blocks(ctx: GSDContext, blocks: Mapping[str, str]) -> str:
    """The first message of a role: upstream-style labelled blocks after the glue line that introduces them."""
    parts = [_glue(ctx, "inputs_intro")]
    parts.extend(
        f"<{name}>\n{body.strip()}\n</{name}>" for name, body in blocks.items() if body and body.strip()
    )
    return "\n\n".join(parts)


def _included(ctx: GSDContext, command_key: str, compact: bool) -> list[str]:
    """The texts of the files a command's ``execution_context`` includes, in order (what the runtime expanded)."""
    text = ctx.prompts.text(command_key, compact=compact)
    out: list[str] = []
    for match in re.finditer(r"^@(\S+)\s*$", text, re.MULTILINE):
        key = ctx.prompts.resolve_virtual(match.group(1))
        if key is not None:
            out.append(ctx.prompts.text(key, compact=compact).strip())
    return out


async def _config_values(ctx: GSDContext, values: Mapping[str, Any]) -> None:
    """Set dotted keys in ``.planning/config.json`` (created when absent); other keys are kept."""
    ws = ctx.workspace
    raw = await _read(ws, CONFIG_PATH)
    try:
        data = json.loads(raw) if raw else {}
    except ValueError:
        data = {}
    if not isinstance(data, dict):
        data = {}
    for key, value in values.items():
        cursor = data
        *head, last = key.split(".")
        for part in head:
            nxt = cursor.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                cursor[part] = nxt
            cursor = nxt
        cursor[last] = value
    await ws.write_text(CONFIG_PATH, json.dumps(data, indent=2) + "\n")


async def _commit_docs(ctx: GSDContext, state: Mapping[str, Any]) -> bool:
    if state.get("commit_docs") is not None:
        return bool(state["commit_docs"])
    return (await ctx.gsd_config()).effective_commit_docs


async def _commit(
    runtime: Runtime[GSDContext], state: Mapping[str, Any], message: str, paths: Sequence[str]
) -> str | None:
    """Commit planning files through ``GitWorkspace.commit``, as ``gsd-tools commit`` does.

    Skipped (an event says why) when ``commit_docs`` is off, when the workspace has no git, or when git
    refuses; committing is idempotent (nothing staged records no commit).
    """
    ctx = runtime.context
    ws = ctx.workspace
    if not await _commit_docs(ctx, state):
        emit(runtime, "commit_skipped", message="commit_docs is false", paths=list(paths))
        return None
    if not isinstance(ws, GitWorkspace):
        emit(runtime, "commit_skipped", message="the workspace has no git", paths=list(paths))
        return None
    existing = [p for p in paths if await ws.exists(p)]
    if not existing:
        return None
    try:
        sha = await ws.commit(message, existing)
    except (WorkspaceError, OSError) as error:
        emit(runtime, "commit_skipped", message=f"git refused the commit: {error}", paths=existing)
        return None
    emit(runtime, "commit", message=message, sha=sha, paths=existing)
    return sha


async def _call_graph(
    graph: Any, payload: Mapping[str, Any], runtime: Runtime[GSDContext]
) -> Mapping[str, Any]:
    """Run a compiled graph inside a node with the node's config (it inherits the checkpointer and resumes in place)."""
    out = await graph.ainvoke(dict(payload), get_config(), context=runtime.context)
    return out if isinstance(out, Mapping) else {}


def _joined_lines(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if line.strip())


# -- the probes of upstream's init bundles (ported from init.cts and onboard-projection.cts) --------------
async def has_code_files(ws: Workspace) -> bool:
    """True when a code file lies within three directory levels (``hasCodeFilesInternal``)."""
    for path in await ws.glob("**/*"):
        parts = path.split("/")
        if len(parts) > 4 or any(p in CODE_SCAN_SKIP_DIRS for p in parts[:-1]):
            continue
        if "." in parts[-1] and "." + parts[-1].rsplit(".", 1)[1] in CODE_EXTENSIONS:
            return True
    return False


async def has_package_file(ws: Workspace) -> bool:
    """True when the root holds a manifest of a language or build tool (``hasPackageFileInternal``)."""
    for name in PACKAGE_FILES:
        if await ws.exists(name):
            return True
    return False


async def codebase_map_files(ws: Workspace) -> list[str]:
    """The required codebase documents that exist under ``.planning/codebase/``."""
    return [d for d in CODEBASE_DOCUMENTS if await ws.exists(f"{CODEBASE_DIR}/{d}")]


_DOC_SEGMENTS = frozenset({"adr", "adrs", "prd", "prds", "spec", "specs", "rfc", "rfcs"})
_DOC_NAME = re.compile(r"(^|[-_ ])(ADR|PRD|SPEC|RFC)([-_ ]|\.)", re.IGNORECASE)


async def planning_doc_candidates(ws: Workspace) -> list[str]:
    """Existing ADR, PRD, SPEC and RFC documents (``listPlanningDocCandidates``)."""
    out: set[str] = set()
    for path in await ws.glob("**/*.md"):
        parts = path.split("/")
        top_level = len(parts) == 1
        roots = parts[0] in ("docs", *_DOC_SEGMENTS)
        if not (top_level or roots) or len(parts) > 5:
            continue
        if any(p in CODE_SCAN_SKIP_DIRS for p in parts[:-1]):
            continue
        name = parts[-1]
        if (
            _DOC_NAME.search(name)
            or re.match(r"^\d{4}[-_].+\.md$", name, re.IGNORECASE)
            or any(p.lower() in _DOC_SEGMENTS for p in parts[:-1])
            or name.upper() == "REQUIREMENTS.MD"
        ):
            out.add(path)
    return sorted(out)


class OnboardProjection(BaseModel):
    """The port of upstream's ``init onboard`` projection: what exists, and the next action."""

    project_exists: bool
    requirements_exists: bool
    roadmap_exists: bool
    state_exists: bool
    is_brownfield: bool
    fast_mode: bool
    map_readiness: Literal["none", "fast", "complete"]
    has_codebase_map: bool
    has_fast_codebase_map: bool
    missing_codebase_map_files: list[str]
    missing_fast_codebase_map_files: list[str]
    doc_candidates: list[str]
    onboarding_summary_exists: bool
    onboarding_summary_path: str
    next_action: Literal[
        "map-codebase",
        "ingest-docs",
        "new-project",
        "complete-map-before-new-project",
        "partial-planning",
        "write-summary",
        "ready",
    ]
    reason: str
    missing: list[str] = Field(default_factory=list)

    @property
    def codebase_map_final_status(self) -> str:
        """``complete``, ``fast/partial; complete map still required for project setup`` or ``missing``."""
        return {
            "complete": "complete",
            "fast": "fast/partial; complete map still required for project setup",
            "none": "missing",
        }[self.map_readiness]

    @property
    def codebase_map_summary_status(self) -> str:
        """The map line of the onboarding summary."""
        return {
            "complete": ".planning/codebase/ (complete codebase map)",
            "fast": ".planning/codebase/ (fast/partial codebase map; complete map still required for project setup)",
            "none": "missing",
        }[self.map_readiness]


async def onboard_projection(ws: Workspace, *, fast: bool = False) -> OnboardProjection:
    """Derive the onboarding projection (``buildOnboardProjection`` of ``onboard-projection.cts``) from the planning files."""
    present = await codebase_map_files(ws)
    missing_map = [f for f in CODEBASE_DOCUMENTS if f not in present]
    missing_fast = [f for f in FAST_CODEBASE_DOCUMENTS if f not in present]
    candidates = await planning_doc_candidates(ws)
    brownfield = await has_code_files(ws) or await has_package_file(ws)
    complete = not missing_map
    fast_map = not missing_fast
    readiness: Literal["none", "fast", "complete"] = (
        "complete" if complete else "fast" if fast_map else "none"
    )
    needs_map = brownfield and (not fast_map if fast else not complete)
    project = await ws.exists(PROJECT_PATH)
    requirements = await ws.exists(REQUIREMENTS_PATH)
    roadmap = await ws.exists(ROADMAP_PATH)
    state = await ws.exists(STATE_PATH)
    summary_path = f"{PLANNING}/onboarding/SUMMARY.md"
    summary = await ws.exists(summary_path)
    missing = [
        n
        for n, ok in (
            ("PROJECT.md", project),
            ("REQUIREMENTS.md", requirements),
            ("ROADMAP.md", roadmap),
            ("STATE.md", state),
        )
        if not ok
    ]
    partial = (project or requirements or roadmap or state) and bool(missing)
    reason: str
    if brownfield and needs_map:
        kind, reason = (
            "map-codebase",
            "Existing code was detected, but the required .planning/codebase/ map is missing.",
        )
    elif partial:
        kind, reason = "partial-planning", "Project planning exists but required planning files are missing."
    elif fast and readiness == "fast" and not project:
        kind = "complete-map-before-new-project"
        reason = "The fast map is enough for lightweight onboarding, but project setup still requires the complete codebase map."
    elif candidates and not project:
        kind, reason = "ingest-docs", "Detected existing ADR/PRD/SPEC/RFC document(s) before project setup."
    elif not brownfield and not project and not candidates:
        kind, reason = "new-project", "No existing code or planning docs were detected."
    elif not project:
        kind, reason = "new-project", "Codebase context is ready for project initialization."
    elif not summary:
        kind, reason = "write-summary", "Onboarding summary is missing."
    else:
        kind, reason = "ready", "Onboarding summary already exists."
    return OnboardProjection(
        project_exists=project,
        requirements_exists=requirements,
        roadmap_exists=roadmap,
        state_exists=state,
        is_brownfield=brownfield,
        fast_mode=fast,
        map_readiness=readiness,
        has_codebase_map=complete,
        has_fast_codebase_map=fast_map,
        missing_codebase_map_files=missing_map,
        missing_fast_codebase_map_files=missing_fast,
        doc_candidates=candidates,
        onboarding_summary_exists=summary,
        onboarding_summary_path=summary_path,
        next_action=kind,  # type: ignore[arg-type]
        reason=reason,
        missing=missing,
    )


async def scan_for_secrets(ws: Workspace, paths: Sequence[str]) -> list[str]:
    """``file:line:text`` for every line of ``paths`` that matches the secret pattern (the grep of ``scan_for_secrets``)."""
    pattern = re.compile(SECRET_PATTERN)
    found: list[str] = []
    for path in paths:
        text = await _read(ws, path)
        for number, line in enumerate((text or "").splitlines(), 1):
            if pattern.search(line):
                found.append(f"{path}:{number}:{line}")
    return found


def _parse_dimension_fields(text: str) -> dict[str, dict[str, str]]:
    """The table of dimension-specific fields of new-milestone.md (step 8) as ``{dimension: {field: value}}``."""
    rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in text.splitlines()
        if line.strip().startswith("|")
    ]
    header = rows[0][1:]
    fields: dict[str, dict[str, str]] = {name: {} for name in header}
    for row in rows[2:]:
        for name, value in zip(header, row[1:], strict=False):
            fields[name][row[0]] = value
    return fields


def _section(text: str, heading: str) -> str:
    match = re.search(rf"^{re.escape(heading)}\s*$", text, re.MULTILINE)
    if not match:
        return ""
    rest = text[match.end() :]
    stop = re.search(r"^#{1,3} ", rest, re.MULTILINE)
    return (rest[: stop.start()] if stop else rest).strip()


async def _brief(ws: Workspace, goals: Mapping[str, Any] | None) -> dict[str, str]:
    """The values that the session model filled into ``[domain]``, ``[greenfield OR subsequent]`` and ``[target features]``.

    The domain is the project's own description (``## What This Is`` of PROJECT.md, else its title);
    the milestone is subsequent when PROJECT.md lists a Validated requirement (upstream's rule,
    new-project.md:714-717); the target features are the milestone's features, or upstream's bracket
    text when there are none.
    """
    text = await _read(ws, PROJECT_PATH) or ""
    title = next((line[2:].strip() for line in text.splitlines() if line.startswith("# ")), "the project")
    domain = _joined_lines(_section(text, "## What This Is")).split("\n\n")[0] or title
    validated = _section(text, "### Validated")
    subsequent = bool(re.search(r"^\s*-\s+(✓|\[x\])", validated, re.MULTILINE | re.IGNORECASE)) or bool(
        validated and "None yet" not in validated
    )
    features = ", ".join((goals or {}).get("features") or []) or "[target features]"
    return {
        "domain": domain,
        "milestone_kind": "subsequent" if subsequent else "greenfield",
        "target_features": features,
        "validated": " ".join(validated.split()) or "(none)",
    }


async def _phases(ws: Workspace) -> list[PhaseRef]:
    from gsd_langgraph.planning.roadmap import parse_roadmap

    text = await _read(ws, ROADMAP_PATH)
    if not text:
        return []
    return [PhaseRef(number=p.number, name=p.name) for p in parse_roadmap(text).phases]


# -- map-codebase -------------------------------------------------------------------------------------
_UNSAFE_PATH = re.compile(r"[;`$&|<>]")


def _valid_paths(paths: Sequence[str]) -> list[str]:
    """Validated ``--paths`` prefixes: no ``..``, no leading ``/``, no shell metacharacters (map-codebase.md, parse_paths_flag)."""
    return [
        p
        for p in (s.strip() for s in paths)
        if p and ".." not in p and not p.startswith("/") and not _UNSAFE_PATH.search(p)
    ]


async def map_init(state: MapCodebaseState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Steps ``parse_paths_flag``, ``init_context`` and ``create_structure``: scope, date, the lanes to run."""
    focus = (state.get("focus") or "").strip()
    wanted = [f for f in re.split(r"[+,\s]+", focus) if f in MAPPER_LANES] or list(MAPPER_LANES)
    return {
        "paths": _valid_paths(state.get("paths") or []),
        "date": datetime.date.today().isoformat(),
        "lanes": wanted,
        "lanes_retried": False,
        "commit_docs": None,
    }


async def map_existing(state: MapCodebaseState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """Step ``check_existing``: when the map exists, ask Refresh, Update or Skip."""
    ctx = runtime.context
    ws = ctx.workspace
    present = [d for d in CODEBASE_DOCUMENTS if await ws.exists(f"{CODEBASE_DIR}/{d}")]
    if not present:
        return Command(goto="lanes")
    listing = "\n".join(f"- {d}" for d in present)
    answer, rec = await _ask(
        runtime,
        state,
        _question(ctx, "core.map_codebase.existing", {"documents": listing}, stage="map-codebase"),
    )
    if answer.chose("Skip"):
        return Command(
            goto=END,
            update={
                "answers": rec,
                "status": "skipped",
                "documents": [f"{CODEBASE_DIR}/{d}" for d in present],
            },
        )
    if answer.chose("Update"):
        return Command(goto="map_update_documents", update={"answers": rec})
    for d in present:
        await ws.remove(f"{CODEBASE_DIR}/{d}")
    return Command(goto="lanes", update={"answers": rec})


async def map_update_documents(state: MapCodebaseState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step ``check_existing``, Update: ask which documents to update; the lanes are filtered to them."""
    ctx = runtime.context
    options = [(d, "") for d in CODEBASE_DOCUMENTS if await ctx.workspace.exists(f"{CODEBASE_DIR}/{d}")]
    question = Question(
        id="core.map_codebase.update_documents",
        text=_glue(ctx, "update_documents"),
        options=tuple(Option(label=a, description=b) for a, b in options),
        multi_select=True,
        stage="map-codebase",
        source="glue/project.toml:update_documents",
    )
    answer, rec = await _ask(runtime, state, question)
    chosen = (
        list(answer.choice)
        if isinstance(answer.choice, tuple)
        else ([answer.choice] if answer.choice else [])
    )
    if not chosen and answer.text:
        chosen = [d for d in CODEBASE_DOCUMENTS if d.lower() in answer.text.lower()]
    lanes = [lane for lane, docs in MAPPER_LANES.items() if any(d in chosen for d in docs)] or list(
        MAPPER_LANES
    )
    return {"answers": rec, "updated_docs": chosen, "lanes": lanes}


def _map_fan_out(state: Mapping[str, Any], attempt: int = 1, only: Sequence[str] | None = None) -> list[Send]:
    return [
        Send(
            "lane",
            {
                "lane": lane,
                "attempt": attempt,
                "date": state.get("date", ""),
                "paths": list(state.get("paths") or []),
            },
        )
        for lane in (only if only is not None else state.get("lanes") or MAPPER_LANES)
    ]


def map_lanes(state: MapCodebaseState) -> list[Send]:
    """Step ``spawn_agents``: four mapper lanes in parallel (``Send``), or the lanes that the focus or an Update selected."""
    return _map_fan_out(state)


async def map_lane(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """One ``gsd-codebase-mapper`` lane; the spawn prompt is upstream's, carried as ``lane-<focus>.md``."""
    ctx = runtime.context
    lane = str(state["lane"])
    scope = ",".join(state.get("paths") or [])
    prompt = ctx.prompts.render(
        f"core/workflows/map-codebase/lane-{lane}",
        {
            "date": state.get("date") or datetime.date.today().isoformat(),
            "codebase_dir": CODEBASE_DIR,
            "path_scope_hint": f"--paths {scope}" if scope else "(full repo)",
            "agent_skills_mapper": await _agent_skills(ctx, "gsd-codebase-mapper"),
        },
    )
    if int(state.get("attempt", 1)) > 1:
        prompt += "\n\n" + _glue(
            ctx, "lane_retry", marker="no confirmation", detail="a document is missing or empty."
        )
    result = await run_agent(MAPPER, prompt, runtime, state=state, stage="map-codebase")
    docs = [f"{CODEBASE_DIR}/{d}" for d in MAPPER_LANES[lane]]
    present = [d for d in docs if await _nonempty(ctx.workspace, d)]
    marker = getattr(result, "marker", type(result).__name__)
    return {
        "lane_results": {
            lane: {
                "marker": marker,
                "documents": docs,
                "ok": len(present) == len(docs),
                "attempt": state.get("attempt", 1),
            }
        }
    }


async def map_check_docs(state: MapCodebaseState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """Step ``verify_output``: every lane's documents exist and are non-empty; a lane that failed is retried once, then reported."""
    results = state.get("lane_results") or {}
    failed = [lane for lane, r in results.items() if not r.get("ok")]
    if failed and not state.get("lanes_retried"):
        return Command(goto=_map_fan_out(state, attempt=2, only=failed), update={"lanes_retried": True})
    for lane in failed:
        emit(
            runtime,
            "lane_failed",
            stage="map-codebase",
            message=f"the {lane} mapper wrote no usable document",
            lane=lane,
        )
    ws = runtime.context.workspace
    documents = [
        f"{CODEBASE_DIR}/{d}" for d in CODEBASE_DOCUMENTS if await _nonempty(ws, f"{CODEBASE_DIR}/{d}")
    ]
    return Command(goto="stamp", update={"documents": documents})


async def map_stamp(state: MapCodebaseState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step ``stamp_codebase_map``: the drift baseline into each document, by ``gsd-tools stamp-codebase-map`` (non-blocking)."""
    argv = ["stamp-codebase-map"]
    if state.get("updated_docs"):
        argv += ["--files", ",".join(state["updated_docs"])]
    try:
        result = await _tools(runtime.context, argv)
    except Exception as error:
        emit(runtime, "stamp_skipped", stage="map-codebase", message=str(error))
        return {}
    if result.exit_code != 0:
        emit(runtime, "stamp_skipped", stage="map-codebase", message=str(result.stderr).strip())
    return {}


async def map_scan(state: MapCodebaseState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """Step ``scan_for_secrets``: a secret pattern in a document pauses before the commit and asks the person."""
    ctx = runtime.context
    found = await scan_for_secrets(ctx.workspace, state.get("documents") or [])
    if not found:
        return Command(goto="commit")
    rounds = int(state.get("secret_rounds", 0))
    if rounds >= MAX_SECRET_ROUNDS:
        emit(
            runtime,
            "commit_skipped",
            stage="map-codebase",
            message="secrets remain in the codebase documents; not committed",
        )
        return Command(goto="hooks_project_post", update={"status": "secrets_found"})
    answer, rec = await _ask(
        runtime,
        state,
        _question(
            ctx,
            "core.map_codebase.secrets",
            {"matches": "\n".join(found)},
            data={"matches": found},
            stage="map-codebase",
        ),
    )
    if answer.chose("safe to proceed") or "safe to proceed" in (answer.text or "").lower():
        return Command(goto="commit", update={"answers": rec})
    return Command(goto="scan", update={"answers": rec, "secret_rounds": rounds + 1})


async def map_commit(state: MapCodebaseState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step ``commit_codebase_map``: ``docs: map existing codebase``."""
    await _commit(runtime, state, "docs: map existing codebase", state.get("documents") or [])
    return {"status": "mapped"}


async def _blocked(state: Mapping[str, Any]) -> dict[str, Any]:
    return {"status": "blocked"}


def build_map_codebase_graph(
    *,
    checkpointer: Checkpointer = None,
    store: Any | None = None,
    name: str = "gsd_map_codebase",
) -> Any:
    """The graph of ``map-codebase``: ``init`` => ``existing`` => four mapper lanes (``Send``) => ``check_docs`` => ``stamp`` => ``scan`` => ``commit`` => ``hooks project:post``.

    Input ``{paths?, focus?}`` (``paths`` scopes an incremental remap; ``focus`` is one or more of ``tech``,
    ``arch``, ``quality``, ``concerns`` joined by ``+``); output ``{documents, status}``.  A lane whose
    documents are missing or empty is retried once.
    """
    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        MapCodebaseState,
        context_schema=GSDContext,
        input_schema=MapCodebaseInput,
        output_schema=MapCodebaseOutput,
    )
    builder.add_node("init", map_init, retry_policy=DEFAULT_CODE_RETRY)
    builder.add_node("existing", map_existing, destinations=("lanes", "map_update_documents", END))
    builder.add_node("map_update_documents", map_update_documents)
    builder.add_node("lanes", lambda state: {}, retry_policy=None)
    add_agent_node(builder, "lane", map_lane)
    builder.add_node(
        "check_docs", map_check_docs, retry_policy=DEFAULT_CODE_RETRY, destinations=("lane", "stamp")
    )
    builder.add_node("stamp", map_stamp, retry_policy=DEFAULT_CODE_RETRY)
    builder.add_node(
        "scan",
        map_scan,
        retry_policy=DEFAULT_CODE_RETRY,
        destinations=("commit", "scan", "hooks_project_post"),
    )
    builder.add_node("commit", map_commit)
    builder.add_node("blocked", _blocked)
    builder.add_edge(START, "init")
    builder.add_edge("init", "existing")
    builder.add_edge("map_update_documents", "lanes")
    builder.add_conditional_edges("lanes", map_lanes, ["lane"])
    builder.add_edge("lane", "check_docs")
    builder.add_edge("stamp", "scan")
    add_hook_point(
        builder, "project:post", stage="map-codebase", source="commit", next_node=END, blocked_node="blocked"
    )
    builder.add_edge("blocked", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


# -- new-project: setup and the brownfield offer ------------------------------------------------------
class ProjectOverrides(TypedDict, total=False):
    """Replaceable subgraphs of the project stages: each a compiled graph with the stage's input and output schema."""

    map_codebase: Any
    new_project: Any


def _is_milestone(state: Mapping[str, Any]) -> bool:
    return bool(state.get("goals"))


async def _document_texts(ws: Workspace, documents: Sequence[str]) -> list[str]:
    """The text of each document: a workspace path is read; anything else is taken as the text itself."""
    parts: list[str] = []
    for doc in documents:
        text: str | None = None
        if "\n" not in doc and len(doc) < 512:
            try:
                text = await _read(ws, doc) if await ws.exists(doc) else None
            except (OSError, WorkspaceError):
                text = None
        parts.append(text if text is not None else doc)
    return parts


async def _idea_text(ws: Workspace, state: Mapping[str, Any]) -> str:
    """The idea: the given text, or the documents (workspace paths are read; anything else is taken as the text itself)."""
    parts = await _document_texts(ws, state.get("documents") or [])
    if state.get("idea"):
        parts.insert(0, state["idea"])
    return "\n\n".join(parts)


async def _ensure_git(runtime: Runtime[GSDContext]) -> None:
    """``git init`` unless the workspace is already inside a repository (#3491: never nest ``.git`` in a worktree)."""
    ws = runtime.context.workspace
    inside = await ws.run("git rev-parse --show-toplevel", timeout=runtime.context.limits.command_timeout)
    if inside.exit_code != 0:
        await ws.run("git init -q", timeout=runtime.context.limits.command_timeout)
        emit(runtime, "git_init", stage="new-project", message="initialised a git repository")


async def setup(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 1: the checks before any interaction (project exists or is half-initialised, auto needs a document, git, brownfield)."""
    ctx = runtime.context
    ws = ctx.workspace
    auto = bool(state.get("auto"))
    idea = await _idea_text(ws, state)
    base: dict[str, Any] = {
        "auto": auto,
        "mode": "auto" if auto else "interactive",
        "idea_text": idea,
        "revisions": 0,
        "lanes_retried": False,
        "instruction_file": (await ctx.gsd_config()).instruction_file,
    }
    if auto and not idea.strip():
        message = _notice(ctx, "core.new_project.auto_requires_document")
        return {**base, "status": "blocked", "blocked": BlockedInfo(point="setup", message=message)}
    exists = await ws.exists(PROJECT_PATH)
    present = {p: await ws.exists(p) for p in (REQUIREMENTS_PATH, ROADMAP_PATH, STATE_PATH)}
    resume: str | None = None
    if exists:
        if all(present.values()):
            return {
                **base,
                "status": "blocked",
                "blocked": BlockedInfo(point="setup", message=_notice(ctx, "core.new_project.exists")),
            }
        resume = "requirements" if not present[REQUIREMENTS_PATH] else "roadmap"
    await _ensure_git(runtime)
    brownfield = await has_code_files(ws) or await has_package_file(ws)
    needs_map = brownfield and len(await codebase_map_files(ws)) != len(CODEBASE_DOCUMENTS)
    return {**base, "project_exists": exists, "resume_from": resume, "needs_codebase_map": needs_map}


def route_after_setup(state: ProjectState) -> str:
    """After setup: stop, resume at the first missing artifact, configure first (auto mode), offer the map, or go on."""
    if state.get("blocked") is not None:
        return END
    if state.get("resume_from") == "requirements":
        return "requirements"
    if state.get("resume_from") == "roadmap":
        return "structure_mode"
    if state.get("auto"):
        return "configure"
    return "map_offer" if state.get("needs_codebase_map") else "prior_findings"


async def map_offer(state: ProjectState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """Step 2: on existing code without a map, offer to map the codebase first (the question of ``codebase-map-offer.md``)."""
    ctx = runtime.context
    answer, rec = await _ask(
        runtime, state, _question(ctx, "core.new_project.map_offer", stage="new-project")
    )
    goto = "map_codebase" if answer.chose("Map codebase first") else "prior_findings"
    return Command(goto=goto, update={"answers": rec})


async def prior_findings(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 2b: surface prior spike and sketch findings before questioning (elaboration section 1); the role reads a findings skill."""
    ctx = runtime.context
    ws = ctx.workspace
    spike = (await ws.glob(".claude/skills/spike-findings-*/SKILL.md") or [""])[0]
    sketch = (await ws.glob(".claude/skills/sketch-findings-*/SKILL.md") or [""])[0]
    has_spikes = await ws.exists(f"{PLANNING}/spikes/MANIFEST.md")
    has_sketches = await ws.exists(f"{PLANNING}/sketches/MANIFEST.md")
    if not (spike or sketch or has_spikes or has_sketches):
        return {"prior_findings": ""}
    banner = ctx.prompts.render(
        "core/workflows/new-project/prior-findings",
        {
            "spike_skill": spike,
            "sketch_skill": sketch,
            "raw_spikes": bool(has_spikes and not spike),
            "raw_sketches": bool(has_sketches and not sketch),
        },
    )
    return {"prior_findings": _joined_lines(banner)}


def _conversation(spec: AgentSpec, key: str, name: str) -> Any:
    return conversation_graph(spec, contributions_key=key, name=name)


async def _session_texts(ctx: GSDContext, keys: Sequence[str]) -> list[str]:
    compact = await ctx.compact()
    return [ctx.prompts.text(k, compact=compact).strip() for k in keys]


async def questioning(conv: Any, state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Steps 3 and 4: the questioning role talks with the person and writes PROJECT.md (auto mode: from the document)."""
    ctx = runtime.context
    ws = ctx.workspace
    auto = bool(state.get("auto"))
    docs = await codebase_map_files(ws)
    task = _blocks(
        ctx,
        {
            "mode": "auto" if auto else "interactive",
            "idea_document" if auto else "idea": state.get("idea_text", ""),
            "prior_findings": state.get("prior_findings", ""),
            "codebase_map": f"{CODEBASE_DIR}/ ({', '.join(docs)})" if docs else "",
        },
    )
    out = await _call_graph(
        conv,
        {
            "task": task,
            "contributions": {
                "questioning": _included(ctx, "core/commands/new-project", await ctx.compact())
            },
        },
        runtime,
    )
    update: dict[str, Any] = {"answers": list(out.get("answers") or [])}
    if not await _nonempty(ws, PROJECT_PATH):
        message = f"PROJECT.md was not written ({out.get('status')}: {out.get('stop_reason', '')})"
        update.update(status="blocked", blocked=BlockedInfo(point="questioning", message=message))
    return update


async def commit_project(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The commit of PROJECT.md that step 4 asks for: ``docs: initialize project``."""
    await _commit(runtime, state, "docs: initialize project", [PROJECT_PATH])
    return {}


def route_after_project(state: ProjectState) -> str:
    """After PROJECT.md: stop when it was not written; auto mode has configured already and goes to sub-repo detection."""
    if state.get("blocked") is not None:
        return "blocked"
    return "sub_repos" if state.get("auto") else "configure"


# -- new-project: the workflow preferences, one question per node -------------------------------------
def _yes(label: str) -> bool:
    return label.lower().startswith(("yes", "parallel"))


def _chosen(answer: Answer) -> list[str]:
    if isinstance(answer.choice, tuple):
        return list(answer.choice)
    return [answer.choice] if answer.choice else []


def _models(answer: Answer) -> dict[str, Any]:
    label = _label(answer).lower()
    if label.startswith("adaptive"):
        return {"model_profile": "adaptive"}
    if label.startswith("inherit"):
        return {"model_profile": "inherit"}
    return {"_standard": True}


def _pr_body(answer: Answer) -> dict[str, Any]:
    picked = set(_chosen(answer))
    return {"ship.pr_body_sections": [{**s, "enabled": s["heading"] in picked} for s in PR_BODY_SECTIONS]}


_Mapper = Any
_INTERACTIVE_STEPS: tuple[tuple[str, str, _Mapper], ...] = (
    (
        "mode",
        "core.new_project.mode",
        lambda a: {"mode": "yolo" if _label(a).upper().startswith("YOLO") else "interactive"},
    ),
    ("granularity", "core.new_project.granularity", lambda a: {"granularity": _label(a).split()[0].lower()}),
    ("execution", "core.new_project.execution", lambda a: {"parallelization": _yes(_label(a))}),
    ("git_tracking", "core.new_project.git_tracking", lambda a: {"commit_docs": _yes(_label(a))}),
    ("research", "core.new_project.workflow_research", lambda a: {"workflow.research": _yes(_label(a))}),
    ("plan_check", "core.new_project.plan_check", lambda a: {"workflow.plan_check": _yes(_label(a))}),
    ("verifier", "core.new_project.verifier", lambda a: {"workflow.verifier": _yes(_label(a))}),
    (
        "compact_content",
        "core.new_project.compact_content",
        lambda a: {"workflow.compact_content": _yes(_label(a))},
    ),
    ("ai_models", "core.new_project.ai_models", _models),
    ("model_tier", "core.new_project.model_tier", lambda a: {"model_profile": _label(a).split()[0].lower()}),
    ("pr_body", "core.new_project.pr_body", _pr_body),
)
_AUTO_STEPS: tuple[tuple[str, str, _Mapper], ...] = (
    (
        "auto_granularity",
        "core.new_project.auto.granularity",
        lambda a: {"granularity": _label(a).split()[0].lower()},
    ),
    ("auto_execution", "core.new_project.auto.execution", lambda a: {"parallelization": _yes(_label(a))}),
    ("auto_git_tracking", "core.new_project.auto.git_tracking", lambda a: {"commit_docs": _yes(_label(a))}),
    (
        "auto_research",
        "core.new_project.auto.workflow_research",
        lambda a: {"workflow.research": _yes(_label(a))},
    ),
    (
        "auto_plan_check",
        "core.new_project.auto.plan_check",
        lambda a: {"workflow.plan_check": _yes(_label(a))},
    ),
    ("auto_verifier", "core.new_project.auto.verifier", lambda a: {"workflow.verifier": _yes(_label(a))}),
    (
        "auto_drift_guard",
        "core.new_project.auto.drift_guard",
        lambda a: {"plan_review.source_grounding": _yes(_label(a))},
    ),
    ("auto_ai_models", "core.new_project.auto.ai_models", _models),
    (
        "auto_model_tier",
        "core.new_project.auto.model_tier",
        lambda a: {"model_profile": _label(a).split()[0].lower()},
    ),
    ("auto_pr_body", "core.new_project.pr_body", _pr_body),
)


async def configure(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 5 (step 2a in auto mode): the start of the preference questions, which follow one per node.

    The saved-defaults question of upstream (a file in the person's home directory) is not asked: a caller
    supplies defaults through ``GSDContext.config``.
    """
    return {}


def _config_node(qid: str, mapper: _Mapper, *, tier: bool) -> Any:
    async def node(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        if tier and not (state.get("choices") or {}).get("_standard"):
            return {}  # upstream: the tier question is asked only after "Standard tier…"
        ctx = runtime.context
        answer, rec = await _ask(runtime, state, _question(ctx, qid, stage="new-project"))
        return {"answers": rec, "choices": mapper(answer)}

    return node


def _nest(flat: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in flat.items():
        cursor = out
        *head, last = key.split(".")
        for part in head:
            cursor = cursor.setdefault(part, {})
        cursor[last] = value
    return out


def _deep_merge(base: dict[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    for key, value in extra.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


async def _ensure_gitignore(ws: Workspace) -> None:
    from gsd_langgraph.planning.subrepos import apply_sub_repos

    existing = await _read(ws, ".gitignore")
    _, text = apply_sub_repos([], existing)
    if text != (existing or ""):
        await ws.write_text(".gitignore", text)


async def write_config(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Create ``.planning/config.json`` from the answers (``gsd-tools config-new-project``) and commit it."""
    ctx = runtime.context
    ws = ctx.workspace
    flat = {k: v for k, v in (state.get("choices") or {}).items() if not k.startswith("_")}
    nested = _nest(flat)
    workflow = nested.setdefault("workflow", {})
    workflow["nyquist_validation"] = nested.get("granularity") != "coarse"
    if state.get("auto"):
        nested["mode"] = "yolo"
        workflow["auto_advance"] = True
    created = False
    try:
        result = await _tools(ctx, ["config-new-project", json.dumps(nested)])
        created = result.exit_code == 0 and await ws.exists(CONFIG_PATH)
    except Exception:
        created = False
    if (
        not created
    ):  # the verb is unavailable or refused: write the choices; GSDConfig supplies the other defaults
        existing = await _read(ws, CONFIG_PATH)
        try:
            base = json.loads(existing) if existing else {}
        except ValueError:
            base = {}
        await ws.write_text(
            CONFIG_PATH,
            json.dumps(_deep_merge(base if isinstance(base, dict) else {}, nested), indent=2) + "\n",
        )
    if state.get("auto"):
        try:
            done = await _tools(ctx, ["config-set", "workflow._auto_chain_active", "true"])
            ok = done.exit_code == 0
        except Exception:
            ok = False
        if not ok:
            await _config_values(ctx, {"workflow._auto_chain_active": True})
    commit_docs = flat.get("commit_docs")
    if commit_docs is False:
        await _ensure_gitignore(ws)
    update: dict[str, Any] = {}
    if commit_docs is not None:
        update["commit_docs"] = commit_docs
    await _commit(runtime, {**state, **update}, "chore: add project config", [CONFIG_PATH])
    return update


def route_after_config(state: ProjectState) -> str:
    """After the config: auto mode goes on to questioning (its document), interactive mode to sub-repo detection."""
    return "questioning" if state.get("auto") else "sub_repos"


async def sub_repos(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 5.1: nested git repositories; the person picks the ones GSD commits to (``planning.sub_repos``)."""
    from gsd_langgraph.planning.subrepos import apply_sub_repos, detect_sub_repos

    ctx = runtime.context
    ws = ctx.workspace
    found = await detect_sub_repos(ws)
    if not found:
        return {}
    question = _question(
        ctx,
        "core.new_project.sub_repos",
        options=[(d, "Separate git repo") for d in found],
        stage="new-project",
    )
    answer, rec = await _ask(runtime, state, question)
    chosen = [d for d in _chosen(answer) if d in found]
    if not chosen:
        return {"answers": rec}
    _, ignore = apply_sub_repos(chosen, await _read(ws, ".gitignore"))
    values: dict[str, Any] = {"planning.sub_repos": chosen, "planning.commit_docs": False}
    if (await ctx.gsd_config()).is_set("commit_docs"):
        values["commit_docs"] = False  # the top-level key outranks planning.commit_docs when the file sets it
    await _config_values(ctx, values)
    await ws.write_text(".gitignore", ignore)
    return {"answers": rec, "commit_docs": False}


# -- research -----------------------------------------------------------------------------------------
async def research_decision(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 6: research the domain first, or skip (auto mode: research first, without asking)."""
    ctx = runtime.context
    qid = "core.new_project.research_decision"
    answer, rec = await _ask(
        runtime, state, _question(ctx, qid, stage="new-project"), rules=[_recommended_when_auto(qid)]
    )
    return {
        "answers": rec,
        "research": _label(answer).lower().startswith("research first"),
        "brief": await _brief(ctx.workspace, None),
    }


async def milestone_research_decision(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 8 of new-milestone: the question depends on ``workflow.research``; the choice is never written to the config."""
    ctx = runtime.context
    enabled = bool((await ctx.gsd_config()).workflow.research)
    qid = "core.new_milestone.research_enabled" if enabled else "core.new_milestone.research_disabled"
    answer, rec = await _ask(runtime, state, _question(ctx, qid, stage="new-milestone"))
    return {
        "answers": rec,
        "research": _label(answer).lower().startswith("research first"),
        "brief": await _brief(ctx.workspace, state.get("goals")),
    }


def _lane_sends(
    state: Mapping[str, Any], dimensions: Sequence[str], attempt: int, detail: str = ""
) -> list[Send]:
    return [
        Send(
            "lane",
            {
                "dimension": d,
                "attempt": attempt,
                "detail": detail,
                "brief": dict(state.get("brief") or {}),
                "milestone": _is_milestone(state),
            },
        )
        for d in dimensions
    ]


def lanes(state: ProjectState) -> list[Send] | str:
    """Step 6: four ``gsd-project-researcher`` lanes in parallel (``Send``): Stack, Features, Architecture, Pitfalls; or skip research."""
    if not state.get("research"):
        return "requirements"
    return _lane_sends(state, list(RESEARCH_DIMENSIONS), 1)


async def lane(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """One researcher lane: upstream's lane prompt (elaboration section 2, or the common structure of new-milestone step 8)."""
    ctx = runtime.context
    dim = str(state["dimension"])
    file = RESEARCH_DIMENSIONS[dim]
    brief = state.get("brief") or {}
    common = {
        "project_path": PROJECT_PATH,
        "research_dir": RESEARCH_DIR,
        "agent_skills_researcher": await _agent_skills(ctx, "gsd-project-researcher"),
    }
    if state.get("milestone"):
        fields = _parse_dimension_fields(ctx.prompts.text("core/workflows/new-milestone/dimension-fields"))[
            dim
        ]

        def fill(text: str) -> str:
            for token in ("[from PROJECT.md or codebase map]", "[from PROJECT.md]"):
                text = text.replace(token, brief.get("validated", ""))
            features = brief.get("target_features", "")
            return (
                text.replace("[target features]", features)
                .replace("[new features]", features)
                .replace("[domain]", brief.get("domain", ""))
            )

        prompt = ctx.prompts.render(
            "core/workflows/new-milestone/lane",
            {
                **common,
                "dimension": dim,
                "existing_context": fill(fields["EXISTING_CONTEXT"]),
                "question": fill(fields["QUESTION"]),
                "consumer": fill(fields["CONSUMER"]),
                "gates": fill(fields["GATES"]),
                "file": fields["FILE"],
                "new_features": brief.get("target_features", ""),
                "target_features": brief.get("target_features", ""),
            },
        )
    else:
        prompt = ctx.prompts.render(
            f"core/workflows/new-project/lane-{dim.lower()}",
            {
                **common,
                "domain": brief.get("domain", ""),
                "milestone_kind": brief.get("milestone_kind", "greenfield"),
                "target_features": brief.get("target_features", "[target features]"),
            },
        )
    if int(state.get("attempt", 1)) > 1:
        prompt += "\n\n" + _glue(
            ctx,
            "lane_retry",
            marker="a blocked return",
            detail=str(state.get("detail") or "no file was written."),
        )
    result = await run_agent(
        RESEARCHER,
        prompt,
        runtime,
        state=state,
        stage="new-milestone" if state.get("milestone") else "new-project",
    )
    marker = getattr(result, "marker", type(result).__name__)
    ok = marker != "## RESEARCH BLOCKED" and await _nonempty(ctx.workspace, f"{RESEARCH_DIR}/{file}")
    detail = getattr(result, "body", "") if marker == "## RESEARCH BLOCKED" else ""
    return {"lane_results": {dim: {"marker": marker, "ok": ok, "detail": detail}}}


async def check_lanes(state: ProjectState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """After the lanes: a lane that returned BLOCKED or wrote no file is retried once, then a BLOCKER note stands in for its file."""
    ctx = runtime.context
    results = state.get("lane_results") or {}
    failed = [d for d in RESEARCH_DIMENSIONS if not (results.get(d) or {}).get("ok")]
    if failed and not state.get("lanes_retried"):
        details = " ".join(str((results.get(d) or {}).get("detail", "")) for d in failed).strip()
        return Command(goto=_lane_sends(state, failed, 2, details), update={"lanes_retried": True})
    for d in failed:
        path = f"{RESEARCH_DIR}/{RESEARCH_DIMENSIONS[d]}"
        if not await _nonempty(ctx.workspace, path):
            await ctx.workspace.write_text(
                path,
                _glue(
                    ctx, "research_blocker_file", name=d, detail=str((results.get(d) or {}).get("detail", ""))
                ),
            )
        emit(runtime, "lane_failed", stage="new-project", message=f"{d} research stayed blocked", dimension=d)
    return Command(goto="synthesize")


async def synthesize(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """After all four lanes: the ``gsd-research-synthesizer`` writes SUMMARY.md (it commits all research itself)."""
    ctx = runtime.context
    key = (
        "core/workflows/new-milestone/synthesizer"
        if _is_milestone(state)
        else "core/workflows/new-project/synthesizer"
    )
    prompt = ctx.prompts.render(
        key,
        {
            "research_dir": RESEARCH_DIR,
            "agent_skills_synthesizer": await _agent_skills(ctx, "gsd-research-synthesizer"),
        },
    )
    result = await run_agent(SYNTHESIZER, prompt, runtime, state=state, stage="new-project")
    return {
        "synthesis": {
            "marker": getattr(result, "marker", type(result).__name__),
            "body": getattr(result, "body", "") or getattr(result, "text", ""),
        }
    }


async def heal_summary(state: ProjectState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """The #222 self-heal of step 6: verify that SUMMARY.md materialised; persist a document that came back inline; else stop."""
    ctx = runtime.context
    ws = ctx.workspace
    path = f"{RESEARCH_DIR}/SUMMARY.md"
    text = await _read(ws, path)
    if text and text.strip() and WRITE_CONTINUE not in text:
        return Command(goto="research_gate")
    body = (state.get("synthesis") or {}).get("body", "")
    if all(marker in body for marker in SUMMARY_MARKERS):
        await ws.write_text(path, body if body.endswith("\n") else body + "\n")
        emit(runtime, "self_heal", stage="new-project", message=_notice(ctx, "core.new_project.self_heal"))
        files = [f"{RESEARCH_DIR}/{f}" for f in ("SUMMARY.md", *RESEARCH_DIMENSIONS.values())]
        await _commit(runtime, state, "docs: complete project research", files)
        return Command(goto="research_gate")
    message = _glue(
        ctx, "research_not_ready", detail=(state.get("synthesis") or {}).get("marker", "no return")
    )
    return Command(
        goto="blocked",
        update={"status": "blocked", "blocked": BlockedInfo(point="research", message=message)},
    )


# -- requirements, structure mode and the roadmap -----------------------------------------------------
async def requirements(conv: Any, state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 7 (step 9 of new-milestone): the requirements role scopes each category with the person and writes REQUIREMENTS.md."""
    ctx = runtime.context
    milestone = _is_milestone(state)
    keys = (
        ["core/workflows/new-milestone/requirements", "core/templates/requirements"]
        if milestone
        else ["core/workflows/new-project/requirements", "core/templates/requirements"]
    )
    blocks: dict[str, str] = {"mode": "auto" if state.get("auto") else "interactive"}
    if milestone:
        goals = state.get("goals") or {}
        blocks["milestone"] = (
            f"{goals.get('version', '')} {goals.get('name', '')}\nGoal: {goals.get('goal', '')}\nTarget features: {', '.join(goals.get('features') or [])}"
        )
        if goals.get("selected_seeds"):
            blocks["seeds"] = _glue(ctx, "seed_context_line", seeds="; ".join(goals["selected_seeds"]))
    out = await _call_graph(
        conv,
        {"task": _blocks(ctx, blocks), "contributions": {"requirements": await _session_texts(ctx, keys)}},
        runtime,
    )
    update: dict[str, Any] = {"answers": list(out.get("answers") or [])}
    if not await _nonempty(ctx.workspace, REQUIREMENTS_PATH):
        message = f"REQUIREMENTS.md was not written ({out.get('status')}: {out.get('stop_reason', '')})"
        update.update(status="blocked", blocked=BlockedInfo(point="requirements", message=message))
    return update


async def commit_requirements(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The commit of REQUIREMENTS.md that step 7 (step 9 of new-milestone) asks for."""
    goals = state.get("goals")
    message = (
        f"docs: define milestone {goals['version']} requirements" if goals else "docs: define v1 requirements"
    )
    await _commit(runtime, state, message, [REQUIREMENTS_PATH])
    return {}


def route_after_requirements(state: ProjectState) -> str:
    """After requirements: stop when the file is missing, else the next step of the flow."""
    if state.get("blocked") is not None:
        return "blocked"
    return "roadmap" if _is_milestone(state) else "structure_mode"


async def structure_mode(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 7.5: vertical MVP or horizontal layers (auto mode: ``PROJECT_MODE=mvp`` without asking)."""
    ctx = runtime.context
    qid = "core.new_project.structure_mode"
    answer, rec = await _ask(
        runtime, state, _question(ctx, qid, stage="new-project"), rules=[_recommended_when_auto(qid)]
    )
    return {"answers": rec, "project_mode": "mvp" if answer.chose("Vertical MVP") else "standard"}


async def roadmap(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 8 (step 10 of new-milestone): the ``gsd-roadmapper`` creates the roadmap, or revises it with the person's feedback."""
    ctx = runtime.context
    ws = ctx.workspace
    skills = await _agent_skills(ctx, "gsd-roadmapper")
    paths = {
        "project_path": PROJECT_PATH,
        "requirements_path": REQUIREMENTS_PATH,
        "research_dir": RESEARCH_DIR,
        "config_path": CONFIG_PATH,
        "agent_skills_roadmapper": skills,
    }
    feedback = state.get("feedback") or ""
    goals = state.get("goals")
    if feedback:
        prompt = ctx.prompts.render(
            "core/workflows/new-project/roadmapper-revision",
            {"feedback": feedback, "roadmap_path": ROADMAP_PATH, "agent_skills_roadmapper": skills},
        )
    elif goals:
        prompt = ctx.prompts.render(
            "core/workflows/new-milestone/roadmapper",
            {**paths, "milestones_path": MILESTONES_PATH, "milestone_version": goals["version"]},
        )
    else:
        mode = state.get("project_mode") or "standard"
        prompt = "\n\n".join(
            [
                ctx.prompts.render("core/workflows/new-project/roadmapper", paths),
                ctx.prompts.text("core/workflows/new-project/roadmapper-mode").strip(),
                _glue(ctx, "project_mode_line", project_mode=mode),
            ]
        )
    if state.get("roadmap_notes"):
        prompt += "\n\n" + state["roadmap_notes"]
    result = await run_agent(
        ROADMAPPER, prompt, runtime, state=state, stage="new-milestone" if goals else "new-project"
    )
    marker = getattr(result, "marker", None)
    body = getattr(result, "body", "") or getattr(result, "text", "")
    if marker is None:
        marker = "## ROADMAP CREATED" if await _nonempty(ws, ROADMAP_PATH) else ("## ROADMAP BLOCKED")
        if isinstance(result, AgentLimitReached):
            body = f"the roadmapper stopped at its {result.limit} limit"
    return {"roadmap_marker": marker, "roadmap_body": body, "feedback": "", "roadmap_notes": ""}


def route_after_roadmap(state: ProjectState) -> str:
    """After the roadmapper: ROADMAP CREATED or REVISED goes to the approval, BLOCKED to the person."""
    return (
        "approve"
        if state.get("roadmap_marker") in ("## ROADMAP CREATED", "## ROADMAP REVISED")
        else "roadmap_blocked"
    )


async def roadmap_blocked(state: ProjectState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """``## ROADMAP BLOCKED``: present the blocker, work it out with the person, spawn the roadmapper again (bounded)."""
    ctx = runtime.context
    revisions = int(state.get("revisions", 0))
    body = state.get("roadmap_body", "")
    if revisions >= ctx.limits.roadmap_revisions:
        return Command(
            goto="blocked",
            update={
                "status": "blocked",
                "blocked": BlockedInfo(point="roadmap", message=body or "the roadmapper is blocked"),
            },
        )
    question = Question(
        id="core.new_project.roadmap_blocked",
        text=body or "## ROADMAP BLOCKED",
        stage="new-project",
        source="gsd-core/workflows/new-project.md:1019-1023 (no upstream wording: the roadmapper's own return is shown)",
        data={"blocker": body},
    )
    answer, rec = await _ask(runtime, state, question)
    return Command(
        goto="roadmap", update={"answers": rec, "roadmap_notes": answer.value, "revisions": revisions + 1}
    )


async def approve(state: ProjectState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """The roadmap approval (skipped in auto mode); Adjust loops back to the roadmapper, bounded by ``Limits.roadmap_revisions``."""
    ctx = runtime.context
    milestone = _is_milestone(state)
    text = await _read(ctx.workspace, ROADMAP_PATH) or ""
    revisions = int(state.get("revisions", 0))
    done = "commit_roadmap" if milestone else "instruction_file"
    if revisions >= ctx.limits.roadmap_revisions and not state.get("auto"):
        options = [(_glue(ctx, "revision_limit_approve"), ""), (_glue(ctx, "revision_limit_stop"), "")]
        question = Question(
            id="core.new_project.roadmap_revision_limit",
            text=_glue(
                ctx, "roadmap_revision_limit", revisions=revisions, limit=ctx.limits.roadmap_revisions
            ),
            options=tuple(Option(a, b, recommended=(a == options[0][0])) for a, b in options),
            stage="new-milestone" if milestone else "new-project",
            source="glue/project.toml:roadmap_revision_limit (added bound, design D8)",
            data={"roadmap": text},
        )
        answer, rec = await _ask(runtime, state, question)
        if answer.chose(options[0][0]):
            return Command(goto=done, update={"answers": rec})
        return Command(
            goto="blocked",
            update={
                "answers": rec,
                "status": "blocked",
                "blocked": BlockedInfo(point="roadmap", message="the person stopped at the revision limit"),
            },
        )
    qid = "core.new_milestone.roadmap_approval" if milestone else "core.new_project.roadmap_approval"
    question = _question(
        ctx,
        qid,
        data={"roadmap": text, "review": bool(state.get("review"))},
        stage="new-milestone" if milestone else "new-project",
    )
    answer, rec = await _ask(runtime, state, question, rules=[_recommended_when_auto(qid)])
    if answer.chose("Approve"):
        return Command(goto=done, update={"answers": rec, "review": False})
    if answer.chose("Review full file"):
        return Command(goto="approve", update={"answers": rec, "review": True})
    if answer.chose("Adjust phases"):
        return Command(goto="adjust", update={"answers": rec, "review": False})
    return Command(
        goto="roadmap",
        update={"answers": rec, "feedback": answer.value, "revisions": revisions + 1, "review": False},
    )


async def adjust(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """``Adjust phases``: get the person's adjustment notes; the roadmapper revises with them."""
    ctx = runtime.context
    answer, rec = await _ask(
        runtime, state, _question(ctx, "core.new_project.roadmap_feedback", stage="new-project")
    )
    return {"answers": rec, "feedback": answer.value, "revisions": int(state.get("revisions", 0)) + 1}


async def instruction_file(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Before the final commit: ``gsd-tools generate-claude-md`` writes the GSD guidance to ``config.instruction_file``."""
    name = state.get("instruction_file")
    if not name:
        return {}
    try:
        result = await _tools(runtime.context, ["generate-claude-md", "--output", name])
        ok = result.exit_code == 0
        detail = str(result.stderr).strip()
    except Exception as error:
        ok, detail = False, str(error)
    if not ok:
        emit(
            runtime,
            "instruction_file_skipped",
            stage="new-project",
            message=detail or "generate-claude-md failed",
        )
        return {"instruction_file": None}
    return {}


async def commit_roadmap(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The commit after approval: the roadmap, STATE.md, REQUIREMENTS.md and the instruction file."""
    count = len(await _phases(runtime.context.workspace))
    goals = state.get("goals")
    paths = [ROADMAP_PATH, STATE_PATH, REQUIREMENTS_PATH]
    if goals:
        message = f"docs: create milestone {goals['version']} roadmap ({count} phases)"
    else:
        message = f"docs: create roadmap ({count} phases)"
        if state.get("instruction_file"):
            paths.append(str(state["instruction_file"]))
    await _commit(runtime, state, message, paths)
    return {}


async def finish(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The end: the paths and phases of what was built (progress and what follows are the caller's, design 5.12)."""
    phases = await _phases(runtime.context.workspace)
    emit(
        runtime,
        "done",
        stage="new-milestone" if _is_milestone(state) else "new-project",
        message="initialized",
        phases=len(phases),
    )
    return {
        "status": "complete",
        "project_path": PROJECT_PATH,
        "roadmap_path": ROADMAP_PATH,
        "phases": phases,
    }


async def run_map_codebase(state: ProjectState, runtime: Runtime[GSDContext], graph: Any) -> dict[str, Any]:
    """Run the map-codebase subgraph (the offer of step 2 accepted)."""
    out = await _call_graph(graph, {}, runtime)
    return {"answers": list(out.get("answers") or [])}


def _project_graph_nodes(
    builder: StateGraph[Any, Any, Any, Any], *, milestone: bool, requirements_conv: Any
) -> None:
    """Nodes shared by the project and milestone graphs: research, requirements, roadmap, instruction file, commit."""
    builder.add_node("research_gate", lambda state: {}, retry_policy=None)
    add_agent_node(builder, "lane", lane)
    builder.add_node(
        "check_lanes", check_lanes, retry_policy=DEFAULT_CODE_RETRY, destinations=("lane", "synthesize")
    )
    add_agent_node(builder, "synthesize", synthesize)
    builder.add_node(
        "heal_summary",
        heal_summary,
        retry_policy=DEFAULT_CODE_RETRY,
        destinations=("research_gate", "blocked"),
    )

    async def requirements_node(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        return await requirements(requirements_conv, state, runtime)

    builder.add_node("requirements", requirements_node, retry_policy=None)
    builder.add_node("commit_requirements", commit_requirements, retry_policy=DEFAULT_CODE_RETRY)
    add_agent_node(builder, "roadmap", roadmap)
    builder.add_node("roadmap_blocked", roadmap_blocked, destinations=("roadmap", "blocked"))
    builder.add_node(
        "approve",
        approve,
        destinations=(
            "roadmap",
            "approve",
            "adjust",
            "blocked",
            "commit_roadmap",
            *(() if milestone else ("instruction_file",)),
        ),
    )
    builder.add_node("adjust", adjust)
    builder.add_node("commit_roadmap", commit_roadmap, retry_policy=DEFAULT_CODE_RETRY)
    builder.add_node("finish", finish, retry_policy=DEFAULT_CODE_RETRY)
    builder.add_node("blocked", _blocked)
    stage = "new-milestone" if milestone else "new-project"
    builder.add_edge("lane", "check_lanes")
    builder.add_edge("synthesize", "heal_summary")
    add_hook_point(
        builder,
        "research:post",
        stage=stage,
        source="research_gate",
        next_node="requirements",
        blocked_node="blocked",
    )
    builder.add_edge("requirements", "commit_requirements")
    builder.add_conditional_edges(
        "commit_requirements",
        route_after_requirements,
        ["structure_mode", "roadmap", "blocked"] if not milestone else ["roadmap", "blocked"],
    )
    builder.add_conditional_edges("roadmap", route_after_roadmap, ["approve", "roadmap_blocked"])
    builder.add_edge("adjust", "roadmap")
    add_hook_point(
        builder,
        "roadmap:post",
        stage=stage,
        source="commit_roadmap",
        next_node="link_todos" if milestone else "finish",
        blocked_node="blocked",
    )
    builder.add_edge("finish", END)
    builder.add_edge("blocked", END)


def _chain(steps: Sequence[tuple[str, str, _Mapper]]) -> list[tuple[str, str, _Mapper, bool]]:
    return [(f"cfg_{key}", qid, mapper, key.endswith("model_tier")) for key, qid, mapper in steps]


def build_new_project_graph(
    *,
    checkpointer: Checkpointer = None,
    store: Any | None = None,
    overrides: ProjectOverrides | None = None,
    name: str = "gsd_new_project",
) -> Any:
    """The graph of ``new-project`` (design 3.11, graph 2).

    Input ``{idea?, documents?, auto}``; output ``{project_path, roadmap_path, phases, status}``.  With
    ``auto`` the idea comes from ``documents`` (workspace paths or text) and the questions that upstream
    skips in auto mode are answered by upstream's own rules; every other question goes to the context's
    policy, else to a person through ``interrupt``.  ``overrides["map_codebase"]`` replaces the
    map-codebase subgraph.  ``Limits.roadmap_revisions`` bounds the approve and revise loop.
    """
    parts = overrides or {}
    map_graph = parts.get("map_codebase") or build_map_codebase_graph()
    questioning_conv = _conversation(QUESTIONING, "questioning", f"{name}_questioning")
    requirements_conv = _conversation(REQUIREMENTS, "requirements", f"{name}_requirements")
    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        ProjectState, context_schema=GSDContext, input_schema=NewProjectInput, output_schema=NewProjectOutput
    )

    async def map_codebase_node(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        return await run_map_codebase(state, runtime, map_graph)

    async def questioning_node(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        return await questioning(questioning_conv, state, runtime)

    builder.add_node("setup", setup, retry_policy=DEFAULT_CODE_RETRY)
    builder.add_node("map_offer", map_offer, destinations=("map_codebase", "prior_findings"))
    builder.add_node("map_codebase", map_codebase_node, retry_policy=None)
    builder.add_node("prior_findings", prior_findings, retry_policy=DEFAULT_CODE_RETRY)
    builder.add_node("questioning", questioning_node, retry_policy=None)
    builder.add_node("commit_project", commit_project, retry_policy=DEFAULT_CODE_RETRY)
    builder.add_node("configure", configure)
    interactive = _chain(_INTERACTIVE_STEPS)
    auto = _chain(_AUTO_STEPS)
    for node_name, qid, mapper, tier in [*interactive, *auto]:
        builder.add_node(node_name, _config_node(qid, mapper, tier=tier))
    builder.add_node("write_config", write_config, retry_policy=DEFAULT_CODE_RETRY)
    builder.add_node("sub_repos", sub_repos, retry_policy=DEFAULT_CODE_RETRY)
    builder.add_node("research_decision", research_decision, retry_policy=DEFAULT_CODE_RETRY)
    builder.add_node("structure_mode", structure_mode)
    builder.add_node("instruction_file", instruction_file, retry_policy=DEFAULT_CODE_RETRY)
    _project_graph_nodes(builder, milestone=False, requirements_conv=requirements_conv)

    builder.add_edge(START, "setup")
    builder.add_conditional_edges(
        "setup",
        route_after_setup,
        [END, "requirements", "structure_mode", "configure", "map_offer", "prior_findings"],
    )
    builder.add_edge("map_codebase", "prior_findings")
    builder.add_edge("prior_findings", "questioning")
    builder.add_edge("questioning", "commit_project")
    builder.add_conditional_edges(
        "commit_project", route_after_project, ["blocked", "sub_repos", "configure"]
    )
    builder.add_conditional_edges(
        "configure",
        lambda s: auto[0][0] if s.get("auto") else interactive[0][0],
        [interactive[0][0], auto[0][0]],
    )
    for chain in (interactive, auto):
        for (a, *_), (b, *_) in itertools.pairwise(chain):
            builder.add_edge(a, b)
        builder.add_edge(chain[-1][0], "write_config")
    builder.add_conditional_edges("write_config", route_after_config, ["questioning", "sub_repos"])
    builder.add_edge("sub_repos", "research_decision")
    builder.add_conditional_edges("research_decision", lanes, ["lane", "requirements"])
    builder.add_edge("structure_mode", "roadmap")
    builder.add_edge("instruction_file", "commit_roadmap")
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


# -- new-milestone ------------------------------------------------------------------------------------
def _milestone_block(goals: Mapping[str, Any]) -> str:
    features = "\n".join(f"- {f}" for f in goals.get("features") or [])
    return f"Milestone {goals.get('version', '')}: {goals.get('name', '')}\n\n**Goal:** {goals.get('goal', '')}\n\n**Target features:**\n{features}"


MILESTONE_CONTEXT_PATH = f"{PLANNING}/MILESTONE-CONTEXT.md"


async def _write_milestone_context(ws: Workspace, documents: Sequence[str]) -> None:
    """Put the documents in MILESTONE-CONTEXT.md, after what the file already holds (once: a re-run adds nothing)."""
    text = "\n\n".join(t.strip() for t in await _document_texts(ws, documents) if t.strip())
    if not text:
        return
    existing = await ws.read_text(MILESTONE_CONTEXT_PATH) if await ws.exists(MILESTONE_CONTEXT_PATH) else ""
    if text in existing:
        return
    await ws.write_text(
        MILESTONE_CONTEXT_PATH, f"{existing.rstrip()}\n\n{text}\n" if existing.strip() else f"{text}\n"
    )


async def new_milestone_setup(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 1 of new-milestone: the project must exist; arguments are the typed input of the factory.

    ``documents`` are written to MILESTONE-CONTEXT.md, which step 1 checks for and step 2 takes the
    milestone's goals from (step 6 consumes it).
    """
    ctx = runtime.context
    base = {
        "auto": bool(state.get("auto")),
        "mode": "auto" if state.get("auto") else "interactive",
        "revisions": 0,
        "lanes_retried": False,
        "instruction_file": None,
    }
    if not await ctx.workspace.exists(PROJECT_PATH):
        return {
            **base,
            "status": "blocked",
            "blocked": BlockedInfo(point="setup", message=_glue(ctx, "no_project")),
        }
    await _write_milestone_context(ctx.workspace, state.get("documents") or [])
    return base


def route_after_milestone_setup(state: ProjectState) -> str:
    """After setup: the goals role, or the stop."""
    return "blocked" if state.get("blocked") is not None else "goals"


async def goals_role(conv: Any, state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Steps 2 to 3.5: the goals role asks what to build next, scans seeds, settles the version and confirms the summary."""
    ctx = runtime.context
    task = _blocks(
        ctx,
        {
            "mode": "auto" if state.get("auto") else "interactive",
            "milestone_name": state.get("milestone", ""),
        },
    )
    out = await _call_graph(
        conv,
        {
            "task": task,
            "contributions": {"goals": _included(ctx, "core/commands/new-milestone", await ctx.compact())},
        },
        runtime,
    )
    update: dict[str, Any] = {"answers": list(out.get("answers") or [])}
    result = out.get("result")
    if isinstance(result, MilestoneGoals):
        update["goals"] = result.model_dump()
    else:
        message = f"the milestone was not confirmed ({out.get('status')}: {out.get('stop_reason', '')})"
        update.update(status="blocked", blocked=BlockedInfo(point="goals", message=message))
    return update


def route_after_goals(state: ProjectState) -> str:
    """After the goals role: write PROJECT.md, or stop."""
    return "blocked" if state.get("blocked") is not None else "project_write"


async def project_write(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 4: an agent updates PROJECT.md (Part A: the Current Milestone section; Part B: the Evolution section)."""
    ctx = runtime.context
    texts = await _session_texts(
        ctx,
        [
            "core/workflows/new-milestone/project-write-intro",
            "core/workflows/new-milestone/steps/project-md-milestone-write",
            "core/workflows/new-milestone/project-write-part-b",
        ],
    )
    task = _blocks(ctx, {"milestone": _milestone_block(state["goals"])})
    await run_agent(PROJECT_WRITE, task, runtime, contributions=texts, state=state, stage="new-milestone")
    return {}


async def new_milestone_state(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 5 (and the reset-phase safety of step 7): capture the outgoing milestone, then ``state.milestone-switch``."""
    ctx = runtime.context
    goals = state["goals"]
    outgoing = ""
    try:
        got = await _tools(ctx, ["state.get", "milestone", "--raw"])
        outgoing = str(got.stdout).strip() if got.exit_code == 0 else ""
    except Exception:
        outgoing = ""
    if (
        state.get("reset_phase_numbers")
        and not outgoing
        and await ctx.workspace.glob(f"{PLANNING}/phases/*/*")
    ):
        message = _notice(ctx, "core.new_milestone.reset_unsafe").replace(" ${GSD_WS}", "")
        return {"status": "blocked", "blocked": BlockedInfo(point="setup", message=message)}
    switched = await _tools(
        ctx, ["state.milestone-switch", "--milestone", goals["version"], "--name", goals["name"]]
    )
    if switched.exit_code != 0:
        message = str(switched.stderr).strip() or "state.milestone-switch failed"
        return {"status": "blocked", "blocked": BlockedInfo(point="state", message=message)}
    return {"outgoing": outgoing}


async def new_milestone_cleanup(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 6: consume MILESTONE-CONTEXT.md, archive and clear the previous milestone's phases, commit the start."""
    ctx = runtime.context
    ws = ctx.workspace
    goals = state["goals"]
    if await ws.exists(MILESTONE_CONTEXT_PATH):
        await ws.remove(MILESTONE_CONTEXT_PATH)
    argv = ["phases.clear", "--confirm"]
    if state.get("outgoing"):
        argv += ["--archive-version", state["outgoing"]]
    cleared = await _tools(ctx, argv)
    if cleared.exit_code != 0:
        emit(runtime, "phases_clear_failed", stage="new-milestone", message=str(cleared.stderr).strip())
    if await _commit_docs(ctx, state) and isinstance(ws, GitWorkspace):
        await ws.run(f"git add -A -- {PLANNING}/milestones {PLANNING}/phases 2>/dev/null || true")
    await _commit(
        runtime,
        state,
        f"docs: start milestone {goals['version']} {goals['name']}",
        [PROJECT_PATH, STATE_PATH],
    )
    return {}


async def link_todos(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 10.5: tag pending todos that a roadmap phase resolves (an agent; skipped silently without pending todos)."""
    ctx = runtime.context
    todos = await ctx.workspace.glob(f"{PLANNING}/todos/pending/*.md")
    if not todos:
        return {}
    texts = await _session_texts(ctx, ["core/workflows/new-milestone/link-todos"])
    goals = state.get("goals") or {}
    task = _blocks(
        ctx,
        {
            "roadmap": ROADMAP_PATH,
            "pending_todos": "\n".join(todos[:50]),
            "milestone": goals.get("version", ""),
        },
    )
    await run_agent(LINK_TODOS, task, runtime, contributions=texts, state=state, stage="new-milestone")
    return {}


def build_new_milestone_graph(
    *,
    checkpointer: Checkpointer = None,
    store: Any | None = None,
    name: str = "gsd_new_milestone",
) -> Any:
    """The graph of ``new-milestone``: the new-project sequence for the next version of an existing project.

    Input ``{milestone?, reset_phase_numbers?, auto?, documents?}``; output ``{project_path, roadmap_path, phases, status}``.
    The goals role asks what to build next and confirms the milestone; an agent updates PROJECT.md; STATE.md
    is switched and the previous phases are archived (``gsd-tools``); then research (optional, new features only),
    requirements, and the roadmap, which continues the phase numbers unless ``reset_phase_numbers`` is set.
    """
    goals_conv = _conversation(GOALS, "goals", f"{name}_goals")
    requirements_conv = _conversation(MILESTONE_REQUIREMENTS, "requirements", f"{name}_requirements")
    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        ProjectState,
        context_schema=GSDContext,
        input_schema=NewMilestoneInput,
        output_schema=NewProjectOutput,
    )

    async def goals_node(state: ProjectState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        return await goals_role(goals_conv, state, runtime)

    builder.add_node("new_milestone_setup", new_milestone_setup, retry_policy=DEFAULT_CODE_RETRY)
    builder.add_node("goals", goals_node, retry_policy=None)
    add_agent_node(builder, "project_write", project_write)
    builder.add_node("state_switch", new_milestone_state, retry_policy=DEFAULT_CODE_RETRY)
    builder.add_node("cleanup", new_milestone_cleanup, retry_policy=DEFAULT_CODE_RETRY)
    builder.add_node("research_decision", milestone_research_decision, retry_policy=DEFAULT_CODE_RETRY)
    add_agent_node(builder, "link_todos", link_todos)
    _project_graph_nodes(builder, milestone=True, requirements_conv=requirements_conv)
    builder.add_edge(START, "new_milestone_setup")
    builder.add_conditional_edges("new_milestone_setup", route_after_milestone_setup, ["blocked", "goals"])
    builder.add_conditional_edges("goals", route_after_goals, ["blocked", "project_write"])
    builder.add_edge("project_write", "state_switch")
    builder.add_conditional_edges(
        "state_switch",
        lambda s: "blocked" if s.get("blocked") is not None else "cleanup",
        ["blocked", "cleanup"],
    )
    builder.add_edge("cleanup", "research_decision")
    builder.add_conditional_edges("research_decision", lanes, ["lane", "requirements"])
    builder.add_edge("link_todos", "finish")
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


# -- onboard ------------------------------------------------------------------------------------------
_COMMANDS = {
    "manager": "/gsd:manager",
    "new_project": "/gsd:new-project",
    "onboard": "/gsd:onboard",
    "ingest_docs": "/gsd:ingest-docs",
    "map_codebase": "/gsd:map-codebase",
    "map_codebase_fast": "/gsd:map-codebase --fast",
}
MAX_ONBOARD_ROUNDS = 6


def _projection(state: OnboardState) -> OnboardProjection:
    return OnboardProjection.model_validate(state["projection"])


def _flags(p: OnboardProjection) -> dict[str, Any]:
    return {
        "project_exists": p.project_exists,
        "requirements_exists": p.requirements_exists,
        "roadmap_exists": p.roadmap_exists,
        "state_exists": p.state_exists,
        "onboard_command": _COMMANDS["onboard"],
        "new_project_command": _COMMANDS["new_project"],
        "ingest_docs_command": _COMMANDS["ingest_docs"],
        "root": ".",
    }


async def onboard_probe(state: OnboardState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 1: the onboarding projection (the port of ``init onboard``) and its next action; bounded rounds."""
    rounds = int(state.get("rounds", 0)) + 1
    if rounds > MAX_ONBOARD_ROUNDS:
        return {
            "status": "blocked",
            "next_action": "blocked",
            "rounds": rounds,
            "blocked": BlockedInfo(point="onboard", message="onboarding did not settle"),
        }
    projection = await onboard_projection(runtime.context.workspace, fast=bool(state.get("fast")))
    return {
        "projection": projection.model_dump(),
        "next_action": projection.next_action,
        "rounds": rounds,
        "mode": "interactive",
    }


def route_onboard(state: OnboardState) -> str:
    """Step 2: execute ``next_action``."""
    return {
        "map-codebase": "ask_map",
        "ingest-docs": "ask_ingest",
        "complete-map-before-new-project": "run_map",
        "new-project": "run_new_project",
        "partial-planning": "partial_planning",
        "write-summary": "write_summary",
        "ready": "final_status",
        "blocked": "blocked",
    }[state.get("next_action", "ready")]


async def onboard_ask_map(state: OnboardState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """``map-codebase``: ask to map first; skipping routes as upstream's skip branches do."""
    ctx = runtime.context
    p = _projection(state)
    command = _COMMANDS["map_codebase_fast" if p.fast_mode else "map_codebase"]
    values = {"reason": p.reason, "command": command, "root": "."}
    answer, rec = await _ask(
        runtime, state, _question(ctx, "core.onboard.map_codebase", values, stage="onboard")
    )
    if answer.chose("Map codebase first"):
        return Command(goto="run_map", update={"answers": rec})
    flags = _flags(p)
    if (p.project_exists or p.requirements_exists or p.roadmap_exists or p.state_exists) and p.missing:
        message = _notice(ctx, "core.onboard.skip_partial", **flags)
        return Command(
            goto="blocked",
            update={
                "answers": rec,
                "status": "handoff",
                "blocked": BlockedInfo(point="onboard", message=message),
            },
        )
    if p.doc_candidates and not p.project_exists:
        message = _notice(ctx, "core.onboard.skip_ingest", **flags, command=command)
        return Command(
            goto="blocked",
            update={
                "answers": rec,
                "status": "handoff",
                "blocked": BlockedInfo(point="onboard", message=message),
            },
        )
    emit(runtime, "notice", stage="onboard", message=_notice(ctx, "core.onboard.skip_map", **flags))
    return Command(goto="run_new_project", update={"answers": rec})


async def onboard_ask_ingest(state: OnboardState, runtime: Runtime[GSDContext]) -> Command[Any]:
    """``ingest-docs``: the ingest command is not carried, so choosing it hands off with upstream's instruction."""
    ctx = runtime.context
    p = _projection(state)
    flags = _flags(p)
    values = {
        "doc_candidate_count": len(p.doc_candidates),
        "command": _COMMANDS["ingest_docs"],
        "root": ".",
        "new_project_command": _COMMANDS["new_project"],
    }
    answer, rec = await _ask(
        runtime, state, _question(ctx, "core.onboard.ingest_docs", values, stage="onboard")
    )
    if answer.chose("Ingest docs first"):
        message = _notice(ctx, "core.onboard.ingest_chosen", **flags, command=_COMMANDS["ingest_docs"])
        return Command(
            goto="blocked",
            update={
                "answers": rec,
                "status": "handoff",
                "blocked": BlockedInfo(point="onboard", message=message),
            },
        )
    emit(runtime, "notice", stage="onboard", message=_notice(ctx, "core.onboard.skip_ingest_docs", **flags))
    return Command(goto="run_new_project", update={"answers": rec})


async def onboard_partial(state: OnboardState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """``partial-planning``: print upstream's text and stop."""
    p = _projection(state)
    message = _notice(
        runtime.context, "core.onboard.partial_planning", **_flags(p), missing=", ".join(p.missing)
    )
    return {"status": "blocked", "blocked": BlockedInfo(point="onboard", message=message)}


async def onboard_write_summary(state: OnboardState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 3: create the onboarding summary (never overwriting one) and commit it when ``commit_docs`` holds."""
    ctx = runtime.context
    p = _projection(state)
    values = {
        **_flags(p),
        "is_brownfield": p.is_brownfield,
        "has_fast_codebase_map": p.has_fast_codebase_map,
        "map_readiness": p.map_readiness,
        "codebase_map_summary_status": p.codebase_map_summary_status,
        "doc_candidate_count": len(p.doc_candidates),
        "manager_command": _COMMANDS["manager"],
    }
    path = p.onboarding_summary_path
    if not await ctx.workspace.exists(path):
        await ctx.workspace.write_text(path, ctx.prompts.render("core/workflows/onboard/summary", values))
    await _commit(runtime, state, "docs: create onboarding summary", [path])
    return {"summary_path": path}


async def onboard_final_status(state: OnboardState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Step 4: the final status block."""
    ctx = runtime.context
    p = await onboard_projection(ctx.workspace, fast=bool(state.get("fast")))
    text = ctx.prompts.render(
        "core/workflows/onboard/final-status",
        {
            **_flags(p),
            "codebase_map_final_status": p.codebase_map_final_status,
            "manager_command": _COMMANDS["manager"],
        },
    )
    emit(runtime, "final_status", stage="onboard", message=text)
    return {"status": "ready", "summary_path": p.onboarding_summary_path}


def build_onboard_graph(
    *,
    checkpointer: Checkpointer = None,
    store: Any | None = None,
    overrides: ProjectOverrides | None = None,
    name: str = "gsd_onboard",
) -> Any:
    """The graph of ``onboard``: map the codebase, start the project (brownfield), write the onboarding summary.

    Each round derives the next action from the planning files (:func:`onboard_projection`) and executes it:
    asking to map first, asking about documents to ingest (handed off, that command is not carried), mapping,
    running the new-project subgraph, writing the summary.  Output ``{status, next_action, summary_path}`` with
    status ``ready``, ``handoff`` (upstream's printed instruction) or ``blocked``.  ``overrides`` replace the
    ``map_codebase`` and ``new_project`` subgraphs.
    """
    parts = overrides or {}
    map_graph = parts.get("map_codebase") or build_map_codebase_graph()
    project_graph = parts.get("new_project") or build_new_project_graph(overrides={"map_codebase": map_graph})
    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        OnboardState, context_schema=GSDContext, input_schema=OnboardInput, output_schema=OnboardOutput
    )

    async def run_map(state: OnboardState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        focus = "tech+arch" if state.get("fast") and state.get("next_action") == "map-codebase" else ""
        out = await _call_graph(map_graph, {"focus": focus} if focus else {}, runtime)
        return {"answers": list(out.get("answers") or [])}

    async def run_new_project(state: OnboardState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        out = await _call_graph(project_graph, {"auto": False}, runtime)
        update: dict[str, Any] = {"answers": list(out.get("answers") or [])}
        if out.get("status") not in ("complete", None):
            blocked = out.get("blocked")
            update.update(
                status="blocked",
                blocked=blocked
                if isinstance(blocked, BlockedInfo)
                else BlockedInfo(point="new-project", message=str(out.get("status"))),
            )
        return update

    builder.add_node("probe", onboard_probe, retry_policy=DEFAULT_CODE_RETRY)
    builder.add_node("ask_map", onboard_ask_map, destinations=("run_map", "run_new_project", "blocked"))
    builder.add_node("ask_ingest", onboard_ask_ingest, destinations=("run_new_project", "blocked"))
    builder.add_node("run_map", run_map, retry_policy=None)
    builder.add_node("run_new_project", run_new_project, retry_policy=None)
    builder.add_node("partial_planning", onboard_partial)
    builder.add_node("write_summary", onboard_write_summary, retry_policy=DEFAULT_CODE_RETRY)
    builder.add_node("final_status", onboard_final_status, retry_policy=DEFAULT_CODE_RETRY)
    builder.add_node("blocked", _blocked_onboard)
    builder.add_edge(START, "probe")
    builder.add_conditional_edges(
        "probe",
        route_onboard,
        [
            "ask_map",
            "ask_ingest",
            "run_map",
            "run_new_project",
            "partial_planning",
            "write_summary",
            "final_status",
            "blocked",
        ],
    )
    builder.add_edge("run_map", "probe")
    builder.add_conditional_edges(
        "run_new_project",
        lambda s: "blocked" if s.get("blocked") is not None else "probe",
        ["blocked", "probe"],
    )
    builder.add_edge("partial_planning", "blocked")
    builder.add_edge("write_summary", "final_status")
    builder.add_edge("final_status", END)
    builder.add_edge("blocked", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


async def _blocked_onboard(state: OnboardState) -> dict[str, Any]:
    return {"status": state.get("status") if state.get("status") == "handoff" else "blocked"}
