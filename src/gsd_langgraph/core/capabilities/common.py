"""Helpers shared by the capability graphs and by :mod:`gsd_langgraph.core.review`.

* :func:`phase_facts` reads the facts of a phase the way upstream's ``init phase-op`` bundle gives
  them, through the in-process ``gsd-tools`` of :mod:`gsd_langgraph.planning.cli`;
* :func:`run_role` runs one agent and turns a limit or an error into a value, so that an advisory
  stage can report it (upstream's "if the Agent() call fails" branches);
* :func:`run_session_role` runs a session-model role (a span of a workflow that the model itself
  performed) as a conversation loop that ends on its result tool;
* :func:`inputs_message` assembles the labelled inputs of a role's first message;
* :func:`ask_carried` asks one carried question (``core/questions/quality.toml``).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar

from langchain_core.tools import BaseTool
from langgraph.errors import GraphBubbleUp
from langgraph.runtime import Runtime
from pydantic import BaseModel

from gsd_langgraph.agents import (
    AgentLimitReached,
    AgentReply,
    AgentSpec,
    conversation_graph,
    run_agent,
)
from gsd_langgraph.context import GSDContext
from gsd_langgraph.core.state import PhaseRef
from gsd_langgraph.interaction import Answer, AnsweredQuestion, Question, Rule, ask, record
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.workspace.protocol import Workspace

GLUE_KEY = "glue/quality"
PHASE_NUMBER_RE = re.compile(r"^[0-9]+[A-Z]?(\.[0-9]+)*$")
"""The canonical phase-number grammar (``src/phase-id.cts``): digits, an optional letter, dotted segments."""

M = TypeVar("M", bound=BaseModel)


# -- glue ---------------------------------------------------------------------------------------
def glue(prompts: PromptRegistry, key: str) -> str:
    """The text of a glue entry of this package (``glue/quality.toml``)."""
    entry: Any = prompts.data(GLUE_KEY)
    for part in key.split("."):
        entry = entry[part]
    return str(entry["text"])


def render_glue(prompts: PromptRegistry, key: str, values: Mapping[str, object]) -> str:
    """A glue entry with its ``{{placeholders}}`` filled (strict, like every carried prompt)."""
    from gsd_langgraph.prompts.render import render as render_template

    return render_template(glue(prompts, key), values, name=f"glue:{key}")


def described(key: str) -> Callable[[type[M]], type[M]]:
    """Class decorator: the description of the model's result tool is the glue entry ``result_tool.<key>``.

    The text is read from the run's registry when the agent is built
    (:func:`gsd_langgraph.results.describe_strategy`), so the class stays static and restorable.
    """
    from gsd_langgraph.results import glued

    return glued(GLUE_KEY, f"result_tool.{key}")


def inputs_message(prompts: PromptRegistry, blocks: Mapping[str, str], *, lead: str = "") -> str:
    """The first message of a role: ``lead`` (a task line), the glue line that introduces the inputs, then ``<label>`` blocks."""
    parts = [lead] if lead else []
    parts.append(glue(prompts, "inputs_intro"))
    for label, text in blocks.items():
        parts.append(f"<{label}>\n{text}\n</{label}>")
    return "\n\n".join(parts) + "\n"


def render(prompts: PromptRegistry, key: str, values: Mapping[str, object]) -> str:
    """Render the carried prompt ``key`` (``core/workflows/...``) with ``values``; the registry's strict placeholders apply."""
    return prompts.render(key, values)


# -- phase facts --------------------------------------------------------------------------------
@dataclass(frozen=True)
class PhaseFacts:
    """What upstream's ``init phase-op`` reports about a phase (the fields the stages read)."""

    found: bool
    number: str | None = None
    name: str | None = None
    slug: str | None = None
    padded: str | None = None
    directory: str | None = None
    commit_docs: bool = True
    state_path: str | None = None
    roadmap_path: str | None = None
    requirements_path: str | None = None
    has_context: bool = False
    has_research: bool = False
    planning_exists: bool = True
    raw: Mapping[str, Any] = field(default_factory=dict)

    def ref(self) -> PhaseRef:
        """The :class:`PhaseRef` of the phase."""
        return PhaseRef(
            number=self.number or "",
            padded=self.padded or "",
            name=self.name or "",
            slug=self.slug or "",
            dir=self.directory or "",
        )


def phase_arg(phase: Any) -> str | None:
    """The phase number of a ``PhaseRef``, a mapping with ``number``, or a string; ``None`` when absent."""
    if phase is None or phase == "":
        return None
    if isinstance(phase, PhaseRef):
        return phase.number
    if isinstance(phase, Mapping):
        value = phase.get("number")
        return None if value is None else str(value)
    return str(phase)


async def run_gsd(workspace: Workspace, argv: Sequence[str]) -> Any:
    """Run ``gsd-tools <argv> --raw`` in process and return its JSON output (``None`` when the command fails)."""
    from gsd_langgraph.planning.cli import run_in_process

    result = await run_in_process([*argv, "--raw"], workspace)
    if result.exit_code != 0:
        return None
    text = result.stdout.strip()
    try:
        return json.loads(text) if text else None
    except json.JSONDecodeError:
        return text


async def default_phase(
    workspace: Workspace, mode: Literal["last_completed", "next_unplanned"]
) -> str | None:
    """The phase an optional argument defaults to: the last executed phase, or the next one not yet planned."""
    from gsd_langgraph.planning import PlanningTree, analyze_roadmap

    analysis = await analyze_roadmap(PlanningTree(workspace))
    if mode == "next_unplanned":
        return analysis.next_phase
    done = [p.number for p in analysis.phases if p.summary_count > 0]
    return done[-1] if done else None


async def phase_facts(
    runtime: Runtime[GSDContext],
    phase: Any,
    *,
    default: Literal["last_completed", "next_unplanned"] | None = None,
) -> PhaseFacts:
    """The facts of ``phase`` (``init phase-op``); with no phase, ``default`` says which one is meant."""
    ws = runtime.context.workspace
    arg = phase_arg(phase)
    if arg is None and default is not None:
        arg = await default_phase(ws, default)
    if arg is None:
        return PhaseFacts(found=False)
    raw = await run_gsd(ws, ["init", "phase-op", arg])
    if not isinstance(raw, Mapping):
        return PhaseFacts(found=False)
    return PhaseFacts(
        found=bool(raw.get("phase_found")),
        number=raw.get("phase_number"),
        name=raw.get("phase_name"),
        slug=raw.get("phase_slug"),
        padded=raw.get("padded_phase"),
        directory=raw.get("phase_dir"),
        commit_docs=bool(raw.get("commit_docs", True)),
        state_path=raw.get("state_path"),
        roadmap_path=raw.get("roadmap_path"),
        requirements_path=raw.get("requirements_path"),
        has_context=bool(raw.get("has_context")),
        has_research=bool(raw.get("has_research")),
        planning_exists=bool(raw.get("planning_exists", True)),
        raw=raw,
    )


async def phase_files(workspace: Workspace, directory: str, suffix: str) -> list[str]:
    """The files of a phase directory whose name ends with ``suffix`` (``-SUMMARY.md``), sorted."""
    found = await workspace.glob(f"{directory}/*{suffix}")
    return sorted(p for p in found if "/" not in p[len(directory) + 1 :])


async def read_optional(workspace: Workspace, path: str) -> str | None:
    """The text of ``path``, or ``None`` when there is no such file."""
    try:
        return await workspace.read_text(path)
    except (FileNotFoundError, IsADirectoryError):
        return None


def first(items: Sequence[str]) -> str | None:
    """The first item, or ``None`` (upstream's ``ls ... | head -1``)."""
    return items[0] if items else None


# -- running roles ------------------------------------------------------------------------------
class AgentFailure(BaseModel):
    """An agent run that raised: the error text (upstream's ``Agent()`` failure branch)."""

    error: str


async def run_role(
    spec: AgentSpec,
    task: str,
    runtime: Runtime[GSDContext],
    *,
    stage: str,
    phase: str | None,
    state: Mapping[str, Any] | None = None,
    workspace: Workspace | None = None,
    extra_tools: Sequence[BaseTool] = (),
    contributions: Sequence[str] = (),
) -> BaseModel:
    """Run one agent; a call limit, a timeout or an error comes back as a value.

    Returns the agent's result, an :class:`AgentReply` (it ended without a result), an
    :class:`AgentLimitReached` or an :class:`AgentFailure`.  An interrupt (a question to the person)
    is never swallowed.
    """
    try:
        return await run_agent(
            spec,
            task,
            runtime,
            workspace=workspace,
            extra_tools=extra_tools,
            contributions=contributions,
            state=state,
            stage=stage,
            phase=phase,
        )
    except GraphBubbleUp:
        raise
    except Exception as error:
        return AgentFailure(error=f"{type(error).__name__}: {error}")


def describe_failure(result: BaseModel) -> str | None:
    """Why an agent run did not return what the stage needs, or ``None`` when it did."""
    if isinstance(result, AgentFailure):
        return result.error
    if isinstance(result, AgentLimitReached):
        return f"the agent stopped at its {result.limit.replace('_', '-')} limit"
    return None


def command_tools(prompts: PromptRegistry, command_key: str) -> list[str] | None:
    """The tools a command's frontmatter allows (``allowed-tools:``), for the role that performs its workflow."""
    meta = prompts.role(command_key).frontmatter
    allowed = meta.get("allowed-tools")
    if isinstance(allowed, str):
        return [t.strip() for t in allowed.split(",") if t.strip()]
    if isinstance(allowed, list):
        return [str(t) for t in allowed]
    return None


async def run_session_role(
    *,
    role: str,
    result: type[BaseModel],
    task: str,
    runtime: Runtime[GSDContext],
    tools: Sequence[str] | None = None,
    extra_tools: Callable[[Mapping[str, Any], Runtime[GSDContext]], Sequence[BaseTool]] | None = None,
    model_role: str | None = None,
    values: Mapping[str, object] | None = None,
) -> tuple[BaseModel | None, list[AnsweredQuestion], str]:
    """Run a session-model role (a span of a workflow) as a conversation loop that ends on its result tool.

    ``role`` is the registry key of the span (``core/workflows/secure-phase/discovery``), the system
    prompt.  A plain-text turn is relayed to the person as a free-text question (text mode, or a role
    that asks in its own words).  ``values`` renders the placeholders of the span (the phase directory,
    the padded phase) into its text before the run.  ``model_role`` is the
    :class:`~gsd_langgraph.models.ModelRegistry` key (``secure-phase:discovery``).  Returns
    ``(result, answers, status)``; the result is ``None`` when the run ended in a limit or a stop
    (``status`` says which).
    """
    spec = AgentSpec(role=role, result=result, tools=tools, model_role=model_role or role.rsplit("/", 1)[-1])
    ctx = runtime.context
    if values is not None:
        ctx = ctx.evolve(prompts=ctx.prompts.with_override(role, ctx.prompts.render(role, values)))
    graph = conversation_graph(spec, extra_tools=extra_tools)
    out = await graph.ainvoke(
        {"task": task},
        {"run_name": f"gsd:{spec.name}", "tags": ["gsd", spec.name]},
        context=ctx,
    )
    produced = out.get("result")
    value = produced if isinstance(produced, result) else None
    return value, list(out.get("answers") or []), str(out.get("status", ""))


# -- questions ----------------------------------------------------------------------------------
def auto_rule(*ids: str) -> Rule:
    """Upstream's ``--auto`` rule for the existing-artifact questions: the recommended option is taken."""
    wanted = set(ids)

    def rule(question: Question, state: Mapping[str, Any]) -> Answer | None:
        if (
            (state.get("auto") or state.get("mode") == "auto")
            and question.id in wanted
            and question.recommended
        ):
            return Answer(choice=question.recommended, by="rule")
        return None

    return rule


async def ask_carried(
    qid: str,
    runtime: Runtime[GSDContext],
    state: Mapping[str, Any],
    values: Mapping[str, object] | None = None,
    *,
    phase: str | None = None,
    stage: str = "",
    data: Mapping[str, Any] | None = None,
    rules: Sequence[Rule] = (),
) -> tuple[Answer, AnsweredQuestion]:
    """Ask the carried question ``qid`` (rules, then the policy, then one interrupt) and record the answer."""
    spec = runtime.context.prompts.question(qid)
    question = spec.to_question(values or {}, data=data, phase=phase, stage=stage or spec.stage)
    answer = await ask(question, runtime, state, rules=rules)
    return answer, record([question], [answer])[0]


def chose(answer: Answer, label_prefix: str) -> bool:
    """Whether the answer chose the option whose label starts with ``label_prefix`` (case-insensitive)."""
    return answer.choice is not None and str(answer.choice).lower().startswith(label_prefix.lower())


def table_of(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> str:
    """A markdown table of ``rows`` (dicts) with ``columns``; the text of a threat or gap table."""
    if not rows:
        return "(none)"
    head = "| " + " | ".join(columns) + " |"
    rule = "|" + "|".join("---" for _ in columns) + "|"
    body = ["| " + " | ".join(str(r.get(c, "")) for c in columns) + " |" for r in rows]
    return "\n".join([head, rule, *body])


__all__ = [
    "GLUE_KEY",
    "PHASE_NUMBER_RE",
    "AgentFailure",
    "AgentLimitReached",
    "AgentReply",
    "PhaseFacts",
    "ask_carried",
    "auto_rule",
    "chose",
    "command_tools",
    "default_phase",
    "describe_failure",
    "described",
    "first",
    "glue",
    "render_glue",
    "inputs_message",
    "phase_arg",
    "phase_facts",
    "phase_files",
    "read_optional",
    "render",
    "run_gsd",
    "run_role",
    "run_session_role",
    "table_of",
]
