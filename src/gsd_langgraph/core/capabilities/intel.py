"""Codebase intelligence: ``build_intel_update_graph`` (the ``gsd-intel-updater`` agent of the ``intel`` capability).

Upstream spawns ``gsd-intel-updater`` from ``/gsd:map-codebase --query``, after the command has
confirmed that ``intel.enabled`` is true; its spawn prompt carries a ``focus: full|partial``
directive and the project root path (``gsd-intel-updater.md``, ``<upstream_input>``).  No workflow of
the carried flow runs it, so the graph is not registered at a loop point: a caller that wants fresh
intelligence before planning runs it as a ``Step`` of its own.  The capability's loop step itself,
``intel api-surface`` at ``plan:pre``, is a ``gsd-tools`` command and needs no graph.
"""

from __future__ import annotations

import operator
from collections.abc import Mapping
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import RetryPolicy

from gsd_langgraph.agents import AgentSpec, add_agent_node
from gsd_langgraph.context import GSDContext
from gsd_langgraph.core.capabilities.common import describe_failure, render_glue, run_role
from gsd_langgraph.core.nodes import DEFAULT_CODE_RETRY, emit
from gsd_langgraph.core.state import StageState

STAGE = "intel"
INTEL_DIR = ".planning/intel"


class IntelInput(TypedDict, total=False):
    """Input of the intel graph: ``focus`` (``full`` by default) and, for ``partial``, the ``files`` whose entries to update."""

    focus: Literal["full", "partial"]
    files: list[str]


class IntelOutput(TypedDict, total=False):
    """Output of the intel graph: ``status`` (``updated``, ``skipped`` when ``intel.enabled`` is off, ``failed``) and the files under ``.planning/intel/``."""

    status: str
    files: list[str]
    messages: list[str]


class IntelState(StageState, total=False):
    """State of the intel graph."""

    focus: str
    files: list[str]
    stop: str | None
    status: str
    written: list[str]
    messages: Annotated[list[str], operator.add]


UPDATER = AgentSpec(role="core/agents/gsd-intel-updater", result=None)


async def intel_init(state: IntelState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The gate the command applied before spawning the agent: ``intel.enabled``."""
    config = await runtime.context.gsd_config()
    if config.get("intel.enabled", False):
        return {}
    text = "Intel is disabled (intel.enabled is false): the updater was not run."
    emit(runtime, "intel", stage=STAGE, message=text)
    return {"stop": "skipped", "messages": [text]}


async def spawn_updater(state: IntelState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """One run of ``gsd-intel-updater`` with the directive and the project root, as its ``<upstream_input>`` describes."""
    ctx = runtime.context
    focus = state.get("focus") or "full"
    root = ""
    resolve = getattr(ctx.workspace, "resolve", None)
    if callable(resolve):
        root = str(resolve("."))
    task = render_glue(ctx.prompts, "intel_spawn", {"focus": focus, "project_root": root or "."})
    if focus == "partial" and state.get("files"):
        task += "\n" + render_glue(ctx.prompts, "intel_partial_files", {"files": " ".join(state["files"])})
    result = await run_role(UPDATER, task, runtime, stage=STAGE, phase=None, state=state)
    fault = describe_failure(result)
    if fault:
        return {"stop": "failed", "messages": [f"The intel updater failed: {fault}"]}
    return {}


async def intel_finish(state: IntelState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The output: the files the updater left under ``.planning/intel/``."""
    files = sorted(await runtime.context.workspace.glob(f"{INTEL_DIR}/*.json"))
    return {"status": state.get("stop") or "updated", "files": files}


def _stop_or(next_node: str) -> Any:
    def route(state: Mapping[str, Any]) -> str:
        return "finish" if state.get("stop") else next_node

    return route


def build_intel_update_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    retry_policy: RetryPolicy | None = DEFAULT_CODE_RETRY,
    name: str = "intel-update",
) -> Any:
    """The intel updater as a compiled graph (module docstring)."""
    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        IntelState, context_schema=GSDContext, input_schema=IntelInput, output_schema=IntelOutput
    )
    builder.add_node("intel_init", intel_init, retry_policy=retry_policy)
    add_agent_node(builder, "spawn_updater", spawn_updater)
    builder.add_node("finish", intel_finish, retry_policy=retry_policy)
    builder.add_edge(START, "intel_init")
    builder.add_conditional_edges("intel_init", _stop_or("spawn_updater"), ["spawn_updater", "finish"])
    builder.add_conditional_edges("spawn_updater", _stop_or("finish"), ["finish"])
    builder.add_edge("finish", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


__all__ = ["IntelInput", "IntelOutput", "build_intel_update_graph"]
