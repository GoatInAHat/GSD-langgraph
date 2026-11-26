"""Ad-hoc delegation to a child agent: ``Agent`` (gsd-core) and ``subagent`` (gsd-pi).

Upstream leaves some delegation to the model's judgment (the debugger called by the debug
session manager, a scout during planning, a reviewer during slice close).  These tools run one
named child agent in a fresh context through :func:`gsd_langgraph.agents.run_agent` and return its
final text, as the original harnesses returned the subagent's last message.  Fixed fan-outs of the
method never use these tools; they are ``Send`` fan-outs of the graphs.

* ``Agent`` takes Claude Code's arguments (``subagent_type``, ``description``, ``prompt``; ``model``
  and ``run_in_background`` are accepted, and the child always runs in the foreground, as the
  carried prompts require).  ``subagent_type`` names a carried agent definition
  (``core/agents/<subagent_type>``), or is ``general-purpose``, the harness's built-in agent with
  every tool and no role file.
* ``subagent`` takes gsd-pi's arguments: single (``agent``, ``task``), parallel (``tasks``) and chain
  (``chain``, each step's ``{previous}`` replaced by the prior output).  Children of a parallel call
  run one after another inside the tool (an adaptation: ad-hoc concurrency is not kept).  ``agent``
  names a carried gsd-pi agent (``pi/agents/<agent>``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.tools import BaseTool, ToolException

from gsd_langgraph.tools.env import ToolEnv, make_tool

AGENT_DESCRIPTION = (
    "Launch a new agent to handle a complex, multi-step task autonomously. subagent_type names the agent "
    "definition to use; prompt is the complete task for the agent, which starts with a fresh context and "
    "returns its final report."
)
SUBAGENT_DESCRIPTION = " ".join(
    [
        "Delegate tasks to specialized subagents, each with its own isolated context window, tools, model, and system prompt.",
        "Modes: single ({ agent, task }), parallel ({ tasks: [{agent, task},...] }), chain ({ chain: [{agent, task},...] } where each step's {previous} placeholder receives the prior output).",
    ]
)


def _text_of(result: Any) -> str:
    from gsd_langgraph.agents import AgentLimitReached, AgentReply, AgentResult

    if isinstance(result, AgentReply):
        return result.text
    if isinstance(result, AgentLimitReached):
        note = f"[the agent stopped: {result.limit} limit reached]"
        return f"{result.partial}\n\n{note}" if result.partial else note
    if isinstance(result, AgentResult):
        return f"{result.marker}\n\n{result.body}".strip()
    dump = getattr(result, "model_dump_json", None)
    return dump(indent=2) if callable(dump) else str(result)


async def run_child(env: ToolEnv, role_key: str, task: str) -> str:
    """Run one child agent of ``role_key`` on ``task`` in the caller's workspace and return its text."""
    from gsd_langgraph.agents import AgentSpec, run_agent

    if role_key not in env.prompts:
        raise ToolException(f"Unknown agent: {role_key.rsplit('/', 1)[-1]}")
    result = await run_agent(
        AgentSpec(role=role_key, result=None), task, env.runtime, workspace=env.workspace
    )
    return _text_of(result)


GENERAL_PURPOSE = "general-purpose"


async def run_general_purpose(env: ToolEnv, task: str) -> str:
    """Run Claude Code's built-in ``general-purpose`` child: no role file, every tool, the task as its only input.

    The harness's own system prompt of that agent is not upstream text and is not carried, so the child
    runs without a system prompt (``discuss-phase-assumptions.md`` spawns it for external research).
    """
    from gsd_langgraph.agents import AgentSpec, run_agent

    result = await run_agent(
        AgentSpec(role=GENERAL_PURPOSE, result=None),
        task,
        env.runtime,
        workspace=env.workspace,
        system_prompt="",
    )
    return _text_of(result)


def _available(env: ToolEnv, prefix: str) -> str:
    names = sorted(
        k[len(prefix) :]
        for k in env.prompts.keys()
        if k.startswith(prefix) and "/" not in k[len(prefix) :] and not k.endswith(".compact")
    )
    return ", ".join(names) or "(none)"


def _agent_tool(env: ToolEnv) -> BaseTool:
    async def agent(subagent_type: str, prompt: str, description: str = "", **_: Any) -> str:
        if subagent_type == GENERAL_PURPOSE:
            return await run_general_purpose(env, prompt)
        key = f"core/agents/{subagent_type}"
        if key not in env.prompts:
            raise ToolException(
                f"Unknown subagent_type: {subagent_type}. Available: {_available(env, 'core/agents/')}"
            )
        return await run_child(env, key, prompt)

    schema = {
        "type": "object",
        "properties": {
            "description": {"type": "string", "description": "A short (3-5 word) description of the task"},
            "prompt": {"type": "string", "description": "The task for the agent to perform"},
            "subagent_type": {
                "type": "string",
                "description": "The type of specialized agent to use for this task",
            },
            "model": {
                "type": "string",
                "description": "Accepted for compatibility; the model is chosen by the run's registry",
            },
            "run_in_background": {
                "type": "boolean",
                "description": "Accepted for compatibility; the agent always runs in the foreground",
            },
        },
        "required": ["description", "prompt", "subagent_type"],
    }
    return make_tool("Agent", AGENT_DESCRIPTION, schema, agent)


def _subagent_tool(env: ToolEnv) -> BaseTool:
    async def subagent(**params: Any) -> str:
        def key(name: str) -> str:
            k = f"pi/agents/{name}"
            if k not in env.prompts:
                raise ToolException(f"Unknown agent: {name}. Available: {_available(env, 'pi/agents/')}")
            return k

        action = params.get("action") or "launch"
        if action != "launch":
            raise ToolException(f"action {action!r} is not supported: delegated runs are not persisted")
        tasks: Sequence[Mapping[str, Any]] | None = params.get("tasks")
        chain: Sequence[Mapping[str, Any]] | None = params.get("chain")
        if chain:
            previous = ""
            outputs = []
            for index, step in enumerate(chain, start=1):
                task = str(step.get("task", "")).replace("{previous}", previous)
                previous = await run_child(env, key(str(step.get("agent", ""))), task)
                outputs.append(f"## Step {index}: {step.get('agent')}\n\n{previous}")
            return "\n\n".join(outputs)
        if tasks:
            outputs = []
            for index, item in enumerate(tasks, start=1):
                text = await run_child(env, key(str(item.get("agent", ""))), str(item.get("task", "")))
                outputs.append(f"## Task {index}: {item.get('agent')}\n\n{text}")
            return "\n\n".join(outputs)
        if params.get("agent") and params.get("task"):
            return await run_child(env, key(str(params["agent"])), str(params["task"]))
        raise ToolException("Provide { agent, task }, { tasks: [...] } or { chain: [...] }.")

    item: dict[str, Any] = {
        "type": "object",
        "properties": {
            "agent": {"type": "string", "description": "Name of the agent to invoke"},
            "task": {"type": "string", "description": "Task to delegate to the agent"},
            "cwd": {"type": "string", "description": "Working directory for the agent process"},
            "model": {"type": "string", "description": "Model override for this task"},
        },
        "required": ["agent", "task"],
    }
    schema = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["launch", "status", "resume"]},
            "agent": {"type": "string", "description": "Name of the agent to invoke (for single mode)"},
            "task": {"type": "string", "description": "Task to delegate (for single mode)"},
            "tasks": {
                "type": "array",
                "items": item,
                "description": "Array of {agent, task} for parallel execution",
            },
            "chain": {
                "type": "array",
                "items": {
                    **item,
                    "properties": {
                        **item["properties"],
                        "task": {
                            "type": "string",
                            "description": "Task with optional {previous} placeholder for prior step output",
                        },
                    },
                },
                "description": "Array of {agent, task} for sequential execution",
            },
            "context": {"type": "string", "enum": ["fresh", "fork"]},
            "model": {"type": "string", "description": "Model override for the subagent"},
            "background": {"type": "boolean"},
        },
    }
    return make_tool("subagent", SUBAGENT_DESCRIPTION, schema, subagent)


DELEGATE_TOOLS = {"Agent": _agent_tool, "subagent": _subagent_tool}
