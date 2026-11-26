"""A scripted chat model for tests that run without a network.

:class:`ScriptedChatModel` replays a list of turns (``AIMessage`` objects, or callables that build
one from the messages of the request).  It records every request in ``calls`` and the names of
the tools bound to it; a scripted tool call to a tool that was not bound fails the test, and
exhausting the script raises :class:`ScriptExhausted`, so a test that expects no further call of
a role (after a resume, for instance) proves it.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, Field, PrivateAttr

from gsd_langgraph.models import ModelRegistry

Turn = AIMessage | Callable[[list[BaseMessage]], AIMessage]


class ScriptExhausted(AssertionError):
    """The script of a role has no turn left for a call."""

    def __init__(self, role: str, calls: int) -> None:
        self.role = role
        super().__init__(f"script of {role!r} exhausted after {calls} call(s)")


class UnboundToolCall(AssertionError):
    """A scripted turn calls a tool that the agent did not bind."""


class InjectedCrash(RuntimeError):
    """An exception injected by :func:`crash` or :func:`crash_after` to test resume."""


@dataclass
class _ScriptState:
    position: int = 0
    calls: list[list[BaseMessage]] = field(default_factory=list)
    bound: list[str] = field(default_factory=list)
    crash_at: set[int] = field(default_factory=set)
    crashed: set[int] = field(default_factory=set)


class _CrashTurn:
    """A script item that raises :class:`InjectedCrash` the first time it is reached."""


def crash() -> Any:
    """A script item: the model call that reaches it raises :class:`InjectedCrash` (once); the next call gets the next item."""
    return _CrashTurn()


class ScriptedChatModel(BaseChatModel):
    """A chat model that replays ``script`` (see the module docstring)."""

    script: list[Any] = Field(default_factory=list)
    role: str = "scripted"
    check_tools: bool = True
    _state: _ScriptState = PrivateAttr(default_factory=_ScriptState)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    @property
    def calls(self) -> list[list[BaseMessage]]:
        """Every request so far (the messages sent), in order."""
        return self._state.calls

    @property
    def bound_tools(self) -> list[str]:
        """The tool names of the last ``bind_tools``."""
        return list(self._state.bound)

    @property
    def remaining(self) -> int:
        """Turns not yet consumed."""
        return len(self.script) - self._state.position

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedChatModel:  # type: ignore[override]
        names: list[str] = []
        for tool in tools:
            if isinstance(tool, BaseTool):
                names.append(tool.name)
            else:
                try:
                    names.append(convert_to_openai_tool(tool)["function"]["name"])
                except Exception:
                    names.append(getattr(tool, "name", getattr(tool, "__name__", str(tool))))
        self._state.bound = names
        return self

    def _next(self, messages: list[BaseMessage]) -> AIMessage:
        state = self._state
        call_number = len(state.calls) + 1
        state.calls.append(list(messages))
        if call_number in state.crash_at and call_number not in state.crashed:
            state.crashed.add(call_number)
            raise InjectedCrash(f"{self.role}: injected crash on model call {call_number}")
        while True:
            if state.position >= len(self.script):
                raise ScriptExhausted(self.role, len(state.calls))
            item = self.script[state.position]
            state.position += 1
            if isinstance(item, _CrashTurn):
                raise InjectedCrash(f"{self.role}: injected crash on model call {call_number}")
            break
        message = item(list(messages)) if callable(item) and not isinstance(item, AIMessage) else item
        if not isinstance(message, AIMessage):
            raise TypeError(f"script item of {self.role!r} produced {type(message).__name__}, not AIMessage")
        if self.check_tools and message.tool_calls:
            unbound = [c["name"] for c in message.tool_calls if c["name"] not in state.bound]
            if unbound:
                raise UnboundToolCall(
                    f"{self.role}: scripted call to unbound tool(s) {unbound}; bound: {state.bound}"
                )
        return message.model_copy(update={"id": None}) if message.id else message.model_copy()

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next(messages))])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next(messages))])


_ids = itertools.count(1)


def tool_call(name: str, /, **args: Any) -> AIMessage:
    """A turn that calls one tool."""
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": f"call_{next(_ids)}", "type": "tool_call"}]
    )


def tool_calls(*calls: tuple[str, Mapping[str, Any]]) -> AIMessage:
    """A turn that calls several tools at once: ``tool_calls(("Write", {...}), ("AskUserQuestion", {...}))``."""
    return AIMessage(
        content="",
        tool_calls=[
            {"name": n, "args": dict(a), "id": f"call_{next(_ids)}", "type": "tool_call"} for n, a in calls
        ],
    )


def write_file(path: str, content: str) -> AIMessage:
    """A ``Write`` tool call."""
    return tool_call("Write", file_path=path, content=content)


def returns(result: BaseModel) -> AIMessage:
    """The ``ToolStrategy`` call that ends an agent run with ``result``."""
    return tool_call(type(result).__name__, **result.model_dump(mode="json"))


def says(text: str) -> AIMessage:
    """A plain-text turn (in a conversation loop, it is relayed to the person)."""
    return AIMessage(content=text)


def scripted_models(
    script: Mapping[str, Sequence[Any]] | None = None,
    default: Sequence[Any] = (),
) -> ModelRegistry:
    """A registry with one :class:`ScriptedChatModel` per role (keys as ``ModelRegistry.roles``) and a default."""
    roles = {role: ScriptedChatModel(script=list(turns), role=role) for role, turns in (script or {}).items()}
    return ModelRegistry(default=ScriptedChatModel(script=list(default), role="default"), roles=roles)


def crash_after(target: Any, n: int) -> Any:
    """Inject an :class:`InjectedCrash` after ``n`` successful calls of a scripted model or a tool.

    For a :class:`ScriptedChatModel` the call number ``n + 1`` raises once (the script position does
    not advance, so the repeated call gets the turn the crashed one would have had).  For a tool, a
    wrapping tool is returned whose call number ``n + 1`` raises once.
    """
    if isinstance(target, ScriptedChatModel):
        target._state.crash_at.add(n + 1)
        return target
    if isinstance(target, BaseTool):
        return _CrashingTool(target, n)
    raise TypeError("crash_after takes a ScriptedChatModel or a BaseTool")


def _CrashingTool(tool: BaseTool, n: int) -> BaseTool:
    from langchain_core.tools import StructuredTool

    counter = {"calls": 0, "crashed": False}

    async def run(**kwargs: Any) -> Any:
        counter["calls"] += 1
        if counter["calls"] == n + 1 and not counter["crashed"]:
            counter["crashed"] = True
            raise InjectedCrash(f"injected crash on call {n + 1} of tool {tool.name}")
        return await tool.ainvoke(kwargs)

    schema = (
        tool.args_schema
        if isinstance(tool.args_schema, dict)
        else convert_to_openai_tool(tool)["function"]["parameters"]
    )
    return StructuredTool.from_function(
        coroutine=run, name=tool.name, description=tool.description, args_schema=schema
    )
