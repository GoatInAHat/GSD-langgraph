"""The framework of upstream's tool guards, ported as ``wrap_tool_call`` agent middleware.

Upstream enforces some rules by code because instructions alone failed (``gsd-core/hooks/``,
installed by ``hooks.json``).  The port keeps them as middleware on every agent: a
:class:`Guard` names its upstream hook, the tools it sees, whether it is on by default (as
``hooks.json`` installs it) or behind a config key, and builds a fresh middleware per agent run.

A blocking guard answers with a ``ToolMessage`` that carries upstream's refusal text and
``status="error"``, so the model sees the refusal it saw upstream; an advisory guard appends
upstream's advisory text to the tool's result.  A block decided after the tool ran (upstream's
PostToolUse ``decision: "block"``) replaces the result with the refusal, so the content it judged
does not reach the model.  :class:`ToolGuard` implements both shapes; a
guard subclasses it and implements :meth:`ToolGuard.before` and/or :meth:`ToolGuard.after`.

:class:`GuardSet` is the immutable set in ``GSDContext.guards``: ``GuardSet.default()`` (the guards
of ``hooks.json`` and the opt-in ones), ``.without(name)``, ``.none()``, and ``.with_guard(...)``
for a caller's own middleware.
"""

from __future__ import annotations

import importlib
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage

from gsd_langgraph.config import GSDConfig

if TYPE_CHECKING:
    from langchain.agents.middleware import ToolCallRequest
    from langgraph.types import Command

    from gsd_langgraph.prompts.registry import PromptRegistry
    from gsd_langgraph.workspace.protocol import Workspace


GUARD_MODULES: tuple[str, ...] = (
    "write_guard",
    "secret_read",
    "read_before_edit",
    "prompt_guard",
    "read_injection",
    "workflow_guard",
    "validate_commit",
    "phase_boundary",
)
"""The modules of ``gsd_langgraph.guards`` that port upstream's hooks; each defines ``GUARD``."""


@dataclass(frozen=True)
class GuardContext:
    """What a guard is built with: the agent's workspace, the project config, the prompts and the role."""

    workspace: Workspace
    config: GSDConfig
    prompts: PromptRegistry
    role: str


@dataclass(frozen=True)
class GuardDecision:
    """A guard's verdict on one tool call: ``block`` refuses it, ``advise`` lets it run and adds text."""

    action: Literal["block", "advise"]
    message: str


class ToolGuard(AgentMiddleware):  # type: ignore[type-arg]
    """Base of a ported guard: matcher, decision and message.

    ``matcher`` is upstream's matcher (the tool names the hook sees; empty: every tool).  :meth:`before` runs before
    the tool and may block it or attach an advisory; :meth:`after` runs on the tool's result and
    may withhold it (``block``) or attach an advisory.  ``fail_open`` is upstream's posture on an internal error of the guard:
    ``True`` lets the call through, ``False`` refuses it.
    """

    matcher: frozenset[str] = frozenset()
    fail_open: bool = True

    def __init__(self, context: GuardContext) -> None:
        super().__init__()
        self.context = context

    @property
    def name(self) -> str:
        return type(self).__name__

    def matches(self, tool_name: str) -> bool:
        """True when this guard sees calls of ``tool_name``."""
        return not self.matcher or tool_name in self.matcher

    async def before(self, request: ToolCallRequest) -> GuardDecision | None:
        """Decide before the tool runs; ``None`` lets it run unchanged."""
        return None

    async def after(self, request: ToolCallRequest, result: ToolMessage) -> GuardDecision | None:
        """Inspect the result; ``block`` replaces it with a refusal, ``advise`` appends its message."""
        return None

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        call = request.tool_call
        if not self.matches(str(call.get("name", ""))):
            return await handler(request)
        advisories: list[str] = []
        try:
            decision = await self.before(request)
        except Exception as error:
            if not self.fail_open:
                return refusal(call, f"{self.name}: guard failed closed ({type(error).__name__}: {error})")
            decision = None
        if decision is not None:
            if decision.action == "block":
                return refusal(call, decision.message)
            advisories.append(decision.message)
        result = await handler(request)
        if isinstance(result, ToolMessage):
            try:
                after = await self.after(request, result)
            except Exception:
                after = None
            if after is not None:
                if after.action == "block":
                    return refusal(call, after.message)
                advisories.append(after.message)
            if advisories:
                return append_advisory(result, "\n\n".join(advisories))
        return result


def refusal(call: Any, message: str) -> ToolMessage:
    """A refused tool call: upstream's text with ``status="error"``."""
    return ToolMessage(
        content=message, tool_call_id=str(call.get("id", "")), name=call.get("name"), status="error"
    )


def append_advisory(result: ToolMessage, message: str) -> ToolMessage:
    """``result`` with ``message`` appended to its content."""
    content = result.content
    if isinstance(content, str):
        new_content: Any = f"{content}\n\n{message}" if content else message
    else:
        new_content = [*content, {"type": "text", "text": message}]
    return result.model_copy(update={"content": new_content})


@dataclass(frozen=True)
class Guard:
    """One guard: its name, upstream hook, activation and the middleware factory."""

    name: str
    build: Callable[[GuardContext], AgentMiddleware]  # type: ignore[type-arg]
    upstream: str = ""
    default_on: bool = True
    config_key: str | None = None
    """When set, the guard is on only while this dotted config key is true (an opt-in guard)."""

    def enabled(self, config: GSDConfig) -> bool:
        """Whether the guard applies under ``config``."""
        if self.config_key is not None:
            return bool(config.get(self.config_key, False))
        return self.default_on


@dataclass(frozen=True)
class GuardSet:
    """An immutable, ordered set of guards (``GSDContext.guards``)."""

    guards: tuple[Guard, ...] = field(default_factory=tuple)

    @classmethod
    def default(cls) -> GuardSet:
        """Every ported guard, on where upstream installs it by default, opt-in behind its config key."""
        found: list[Guard] = []
        for module_name in GUARD_MODULES:
            try:
                module = importlib.import_module(f"gsd_langgraph.guards.{module_name}")
            except ModuleNotFoundError as error:
                if error.name == f"gsd_langgraph.guards.{module_name}":
                    continue
                raise
            guard = getattr(module, "GUARD", None)
            if isinstance(guard, Guard):
                found.append(guard)
        return cls(tuple(found))

    @classmethod
    def none(cls) -> GuardSet:
        """No guards."""
        return cls(())

    def names(self) -> list[str]:
        """The guards' names, in order."""
        return [g.name for g in self.guards]

    def without(self, *names: str) -> GuardSet:
        """A set without the named guards."""
        return GuardSet(tuple(g for g in self.guards if g.name not in names))

    def with_guard(self, guard: Guard) -> GuardSet:
        """A set with ``guard`` added (replacing one of the same name)."""
        return GuardSet((*(g for g in self.guards if g.name != guard.name), guard))

    def with_middleware(self, name: str, factory: Callable[[GuardContext], AgentMiddleware]) -> GuardSet:  # type: ignore[type-arg]
        """A set with a caller's own ``wrap_tool_call`` middleware added under ``name``."""
        return self.with_guard(Guard(name=name, build=factory))

    def middleware(self, context: GuardContext) -> list[AgentMiddleware]:  # type: ignore[type-arg]
        """Fresh middleware for one agent run, of every guard enabled under ``context.config``."""
        return [g.build(context) for g in self.guards if g.enabled(context.config)]

    def __iter__(self) -> Iterable[Guard]:  # type: ignore[override]
        return iter(self.guards)

    def __len__(self) -> int:
        return len(self.guards)


def tool_names(*names: str) -> frozenset[str]:
    """A matcher from upstream's ``"Write|Edit"`` style or plain names."""
    out: set[str] = set()
    for name in names:
        out.update(n.strip() for n in name.split("|") if n.strip())
    return frozenset(out)


__all__: Sequence[str] = (
    "GUARD_MODULES",
    "Guard",
    "GuardContext",
    "GuardDecision",
    "GuardSet",
    "ToolGuard",
    "append_advisory",
    "refusal",
    "tool_names",
)
