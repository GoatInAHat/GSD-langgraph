"""Loop points and the hooks that run at them: steps, gates and contributions.

Upstream's capability system (``gsd-core/references/loop-hook-dispatch.md``) attaches three kinds
of hook to named points of the method:

* a **contribution** is a prompt fragment injected verbatim into a role (``planner``,
  ``executor``, ``orchestrator``, ...); contributions are collected before steps run;
* a **step** is a unit of work run at the point (a skill, an agent or a command upstream; here a
  compiled graph run as a subgraph, or an async callable).  A step is advisory: an error is
  reported and the stage continues, unless the step says ``on_error="halt"``;
* a **gate** is a check that runs after the steps.  ``blocking`` and a ``block`` outcome stop the
  stage (its ``blocked`` exit, with the message); ``advisory`` is reported and the stage
  continues; ``unavailable`` (the check could not read its evidence) or an exception is an error
  handled by ``on_error`` and is **never** read as a pass (upstream #5170).

An empty point is a silent no-op that skips nothing else (#3606).  Each stage graph hosts a node
per point it has (built by :func:`gsd_langgraph.core.nodes.hook_point`), and the edge into it is
:func:`point_router`, which reads the run's hooks and goes straight on when the point has nothing
active, so an empty point costs no superstep and no checkpoint write.  A :class:`Step` with
``replaces="<node>"`` makes the stage skip that node (see
:func:`gsd_langgraph.core.nodes.replaceable`).

The registry is an immutable value: :meth:`HookRegistry.register` and :meth:`HookRegistry.without`
return new registries.  :meth:`HookRegistry.default` registers the first-party capabilities from
the carried manifests (:mod:`gsd_langgraph.capabilities`).
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, get_args

from langgraph.pregel import Pregel
from pydantic import BaseModel, ConfigDict

from gsd_langgraph.config import GSDConfig

if TYPE_CHECKING:
    from langgraph.runtime import Runtime

    from gsd_langgraph.context import GSDContext

LoopPoint = Literal[
    "discuss:pre",
    "discuss:post",
    "plan:pre",
    "plan:post",
    "execute:pre",
    "execute:wave:pre",
    "execute:wave:post",
    "execute:task",
    "execute:post",
    "verify:pre",
    "verify:post",
    "ship:pre",
    "ship:post",
]
"""Upstream's loop points (``loop-host-contract.cjs`` plus ``execute:task``)."""

PortPoint = Literal[
    "project:pre",
    "project:post",
    "research:post",
    "roadmap:post",
    "uat:pre",
    "uat:post",
    "transition:pre",
    "transition:post",
    "milestone:audit:pre",
    "milestone:complete:pre",
    "milestone:complete:post",
    "quick:pre",
    "quick:post",
    "verify:verdict",
]
"""The port's own points, for stages upstream has no points on, and ``verify:verdict``, where a caller's
verdict on the verifier's report enters upstream's gap route.  No upstream manifest uses them.
The gsd-pi edition adds one pair per unit type: ``unit:<unit-type>:pre`` and ``unit:<unit-type>:post``."""

LOOP_POINTS: tuple[str, ...] = get_args(LoopPoint)
PORT_POINTS: tuple[str, ...] = get_args(PortPoint)

LOOP_HOST_CONTRACT: tuple[Mapping[str, Any], ...] = (
    {"step": "discuss", "points": ("discuss:pre", "discuss:post"), "agentRoles": ("orchestrator",)},
    {"step": "plan", "points": ("plan:pre", "plan:post"), "agentRoles": ("researcher", "planner", "checker")},
    {
        "step": "execute",
        "points": ("execute:pre", "execute:wave:pre", "execute:wave:post", "execute:post"),
        "agentRoles": ("executor", "verifier", "code-reviewer"),
    },
    {"step": "verify", "points": ("verify:pre", "verify:post"), "agentRoles": ("orchestrator",)},
    {"step": "ship", "points": ("ship:pre", "ship:post"), "agentRoles": ("orchestrator",)},
)
"""Upstream's loop host contract (``gsd-core/bin/lib/loop-host-contract.cjs``)."""


def is_point(name: str) -> bool:
    """True for an upstream point, a port point, or a gsd-pi unit point."""
    if name in LOOP_POINTS or name in PORT_POINTS:
        return True
    parts = name.split(":")
    return len(parts) == 3 and parts[0] == "unit" and parts[2] in ("pre", "post") and bool(parts[1])


def always(_config: GSDConfig) -> bool:
    """The default ``when``: active under every configuration."""
    return True


def when_key(key: str, default: bool = False) -> Callable[[GSDConfig], bool]:
    """A ``when`` that reads a dotted config key as a boolean (upstream's ``when`` grammar)."""

    def check(config: GSDConfig) -> bool:
        return bool(config.get(key, default))

    check.__name__ = f"when_{key.replace('.', '_')}"
    return check


@dataclass(frozen=True)
class HookInput:
    """What a hook sees: its point, the stage, the phase, artefact paths, the stage state and the config."""

    point: str
    stage: str
    phase: str | None = None
    paths: Mapping[str, str] = field(default_factory=dict)
    state: Mapping[str, Any] = field(default_factory=dict)
    config: GSDConfig = field(default_factory=GSDConfig)


@dataclass(frozen=True)
class GateVerdict:
    """The outcome of a gate's check."""

    outcome: Literal["pass", "block", "advisory", "unavailable", "skip"]
    message: str = ""
    data: Mapping[str, Any] = field(default_factory=dict)


StepRun = (
    Pregel[Any, Any, Any, Any]
    | Callable[[HookInput, "Runtime[GSDContext]"], Awaitable[Mapping[str, Any] | None]]
)


@dataclass(frozen=True)
class Step:
    """A unit of work at a point: a compiled graph (run as a subgraph) or an async callable.

    A compiled graph receives ``{"phase": ..., "hook_point": ..., "paths": ..., **inputs}`` (its input
    schema keeps what it declares) and the run's context; a callable receives ``(HookInput, runtime)``.
    """

    name: str
    run: StepRun
    when: Callable[[GSDConfig], bool] = always
    on_error: Literal["skip", "halt"] = "skip"
    produces: tuple[str, ...] = ()
    consumes: tuple[str, ...] = ()
    replaces: str | None = None
    capability: str | None = None
    inputs: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Gate:
    """A check at a point; see the module docstring for how its verdict is honoured."""

    name: str
    check: Callable[[HookInput, Runtime[GSDContext]], Awaitable[GateVerdict]]
    blocking: bool = True
    on_error: Literal["skip", "halt"] = "halt"
    when: Callable[[GSDConfig], bool] = always
    capability: str | None = None


@dataclass(frozen=True)
class Contribution:
    """A prompt fragment injected verbatim into the role named ``into``."""

    name: str
    into: str
    text: str | Callable[[HookInput], str]
    when: Callable[[GSDConfig], bool] = always
    capability: str | None = None


Hook = Step | Gate | Contribution


class HookReport(BaseModel):
    """A record of what a hook did at a point (kept in the stage's ``hook_reports`` channel)."""

    model_config = ConfigDict(frozen=True)

    point: str
    hook: str
    kind: Literal["step", "gate", "contribution"]
    outcome: Literal["ran", "pass", "block", "advisory", "unavailable", "skip", "error", "halt"]
    message: str = ""
    capability: str | None = None


class BlockedInfo(BaseModel):
    """Why a stage stopped: a blocking gate, a halting step, or an answer that abandons the stage."""

    model_config = ConfigDict(frozen=True)

    point: str | None = None
    hook: str | None = None
    message: str = ""
    data: dict[str, Any] = {}


@dataclass(frozen=True)
class PointResult:
    """The outcome of running every active hook at a point."""

    contributions: Mapping[str, list[str]]
    reports: list[HookReport]
    blocked: BlockedInfo | None = None
    outputs: Mapping[str, Any] = field(default_factory=dict)


class HookRegistry:
    """An immutable, ordered list of ``(point, hook)`` registrations."""

    def __init__(self, entries: Sequence[tuple[str, Hook]] = ()) -> None:
        self._entries: tuple[tuple[str, Hook], ...] = tuple(entries)

    @classmethod
    def empty(cls) -> HookRegistry:
        """A registry with no hooks."""
        return cls()

    @classmethod
    def default(cls) -> HookRegistry:
        """The first-party capabilities of the carried manifests."""
        from gsd_langgraph.capabilities import register_capabilities

        return register_capabilities(cls.empty())

    def register(self, point: str, hook: Hook) -> HookRegistry:
        """A new registry with ``hook`` added at ``point`` (after the existing ones)."""
        if not is_point(point):
            raise ValueError(f"unknown loop point: {point!r}")
        return HookRegistry((*self._entries, (point, hook)))

    def without(self, name: str) -> HookRegistry:
        """A new registry without the hooks named ``name`` (or belonging to capability ``name``)."""
        return HookRegistry(
            tuple(
                (p, h) for p, h in self._entries if h.name != name and getattr(h, "capability", None) != name
            )
        )

    def entries(self) -> tuple[tuple[str, Hook], ...]:
        """Every registration, in order."""
        return self._entries

    def at(self, point: str) -> list[Hook]:
        """Every hook registered at ``point`` (active or not), in order."""
        return [h for p, h in self._entries if p == point]

    def active(
        self, point: str, config: GSDConfig, *, exclude_capabilities: Sequence[str] = ()
    ) -> list[Hook]:
        """The hooks at ``point`` whose ``when`` holds under ``config``, in registration order."""
        return [
            h
            for h in self.at(point)
            if h.when(config) and getattr(h, "capability", None) not in exclude_capabilities
        ]

    def replacing(self, node: str, config: GSDConfig) -> list[Step]:
        """Active steps, at any point, that declare ``replaces=node``."""
        return [h for _, h in self._entries if isinstance(h, Step) and h.replaces == node and h.when(config)]

    def __len__(self) -> int:
        return len(self._entries)

    def __repr__(self) -> str:
        return f"HookRegistry({[(p, h.name) for p, h in self._entries]!r})"


def _contribution_text(hook: Contribution, hook_input: HookInput) -> str:
    return hook.text(hook_input) if callable(hook.text) else hook.text


async def run_step(
    hook: Step, hook_input: HookInput, runtime: Runtime[GSDContext]
) -> Mapping[str, Any] | None:
    """Run one step as :func:`run_point` runs it (a compiled graph as a subgraph, else the callable)."""
    if isinstance(hook.run, Pregel):
        payload = {
            "phase": hook_input.phase,
            "hook_point": hook_input.point,
            "paths": dict(hook_input.paths),
            **dict(hook.inputs),
        }
        graph: Any = hook.run
        result = await graph.ainvoke(payload, context=runtime.context)
        return result if isinstance(result, Mapping) else None
    produced: Any = hook.run(hook_input, runtime)
    if inspect.isawaitable(produced):
        produced = await produced
    return produced if isinstance(produced, Mapping) else None


async def run_point(
    point: str,
    hook_input: HookInput,
    runtime: Runtime[GSDContext],
    *,
    exclude_capabilities: Sequence[str] = (),
) -> PointResult:
    """Run the active hooks at ``point`` by upstream's dispatch rules (module docstring)."""
    from langgraph.errors import GraphBubbleUp

    hooks = runtime.context.hooks.active(point, hook_input.config, exclude_capabilities=exclude_capabilities)
    contributions: dict[str, list[str]] = {}
    reports: list[HookReport] = []
    outputs: dict[str, Any] = {}

    for hook in hooks:
        if isinstance(hook, Contribution):
            text = _contribution_text(hook, hook_input)
            if text:
                contributions.setdefault(hook.into, []).append(text)
                reports.append(
                    HookReport(
                        point=point,
                        hook=hook.name,
                        kind="contribution",
                        outcome="ran",
                        capability=hook.capability,
                    )
                )

    for hook in hooks:
        if not isinstance(hook, Step):
            continue
        try:
            out = await run_step(hook, hook_input, runtime)
        except GraphBubbleUp:
            raise
        except Exception as error:  # a step is advisory unless it halts
            message = f"{type(error).__name__}: {error}"
            if hook.on_error == "halt":
                reports.append(
                    HookReport(
                        point=point,
                        hook=hook.name,
                        kind="step",
                        outcome="halt",
                        message=message,
                        capability=hook.capability,
                    )
                )
                return PointResult(
                    contributions, reports, BlockedInfo(point=point, hook=hook.name, message=message), outputs
                )
            reports.append(
                HookReport(
                    point=point,
                    hook=hook.name,
                    kind="step",
                    outcome="error",
                    message=message,
                    capability=hook.capability,
                )
            )
            continue
        if out is not None:
            outputs[hook.name] = dict(out)
        reports.append(
            HookReport(point=point, hook=hook.name, kind="step", outcome="ran", capability=hook.capability)
        )

    for hook in hooks:
        if not isinstance(hook, Gate):
            continue
        try:
            verdict = await hook.check(hook_input, runtime)
        except GraphBubbleUp:
            raise
        except Exception as error:
            verdict = GateVerdict("unavailable", f"{type(error).__name__}: {error}")
        if verdict.outcome in ("pass", "skip"):
            reports.append(
                HookReport(
                    point=point,
                    hook=hook.name,
                    kind="gate",
                    outcome=verdict.outcome,
                    message=verdict.message,
                    capability=hook.capability,
                )
            )
            continue
        if verdict.outcome == "unavailable":
            # Never a pass: routed by on_error.
            if hook.on_error == "halt":
                reports.append(
                    HookReport(
                        point=point,
                        hook=hook.name,
                        kind="gate",
                        outcome="unavailable",
                        message=verdict.message,
                        capability=hook.capability,
                    )
                )
                return PointResult(
                    contributions,
                    reports,
                    BlockedInfo(
                        point=point,
                        hook=hook.name,
                        message=verdict.message or "the gate could not read its evidence",
                        data=dict(verdict.data),
                    ),
                    outputs,
                )
            reports.append(
                HookReport(
                    point=point,
                    hook=hook.name,
                    kind="gate",
                    outcome="unavailable",
                    message=verdict.message,
                    capability=hook.capability,
                )
            )
            continue
        if verdict.outcome == "block" and hook.blocking:
            reports.append(
                HookReport(
                    point=point,
                    hook=hook.name,
                    kind="gate",
                    outcome="block",
                    message=verdict.message,
                    capability=hook.capability,
                )
            )
            return PointResult(
                contributions,
                reports,
                BlockedInfo(point=point, hook=hook.name, message=verdict.message, data=dict(verdict.data)),
                outputs,
            )
        reports.append(
            HookReport(
                point=point,
                hook=hook.name,
                kind="gate",
                outcome="advisory",
                message=verdict.message,
                capability=hook.capability,
            )
        )
    return PointResult(contributions, reports, None, outputs)


def point_router(
    point: str,
    hook_node: str,
    next_node: str,
    *,
    exclude_capabilities: Sequence[str] = (),
) -> Callable[[Any], Awaitable[str]]:
    """A conditional edge: to ``hook_node`` when ``point`` has an active hook in this run, else to ``next_node``.

    Use with ``graph.add_conditional_edges(source, point_router(...), [hook_node, next_node])``.
    The router reads ``get_runtime(GSDContext).context`` at run time, so one compiled graph serves
    runs with different hook registries, and an empty point adds no superstep.
    """
    from langgraph.runtime import get_runtime

    from gsd_langgraph.context import GSDContext

    async def route(_state: Any) -> str:
        ctx = get_runtime(GSDContext).context
        if len(ctx.hooks) == 0 or not ctx.hooks.at(point):
            return next_node
        config = await ctx.gsd_config()
        return (
            hook_node
            if ctx.hooks.active(point, config, exclude_capabilities=exclude_capabilities)
            else next_node
        )

    route.__name__ = f"route_{point.replace(':', '_')}"
    return route
