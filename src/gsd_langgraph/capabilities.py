"""Registration of the first-party capabilities from the carried manifests.

For every ``prompts/data/core/capabilities/<id>/capability.json`` (upstream's manifests, carried
verbatim) of role ``feature``, each attachment is registered at its point with upstream's
activation rules (``src/loop-resolver.cts``, ``src/capability-activation.cts``):

* ``when``: a dotted config key read as a boolean; an absent key falls back to the manifest's own
  ``config.<key>.default`` (upstream's fourth precedence level), else false;
* ``pointFrom``: the step is live only at the point equal to that config key's value (the
  code-review step registered at both ``execute:post`` and ``execute:wave:post``);
* ``configValues``: resolved config values appended to a contribution's fragment, one
  ``<alias>: <value>`` line each, as the workflows surface them.

What each attachment becomes:

* ``ref.agent`` step: one agent run of that role, with the capability's fragment as the task;
* ``ref.skill`` step: the package graph of that stage (``code-review``, ``ui-phase``, ``ui-review``,
  ``ai-integration-phase``, ``secure-phase``, ``validate-phase``), run as a subgraph with input
  ``{"phase", "hook_point", "paths"}``;
* ``ref.command`` step and ``check.query`` gate: a Python function of ``gsd_langgraph.planning``
  (``planning.cli`` commands; ``planning.gates.QUERIES``), after upstream's in-context validation of
  the value;
* ``check.predicate`` gate: ``planning.predicates.evaluate``;
* contribution: its inline fragment, or the fragment file carried beside the manifest.

An attachment the package cannot run (its module is absent, its manifest value is malformed, its
check is an ``agentVerdict``) is registered as a gate that answers ``unavailable``, so it is
visible and never silently passes.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import re
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal

from gsd_langgraph.config import GSDConfig
from gsd_langgraph.hooks import (
    Contribution,
    Gate,
    GateVerdict,
    HookInput,
    HookRegistry,
    Step,
    is_point,
)
from gsd_langgraph.prompts.registry import PromptRegistry

if TYPE_CHECKING:
    from langgraph.runtime import Runtime

    from gsd_langgraph.context import GSDContext

SKILL_GRAPHS: Mapping[str, str] = {
    "code-review": "gsd_langgraph.core.review:build_code_review_graph",
    "ui-phase": "gsd_langgraph.core.capabilities.ui:build_ui_graph",
    "ui-review": "gsd_langgraph.core.capabilities.ui:build_ui_review_graph",
    "ai-integration-phase": "gsd_langgraph.core.capabilities.ai_integration:build_ai_integration_graph",
    "secure-phase": "gsd_langgraph.core.capabilities.security:build_secure_graph",
    "validate-phase": "gsd_langgraph.core.capabilities.nyquist:build_validate_graph",
}
"""Upstream skill id of a step -> ``module:factory`` of the package graph that performs it."""

QUERY_MODULE = "gsd_langgraph.planning.gates"
PREDICATE_MODULE = "gsd_langgraph.planning.predicates"
COMMAND_MODULE = "gsd_langgraph.planning.cli"

_COMMAND_RE = re.compile(r"^[a-z][a-z0-9-]*( [a-z][a-z0-9-]*)*$")
_QUERY_RE = re.compile(r"^[a-z][a-z0-9]*(-[a-z0-9]+)*( [a-z][a-z0-9]*(-[a-z0-9]+)*)*$")


def module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _load(target: str) -> Any:
    module, _, attr = target.partition(":")
    return getattr(importlib.import_module(module), attr)


def _schema_defaults(manifest: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, spec in (manifest.get("config") or {}).items():
        if isinstance(spec, Mapping) and "default" in spec:
            out[key] = spec["default"]
    return out


def _resolve(config: GSDConfig, key: str, defaults: Mapping[str, Any]) -> tuple[bool, Any]:
    sentinel = object()
    value = config.get(key, sentinel)
    if value is not sentinel:
        return True, value
    if key in defaults:
        return True, defaults[key]
    return False, None


def _activation(
    hook: Mapping[str, Any], point: str, defaults: Mapping[str, Any]
) -> Callable[[GSDConfig], bool]:
    when = hook.get("when")
    point_from = hook.get("pointFrom")

    def active(config: GSDConfig) -> bool:
        if when is not None:
            if not isinstance(when, str) or not when:
                return False
            found, value = _resolve(config, when, defaults)
            if not (found and bool(value)):
                return False
        if point_from is not None:
            if not isinstance(point_from, str) or not point_from:
                return False
            found, value = _resolve(config, point_from, defaults)
            return found and value == point
        return True

    return active


def _unavailable(
    name: str, message: str, capability: str, when: Callable[[GSDConfig], bool], on_error: str = "skip"
) -> Gate:
    async def check(_input: HookInput, _runtime: Runtime[GSDContext]) -> GateVerdict:
        return GateVerdict("unavailable", message)

    return Gate(
        name=name,
        check=check,
        blocking=False,
        on_error="halt" if on_error == "halt" else "skip",
        when=when,
        capability=capability,
    )


def _fragment_text(capability: str, fragment: Any, prompts: PromptRegistry) -> str | None:
    if not isinstance(fragment, Mapping):
        return None
    if isinstance(fragment.get("inline"), str):
        return str(fragment["inline"])
    path = fragment.get("path")
    if isinstance(path, str):
        key = f"core/capabilities/{capability}/{path}"
        if key in prompts:
            return prompts.text(key)
    return None


def _agent_step_runner(agent: str, task: str) -> Callable[[HookInput, Runtime[GSDContext]], Any]:
    async def run(hook_input: HookInput, runtime: Runtime[GSDContext]) -> Mapping[str, Any]:
        from gsd_langgraph.agents import AgentSpec, run_agent

        result = await run_agent(AgentSpec(role=f"core/agents/{agent}", result=None), task, runtime)
        return {"result": result.model_dump()}

    return run


def _skill_step_runner(target: str) -> Callable[[HookInput, Runtime[GSDContext]], Any]:
    async def run(hook_input: HookInput, runtime: Runtime[GSDContext]) -> Mapping[str, Any] | None:
        factory = _load(target)
        graph = factory()
        out = await graph.ainvoke(
            {"phase": hook_input.phase, "hook_point": hook_input.point, "paths": dict(hook_input.paths)},
            context=runtime.context,
        )
        return out if isinstance(out, Mapping) else None

    return run


def _command_step_runner(command: str) -> Callable[[HookInput, Runtime[GSDContext]], Any]:
    async def run(hook_input: HookInput, runtime: Runtime[GSDContext]) -> Mapping[str, Any]:
        cli = importlib.import_module(COMMAND_MODULE)
        argv = [*command.split(" "), *(["--phase", hook_input.phase] if hook_input.phase else []), "--raw"]
        result = await cli.run_in_process(argv, runtime.context.workspace)
        if getattr(result, "exit_code", 0) != 0:
            raise RuntimeError(f"gsd-tools {' '.join(argv)} exited {result.exit_code}: {result.stderr}")
        return {"stdout": getattr(result, "stdout", "")}

    return run


def _query_gate(query: str) -> Callable[[HookInput, Runtime[GSDContext]], Any]:
    async def check(hook_input: HookInput, runtime: Runtime[GSDContext]) -> GateVerdict:
        queries = importlib.import_module(QUERY_MODULE).QUERIES
        fn = queries.get(query) or queries.get(query.replace(".", "-"))
        if fn is None:
            return GateVerdict("unavailable", f"unknown check query: {query}")
        verdict: GateVerdict = await fn(hook_input, runtime)
        return verdict

    return check


def _predicate_gate(predicate: Mapping[str, Any]) -> Callable[[HookInput, Runtime[GSDContext]], Any]:
    async def check(hook_input: HookInput, runtime: Runtime[GSDContext]) -> GateVerdict:
        evaluate = importlib.import_module(PREDICATE_MODULE).evaluate
        verdict: GateVerdict = await evaluate(predicate, hook_input, runtime)
        return verdict

    return check


def _contribution_renderer(text: str, config_values: Mapping[str, str], defaults: Mapping[str, Any]) -> Any:
    if not config_values:
        return text

    def render(hook_input: HookInput) -> str:
        lines = []
        for alias, key in config_values.items():
            found, value = _resolve(hook_input.config, key, defaults)
            if found:
                lines.append(f"{alias}: {json.dumps(value) if not isinstance(value, str) else value}")
        return text if not lines else text + "\n" + "\n".join(lines)

    return render


def register_manifest(
    registry: HookRegistry, manifest: Mapping[str, Any], prompts: PromptRegistry
) -> HookRegistry:
    """Register every attachment of one capability manifest (module docstring)."""
    cap = str(manifest.get("id", ""))
    defaults = _schema_defaults(manifest)

    for index, hook in enumerate(manifest.get("steps") or []):
        point = hook.get("point")
        if not isinstance(point, str) or not is_point(point):
            continue
        when = _activation(hook, point, defaults)
        name = f"{cap}.step.{index}"
        on_error: Literal["skip", "halt"] = "halt" if hook.get("onError") == "halt" else "skip"
        ref = hook.get("ref") or {}
        produces = tuple(hook.get("produces") or ())
        consumes = tuple(hook.get("consumes") or ())
        if "agent" in ref:
            task = _fragment_text(cap, hook.get("fragment"), prompts)
            if task is None:
                registry = registry.register(
                    point, _unavailable(name, f"{cap}: step fragment is not carried", cap, when, on_error)
                )
                continue
            registry = registry.register(
                point,
                Step(
                    name=name,
                    run=_agent_step_runner(str(ref["agent"]), task),
                    when=when,
                    on_error=on_error,
                    produces=produces,
                    consumes=consumes,
                    capability=cap,
                ),
            )
        elif "skill" in ref:
            target = SKILL_GRAPHS.get(str(ref["skill"]))
            if target is None or not module_available(target.partition(":")[0]):
                registry = registry.register(
                    point,
                    _unavailable(
                        name, f"{cap}: no package graph runs the skill {ref['skill']!r}", cap, when, on_error
                    ),
                )
                continue
            registry = registry.register(
                point,
                Step(
                    name=name,
                    run=_skill_step_runner(target),
                    when=when,
                    on_error=on_error,
                    produces=produces,
                    consumes=consumes,
                    capability=cap,
                ),
            )
        elif "command" in ref:
            command = str(ref["command"])
            if not _COMMAND_RE.match(command):
                registry = registry.register(
                    point, _unavailable(name, f"{cap}: malformed manifest command", cap, when)
                )
                continue
            if not module_available(COMMAND_MODULE):
                registry = registry.register(
                    point,
                    _unavailable(
                        name, f"{cap}: gsd-tools command {command!r} is not available", cap, when, on_error
                    ),
                )
                continue
            registry = registry.register(
                point,
                Step(
                    name=name,
                    run=_command_step_runner(command),
                    when=when,
                    on_error=on_error,
                    produces=produces,
                    consumes=consumes,
                    capability=cap,
                ),
            )
        else:
            registry = registry.register(point, _unavailable(name, f"{cap}: step without a ref", cap, when))

    for index, hook in enumerate(manifest.get("contributions") or []):
        point = hook.get("point")
        if not isinstance(point, str) or not is_point(point):
            continue
        when = _activation(hook, point, defaults)
        name = f"{cap}.contribution.{index}"
        text = _fragment_text(cap, hook.get("fragment"), prompts)
        if text is None:
            registry = registry.register(
                point, _unavailable(name, f"{cap}: contribution fragment is not carried", cap, when)
            )
            continue
        rendered = _contribution_renderer(text, hook.get("configValues") or {}, defaults)
        registry = registry.register(
            point,
            Contribution(
                name=name,
                into=str(hook.get("into", "orchestrator")),
                text=rendered,
                when=when,
                capability=cap,
            ),
        )

    for index, hook in enumerate(manifest.get("gates") or []):
        point = hook.get("point")
        if not isinstance(point, str) or not is_point(point):
            continue
        when = _activation(hook, point, defaults)
        name = f"{cap}.gate.{index}"
        blocking = bool(hook.get("blocking", False))
        on_error = "halt" if hook.get("onError") == "halt" else "skip"
        check = hook.get("check") or {}
        if "query" in check:
            query = str(check["query"])
            normalised = query.replace(".", "-")
            if not _QUERY_RE.match(normalised):
                registry = registry.register(
                    point, _unavailable(name, f"{cap}: malformed gate query", cap, when, on_error)
                )
                continue
            if not module_available(QUERY_MODULE):
                registry = registry.register(
                    point, _unavailable(name, f"{cap}: check {query!r} is not available", cap, when, on_error)
                )
                continue
            registry = registry.register(
                point,
                Gate(
                    name=name,
                    check=_query_gate(query),
                    blocking=blocking,
                    on_error=on_error,
                    when=when,
                    capability=cap,
                ),
            )
        elif "predicate" in check and isinstance(check["predicate"], Mapping):
            if not module_available(PREDICATE_MODULE):
                registry = registry.register(
                    point,
                    _unavailable(name, f"{cap}: predicate gates are not available", cap, when, on_error),
                )
                continue
            registry = registry.register(
                point,
                Gate(
                    name=name,
                    check=_predicate_gate(check["predicate"]),
                    blocking=blocking,
                    on_error=on_error,
                    when=when,
                    capability=cap,
                ),
            )
        else:
            registry = registry.register(
                point,
                _unavailable(name, f"{cap}: unsupported gate check {sorted(check)!r}", cap, when, on_error),
            )
    return registry


def carried_manifests(prompts: PromptRegistry) -> list[Mapping[str, Any]]:
    """The carried capability manifests of role ``feature``, by id."""
    out: list[Mapping[str, Any]] = []
    for key in prompts.keys():
        if key.startswith("core/capabilities/") and key.endswith("/capability.json"):
            manifest = json.loads(prompts.text(key))
            if manifest.get("role", "feature") == "feature":
                out.append(manifest)
    return sorted(out, key=lambda m: str(m.get("id", "")))


def register_capabilities(registry: HookRegistry, prompts: PromptRegistry | None = None) -> HookRegistry:
    """Register every carried first-party capability into ``registry``."""
    prompts = prompts or PromptRegistry.default()
    for manifest in carried_manifests(prompts):
        registry = register_manifest(registry, manifest, prompts)
    return registry
