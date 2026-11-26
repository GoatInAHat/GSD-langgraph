"""Declarative gate predicates (port of upstream ``gate-predicate-evaluator``).

A capability gate may carry ``check.predicate`` instead of a named query.  Two kinds exist:

* ``command-exit-zero``: run ``command`` (with ``${PHASE_NUMBER}``, ``${PHASE_DIR}`` and
  ``${PHASE_REQ_IDS}`` interpolated) and block unless it exits 0; ``timeout`` is in seconds
  (default 30), output is cut to 2000 characters, a timed-out command blocks.
* ``artifact-frontmatter-equals``: find the one ``<phase>/*-<artifact>`` (or ``.planning/<artifact>``)
  and block unless its frontmatter ``field`` equals ``equals`` (compared as strings).  No artifact
  or several is a block, never a pass.

A malformed predicate raises :class:`PredicateError`; :func:`evaluate` (the entry the hook registry
calls) turns that into an ``unavailable`` verdict, so a gate that cannot read its evidence is never
a pass.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel

from gsd_langgraph.hooks import GateVerdict, HookInput
from gsd_langgraph.planning.frontmatter import extract_frontmatter
from gsd_langgraph.planning.tree import PlanningTree
from gsd_langgraph.workspace.protocol import Workspace

COMMAND_EXIT_ZERO_DEFAULT_TIMEOUT = 30.0
COMMAND_MAX_OUTPUT_CHARS = 2000
COMMAND_MAX_LENGTH = 4096
EVALUATOR_KINDS = ("command-exit-zero", "artifact-frontmatter-equals")
INTERPOLATION_VAR_NAMES = ("PHASE_NUMBER", "PHASE_DIR", "PHASE_REQ_IDS")
_INTERPOLATION = re.compile(r"\$\{(PHASE_NUMBER|PHASE_DIR|PHASE_REQ_IDS)\}")


class PredicateError(ValueError):
    """The predicate is malformed or its evidence could not be examined."""


class PredicateContext(BaseModel):
    """What a predicate may interpolate and where it looks."""

    phase_number: str | None = None
    phase_dir: str | None = None
    phase_req_ids: str | None = None


class PredicateResult(BaseModel):
    """``block`` and the message; ``details`` names the kind."""

    block: bool
    message: str
    details: dict[str, Any] = {}


def interpolate(command: str, ctx: PredicateContext) -> str:
    """Substitute ``${PHASE_NUMBER}``, ``${PHASE_DIR}`` and ``${PHASE_REQ_IDS}`` (an unknown variable is left as it is)."""
    values = {
        "PHASE_NUMBER": ctx.phase_number or "",
        "PHASE_DIR": ctx.phase_dir or "",
        "PHASE_REQ_IDS": ctx.phase_req_ids or "",
    }
    return _INTERPOLATION.sub(lambda m: values[m.group(1)], command)


def _trim(s: str) -> str:
    return s[:COMMAND_MAX_OUTPUT_CHARS]


def _non_empty(v: object) -> bool:
    return isinstance(v, str) and bool(v.strip())


async def _command_exit_zero(
    pred: Mapping[str, Any], ctx: PredicateContext, ws: Workspace
) -> PredicateResult:
    command = pred.get("command")
    if not _non_empty(command):
        raise PredicateError('command-exit-zero predicate requires a non-empty string "command"')
    assert isinstance(command, str)
    if len(command) > COMMAND_MAX_LENGTH:
        raise PredicateError(f'command-exit-zero predicate "command" exceeds max length {COMMAND_MAX_LENGTH}')
    timeout = COMMAND_EXIT_ZERO_DEFAULT_TIMEOUT
    raw = pred.get("timeout")
    if raw is not None:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or raw <= 0:
            raise PredicateError(
                'command-exit-zero predicate "timeout" must be a positive finite number (seconds)'
            )
        timeout = float(int(raw))
    command = interpolate(command, ctx)
    res = await ws.run(command, timeout=timeout)
    if res.timed_out:
        return PredicateResult(
            block=True,
            message=_trim(f"command timed out after {round(timeout)}s: {res.stderr or command}"),
            details={"kind": "command-exit-zero", "timedOut": True},
        )
    if res.exit_code == 0:
        return PredicateResult(
            block=False, message="command exited 0", details={"kind": "command-exit-zero", "exitCode": 0}
        )
    tail = _trim(res.stderr or res.stdout or "")
    message = f"command exited {res.exit_code}: {tail}" if tail else f"command exited {res.exit_code}"
    return PredicateResult(
        block=True, message=_trim(message), details={"kind": "command-exit-zero", "exitCode": res.exit_code}
    )


async def find_phase_artifact(tree: PlanningTree, phase_dir: str, suffix: str) -> list[str]:
    """Files named ``<suffix>`` or ``*-<suffix>`` in the phase directory, plus ``.planning/<suffix>`` under it."""
    if suffix in (".", "..") or "\0" in suffix or "/" in suffix or "\\" in suffix:
        return []
    found: list[str] = []
    nested = f"{phase_dir}/.planning/{suffix}"
    if await tree.exists(nested) and await tree.read(nested) is not None:
        found.append(nested)
    for f in await tree.files(phase_dir):
        if f == suffix or f.endswith("-" + suffix):
            found.append(f"{phase_dir}/{f}")
    return found


async def _artifact_frontmatter_equals(
    pred: Mapping[str, Any], ctx: PredicateContext, tree: PlanningTree
) -> PredicateResult:
    suffix, field = pred.get("artifact"), pred.get("field")
    if not _non_empty(suffix):
        raise PredicateError('artifact-frontmatter-equals predicate requires a non-empty string "artifact"')
    if not _non_empty(field):
        raise PredicateError('artifact-frontmatter-equals predicate requires a non-empty string "field"')
    if "equals" not in pred:
        raise PredicateError('artifact-frontmatter-equals predicate requires an "equals" key')
    assert isinstance(suffix, str) and isinstance(field, str)
    target = ctx.phase_dir if _non_empty(ctx.phase_dir) else ""
    candidates = sorted(
        set(
            await find_phase_artifact(tree, target or ".", suffix)
            if target
            else await _root_artifact(tree, suffix)
        )
    )
    shown = target or "."
    if not candidates:
        return PredicateResult(
            block=True,
            message=f"Artifact matching {suffix} not found in {shown}",
            details={"kind": "artifact-frontmatter-equals", "artifactNotFound": True},
        )
    if len(candidates) > 1:
        names = ", ".join(c.rsplit("/", 1)[-1] for c in candidates)
        return PredicateResult(
            block=True,
            message=f"Multiple artifacts match {suffix} in {shown}: {names}; remove or rename all but one",
            details={"kind": "artifact-frontmatter-equals", "ambiguous": True, "candidates": candidates},
        )
    text = await tree.read(candidates[0])
    if text is None:
        raise PredicateError(f"predicate artifact disappeared before it could be read: {candidates[0]}")
    actual = extract_frontmatter(text).get(field)
    expected = pred["equals"]
    exp = json.dumps(expected) if isinstance(expected, (dict, list)) else str(expected)
    act = json.dumps(actual) if isinstance(actual, (dict, list)) else str(actual)
    if actual == expected or (actual is not None and act == exp):
        return PredicateResult(
            block=False,
            message=f'Frontmatter field "{field}" matches expected value ({exp})',
            details={"kind": "artifact-frontmatter-equals", "match": True},
        )
    return PredicateResult(
        block=True,
        message=f'Frontmatter field "{field}" in {suffix} is {act}, expected {exp}',
        details={
            "kind": "artifact-frontmatter-equals",
            "match": False,
            "actual": actual,
            "expected": expected,
        },
    )


async def _root_artifact(tree: PlanningTree, suffix: str) -> list[str]:
    """With no phase directory, the artifact is looked up under the project root and ``.planning``."""
    out = []
    for base in ("", tree.planning):
        rel = f"{base}/{suffix}" if base else suffix
        if "/" in suffix or "\\" in suffix:
            return []
        if await tree.read(rel) is not None:
            out.append(rel)
    return out


async def evaluate_predicate(
    predicate: object, ctx: PredicateContext, workspace: Workspace, *, planning: str = ".planning"
) -> PredicateResult:
    """Evaluate one predicate; raises :class:`PredicateError` when it is malformed."""
    if not isinstance(predicate, Mapping):
        raise PredicateError("predicate must be an object")
    kind = predicate.get("kind")
    if not isinstance(kind, str) or not kind:
        raise PredicateError("predicate.kind must be a non-empty string")
    if kind == "command-exit-zero":
        return await _command_exit_zero(predicate, ctx, workspace)
    if kind == "artifact-frontmatter-equals":
        return await _artifact_frontmatter_equals(predicate, ctx, PlanningTree(workspace, planning))
    raise PredicateError(f'Unknown predicate kind: "{kind}". Known kinds: {", ".join(EVALUATOR_KINDS)}')


def _context_of(hook_input: HookInput) -> PredicateContext:
    paths = hook_input.paths
    ids = hook_input.state.get("phase_req_ids") if isinstance(hook_input.state, Mapping) else None
    return PredicateContext(
        phase_number=hook_input.phase,
        phase_dir=paths.get("phase_dir") if isinstance(paths, Mapping) else None,
        phase_req_ids=",".join(ids)
        if isinstance(ids, (list, tuple))
        else (ids if isinstance(ids, str) else None),
    )


async def evaluate(predicate: Mapping[str, Any], hook_input: HookInput, runtime: Any) -> GateVerdict:
    """The entry the capability registry calls: ``pass`` / ``block``, or ``unavailable`` when the predicate cannot be evaluated."""
    workspace = runtime.context.workspace
    try:
        result = await evaluate_predicate(predicate, _context_of(hook_input), workspace)
    except PredicateError as e:
        return GateVerdict("unavailable", f"gate predicate evaluation failed: {e}")
    except Exception as e:  # a workspace failure is "could not look", never a pass
        return GateVerdict("unavailable", f"gate predicate evaluation failed: {e}")
    return GateVerdict(
        "block" if result.block else "pass", result.message, {"block": result.block, **result.details}
    )
