"""Argument models of the ``gsd_*`` tools, built from upstream's schemas, with upstream's normalisers.

:func:`args_model` turns a schema of :mod:`gsd_langgraph.pi.schemas` into a pydantic model whose
field descriptions are upstream's (``prompts/data/pi/tools.toml``).  Upstream normalises some
arguments before validating them; those normalisers are ``model_validator(mode="before")`` hooks
here:

* ``gsd_save_gate_result``: ``prepareSaveGateResultArguments`` (``tools/save-gate-result-args.ts``):
  nested ``arguments``/``args``/``params``/``input``/``payload`` objects are unwrapped; aliases
  ``milestone_id``/``mid``/``milestone``, ``slice_id``/``sid``/``slice``, ``gate_id``/``gate``/
  ``questionId``/``question_id``, ``task_id``/``tid``/``task``, ``result``/``status``/``outcome``
  for ``verdict``, ``reason``/``summary``/``justification``/``explanation`` for ``rationale``,
  ``finding``/``details``/``analysis``/``report`` for ``findings``; gate ids upper-cased and checked
  against ``Q3``-``Q8``/``MV01``-``MV04``; verdicts ``passed``/``ok``/``yes`` → ``pass``,
  ``failed``/``fail``/``concern``/``concerns`` → ``flag``, ``na``/``n/a``/``not_applicable``/``skip`` →
  ``omitted``.
* ``gsd_plan_milestone`` and ``gsd_plan_slice``: milestone and slice titles have ``/`` replaced by
  ``-`` and en and em dashes by `` - `` (the tools' guideline, #2588).
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from gsd_langgraph.pi.schemas import SCHEMAS
from gsd_langgraph.prompts.registry import PromptRegistry

_GATE_ID = re.compile(r"^(Q[3-8]|MV0[1-4])$", re.IGNORECASE)


def _pick(record: Mapping[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _gate_id(value: str | None) -> str | None:
    if not value:
        return None
    upper = value.strip().upper()
    return upper if _GATE_ID.match(upper) else None


def _verdict(value: str | None) -> str | None:
    if not value:
        return None
    lower = value.strip().lower()
    if lower in ("pass", "flag", "omitted"):
        return lower
    if lower in ("passed", "ok", "yes"):
        return "pass"
    if lower in ("failed", "fail", "concern", "concerns"):
        return "flag"
    if lower in ("na", "n/a", "not_applicable", "skip"):
        return "omitted"
    return None


def prepare_save_gate_result(args: Any) -> Any:
    """``prepareSaveGateResultArguments`` without its runtime-snapshot fallback (the tool fills ids from its unit)."""
    if not isinstance(args, Mapping):
        return args
    raw: dict[str, Any] = dict(args)
    for key in ("arguments", "args", "params", "input", "payload"):
        nested = raw.get(key)
        if isinstance(nested, Mapping):
            raw = {**nested, **raw}
            break
    out = dict(raw)
    values = {
        "milestoneId": _pick(raw, "milestoneId", "milestone_id", "mid", "milestone"),
        "sliceId": _pick(raw, "sliceId", "slice_id", "sid", "slice"),
        "gateId": _gate_id(_pick(raw, "gateId", "gate_id", "gate", "questionId", "question_id")),
        "taskId": _pick(raw, "taskId", "task_id", "tid", "task"),
        "verdict": _verdict(_pick(raw, "verdict", "result", "status", "outcome")),
        "rationale": _pick(raw, "rationale", "reason", "summary", "justification", "explanation"),
        "findings": _pick(raw, "findings", "finding", "details", "analysis", "report"),
    }
    for key, value in values.items():
        if value:
            out[key] = value
    return out


def normalize_title(value: Any) -> Any:
    """Forward slashes to ``-`` and en/em dashes to `` - `` (``plan-milestone.ts`` title normalisation)."""
    if not isinstance(value, str):
        return value
    text = value.replace("/", "-")
    text = re.sub(r"\s*[–—]\s*", " - ", text)
    return text


def _normalize_plan_milestone(args: Any) -> Any:
    if not isinstance(args, Mapping):
        return args
    out = dict(args)
    out["title"] = normalize_title(out.get("title"))
    slices = out.get("slices")
    if isinstance(slices, list):
        out["slices"] = [
            {**s, "title": normalize_title(s.get("title"))} if isinstance(s, Mapping) else s for s in slices
        ]
    return out


NORMALISERS: dict[str, Callable[[Any], Any]] = {
    "gsd_save_gate_result": prepare_save_gate_result,
    "gsd_plan_milestone": _normalize_plan_milestone,
}


def _describe(prompts: PromptRegistry, ref: str | None) -> str | None:
    if not ref:
        return None
    if ref.startswith("@"):
        data = prompts.data("pi/tools.toml")
        entry = data.get(ref[1:])
        return str(entry["text"]) if entry else None
    return ref


def _type_for(name: str, schema: Mapping[str, Any], prompts: PromptRegistry) -> Any:
    if "enum" in schema:
        return Literal[tuple(schema["enum"])]  # type: ignore[misc]
    if "anyOf" in schema:
        return Any
    kind = schema.get("type")
    if kind == "string":
        return str
    if kind == "number":
        return float
    if kind == "integer":
        return int
    if kind == "boolean":
        return bool
    if kind == "array":
        items = schema.get("items") or {}
        return list[_type_for(f"{name}Item", items, prompts)]  # type: ignore[misc]
    if kind == "object" and "properties" in schema:
        return _model(name, schema, prompts)
    if kind == "object":
        return dict[str, Any]
    return Any


def _model(
    name: str, schema: Mapping[str, Any], prompts: PromptRegistry, base: type[BaseModel] | None = None
) -> type[BaseModel]:
    fields: dict[str, Any] = {}
    required = set(schema.get("required", []))
    for prop, sub in schema.get("properties", {}).items():
        annotation = _type_for(f"{name}_{prop}", sub, prompts)
        description = _describe(prompts, sub.get("description"))
        if prop in required:
            fields[prop] = (annotation, Field(..., description=description))
        else:
            fields[prop] = (annotation | None, Field(None, description=description))
    safe = re.sub(r"\W", "_", name)
    return create_model(safe, __base__=base or _Base, **fields)  # type: ignore[call-overload,no-any-return]


class _Base(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


@functools.cache
def _cached(name: str, prompts_id: int, prompts: PromptRegistry) -> type[BaseModel]:
    schema = SCHEMAS[name]
    normaliser = NORMALISERS.get(name)
    if normaliser is None:
        return _model(name, schema, prompts)

    normalise: Callable[[Any], Any] = normaliser

    class Normalised(_Base):
        @model_validator(mode="before")
        @classmethod
        def _normalise(cls, data: Any) -> Any:
            return normalise(data)

    return _model(name, schema, prompts, base=Normalised)


def args_model(name: str, prompts: PromptRegistry) -> type[BaseModel]:
    """The argument model of a ``gsd_*`` tool, with upstream's descriptions and normaliser."""
    return _cached(name, id(prompts), prompts)


def tool_description(name: str, prompts: PromptRegistry) -> str:
    """Upstream's description of a ``gsd_*`` tool."""
    return str(prompts.data("pi/tools.toml")[f"{name}.description"]["text"])


def tool_guidelines(name: str, prompts: PromptRegistry) -> list[str]:
    """Upstream's prompt guidelines of a ``gsd_*`` tool, in order."""
    data = prompts.data("pi/tools.toml")
    out: list[str] = []
    n = 1
    while f"{name}.guideline.{n}" in data:
        out.append(str(data[f"{name}.guideline.{n}"]["text"]))
        n += 1
    return out


__all__ = [
    "NORMALISERS",
    "args_model",
    "normalize_title",
    "prepare_save_gate_result",
    "tool_description",
    "tool_guidelines",
]
