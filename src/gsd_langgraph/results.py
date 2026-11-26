"""Result models whose tool descriptions are glue text, and how a run applies them.

A role ends by calling its result tool, whose name is the model's class name and whose description
(and field descriptions) are glue entries of ``prompts/data/glue/*``.  Two needs pull against each
other here: the descriptions must come from the run's :class:`~gsd_langgraph.prompts.PromptRegistry`
(``GSDContext.prompts``), so that a caller's override of a glue entry reaches the model; and the
models must be importable module-level classes, because a structured result is kept in a checkpointed
state channel and a checkpointer restores only types it can import by module and name
(:mod:`gsd_langgraph.serde`).

So the models are static classes, declared once, and each carries a :data:`GLUE_ATTR` declaration of
where its texts live.  :func:`describe_strategy` writes those texts into the tool schemas of a
``ToolStrategy`` for one run, from that run's registry; the classes themselves are never changed.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from pydantic import BaseModel

if TYPE_CHECKING:
    from langchain.agents.structured_output import ToolStrategy

    from gsd_langgraph.prompts.registry import PromptRegistry

M = TypeVar("M", bound=type[BaseModel])

GLUE_ATTR = "__gsd_glue__"
"""Class attribute of a result model that names its glue texts (a :class:`Glue`)."""


@dataclass(frozen=True)
class Glue:
    """Where a result model's texts live: a data key of the registry and dotted paths into it.

    ``doc`` is the path of the tool description (``None``: the class keeps its own); ``fields`` maps a
    top-level field to the path of its description.  An entry that is a table with a ``text`` key is
    read as that text.
    """

    data: str
    doc: str | None
    fields: Mapping[str, str] = field(default_factory=dict)


def glued(data: str, doc: str | None, **fields: str) -> Callable[[M], M]:
    """Class decorator: declare where the model's tool description and field descriptions live."""

    def apply(model: M) -> M:
        setattr(model, GLUE_ATTR, Glue(data, doc, dict(fields)))
        return model

    return apply


def _lookup(data: Any, path: str) -> str:
    entry = data
    for part in path.split("."):
        entry = entry[part]
    if isinstance(entry, Mapping):
        entry = entry["text"]
    return str(entry)


def glue_texts(model: type[BaseModel], prompts: PromptRegistry) -> tuple[str | None, dict[str, str]] | None:
    """The tool description and field descriptions of ``model`` in ``prompts``, or ``None`` when it has no glue."""
    glue = getattr(model, GLUE_ATTR, None)
    if not isinstance(glue, Glue):
        return None
    data = prompts.data(glue.data)
    doc = _lookup(data, glue.doc) if glue.doc is not None else None
    return doc, {name: _lookup(data, path) for name, path in glue.fields.items()}


def _patch(json_schema: dict[str, Any], doc: str | None, fields: Mapping[str, str]) -> dict[str, Any]:
    out = copy.deepcopy(json_schema)
    if doc is not None:
        out["description"] = doc
    properties = out.get("properties", {})
    for name, text in fields.items():
        if name in properties:
            properties[name]["description"] = text
    return out


def tool_schema(model: type[BaseModel], prompts: PromptRegistry) -> dict[str, Any]:
    """The JSON schema of ``model`` with the glue texts of ``prompts`` (for ``with_structured_output``)."""
    schema = model.model_json_schema()
    texts = glue_texts(model, prompts)
    if texts is None:
        return schema
    return _patch(schema, *texts)


def describe_strategy(strategy: ToolStrategy[Any], prompts: PromptRegistry) -> ToolStrategy[Any]:
    """Write the glue texts of ``prompts`` into the result-tool schemas of ``strategy`` (in place) and return it.

    ``ToolStrategy`` builds one schema spec per variant of the result union, and the agent builds each
    result tool from a spec's ``description`` and ``json_schema``; setting them here gives the run the
    texts of its own registry while the model classes stay static and restorable.
    """
    for spec in strategy.schema_specs:
        schema = spec.schema
        if not isinstance(schema, type) or not issubclass(schema, BaseModel):
            continue
        texts = glue_texts(schema, prompts)
        if texts is None:
            continue
        doc, fields = texts
        if doc is not None:
            spec.description = doc
        spec.json_schema = _patch(spec.json_schema, doc, fields)
    return strategy


# -- outcome models: one ``outcome`` field (and, for some, the markdown ``body`` the role returns) --------------
_LIFECYCLE = "glue/lifecycle"
_DISCUSS = "glue/discuss"


def _outcome(data: str, doc: str, *, body: bool = False) -> Callable[[M], M]:
    fields = {"outcome": "outcome_description"}
    if body:
        fields["body"] = "body_description"
    return glued(data, doc, **fields)


@_outcome(_DISCUSS, "result_discuss")
class DiscussionDone(BaseModel):
    """The discuss-phase role's result tool."""

    outcome: Literal["written", "exited"]


@_outcome(_DISCUSS, "result_spec")
class SpecDone(BaseModel):
    """The spec-phase role's result tool."""

    outcome: Literal["written", "exited"]


@_outcome(_DISCUSS, "result_mvp")
class MvpDone(BaseModel):
    """The mvp-phase role's result tool."""

    outcome: Literal["applied", "exited"]


@_outcome(_LIFECYCLE, "result_fast")
class FastDone(BaseModel):
    """The fast role's result tool."""

    outcome: Literal["done", "redirected"]


@_outcome(_LIFECYCLE, "result_quick_discussion")
class QuickDiscussionDone(BaseModel):
    """The quick --discuss role's result tool."""

    outcome: Literal["written", "skipped"]


@_outcome(_LIFECYCLE, "result_pr_body", body=True)
class PrBodyDone(BaseModel):
    """The ship stage's PR-body role's result tool."""

    outcome: Literal["written"]
    body: str = ""


@_outcome(_LIFECYCLE, "result_transition")
class TransitionDone(BaseModel):
    """The transition role's result tool."""

    outcome: Literal["done"]


@_outcome(_LIFECYCLE, "result_graduation")
class GraduationDone(BaseModel):
    """The graduation role's result tool."""

    outcome: Literal["done", "skipped"]


@_outcome(_LIFECYCLE, "result_audit")
class AuditDone(BaseModel):
    """The milestone audit role's result tool."""

    outcome: Literal["written", "exited"]


@_outcome(_LIFECYCLE, "result_learnings")
class LearningsDone(BaseModel):
    """The learnings role's result tool."""

    outcome: Literal["written", "exited"]


@_outcome(_LIFECYCLE, "result_evolve")
class EvolveDone(BaseModel):
    """The evolve role's result tool."""

    outcome: Literal["done"]


@_outcome(_LIFECYCLE, "result_release_map")
class ReleaseMapDone(BaseModel):
    """The release-map role's result tool."""

    outcome: Literal["done", "cancelled"]


@_outcome(_LIFECYCLE, "result_close")
class CloseDone(BaseModel):
    """The milestone close role's result tool."""

    outcome: Literal["done"]


OUTCOME_MODELS: dict[str, type[BaseModel]] = {
    model.__name__: model
    for model in (
        DiscussionDone,
        SpecDone,
        MvpDone,
        FastDone,
        QuickDiscussionDone,
        PrBodyDone,
        TransitionDone,
        GraduationDone,
        AuditDone,
        LearningsDone,
        EvolveDone,
        ReleaseMapDone,
        CloseDone,
    )
}
"""Every outcome model by its tool name."""


__all__ = [
    "GLUE_ATTR",
    "OUTCOME_MODELS",
    "AuditDone",
    "CloseDone",
    "DiscussionDone",
    "EvolveDone",
    "FastDone",
    "Glue",
    "GraduationDone",
    "LearningsDone",
    "MvpDone",
    "PrBodyDone",
    "QuickDiscussionDone",
    "ReleaseMapDone",
    "SpecDone",
    "TransitionDone",
    "describe_strategy",
    "glue_texts",
    "glued",
    "tool_schema",
]
