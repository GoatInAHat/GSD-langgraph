"""State shared by every stage graph of the gsd-core edition: channels, reducers and models.

Progress (upstream's banners, heartbeats and "Next Up" blocks) is not kept in state: it is emitted
on the custom stream as :class:`Event` dicts (:func:`gsd_langgraph.core.nodes.emit`).  State holds
only what routing or a caller's inspection needs.
"""

from __future__ import annotations

import operator
from collections.abc import Mapping
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, field_validator

from gsd_langgraph.hooks import BlockedInfo, HookReport
from gsd_langgraph.interaction import AnsweredQuestion


def merge_lists(
    left: Mapping[str, list[str]] | None, right: Mapping[str, list[str]] | None
) -> dict[str, list[str]]:
    """Reducer of ``contributions``: role -> fragments, appended without duplicates, in order."""
    out: dict[str, list[str]] = {k: list(v) for k, v in (left or {}).items()}
    for role, fragments in (right or {}).items():
        current = out.setdefault(role, [])
        current.extend(f for f in fragments if f not in current)
    return out


def merge_dicts(left: Mapping[str, Any] | None, right: Mapping[str, Any] | None) -> dict[str, Any]:
    """Reducer for keyed results written by parallel branches: right wins per key."""
    return {**(left or {}), **(right or {})}


def last_value(left: Any, right: Any) -> Any:
    """Reducer that keeps the newest value (lets parallel branches write a key without an error)."""
    return right if right is not None else left


class PhaseRef(BaseModel):
    """A phase of the roadmap: its number as written, zero-padded form, slug and directory."""

    model_config = ConfigDict(frozen=True)

    number: str
    padded: str = ""
    name: str = ""
    slug: str = ""
    dir: str = ""

    @field_validator("number", mode="before")
    @classmethod
    def _as_text(cls, value: Any) -> str:
        return str(value)


class PlanRef(BaseModel):
    """A plan of a phase, with the frontmatter fields that scheduling and routing need."""

    model_config = ConfigDict(frozen=True)

    id: str
    path: str
    wave: int = 1
    depends_on: list[str] = Field(default_factory=list)
    files_modified: list[str] = Field(default_factory=list)
    autonomous: bool = True
    agent_hint: str | None = None
    gap_closure: bool = False


class Issue(BaseModel):
    """An issue reported by a checker (``gsd-plan-checker``'s YAML issue shape)."""

    model_config = ConfigDict(frozen=True)

    plan: str | None = None
    dimension: str | None = None
    severity: Literal["blocker", "warning", "info"] = "blocker"
    required_property: str | None = None
    description: str = ""
    task: str | None = None
    fix_hint: str | None = None

    @field_validator("severity", mode="before")
    @classmethod
    def _missing_is_blocker(cls, value: Any) -> str:
        # Upstream: a missing or unknown severity counts as a blocker.
        text = str(value).strip().lower() if value is not None else ""
        return text if text in ("blocker", "warning", "info") else "blocker"


class Event(TypedDict, total=False):
    """A progress event on the custom stream."""

    kind: str
    stage: str
    phase: str | None
    message: str
    data: dict[str, Any]


class StageState(TypedDict, total=False):
    """Channels present in every stage state of the gsd-core edition."""

    phase: PhaseRef | None
    mode: Literal["interactive", "auto"]
    answers: Annotated[list[AnsweredQuestion], operator.add]
    contributions: Annotated[dict[str, list[str]], merge_lists]
    blocked: BlockedInfo | None
    hook_reports: Annotated[list[HookReport], operator.add]
    hook_outputs: Annotated[dict[str, Any], merge_dicts]  # step name -> the mapping that step returned


__all__ = [
    "AnsweredQuestion",
    "BlockedInfo",
    "Event",
    "HookReport",
    "Issue",
    "PhaseRef",
    "PlanRef",
    "StageState",
    "last_value",
    "merge_dicts",
    "merge_lists",
]
