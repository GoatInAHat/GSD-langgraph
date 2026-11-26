"""The edge probe and the shared probe core.

Port of upstream ``edge-probe`` and ``probe-core`` (``references/edge-probe.md``).  A requirement is
classified into *shapes* by cue words; each shape has applicable edge categories (boundary, adjacency,
empty, encoding, ordering, precision, idempotency, concurrency) that become *unresolved items*, each
with a probe question.  A resolution closes an item: ``resolved`` with a verification tier and a
resolution text, ``dismissed`` with a reason, or ``unresolved``.  :func:`analyze_coverage` merges
items and resolutions and counts; it raises ``ProbeError`` for a malformed input (an unknown category,
a duplicate or unmatched resolution), so that a typo is never read as coverage.  The deterministic
spec-less fallback (``references/specless-probe-fallback.md``) runs this over a phase's requirement ids.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

Shape = Literal["numeric-range", "collection", "text", "stateful", "io"]
Status = Literal["resolved", "dismissed", "unresolved"]
VALID_STATUS: tuple[str, ...] = ("resolved", "dismissed", "unresolved")


class ProbeError(ValueError):
    """A probe input is malformed (the CLI exits 2)."""


SHAPE_CUES: dict[str, re.Pattern[str]] = {
    "numeric-range": re.compile(
        r"\b(round(ing|ed)?|threshold|max(imum)?|min(imum)?|limit|bound(ary)?|between|cap|percent|amount|price|count|number|score|rate|decimal)\b",
        re.I,
    ),
    "collection": re.compile(
        r"\b(lists?|arrays?|sets?|items?|collections?|each|every|all|sort(ed|ing)?|merge|dedupe|group|ranges?|intervals?|overlap(ping)?)\b",
        re.I,
    ),
    "text": re.compile(
        r"\b(string|text|names?|labels?|truncate|substring|char(acter)?s?|length|slug|message|unicode)\b",
        re.I,
    ),
    "stateful": re.compile(
        r"\b(save|persist|store|update|toggle|create|delete|remove|submit|retry|apply|register|insert)\b",
        re.I,
    ),
    "io": re.compile(
        r"\b(files?|requests?|fetch|upload|download|network|api|endpoints?|connections?|sockets?)\b", re.I
    ),
}
VALID_SHAPES = frozenset(SHAPE_CUES)


class TaxonomyEntry(BaseModel):
    """An edge category: its id, name, the shapes it applies to and its probe question."""

    id: str
    name: str
    shapes: list[str]
    probe: str


TAXONOMY: list[TaxonomyEntry] = [
    TaxonomyEntry(
        id="boundary",
        name="Boundary values",
        shapes=["numeric-range"],
        probe="What happens exactly at each min/max/threshold — and one step either side?",
    ),
    TaxonomyEntry(
        id="adjacency",
        name="Adjacency / touching",
        shapes=["collection"],
        probe="When two things are exactly equal or just touch, do they merge, collide, or separate?",
    ),
    TaxonomyEntry(
        id="empty",
        name="Empty / degenerate",
        shapes=["collection", "text"],
        probe="What is the result for empty, single-element, or null input?",
    ),
    TaxonomyEntry(
        id="encoding",
        name="Encoding / representation",
        shapes=["text"],
        probe="Whose definition of length/equality applies — bytes, code points, grapheme clusters, or normalized form?",
    ),
    TaxonomyEntry(
        id="ordering",
        name="Ordering / stability",
        shapes=["collection"],
        probe="When elements compare equal, is output order specified and stable?",
    ),
    TaxonomyEntry(
        id="precision",
        name="Precision / overflow",
        shapes=["numeric-range"],
        probe="Where can precision loss, overflow, or rounding/tie-breaking occur — and what is the exact contract (e.g. half-up vs half-to-even, ceil/floor/truncate)?",
    ),
    TaxonomyEntry(
        id="idempotency",
        name="Idempotency / repetition",
        shapes=["stateful"],
        probe="What happens if this runs twice on the same input?",
    ),
    TaxonomyEntry(
        id="concurrency",
        name="Concurrency / effect ordering",
        shapes=["stateful", "io"],
        probe="If interrupted or run in parallel, what is guaranteed?",
    ),
]
UNCLASSIFIED_CATEGORY = "unclassified"
_UNCLASSIFIED_PROBE = "unclassified — review manually"


class Item(BaseModel):
    """One applicable edge: a requirement, a category and its status."""

    requirement_id: str
    category: str
    status: Status = "unresolved"
    verification: str | None = None
    resolution: str | None = None
    reason: str | None = None
    probe: str = ""


class Resolution(BaseModel):
    """A caller's answer for one ``requirement_id::category``."""

    requirement_id: str
    category: str
    status: Status
    verification: str | None = None
    resolution: str | None = None
    reason: str | None = None


class Validators(BaseModel):
    """The categories, verification tiers and tier-required fields of a probe."""

    categories: list[str]
    verification: list[str]
    required_fields_by_verification: dict[str, list[str]]


EDGE_VALIDATORS = Validators(
    categories=[c.id for c in TAXONOMY] + [UNCLASSIFIED_CATEGORY],
    verification=["explicit", "backstop"],
    required_fields_by_verification={"explicit": ["resolution"], "backstop": ["resolution"]},
)
PROHIBITION_VALIDATORS = Validators(
    categories=[],
    verification=["test", "judgment"],
    required_fields_by_verification={"test": [], "judgment": []},
)


class Requirement(BaseModel):
    """A requirement to probe: id, text and optional shapes override."""

    id: str
    text: str | None = None
    text_en: str | None = None
    shapes: list[str] | None = None


class Coverage(BaseModel):
    """Counts of a coverage report."""

    applicable: int
    resolved: int
    unresolved: int
    unclassified: int = 0
    by_verification: dict[str, int] = Field(default_factory=dict)


class CoverageReport(BaseModel):
    """Items and counts; ``model_dump(by_alias=True)`` has upstream's ``byVerification`` key."""

    items: list[Item]
    coverage: Coverage

    def as_upstream(self) -> dict[str, Any]:
        """The report as upstream prints it (``byVerification`` camel-cased)."""
        d = self.model_dump()
        d["coverage"]["byVerification"] = d["coverage"].pop("by_verification")
        return d


def classify_shape(text: object) -> list[str]:
    """The shapes whose cue words occur in ``text``."""
    subject = "" if text is None else str(text)
    return [shape for shape, cue in SHAPE_CUES.items() if cue.search(subject)]


def applicable_categories(shapes: Sequence[str]) -> list[str]:
    """The categories of the taxonomy that apply to any of ``shapes``, in taxonomy order."""
    wanted = set(shapes)
    return [c.id for c in TAXONOMY if any(s in wanted for s in c.shapes)]


def validate_requirement(requirement: Requirement) -> None:
    """Raise :class:`ProbeError` unless the requirement has an id and (without a ``shapes`` override) text."""
    if not requirement.id.strip():
        raise ProbeError(f"requirement id must be a non-empty string (got {requirement.id!r})")
    if requirement.shapes is None and not (requirement.text and requirement.text.strip()):
        raise ProbeError(
            f"requirement {requirement.id} text must be a non-empty string when no shapes override is provided"
        )
    if requirement.text_en is not None and not requirement.text_en.strip():
        raise ProbeError(f"requirement {requirement.id} text_en must be a non-empty string when present")


def validate_resolution(r: Resolution, validators: Validators) -> bool:
    """Check a resolution against the status rules and the tier-required fields; raises :class:`ProbeError`."""
    key = f"{r.requirement_id}::{r.category}"
    if r.status not in VALID_STATUS:
        raise ProbeError(f'invalid status "{r.status}" for {key}')
    if r.status != "resolved" and r.verification is not None:
        raise ProbeError(
            f'verification must be null unless status is "resolved" (got "{r.verification}") for {key}'
        )
    if r.status == "unresolved":
        if r.resolution is not None and str(r.resolution).strip():
            raise ProbeError(f"unresolved must not carry a resolution ({key})")
        if r.reason is not None and str(r.reason).strip():
            raise ProbeError(f"unresolved must not carry a reason ({key})")
    if r.status == "dismissed" and not (r.reason and str(r.reason).strip()):
        raise ProbeError(f"dismissed requires a reason ({key})")
    if r.status == "resolved":
        tier = r.verification
        if tier is None:
            raise ProbeError(
                f"resolved requires a verification tier (one of: {', '.join(validators.verification)}) for {key}"
            )
        if tier not in validators.verification:
            raise ProbeError(
                f'invalid verification "{tier}" for {key} — must be one of: {", ".join(validators.verification)}'
            )
        for field in validators.required_fields_by_verification.get(tier, []):
            value = getattr(r, field)
            if not (value is not None and str(value).strip()):
                raise ProbeError(f"{tier} requires a {field} ({key})")
    return True


def propose_edges(requirement: Requirement) -> list[Item]:
    """The unresolved items for one requirement (``unclassified`` when no shape cue matches)."""
    validate_requirement(requirement)
    if requirement.shapes is not None:
        for s in requirement.shapes:
            if s not in VALID_SHAPES:
                raise ProbeError(
                    f'invalid shape "{s}" for requirement {requirement.id} — must be one of: {", ".join(VALID_SHAPES)}'
                )
        shapes = requirement.shapes
    else:
        shapes = classify_shape(requirement.text_en if requirement.text_en is not None else requirement.text)
        if not shapes:
            return [
                Item(requirement_id=requirement.id, category=UNCLASSIFIED_CATEGORY, probe=_UNCLASSIFIED_PROBE)
            ]
    out = []
    for cat_id in applicable_categories(shapes):
        cat = next(c for c in TAXONOMY if c.id == cat_id)
        out.append(Item(requirement_id=requirement.id, category=cat_id, probe=cat.probe))
    return out


def analyze_items(
    items: Sequence[Item], resolutions: Sequence[Resolution], validators: Validators
) -> CoverageReport:
    """Merge resolutions into items and count (upstream ``probe-core.analyzeCoverage``)."""

    def key(x: Item | Resolution) -> str:
        return f"{x.requirement_id}::{x.category}"

    res_map: dict[str, Resolution] = {}
    for r in resolutions:
        validate_resolution(r, validators)
        if key(r) in res_map:
            raise ProbeError(f"duplicate resolution for {key(r)}")
        res_map[key(r)] = r
    valid_categories = set(validators.categories)
    merged: list[Item] = []
    item_keys: set[str] = set()
    for item in items:
        if validators.categories and item.category not in valid_categories:
            raise ProbeError(
                f'item {key(item)} has unknown category "{item.category}" — not one of: {", ".join(validators.categories)}'
            )
        item_keys.add(key(item))
        o = res_map.get(key(item))
        if o:
            merged.append(
                item.model_copy(
                    update={
                        "status": o.status,
                        "verification": o.verification,
                        "resolution": o.resolution,
                        "reason": o.reason,
                    }
                )
            )
        else:
            validate_resolution(
                Resolution(
                    requirement_id=item.requirement_id,
                    category=item.category,
                    status=item.status,
                    verification=item.verification,
                    resolution=item.resolution,
                    reason=item.reason,
                ),
                validators,
            )
            merged.append(item)
    for k in res_map:
        if k not in item_keys:
            raise ProbeError(
                f"unknown resolution for {k} — no matching proposed item (typo'd category or non-applicable shape?)"
            )
    unresolved = sum(1 for i in merged if i.status == "unresolved")
    by_verification = {tier: 0 for tier in validators.verification}
    for i in merged:
        if i.status == "resolved" and i.verification is not None:
            by_verification[i.verification] = by_verification.get(i.verification, 0) + 1
    return CoverageReport(
        items=merged,
        coverage=Coverage(
            applicable=len(merged),
            resolved=len(merged) - unresolved,
            unresolved=unresolved,
            unclassified=sum(1 for i in merged if i.category == UNCLASSIFIED_CATEGORY),
            by_verification=by_verification,
        ),
    )


def analyze_coverage(
    requirements: Sequence[Requirement], resolutions: Sequence[Resolution] = ()
) -> CoverageReport:
    """The edge coverage of ``requirements`` under ``resolutions`` (duplicate requirement ids raise)."""
    items: list[Item] = []
    seen: set[str] = set()
    for req in requirements:
        validate_requirement(req)
        if req.id in seen:
            raise ProbeError(f"duplicate requirement id {req.id!r}")
        seen.add(req.id)
        items.extend(propose_edges(req))
    return analyze_items(items, list(resolutions), EDGE_VALIDATORS)


def specless_requirements(phase_requirements: dict[str, str]) -> list[Requirement]:
    """Requirements for the spec-less probe fallback from ``{REQ-ID: text}`` of a phase."""
    return [Requirement(id=rid, text=text) for rid, text in phase_requirements.items()]
