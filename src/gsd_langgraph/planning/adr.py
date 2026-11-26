"""ADR parsing for ``plan-phase --ingest`` (port of upstream ``adr-parser``).

An Architecture Decision Record in any common layout (MADR, Nygard, a free-form design note) is read
by *section synonyms*: a heading such as "Context and Problem Statement", "Decision Outcome",
"Considered Options", "Consequences", "Non-goals", "Implementation Plan" or "Amendment" maps to a
canonical role, and its entries (list items, or lines) are collected.  A status of ``superseded``,
``rejected`` or ``deprecated`` is refused by :func:`should_reject_adr_status`.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from gsd_langgraph.planning.markdown import collect_sections

STATUS_REJECT_SET = frozenset({"superseded", "rejected", "deprecated"})

CANONICAL_HEADERS: dict[str, list[str]] = {
    "status": ["status", "state", "lifecycle", "stage"],
    "goal": [
        "context",
        "background",
        "problem statement",
        "problem",
        "situation",
        "forces",
        "motivation",
        "issue",
        "drivers",
        "pain points",
        "story",
        "setting",
        "premise",
        "status quo",
        "context and problem statement",
    ],
    "decisions": [
        "decision",
        "decisions",
        "resolution",
        "conclusion",
        "choice",
        "we decided",
        "direction",
        "approach",
        "solution",
        "outcome",
        "selected option",
        "recommendation",
        "strategy",
        "decision outcome",
        "locked decisions",
    ],
    "considered_options": [
        "considered options",
        "alternatives",
        "options",
        "choices",
        "candidates",
        "approaches considered",
        "variants",
        "pros and cons of the options",
        "discussion",
    ],
    "risks": [
        "risks",
        "trade-offs",
        "drawbacks",
        "cost",
        "tensions",
        "liabilities",
        "negative consequences",
        "side effects",
    ],
    "success_criteria": [
        "success criteria",
        "acceptance criteria",
        "validation",
        "how we'll know",
        "metrics",
        "kpis",
        "verification",
        "test strategy",
        "compliance",
        "definition of done",
        "exit criteria",
        "positive consequences",
    ],
    "plan_sequence": [
        "implementation plan",
        "implementation notes",
        "steps",
        "tasks",
        "roadmap",
        "sequence",
        "migration plan",
        "plan",
        "action items",
        "work breakdown",
        "phases",
        "milestones",
        "stages",
    ],
    "key_files": [
        "affected files",
        "files touched",
        "surface area",
        "modules affected",
        "code locations",
        "file changes",
        "diff summary",
        "touched code",
    ],
    "out_of_scope": [
        "out of scope",
        "non-goals",
        "excluded",
        "not in this adr",
        "out of bounds",
        "won't do",
        "won't have",
        "beyond scope",
        "anti-goals",
    ],
    "deferred": ["future work", "deferred", "future", "later", "follow-up", "next steps"],
    "dependencies": [
        "dependencies",
        "depends on",
        "prerequisites",
        "sequencing",
        "order",
        "blocked by",
        "cross-cuts",
        "related adrs",
        "links",
        "references",
        "see also",
        "upstream",
        "inbound",
    ],
    "update": [
        "update",
        "revision",
        "amendment",
        "locked design",
        "final decision",
        "post-grilling",
        "addendum",
    ],
    "consequences": ["consequences", "implications", "impact", "what this means", "result"],
}
_NEGATIVE = ("negative", "drawback", "risk", "cost", "liability", "trade-off", "tension", "side effect")
_POSITIVE = ("positive", "success", "metric", "kpi", "verification", "acceptance", "benefit")
_LIST_MARKER = re.compile(r"^([-*+]|\d+[.)])\s+")


def normalize_adr_header(raw: object) -> str:
    """Lower-case, punctuation folded, a leading section number dropped."""
    s = raw if isinstance(raw, str) else ""
    s = re.sub(r"[\s:._-]+", " ", s.strip().lower())
    s = re.sub(r"[^\w\s]", "", s).strip()
    return re.sub(r"^\d+(?:\s+\d+)*\s+", "", s)


_INDEX = [(normalize_adr_header(syn), canon) for canon, syns in CANONICAL_HEADERS.items() for syn in syns]


def classify_header(normalized: str) -> str | None:
    """The canonical role of a normalised heading, by exact match or a synonym followed by a space."""
    for syn, canon in _INDEX:
        if normalized == syn or normalized.startswith(syn + " "):
            return canon
    return None


def split_entries(block: object) -> list[str]:
    """List items of a block (continuation lines joined), or its non-blank lines when it has no list."""
    lines = [ln for ln in re.split(r"\r?\n", block if isinstance(block, str) else "") if ln.strip()]
    if not any(_LIST_MARKER.match(ln.strip()) for ln in lines):
        return [ln.strip() for ln in lines]
    entries: list[str] = []
    top_indent = -1
    open_ = False
    for raw in lines:
        text = raw.strip()
        indent = len(raw) - len(raw.lstrip())
        is_marker = bool(_LIST_MARKER.match(text))
        if is_marker and (top_indent < 0 or indent <= top_indent):
            if top_indent < 0:
                top_indent = indent
            entries.append(_LIST_MARKER.sub("", text, count=1).strip())
            open_ = True
        elif open_:
            entries[-1] = f"{entries[-1]} {text}"
        else:
            entries.append(text)
    return [e for e in entries if e]


class AdrUpdate(BaseModel):
    """An amendment section."""

    heading: str
    entries: list[str]


class Adr(BaseModel):
    """A parsed decision record."""

    title: str = ""
    status: str = "accepted"
    context: str = ""
    decisions: list[str] = Field(default_factory=list)
    options_considered: list[str] = Field(default_factory=list)
    consequences_positive: list[str] = Field(default_factory=list)
    consequences_negative: list[str] = Field(default_factory=list)
    out_of_scope: list[str] = Field(default_factory=list)
    deferred: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    updates: list[AdrUpdate] = Field(default_factory=list)
    source_path: str = ""
    key_files: list[str] = Field(default_factory=list)
    plan_sequence: list[str] = Field(default_factory=list)
    format: str = "auto"
    unmapped_headers: list[str] = Field(default_factory=list)


def _status(sections: list[Any]) -> str:
    for sec in sections:
        if classify_header(normalize_adr_header(sec.heading.text)) != "status":
            continue
        entries = split_entries(sec.body)
        norm = normalize_adr_header(entries[0] if entries else "")
        if not norm:
            return ""
        for word in ("accepted", "proposed", "superseded", "rejected", "deprecated"):
            if word in norm:
                return word
        return norm
    return ""


def _push_unique(target: list[str], values: list[str]) -> None:
    for v in values:
        if v not in target:
            target.append(v)


def parse_adr_markdown(markdown: object, *, source_path: str = "", format: str = "auto") -> Adr:
    """Parse an ADR into canonical roles; headings with no role are listed in ``unmapped_headers``."""
    content = markdown if isinstance(markdown, str) else ""
    sections = collect_sections(content, lambda h: True, level_bounded=False)
    title_line = next((ln for ln in re.split(r"\r?\n", content) if re.match(r"^#\s+", ln)), "")
    out = Adr(
        title=re.sub(r"^#\s+", "", title_line).strip(),
        status=_status(sections) or "accepted",
        source_path=source_path,
        format=format,
    )
    for sec in sections:
        heading = sec.heading.text
        if not heading:
            continue
        canon = classify_header(normalize_adr_header(heading))
        entries = split_entries(sec.body)
        prose = sec.body.strip()
        if canon is None:
            out.unmapped_headers.append(heading)
        elif canon == "goal":
            if not out.context and prose:
                out.context = prose
        elif canon == "decisions":
            _push_unique(out.decisions, entries)
        elif canon == "considered_options":
            _push_unique(out.options_considered, entries)
        elif canon == "risks":
            _push_unique(out.consequences_negative, entries)
        elif canon == "success_criteria":
            _push_unique(out.consequences_positive, entries)
        elif canon == "plan_sequence":
            _push_unique(out.plan_sequence, entries)
        elif canon == "key_files":
            _push_unique(out.key_files, entries)
        elif canon == "out_of_scope":
            _push_unique(out.out_of_scope, entries)
        elif canon == "deferred":
            _push_unique(out.deferred, entries)
        elif canon == "dependencies":
            _push_unique(out.dependencies, entries)
        elif canon == "update":
            out.updates.append(AdrUpdate(heading=heading, entries=entries))
        elif canon == "consequences":
            for entry in entries:
                lower = entry.lower()
                if any(h in lower for h in _NEGATIVE):
                    out.consequences_negative.append(entry)
                else:
                    out.consequences_positive.append(entry)
    return out


def should_reject_adr_status(status: str) -> bool:
    """True for ``superseded``, ``rejected`` and ``deprecated``: such a record is not ingested."""
    return normalize_adr_header(status) in STATUS_REJECT_SET


_ = _POSITIVE
