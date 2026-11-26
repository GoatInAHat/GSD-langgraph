"""CONTEXT.md decisions and the decision-coverage rules.

Port of upstream ``decisions`` and ``decision-coverage-support``.  A CONTEXT.md lists locked
decisions as ``- **D-01:** text``, ``- **D4-01:** text`` (phase-prefixed) or ``- **D-01 — title** body``
bullets inside a ``<decisions>`` block (or a ``Decisions`` heading).  Bullets under ``### Claude's
Discretion`` and bullets tagged ``[informational]``, ``[folded]`` or ``[deferred]`` are not trackable.
``extract_decisions`` reports ``parsed``, ``none-present`` or ``could-not-parse``; a decision-shaped
file that cannot be read is never a pass.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from gsd_langgraph.planning.frontmatter import frontmatter_key_block_text, locate_fence
from gsd_langgraph.planning.markdown import (
    collect_section,
    collect_sections,
    extract_tagged_blocks,
    extract_xml_tag_bodies,
    strip_fenced_code,
)

DISCRETION_HEADINGS = {"claude's discretion", "claudes discretion", "claude discretion"}
NON_TRACKABLE_TAGS = {"informational", "folded", "deferred"}
_ID = r"D[0-9]*-[A-Za-z0-9][A-Za-z0-9_-]*"
_ID_ATTEMPT = r"D(?:[0-9][A-Za-z0-9]*)?-"
_TICK = "`"
BULLET_COLON = re.compile(
    rf"^\s*-\s+\*\*(?=({_ID}))\1(?:\s*\[([^\]]+)\])?(?:{_TICK}[^{_TICK}]*{_TICK}|[^:*{_TICK}])*:\*\*\s*(.*)$"
)
BULLET_EM_DASH = re.compile(
    rf"^\s*-\s+\*\*(?=({_ID}))\1(?:\s*\[([^\]]+)\])?(?:{_TICK}[^{_TICK}]*{_TICK}|[^*—–{_TICK}])*[—–](?:{_TICK}[^{_TICK}]*{_TICK}|[^*{_TICK}])*\*\*\s*(.*)$"
)
BULLET_TITLED_COLON = re.compile(
    rf"^\s*-\s+\*\*(?=({_ID}))\1(?:\s*\[([^\]]+)\])?(?:{_TICK}[^{_TICK}]*{_TICK}|:(?=\s)|[^:*{_TICK}])*:(?:{_TICK}[^{_TICK}]*{_TICK}|[^:*{_TICK}])*\*\*\s*(.*)$"
)
_PARSE_MISS_GUARD = re.compile(rf"^\s*-\s+\*\*{_ID_ATTEMPT}")
_DECISION_TOKEN = re.compile(r"\bD[0-9]*-[A-Za-z0-9]", re.M)
_BOLD_LEAD_IN = re.compile(r"^\s*-\s+\*\*[A-Z]+[0-9]*-[A-Za-z0-9]", re.M)
_BLOCK_CONSTRUCT = re.compile(r"^(?:[-*+]\s|\d+[.)]\s|#{1,6}\s|>\s|\|)")


class Decision(BaseModel):
    """One locked decision."""

    id: str
    text: str
    category: str = ""
    tags: list[str] = Field(default_factory=list)
    trackable: bool = True


class DecisionExtraction(BaseModel):
    """What :func:`extract_decisions` found."""

    decisions: list[Decision] = Field(default_factory=list)
    outcome: str = "none-present"
    unreadable_ids: list[str] = Field(default_factory=list)


def _indent(line: str) -> int:
    return len(line.expandtabs(4)) - len(line.expandtabs(4).lstrip())


def _unterminated_bold(text: str) -> bool:
    open_ = text.find("**")
    return open_ != -1 and text.find("**", open_ + 2) == -1


def _join_wrapped_bold_lead_ins(lines: list[str]) -> list[str]:
    joined: list[str] = []
    i = 0
    start_re = re.compile(rf"^\s*-\s+\*\*{_ID_ATTEMPT}")
    while i < len(lines):
        line = lines[i]
        if not start_re.match(line) or not _unterminated_bold(line):
            joined.append(line)
            i += 1
            continue
        segments = [line]
        scan = i + 1
        closed = False
        while scan < len(lines):
            trimmed = lines[scan].strip()
            if trimmed == "" or _BLOCK_CONSTRUCT.match(trimmed):
                break
            segments.append(trimmed)
            scan += 1
            if "**" in trimmed:
                closed = True
                break
        if closed:
            joined.append(" ".join(segments))
            i = scan
        else:
            joined.append(line)
            i += 1
    return joined


def _parse_lines(block: str) -> tuple[list[Decision], int, list[str]]:
    lines = _join_wrapped_bold_lead_ins(re.split(r"\r?\n", block))
    out: list[Decision] = []
    category = ""
    in_discretion = False
    current: Decision | None = None
    open_indent: int | None = None
    misses = 0
    unreadable: list[str] = []

    def flush() -> None:
        nonlocal current, open_indent
        if current is not None:
            current.text = current.text.strip()
            out.append(current)
            current = None
            open_indent = None

    for line in lines:
        trimmed = line.strip()
        h = re.match(r"^###\s+(.+?)\s*$", trimmed)
        if h:
            flush()
            category = h.group(1)
            normalized = re.sub(r"[‘’‚‛“”„‟'\"`]", "", category.lower()).strip()
            in_discretion = normalized in DISCRETION_HEADINGS
            continue
        if (
            current is not None
            and open_indent is not None
            and trimmed.startswith("-")
            and _indent(line) > open_indent
        ):
            current.text += " " + trimmed
            continue
        matched = False
        for pattern in (BULLET_COLON, BULLET_EM_DASH, BULLET_TITLED_COLON):
            m = pattern.match(line)
            if m:
                flush()
                tags = [t.strip().lower() for t in m.group(2).split(",") if t.strip()] if m.group(2) else []
                trackable = not in_discretion and not any(t in NON_TRACKABLE_TAGS for t in tags)
                current = Decision(
                    id=m.group(1), text=m.group(3) or "", category=category, tags=tags, trackable=trackable
                )
                open_indent = _indent(line)
                matched = True
                break
        if matched:
            continue
        if _PARSE_MISS_GUARD.match(line):
            flush()
            misses += 1
            attempted = re.search(r"\*\*\s*(D(?:[0-9][A-Za-z0-9]*)?-[A-Za-z0-9_-]*)", line)
            if attempted and attempted.group(1) not in unreadable:
                unreadable.append(attempted.group(1))
            continue
        if current is not None and trimmed and not trimmed.startswith("-") and re.match(r"^[ \t]", line):
            current.text += " " + trimmed
            continue
        if trimmed == "":
            flush()
    flush()
    return out, misses, unreadable


def extract_decisions(content: object) -> DecisionExtraction:
    """Extract decisions from CONTEXT.md text.

    ``parsed`` when decisions were read and no bullet missed the grammar; ``could-not-parse`` when a
    bullet looks like a decision but is malformed, or the text is decision-shaped with none read;
    ``none-present`` otherwise.
    """
    if not content or not isinstance(content, str):
        return DecisionExtraction()
    stripped, unterminated = strip_fenced_code(content)
    blocks = extract_tagged_blocks(stripped, "decisions")
    if blocks:
        combined = "\n\n".join(blocks)
        decisions, misses, unreadable = _parse_lines(combined)
        if decisions and misses == 0:
            return DecisionExtraction(decisions=decisions, outcome="parsed")
        if misses > 0:
            return DecisionExtraction(
                decisions=decisions, outcome="could-not-parse", unreadable_ids=unreadable
            )
        if _DECISION_TOKEN.search(combined) or _BOLD_LEAD_IN.search(combined) or unterminated:
            return DecisionExtraction(outcome="could-not-parse")
        return DecisionExtraction()
    section = collect_section(
        content,
        lambda h: re.search(r"decisions?\b", h.text, re.I) is not None,
        level_bounded=True,
        strip_fences=True,
    )
    if section is not None:
        decisions, misses, unreadable = _parse_lines(section.body)
        if decisions and misses == 0:
            return DecisionExtraction(decisions=decisions, outcome="parsed")
        if misses > 0:
            return DecisionExtraction(
                decisions=decisions, outcome="could-not-parse", unreadable_ids=unreadable
            )
        if _DECISION_TOKEN.search(section.body) or _BOLD_LEAD_IN.search(section.body):
            return DecisionExtraction(outcome="could-not-parse")
        return DecisionExtraction()
    if unterminated or _DECISION_TOKEN.search(stripped):
        return DecisionExtraction(outcome="could-not-parse")
    return DecisionExtraction()


def parse_decisions(content: object) -> list[Decision]:
    """The decisions of ``content`` (all of them, trackable or not)."""
    return extract_decisions(content).decisions


# -- coverage -----------------------------------------------------------------------------------


def normalize_phrase(text: object) -> str:
    """Lower-case alphanumerics and single spaces."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", str(text or "").lower())).strip()


SOFT_PHRASE_MIN_WORDS = 6


def soft_phrase(text: object) -> str:
    """The first six words of a decision's text (empty when it has fewer): a citation by quotation."""
    words = [w for w in normalize_phrase(text).split(" ") if w]
    return "" if len(words) < SOFT_PHRASE_MIN_WORDS else " ".join(words[:SOFT_PHRASE_MIN_WORDS])


def decision_mentioned(haystack: str | None, decision: Decision) -> bool:
    """Whether ``haystack`` cites the decision's id (word-bounded) or quotes its first six words."""
    if not haystack:
        return False
    if re.search(rf"\b{re.escape(decision.id)}\b", haystack):
        return True
    phrase = soft_phrase(decision.text)
    return bool(phrase) and phrase in normalize_phrase(haystack)


def _strip_comments_and_fences(text: str) -> str:
    return strip_fenced_code(re.sub(r"<!--(?:(?!<!--)[\s\S])*?-->", " ", text))[0]


_DESIGNATED_HEADINGS = re.compile(r"^#{1,6}\s+(?:must[_ ]haves?|truths?|tasks?|objective)\b", re.I)


def extract_plan_designated_sections(plan_content: str | None) -> str:
    """The parts of a plan that may cite a decision: ``must_haves`` / ``truths`` / ``objective`` of the frontmatter, the headings
    ``must_haves`` / ``truths`` / ``tasks`` / ``objective`` and the bodies of ``<objective>``, ``<tasks>``, ``<task>``, ``<action>``,
    ``<read_first>``, ``<behavior>``, ``<verify>``, ``<acceptance_criteria>`` and ``<done>``.  Prose elsewhere and comments are not scanned."""
    if not plan_content:
        return ""
    cleaned = _strip_comments_and_fences(plan_content)
    fence = locate_fence(cleaned)
    body = re.sub(r"^\r?\n", "", cleaned[fence.closing_fence_end :]) if fence and fence.closed else cleaned
    parts = [
        b for key in ("must_haves", "truths", "objective") if (b := frontmatter_key_block_text(cleaned, key))
    ]
    body_parts: list[str] = []
    for section in collect_sections(body, lambda h: True, level_bounded=True):
        heading_line = "#" * section.heading.level + " " + section.heading.text
        if _DESIGNATED_HEADINGS.match(heading_line):
            body_parts.append(heading_line)
            if section.body:
                body_parts.append(section.body)
    parts.append("\n".join(body_parts))
    parts.append(extract_xml_tag_bodies(cleaned))
    return "\n\n".join(parts)


class UncoveredItem(BaseModel):
    """A decision that no plan cites (or that shipped artifacts do not honour)."""

    id: str
    text: str
    category: str = ""


def build_plan_message(uncovered: list[UncoveredItem]) -> str:
    """The gap report of the plan-time gate."""
    if not uncovered:
        return "All trackable CONTEXT.md decisions are covered by plans."
    return "\n".join(
        [
            "## Decision Coverage Gap",
            "",
            f"{len(uncovered)} CONTEXT.md decision(s) are not covered by any plan:",
            "",
            *[f"- **{i.id}** ({i.category or 'uncategorized'}): {i.text}" for i in uncovered],
            "",
            "Resolve by citing `D-NN:` in any of the scanned plan surfaces: front-matter",
            "`must_haves`/`truths`/`objective`, a `## must_haves`/`truths`/`tasks`/`objective`",
            "heading, or an `<objective>`/`<tasks>`/`<task>`/`<action>`/`<read_first>`/`<behavior>`/`<verify>`/`<acceptance_criteria>`/`<done>`",
            "tag body. Other locations (prose outside those headings, comments, other XML tags) are not scanned.",
            "OR move the decision to `### Claude's Discretion` / tag it `[informational]` if it should not be tracked.",
        ]
    )


def build_verify_message(not_honored: list[UncoveredItem]) -> str:
    """The soft warning of the verify-time gate."""
    if not not_honored:
        return "All trackable CONTEXT.md decisions are honored by shipped artifacts."
    return "\n".join(
        [
            "### Decision Coverage (warning)",
            "",
            f"{len(not_honored)} decision(s) not found in shipped artifacts:",
            "",
            *[f"- **{i.id}** ({i.category or 'uncategorized'}): {i.text}" for i in not_honored],
            "",
            "This is a soft warning - verification status is unchanged.",
        ]
    )
