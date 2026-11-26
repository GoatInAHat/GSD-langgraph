"""UAT files: parse, record, merge (never reset), severity inference.

Port of the rules of ``templates/UAT.md`` and of execute-phase's ``human_needed`` Step A (#5845):
a ``NN-UAT.md`` that already holds a person's recorded results is merged in place and never reset,
overwritten or renamed aside.  Existing tests keep every recorded result, ``source``, ``coverage_id``,
``## Gaps`` and ``## Deferred Follow-Ups``; ``status`` and ``started`` are unchanged; only
human-verification items that are absent (matched by description, case-insensitive, whitespace
collapsed) are appended as the next numbered test with ``result: [pending]``; the ``## Summary``
counts are recomputed from the merged list; when nothing is appended the text is returned unchanged,
which tells the caller not to write and not to commit.
"""

from __future__ import annotations

import contextlib
import re
from typing import Any

from pydantic import BaseModel, Field

from gsd_langgraph.planning.frontmatter import extract_frontmatter, splice_frontmatter_field

UAT_COMMIT_MESSAGE = "test({phase_num}): persist human verification items as UAT"
RESULT_VALUES = ("pending", "pass", "issue", "skipped", "blocked")
SEVERITIES = ("blocker", "major", "minor", "cosmetic")


class UATTest(BaseModel):
    """One ``### N. Name`` entry."""

    number: int
    name: str
    expected: str = ""
    result: str = "pending"
    reported: str | None = None
    severity: str | None = None
    reason: str | None = None
    blocked_by: str | None = None
    extra: dict[str, str] = Field(default_factory=dict)


class UATDocument(BaseModel):
    """A parsed UAT file."""

    status: str = "testing"
    phase: str | None = None
    source: str | list[str] | None = None
    started: str | None = None
    updated: str | None = None
    tests: list[UATTest] = Field(default_factory=list)
    gaps: list[dict[str, Any]] = Field(default_factory=list)
    summary: dict[str, int] = Field(default_factory=dict)

    def counts(self) -> dict[str, int]:
        """``total``, ``passed``, ``issues``, ``pending``, ``skipped``, ``blocked`` from the tests."""
        return summary_counts(self.tests)


def normalize_description(text: str) -> str:
    """Case-insensitive, whitespace-collapsed form used to match an item to an existing test."""
    return re.sub(r"\s+", " ", text).strip().lower()


def summary_counts(tests: list[UATTest]) -> dict[str, int]:
    """The ``## Summary`` counts of a list of tests."""

    def n(result: str) -> int:
        return sum(1 for t in tests if t.result == result)

    return {
        "total": len(tests),
        "passed": n("pass"),
        "issues": n("issue"),
        "pending": n("pending"),
        "skipped": n("skipped"),
        "blocked": n("blocked"),
    }


def _clean_result(raw: str) -> str:
    value = raw.strip().strip("[]").strip().lower()
    return value if value in RESULT_VALUES else "pending"


def _tests_section(text: str) -> tuple[int, int] | None:
    m = re.search(r"^## Tests[ \t]*$", text, re.M)
    if not m:
        return None
    nxt = re.search(r"^## \S", text[m.end() :], re.M)
    return m.end(), m.end() + nxt.start() if nxt else len(text)


def parse_tests(text: str) -> list[UATTest]:
    """The ``### N. Name`` entries of the ``## Tests`` section."""
    span = _tests_section(text)
    if span is None:
        return []
    section = text[span[0] : span[1]]
    tests: list[UATTest] = []
    blocks = re.split(r"^### ", section, flags=re.M)[1:]
    for block in blocks:
        head, _, rest = block.partition("\n")
        m = re.match(r"^(\d+)\.\s*(.*)$", head.strip())
        if not m:
            continue
        fields: dict[str, str] = {}
        key: str | None = None
        for line in rest.split("\n"):
            km = re.match(r"^([a-z_]+):[ \t]*(.*)$", line)
            if km:
                key = km.group(1)
                fields[key] = km.group(2).strip()
            elif key and line.startswith((" ", "\t")) and line.strip():
                fields[key] = (fields[key] + " " + line.strip()).strip()
        known = {"expected", "result", "reported", "severity", "reason", "blocked_by"}
        tests.append(
            UATTest(
                number=int(m.group(1)),
                name=m.group(2).strip(),
                expected=fields.get("expected", "").lstrip("|").strip(),
                result=_clean_result(fields.get("result", "[pending]")),
                reported=fields.get("reported", "").strip('"') or None,
                severity=fields.get("severity") or None,
                reason=fields.get("reason") or None,
                blocked_by=fields.get("blocked_by") or None,
                extra={k: v for k, v in fields.items() if k not in known},
            )
        )
    return tests


def parse_gaps(text: str) -> list[dict[str, Any]]:
    """The YAML list under ``## Gaps`` (``truth``, ``status``, ``reason``, ``severity``, ``test``, ``root_cause`` ...)."""
    import yaml

    m = re.search(r"^## Gaps[ \t]*$", text, re.M)
    if not m:
        return []
    nxt = re.search(r"^## \S", text[m.end() :], re.M)
    body = text[m.end() : m.end() + nxt.start() if nxt else len(text)]
    body = re.sub(r"<!--[\s\S]*?-->", "", body).strip()
    if not body:
        return []
    try:
        parsed = yaml.load(body, Loader=yaml.BaseLoader)
    except yaml.YAMLError:
        return []
    return [g for g in parsed if isinstance(g, dict)] if isinstance(parsed, list) else []


def parse_uat(text: str) -> UATDocument:
    """Parse a UAT file."""
    fm = extract_frontmatter(text)
    summary: dict[str, int] = {}
    m = re.search(r"^## Summary[ \t]*$([\s\S]*?)(?=^## |\Z)", text, re.M)
    if m:
        for km in re.finditer(r"^([a-z]+):[ \t]*(\d+)", m.group(1), re.M):
            summary[km.group(1)] = int(km.group(2))
    return UATDocument(
        status=str(fm.get("status", "testing")),
        phase=fm.get("phase") if isinstance(fm.get("phase"), str) else None,
        source=fm.get("source") if isinstance(fm.get("source"), (str, list)) else None,
        started=fm.get("started") if isinstance(fm.get("started"), str) else None,
        updated=fm.get("updated") if isinstance(fm.get("updated"), str) else None,
        tests=parse_tests(text),
        gaps=parse_gaps(text),
        summary=summary,
    )


def _render_summary(counts: dict[str, int]) -> str:
    return "\n".join(
        f"{k}: {counts[k]}" for k in ("total", "passed", "issues", "pending", "skipped", "blocked")
    )


def recompute_summary(text: str) -> str:
    """Rewrite the ``## Summary`` counts from the tests (a ``blocked`` line is added when it was absent)."""
    counts = summary_counts(parse_tests(text))
    m = re.search(r"^## Summary[ \t]*\n([\s\S]*?)(?=^## |\Z)", text, re.M)
    if not m:
        return text
    return text[: m.start(1)] + "\n" + _render_summary(counts) + "\n\n" + text[m.end(1) :]


def render_new_uat(*, phase_label: str, source: str, items: list[dict[str, str]], now: str) -> str:
    """A UAT file for ``human_verification`` items when none exists (``status: testing``, all tests ``[pending]``)."""
    first = items[0] if items else {"description": "", "expected": ""}
    tests = "\n\n".join(
        f"### {i}. {it['description']}\nexpected: {it['expected']}\nresult: [pending]"
        for i, it in enumerate(items, 1)
    )
    return (
        f"---\nstatus: testing\nphase: {phase_label}\nsource: [{source}]\nstarted: {now}\nupdated: {now}\n---\n\n"
        f"## Current Test\n\nnumber: 1\nname: {first['description']}\nexpected: |\n  {first['expected']}\nawaiting: user response\n\n"
        f"## Tests\n\n{tests}\n\n## Summary\n\ntotal: {len(items)}\npassed: 0\nissues: 0\npending: {len(items)}\nskipped: 0\nblocked: 0\n\n## Gaps\n"
    )


def merge_human_items(
    existing: str | None, items: list[dict[str, str]], *, phase_label: str, source: str, now: str
) -> tuple[str, bool]:
    """Merge-or-create a UAT file for ``human_verification`` items.  Returns ``(text, changed)``.

    ``items`` are ``{"description", "expected"}``.  With no existing file the template is created.
    With one, nothing recorded is touched; absent items are appended as pending tests, the Summary is
    recomputed and ``updated`` is set.  ``changed`` is False (and ``text`` equal to ``existing``) when
    every item is already present: the caller then writes nothing and commits nothing.
    """
    if existing is None:
        return render_new_uat(phase_label=phase_label, source=source, items=items, now=now), True
    tests = parse_tests(existing)
    known = {normalize_description(t.name) for t in tests}
    next_number = max((t.number for t in tests), default=0) + 1
    additions: list[str] = []
    for item in items:
        key = normalize_description(item["description"])
        if key in known:
            continue
        known.add(key)
        additions.append(
            f"### {next_number}. {item['description']}\nexpected: {item['expected']}\nresult: [pending]\n"
        )
        next_number += 1
    if not additions:
        return existing, False
    span = _tests_section(existing)
    block = "\n".join(additions)
    if span is None:
        text = existing.rstrip("\n") + "\n\n## Tests\n\n" + block + "\n"
    else:
        head = existing[: span[1]].rstrip("\n")
        text = head + "\n\n" + block + "\n" + existing[span[1] :]
    text = recompute_summary(text)
    if re.match(r"^---\r?\n", text) and re.search(r"^updated:", text, re.M):
        with contextlib.suppress(ValueError):
            text = splice_frontmatter_field(text, "updated", now)
    return text, True


_BLOCKER = re.compile(
    r"\b(crash(?:es|ed)?|error|exception|fails? completely|unusable|broken|can'?t (?:use|open|start))\b", re.I
)
_MAJOR = re.compile(
    r"\b(doesn'?t work|does not work|nothing happens|wrong|missing|not working|fails?)\b", re.I
)
_COSMETIC = re.compile(r"\b(colou?r|font|spacing|alignment|visual|looks? off|padding|margin|pixel)\b", re.I)
_MINOR = re.compile(r"\b(works but|slow|weird|minor|small issue|slightly)\b", re.I)


def infer_severity(reported: str) -> str:
    """Severity inferred from a person's words (``verify-work``: never asked; default ``major``)."""
    if _BLOCKER.search(reported):
        return "blocker"
    if _COSMETIC.search(reported) and not _MAJOR.search(reported):
        return "cosmetic"
    if _MAJOR.search(reported):
        return "major"
    if _MINOR.search(reported):
        return "minor"
    return "major"


def overall_status(tests: list[UATTest], gaps: list[dict[str, Any]]) -> str:
    """``partial`` while a test is pending, blocked or skipped without a reason; ``diagnosed`` when every gap has a root cause; else ``complete``."""
    for t in tests:
        if t.result in ("pending", "blocked") or (t.result == "skipped" and not t.reason):
            return "partial"
    open_gaps = [g for g in gaps if g.get("status") != "resolved"]
    if open_gaps and all(g.get("root_cause") for g in open_gaps):
        return "diagnosed"
    return "complete"


def uat_phase_warnings(file_name: str, content: str) -> list[str]:
    """The warnings ``phase complete`` raises for a UAT file (pending, blocked, partial, diagnosed gaps)."""
    out = []
    if re.search(r"result: pending", content):
        out.append(f"{file_name}: has pending tests")
    if re.search(r"result: blocked", content):
        out.append(f"{file_name}: has blocked tests")
    if re.search(r"status: partial", content):
        out.append(f"{file_name}: testing incomplete (partial)")
    if re.search(r"status: diagnosed", content):
        out.append(f"{file_name}: has diagnosed gaps")
    return out


def resolve_parent_gaps(text: str, *, now: str) -> tuple[str, list[str], bool]:
    """Close the parent phase's UAT after a decimal gap-closure phase (``close_parent_artifacts``).

    Every ``## Gaps`` entry with ``status: failed`` becomes ``status: resolved``; when none is open any
    longer and the frontmatter ``status`` is ``diagnosed`` it becomes ``resolved`` and ``updated`` is
    set.  Returns ``(new text, debug_session paths of the entries that were resolved, changed)``; the
    caller then resolves those debug sessions (frontmatter ``status: resolved``, moved under
    ``debug/resolved/``) and commits.
    """
    match = re.search(r"^## Gaps[ \t]*$", text, re.M)
    if match is None:
        return text, [], False
    nxt = re.search(r"^## \S", text[match.end() :], re.M)
    end = match.end() + nxt.start() if nxt else len(text)
    section = text[match.end() : end]
    sessions: list[str] = []
    lines = section.split("\n")
    entry_failed = False
    for i, line in enumerate(lines):
        if re.match(r"^-[ \t]+\S", line):
            entry_failed = False
        status = re.match(r"^(\s+(?:-\s+)?status:\s*)failed\b(.*)$", line)
        if status:
            lines[i] = f"{status.group(1)}resolved{status.group(2)}"
            entry_failed = True
        session = re.match(r"^\s+debug_session:\s*[\"']?([^\"'\n]+?)[\"']?\s*$", line)
        if session and session.group(1) and entry_failed:
            sessions.append(session.group(1))
    new_section = "\n".join(lines)
    changed = new_section != section
    new_text = text[: match.end()] + new_section + text[end:]
    still_open = re.search(r"^\s+(?:-\s+)?status:\s*failed\b", new_section, re.M) is not None
    if not still_open and re.search(r"^status:\s*diagnosed\s*$", new_text, re.M):
        new_text = re.sub(r"^status:\s*diagnosed\s*$", "status: resolved", new_text, count=1, flags=re.M)
        new_text = re.sub(r"^updated:.*$", f"updated: {now}", new_text, count=1, flags=re.M)
        changed = True
    return new_text, sessions, changed
