"""Learnings: parsing a project's LEARNINGS.md into records (port of upstream ``learnings``).

Upstream copies a phase's ``*-LEARNINGS.md`` (or ``.planning/LEARNINGS.md``) into a global store of one
JSON file per learning, deduplicated by a content hash of the text and its project.  This package keeps
no store of its own: :func:`parse_learnings` returns the records (and :func:`copy_learnings` those not
already known by hash), and the caller persists them wherever it keeps knowledge, for example in the
LangGraph ``store`` it passes to ``compile``.
"""

from __future__ import annotations

import hashlib
import re
import secrets
import time
from collections.abc import Iterable
from datetime import UTC, datetime

from pydantic import BaseModel, Field

from gsd_langgraph.planning.tree import PlanningTree


class LearningRecord(BaseModel):
    """One learning."""

    id: str
    source_project: str
    date: str
    context: str = ""
    learning: str
    tags: list[str] = Field(default_factory=list)
    content_hash: str


def content_hash(learning: str, source_project: str) -> str:
    """SHA-256 of ``learning + "\\n" + source_project``."""
    return hashlib.sha256(f"{learning}\n{source_project}".encode()).hexdigest()


def generate_id() -> str:
    """``<base36 ms>-<8 hex>``, the id shape the store accepts (``^[a-z0-9]+-[a-f0-9]+$``)."""
    ms = int(time.time() * 1000)
    digits = "0123456789abcdefghijklmnopqrstuvwxyz"
    n, out = ms, ""
    while n:
        n, r = divmod(n, 36)
        out = digits[r] + out
    return f"{out or '0'}-{secrets.token_hex(4)}"


def is_valid_learning_id(value: str) -> bool:
    """True for an id of the shape :func:`generate_id` returns."""
    return re.fullmatch(r"[a-z0-9]+-[a-f0-9]+", value) is not None


def parse_learnings(
    content: str, source_project: str, *, now: datetime | None = None
) -> list[LearningRecord]:
    """The learnings of a LEARNINGS.md: each ``## Category`` is one learning, or one per ``### Item`` when it has item headings.

    Tags are the category's first word and the words of the title longer than two characters.
    """
    stamp = (now or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    records: list[LearningRecord] = []

    def one(title: str, body: str, extra: list[str]) -> None:
        tags = list(dict.fromkeys([*extra, *[w for w in title.lower().split() if len(w) > 2]]))
        records.append(
            LearningRecord(
                id=generate_id(),
                source_project=source_project,
                date=stamp,
                context=title,
                learning=body,
                tags=tags,
                content_hash=content_hash(body, source_project),
            )
        )

    for section in re.split(r"^## ", content, flags=re.M)[1:]:
        lines = section.strip().split("\n")
        category = lines[0].strip()
        body = "\n".join(lines[1:]).strip()
        if not body:
            continue
        cat_tag = (category.lower().split() or [""])[0]
        tags = [cat_tag] if cat_tag else []
        if not re.search(r"^### ", body, re.M):
            one(category, body, tags)
            continue
        for item in (s.strip() for s in re.split(r"^### ", body, flags=re.M)):
            if not item:
                continue
            item_lines = item.split("\n")
            title = item_lines[0].strip()
            item_body = "\n".join(item_lines[1:]).strip()
            if item_body or title:
                one(title, item_body or title, tags)
    return records


def copy_learnings(
    records: Iterable[LearningRecord], known_hashes: Iterable[str]
) -> tuple[list[LearningRecord], int]:
    """``(records to store, skipped)``: those whose content hash is not yet known (and not repeated in ``records``)."""
    known = set(known_hashes)
    created: list[LearningRecord] = []
    skipped = 0
    for r in records:
        if r.content_hash in known:
            skipped += 1
        else:
            known.add(r.content_hash)
            created.append(r)
    return created, skipped


async def resolve_learnings_source(tree: PlanningTree) -> str | None:
    """The newest phase ``*-LEARNINGS.md`` (by path order of the last phase that has one), else ``.planning/LEARNINGS.md``."""
    best: str | None = None
    for name in await tree.subdirs(tree.phases):
        for f in await tree.files(f"{tree.phases}/{name}"):
            if re.search(r"-LEARNINGS\.md$", f, re.I):
                best = f"{tree.phases}/{name}/{f}"
    if best is not None:
        return best
    root = tree.path("LEARNINGS.md")
    return root if await tree.exists(root) else None
