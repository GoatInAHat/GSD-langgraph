"""Drift detection: codebase structure, context artifacts and schema.

Ports of upstream ``drift`` (structural drift against ``.planning/codebase/STRUCTURE.md``, #2003),
``gate-context-drift`` (artifacts older than CONTEXT.md) and ``schema-detect`` (a schema file changed
with no database push executed).  The functions here are pure; the gates of :mod:`gates` read the
workspace and git and wrap them.
"""

from __future__ import annotations

import posixpath
import re
from typing import Any

from pydantic import BaseModel, Field

from gsd_langgraph.planning.frontmatter import extract_frontmatter

DRIFT_CATEGORIES = ("new_dir", "barrel", "migration", "route", "modified", "deleted")
_CATEGORY_PRIORITY = {"new_dir": 0, "barrel": 1, "route": 2, "migration": 3, "modified": 4, "deleted": 5}
_BARREL = re.compile(r"^(packages|apps)/[^/]+/src/index\.(ts|tsx|js|mjs|cjs)$")
_MIGRATIONS = [
    re.compile(p)
    for p in (
        r"^supabase/migrations/.+\.sql$",
        r"^prisma/migrations/.+",
        r"^drizzle/meta/.+",
        r"^drizzle/migrations/.+",
        r"^src/migrations/.+\.(ts|js|sql)$",
        r"^db/migrations/.+\.(sql|ts|js)$",
        r"^migrations/.+\.(sql|ts|js)$",
    )
]
_ROUTES = [
    re.compile(p)
    for p in (
        r"^(apps|packages)/[^/]+/src/routes/.+\.(ts|tsx|js|jsx|mjs|cjs)$",
        r"^src/routes/.+\.(ts|tsx|js|jsx|mjs|cjs)$",
        r"^src/api/.+\.(ts|tsx|js|jsx|mjs|cjs)$",
        r"^(apps|packages)/[^/]+/src/api/.+\.(ts|tsx|js|jsx|mjs|cjs)$",
    )
]
_SAFE_PATH = re.compile(r"^(?!.*\.\.)(?:[A-Za-z0-9_.][A-Za-z0-9_.\-]*)(?:/[A-Za-z0-9_.][A-Za-z0-9_.\-]*)*$")
_DISPLAY_UNSAFE = re.compile("[\u0000-\u001f\u007f-\u009f؜​-‏  ‪-‮⁠⁦-⁩﻿]")
_BEFORE = re.compile(r"[A-Za-z0-9_.-]")
_AFTER = re.compile(r"[A-Za-z0-9_-]")
REQUIRED_CODEBASE_MAP_FILES = (
    "STACK.md",
    "ARCHITECTURE.md",
    "STRUCTURE.md",
    "CONVENTIONS.md",
    "TESTING.md",
    "INTEGRATIONS.md",
    "CONCERNS.md",
)


def posix_normalize(p: str) -> str:
    """Forward slashes, no leading ``./``."""
    return re.sub(r"^\./", "", p.replace("\\", "/"))


def classify_file(file: object) -> str | None:
    """``migration``, ``route`` or ``barrel`` for a file of that structural kind, else ``None``."""
    if not isinstance(file, str) or not file:
        return None
    norm = posix_normalize(file)
    if any(r.match(norm) for r in _MIGRATIONS):
        return "migration"
    if any(r.match(norm) for r in _ROUTES):
        return "route"
    if _BARREL.match(norm):
        return "barrel"
    return None


def occurs_at_boundary(corpus: str, needle: str) -> bool:
    """Whether ``needle`` occurs in ``corpus`` not inside a longer path component."""
    if not needle:
        return False
    start = 0
    while True:
        at = corpus.find(needle, start)
        if at == -1:
            return False
        end = at + len(needle)
        if (at == 0 or not _BEFORE.match(corpus[at - 1])) and (
            end >= len(corpus) or not _AFTER.match(corpus[end])
        ):
            return True
        start = at + 1


def is_path_mapped(file: str, corpus: str) -> bool:
    """Whether a directory prefix of ``file`` (or the file's top-level name) appears in the mapped documents."""
    parts = posix_normalize(file).split("/")
    for i in range(len(parts) - 1, 0, -1):
        prefix = parts[:i]
        if any(p == "" for p in prefix):
            continue
        if occurs_at_boundary(corpus, "/".join(prefix)):
            return True
    return (
        len(parts) == 1
        and bool(parts[0])
        and (occurs_at_boundary(corpus, parts[0] + "/") or ("`" + parts[0] + "`") in corpus)
    )


def display_safe_path(p: str, max_units: int = 200) -> str:
    """A path with control and bidi characters escaped and the length capped."""
    pieces = [f"\\u{ord(ch):04x}" if _DISPLAY_UNSAFE.match(ch) else ch for ch in str(p)]
    if sum(len(x) for x in pieces) <= max_units:
        return "".join(pieces)
    out = ""
    for piece in pieces:
        if len(out) + len(piece) > max_units - 1:
            break
        out += piece
    return out + "…"


def sanitize_paths(paths: object) -> list[str]:
    """Paths safe to hand to a mapper: relative, plain characters, no ``..`` or ``.`` components."""
    if not isinstance(paths, list):
        return []
    out = []
    for p in paths:
        if isinstance(p, str) and not p.startswith("/") and _SAFE_PATH.match(p) and "." not in p.split("/"):
            out.append(p)
    return out


def choose_affected_paths(paths: list[str]) -> list[str]:
    """The top-level directory (two levels under ``apps`` / ``packages``) of each path, sorted."""
    out: set[str] = set()
    for raw in paths:
        parts = posix_normalize(raw).split("/")
        top = parts[0] if parts else ""
        if not top:
            continue
        out.add(f"{top}/{parts[1]}" if top in ("apps", "packages") and len(parts) >= 2 else top)
    return sorted(out)


class DriftElement(BaseModel):
    """One structural change."""

    category: str
    path: str


class DriftResult(BaseModel):
    """What :func:`detect_drift` found."""

    skipped: bool = False
    reason: str | None = None
    elements: list[DriftElement] = Field(default_factory=list)
    action_required: bool = False
    directive: str = "none"
    spawn_mapper: bool = False
    affected_paths: list[str] = Field(default_factory=list)
    withheld_paths: list[str] = Field(default_factory=list)
    threshold: int = 3
    action: str = "warn"
    message: str = ""
    counts: dict[str, int] = Field(default_factory=dict)


_LABELS = {
    "new_dir": "New directories",
    "barrel": "New barrel exports",
    "migration": "New migrations",
    "route": "New route modules",
    "modified": "Modified files in mapped directories",
    "deleted": "Deleted files in mapped directories",
}


def _build_message(elements: list[DriftElement], affected: list[str], withheld: int, action: str) -> str:
    listable = set(sanitize_paths([e.path for e in elements]))
    by_cat: dict[str, list[str]] = {}
    for e in elements:
        if e.path in listable:
            by_cat.setdefault(e.category, []).append(e.path)
    lines = [f"Codebase drift detected: {len(elements)} structural element(s) since last mapping.", ""]
    for cat in DRIFT_CATEGORIES:
        if cat in by_cat:
            lines.append(f"{_LABELS[cat]}:")
            lines.extend(f"  - {p}" for p in by_cat[cat])
    lines.append("")
    if withheld > 0:
        lines.append(
            f"{withheld} path(s) withheld: not passed to the mapper or listed (absolute, traversal, whitespace, non-ASCII or shell-metacharacter characters)"
        )
    if affected and action == "auto-remap":
        lines.append(f"Auto-remap scheduled for paths: {', '.join(affected)}")
    elif affected:
        lines.append(f"Run /gsd-map-codebase --paths {','.join(affected)} to refresh planning context.")
    return "\n".join(lines)


def detect_drift(
    *,
    added_files: list[str],
    modified_files: list[str],
    deleted_files: list[str],
    documents: dict[str, str] | None,
    threshold: int = 3,
    action: str = "warn",
) -> DriftResult:
    """Structural drift since the codebase was mapped.

    ``STRUCTURE.md`` must be among ``documents`` (else ``skipped``).  An added file is drift when it is
    a migration, route or barrel, or lies in no mapped directory (``new_dir``); a modified or deleted
    file counts only inside a mapped directory.  The result requires action when at least
    ``threshold`` elements are found.
    """
    th = threshold if isinstance(threshold, int) and threshold >= 1 else 3
    act = "auto-remap" if action == "auto-remap" else "warn"
    docs = documents or {}
    structure = docs.get("STRUCTURE.md")
    if structure is None:
        return DriftResult(skipped=True, reason="missing-structure-md", threshold=th, action=act)
    corpus = "\n".join(d for d in docs.values() if isinstance(d, str))
    seen: dict[str, str] = {}

    def count(file: str, category: str) -> None:
        prior = seen.get(file)
        if prior and _CATEGORY_PRIORITY[prior] >= _CATEGORY_PRIORITY[category]:
            return
        seen[file] = category

    for raw in added_files:
        file = posix_normalize(raw)
        category = classify_file(file)
        if category is None:
            if is_path_mapped(file, corpus):
                continue
            category = "new_dir"
        count(file, category)
    for raws, cat in ((modified_files, "modified"), (deleted_files, "deleted")):
        for raw in raws:
            file = posix_normalize(raw)
            if file and is_path_mapped(file, corpus):
                count(file, cat)
    elements = sorted(
        (DriftElement(category=c, path=p) for p, c in seen.items()), key=lambda e: (e.category, e.path)
    )
    required = len(elements) >= th
    result = DriftResult(
        elements=elements,
        action_required=required,
        threshold=th,
        action=act,
        counts={"added": len(added_files), "modified": len(modified_files), "deleted": len(deleted_files)},
    )
    if required:
        element_paths = [e.path for e in elements]
        chosen = choose_affected_paths(element_paths)
        affected = sanitize_paths(chosen)
        kept = set(sanitize_paths(element_paths)) | set(affected)
        withheld = sorted({p for p in [*element_paths, *chosen] if p not in kept})
        result.directive = act
        result.affected_paths = affected
        result.withheld_paths = withheld
        result.spawn_mapper = act == "auto-remap" and bool(affected)
        result.message = _build_message(elements, affected, len(withheld), act)
    return result


def read_mapped_commit(structure_text: str | None) -> str | None:
    """The ``last_mapped_commit`` stamp of STRUCTURE.md's frontmatter."""
    if not structure_text:
        return None
    sha = extract_frontmatter(structure_text).get("last_mapped_commit")
    return sha if isinstance(sha, str) and sha else None


def write_mapped_commit(structure_text: str, commit_sha: str, iso_date: str | None = None) -> str:
    """STRUCTURE.md with ``last_mapped_commit`` (and ``last_mapped_at``) stamped into its frontmatter."""
    from gsd_langgraph.planning.frontmatter import frontmatter_block, splice_frontmatter_field

    text = structure_text
    if frontmatter_block(text) is None:
        text = "---\nlast_mapped_commit: placeholder\n---\n" + text
    text = splice_frontmatter_field(text, "last_mapped_commit", commit_sha)
    if iso_date:
        text = splice_frontmatter_field(text, "last_mapped_at", iso_date)
    return text


# -- context drift ---------------------------------------------------------------------------


def compute_context_drift(context_effective: float, entries: list[tuple[str, float]]) -> list[str]:
    """The artifacts whose effective time is older than CONTEXT.md's: derived from a premise that has since changed."""
    return [f for f, t in entries if t < context_effective]


def build_context_drift_message(stale: list[str], phase_arg: str) -> str:
    """The remedy text of the context-drift gate."""
    parts = [f"CONTEXT.md decisions are newer than: {', '.join(stale)}."]
    if any(f.endswith("-RESEARCH.md") for f in stale):
        parts.append(f"Regenerate research: /gsd-plan-phase {phase_arg} --research.")
    if any(f.endswith("-PATTERNS.md") for f in stale):
        parts.append("Regenerate patterns: delete the PATTERNS.md file, then re-run /gsd-plan-phase.")
    if any(f.endswith("-VALIDATION.md") or f.endswith("-SPEC.md") or f == "SPEC.md" for f in stale):
        parts.append(
            "Regenerate or manually reconcile VALIDATION.md / SPEC.md against the current decisions."
        )
    parts.append(
        "Do not hand-inject the newer decisions into a prompt as a substitute for regenerating — that carries the staleness forward."
    )
    return " ".join(parts)


# -- schema drift ----------------------------------------------------------------------------

SCHEMA_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^src/collections/.*\.ts$"), "payload"),
    (re.compile(r"^src/globals/.*\.ts$"), "payload"),
    (re.compile(r"^prisma/schema\.prisma$"), "prisma"),
    (re.compile(r"^prisma/schema/.*\.prisma$"), "prisma"),
    (re.compile(r"^drizzle/schema\.ts$"), "drizzle"),
    (re.compile(r"^src/db/schema\.ts$"), "drizzle"),
    (re.compile(r"^drizzle/.*\.ts$"), "drizzle"),
    (re.compile(r"^supabase/migrations/.*\.sql$"), "supabase"),
    (re.compile(r"^src/entities/.*\.ts$"), "typeorm"),
    (re.compile(r"^src/migrations/.*\.ts$"), "typeorm"),
]
ORM_INFO: dict[str, dict[str, Any]] = {
    "payload": {
        "push_command": "npx payload migrate",
        "env_hint": "CI=true PAYLOAD_MIGRATING=true npx payload migrate",
        "evidence": [re.compile(r"payload\s+migrate", re.I), re.compile(r"PAYLOAD_MIGRATING")],
    },
    "prisma": {
        "push_command": "npx prisma db push",
        "env_hint": "npx prisma db push --accept-data-loss (if destructive changes are intended)",
        "evidence": [
            re.compile(r"prisma\s+db\s+push", re.I),
            re.compile(r"prisma\s+migrate\s+deploy", re.I),
            re.compile(r"prisma\s+migrate\s+dev", re.I),
        ],
    },
    "drizzle": {
        "push_command": "npx drizzle-kit push",
        "env_hint": "npx drizzle-kit push",
        "evidence": [re.compile(r"drizzle-kit\s+push", re.I), re.compile(r"drizzle-kit\s+migrate", re.I)],
    },
    "supabase": {
        "push_command": "supabase db push",
        "env_hint": "supabase db push",
        "evidence": [
            re.compile(r"supabase\s+db\s+push", re.I),
            re.compile(r"supabase\s+migration\s+up", re.I),
        ],
    },
    "typeorm": {
        "push_command": "npx typeorm migration:run",
        "env_hint": "npx typeorm migration:run -d src/data-source.ts",
        "evidence": [
            re.compile(r"typeorm\s+migration:run", re.I),
            re.compile(r"typeorm\s+schema:sync", re.I),
        ],
    },
}


def detect_schema_files(files: list[str]) -> tuple[list[str], list[str]]:
    """``(matching files, ORMs)`` among changed files."""
    matches: list[str] = []
    orms: list[str] = []
    for raw in files:
        norm = posix_normalize(raw)
        for pattern, orm in SCHEMA_PATTERNS:
            if pattern.match(norm):
                matches.append(raw)
                if orm not in orms:
                    orms.append(orm)
                break
    return matches, orms


class SchemaDriftResult(BaseModel):
    """Whether schema files changed with no database push in the execution log."""

    drift_detected: bool = False
    blocking: bool = False
    skipped: bool = False
    schema_files: list[str] = Field(default_factory=list)
    orms: list[str] = Field(default_factory=list)
    unpushed_orms: list[str] = Field(default_factory=list)
    message: str = ""


def check_schema_drift(
    changed_files: list[str], execution_log: str, *, skip_check: bool = False
) -> SchemaDriftResult:
    """Schema drift: an ORM's schema files changed and no push command appears in the execution log."""
    matches, orms = detect_schema_files(changed_files)
    if not matches:
        return SchemaDriftResult()
    unpushed = [
        o for o in orms if o in ORM_INFO and not any(p.search(execution_log) for p in ORM_INFO[o]["evidence"])
    ]
    if not unpushed:
        return SchemaDriftResult(schema_files=matches, orms=orms)
    commands = "\n".join(f"  {o}: {ORM_INFO[o]['env_hint'] or ORM_INFO[o]['push_command']}" for o in unpushed)
    message = "\n".join(
        [
            "Schema drift detected: schema-relevant files changed but no database push was executed.",
            "",
            f"Schema files changed: {', '.join(matches)}",
            f"ORMs requiring push: {', '.join(unpushed)}",
            "",
            "Required push commands:",
            commands,
            "",
            "Run the appropriate push command, or set GSD_SKIP_SCHEMA_CHECK=true to bypass this gate.",
        ]
    )
    if skip_check:
        return SchemaDriftResult(
            drift_detected=True,
            skipped=True,
            schema_files=matches,
            orms=orms,
            unpushed_orms=unpushed,
            message="Schema drift detected but check was skipped (GSD_SKIP_SCHEMA_CHECK=true).",
        )
    return SchemaDriftResult(
        drift_detected=True,
        blocking=True,
        schema_files=matches,
        orms=orms,
        unpushed_orms=unpushed,
        message=message,
    )


_ = posixpath
