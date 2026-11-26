#!/usr/bin/env python3
"""Inventory the ``gsd-tools`` call forms in upstream's text, or in the generated prompt data.

Upstream's prompts call the deterministic CLI as ``gsd_run …``, ``gsd-tools …`` and
``node …/gsd-tools.cjs …`` (often ``gsd_run query <verb> …``).  The port reimplements every verb a
carried text calls; this script lists them so that each one is decided.

Usage::

    python tools/verb_inventory.py                 # write upstream/VERBS.tsv from every prompt-bearing inventoried file
    python tools/verb_inventory.py --generated     # print the verbs called by src/gsd_langgraph/prompts/data

``VERBS.tsv`` columns: ``verb`` (with its sub-verb when the verb takes one), ``form`` (``gsd_run``,
``gsd-tools`` or ``node``), ``query`` (whether the call went through ``query``), ``flags`` (the
``--flags`` on the line), ``known`` (whether the verb appears as a literal in upstream's CLI
sources, a hint for prose false positives), ``file``, ``line`` and ``span`` (the call as written,
up to the first shell operator).  Code files are not scanned: their mentions are not calls a
model makes.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = ROOT / "upstream"
INVENTORY = UPSTREAM / "INVENTORY.tsv"
VERBS = UPSTREAM / "VERBS.tsv"
DATA = ROOT / "src" / "gsd_langgraph" / "prompts" / "data"

TEXT_SUFFIXES = frozenset({".md", ".json", ".toml", ".yaml", ".yml", ".sh", ".txt", ".tmpl"})
CLI_SOURCES = ("gsd-core/gsd-core/bin/gsd-tools.cjs",)

_CALL_RE = re.compile(
    r"(?P<form>\bgsd_run\b|\bgsd-tools(?:\.cjs)?\b(?!\.)|\bnode\s+\S*gsd-tools\.cjs)"
    r"(?P<rest>[^\n`|;&)]*)"
)
_VERB_RE = re.compile(r"^[a-z][a-z0-9]*(?:[.-][a-z0-9]+)*$")
_SUBVERB_RE = re.compile(r"^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$")
_FLAG_RE = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]*")
# Words that follow "gsd-tools"/"gsd_run" in prose rather than in a call.
_PROSE = frozenset(
    "a an and are as at be binary by call called calls can cli command commands could detection does exists fails for from into layer maps present resolves shell through "
    "has helper if in invocation invocations is it its launcher must no not of on or output path preamble resolver "
    "returns runs shim should snippet that the then this to under uses via was when which will with would".split()
)
# Verbs whose next word is a sub-verb, as upstream's dispatch has them.
_SUBVERB_PARENTS = frozenset(
    {
        "agent",
        "assumption-delta",
        "audit",
        "check",
        "commit-docs-guard",
        "config",
        "drift-guard",
        "effort",
        "eval",
        "frontmatter",
        "graphify",
        "init",
        "intel",
        "learnings",
        "loop",
        "milestone",
        "package-legitimacy",
        "phase",
        "phases",
        "plan",
        "planning",
        "quick-batch",
        "refactor-trigger",
        "requirements",
        "research-store",
        "review-lane",
        "roadmap",
        "state",
        "task",
        "template",
        "todo",
        "uat",
        "user-story",
        "validate",
        "verification",
        "verify",
        "workstream",
        "worktree",
        "capability",
    }
)


@dataclass(frozen=True)
class Call:
    """One call form found in a text."""

    verb: str
    form: str
    query: bool
    flags: tuple[str, ...]
    file: str
    line: int
    span: str


def calls_in_text(text: str, file: str = "") -> Iterator[Call]:
    """Every ``gsd-tools`` call form in ``text``."""
    for number, line in enumerate(text.splitlines(), start=1):
        for match in _CALL_RE.finditer(line):
            form_raw = match.group("form")
            form = (
                "node"
                if form_raw.startswith("node")
                else ("gsd_run" if form_raw == "gsd_run" else "gsd-tools")
            )
            rest = match.group("rest")
            tokens = rest.split()
            query = False
            if tokens and tokens[0] == "query":
                query = True
                tokens = tokens[1:]
            if not tokens:
                continue
            verb = tokens[0].strip("\"'`,.:")
            if not _VERB_RE.match(verb) or verb in _PROSE:
                continue
            if len(tokens) > 1 and verb in _SUBVERB_PARENTS:
                sub = tokens[1].strip("\"'`,.:")
                if _SUBVERB_RE.match(sub) and not sub.startswith("-"):
                    verb = f"{verb} {sub}"
            flags = tuple(dict.fromkeys(_FLAG_RE.findall(rest)))
            span = (form_raw + rest).strip()
            yield Call(verb, form, query, flags, file, number, span[:200])


def _known_verbs() -> str:
    texts = []
    for rel in CLI_SOURCES:
        path = UPSTREAM / rel
        if path.is_file():
            texts.append(path.read_text(encoding="utf-8", errors="replace"))
    for path in sorted((UPSTREAM / "gsd-core" / "src").glob("*command-router*.cts")):
        texts.append(path.read_text(encoding="utf-8", errors="replace"))
    for path in [
        UPSTREAM / "gsd-core" / "src" / "cli-surface.cts",
        UPSTREAM / "gsd-core" / "src" / "command-routing-hub.cts",
    ]:
        if path.is_file():
            texts.append(path.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(texts)


def _is_known(verb: str, corpus: str) -> bool:
    head = verb.split(" ")[0]
    candidates = {head, head.split(".")[0], verb.replace(" ", "."), verb.split(" ")[-1]}
    return any(f"'{c}'" in corpus or f'"{c}"' in corpus for c in candidates)


def inventory_files() -> list[str]:
    """Prompt-bearing inventoried files (``repo/path``), from ``upstream/INVENTORY.tsv``."""
    rows = INVENTORY.read_text(encoding="utf-8").splitlines()[1:]
    out = []
    for row in rows:
        repo, path = row.split("\t")[:2]
        if Path(path).suffix in TEXT_SUFFIXES:
            out.append(f"{repo}/{path}")
    return out


def scan_upstream() -> list[Call]:
    """Every call form in the prompt-bearing inventoried files."""
    calls: list[Call] = []
    for rel in inventory_files():
        text = (UPSTREAM / rel).read_text(encoding="utf-8", errors="replace")
        calls.extend(calls_in_text(text, rel))
    return calls


def scan_generated(data: Path = DATA) -> list[Call]:
    """Every call form in the generated prompt data."""
    calls: list[Call] = []
    if data.is_dir():
        for path in sorted(data.rglob("*")):
            if path.is_file() and path.suffix in TEXT_SUFFIXES:
                calls.extend(
                    calls_in_text(path.read_text(encoding="utf-8"), path.relative_to(data).as_posix())
                )
    return calls


def write_tsv(calls: list[Call]) -> int:
    corpus = _known_verbs()
    header = "verb\tform\tquery\tflags\tknown\tfile\tline\tspan"
    lines = [header]
    for c in sorted(calls, key=lambda c: (c.verb, c.file, c.line)):
        span = c.span.replace("\t", " ")
        known = "yes" if _is_known(c.verb, corpus) else "no"
        lines.append(
            f"{c.verb}\t{c.form}\t{'yes' if c.query else 'no'}\t{' '.join(c.flags)}\t{known}\t{c.file}\t{c.line}\t{span}"
        )
    VERBS.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines) - 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inventory gsd-tools call forms")
    parser.add_argument(
        "--generated", action="store_true", help="print the verbs called by the generated data"
    )
    args = parser.parse_args(argv)
    if args.generated:
        verbs = sorted({c.verb for c in scan_generated()})
        print("\n".join(verbs))
        return 0
    calls = scan_upstream()
    count = write_tsv(calls)
    distinct = len({c.verb for c in calls})
    print(
        f"wrote {count} call forms ({distinct} distinct verbs) to {VERBS.relative_to(ROOT)}", file=sys.stderr
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
