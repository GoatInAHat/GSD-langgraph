#!/usr/bin/env python3
"""Copy the inventoried upstream files into ``upstream/`` and write ``upstream/INVENTORY.tsv``.

The port reads its prompts from verbatim copies of two upstream repositories at pinned
commits.  This script selects the files that the port inventories (every prompt-bearing
file and the code files from which text is extracted), copies them byte for byte from local
checkouts, and records each file's size, line count and sha256.

Usage::

    python tools/fetch_upstream.py --core PATH_TO_GSD_CORE --pi PATH_TO_GSD_PI   # copy and write
    python tools/fetch_upstream.py --check                                       # verify upstream/

Both checkouts must be at the pinned commits (checked with ``git rev-parse HEAD``).  Only files
tracked by git at that commit are taken.  ``--check`` needs no checkout: it recomputes the sha256
of every file under ``upstream/`` and compares it with the inventory.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = ROOT / "upstream"
INVENTORY = UPSTREAM / "INVENTORY.tsv"

PINS = {
    "gsd-core": "d668c307be153e86f63e1eb23366094a648d8854",
    "gsd-pi": "b5fec6ed4d8cdd91defabed3d02a03959d15c484",
}

PIX = "src/resources/extensions/gsd"


@dataclass(frozen=True)
class Block:
    """A named set of upstream paths, selected by glob patterns over tracked files."""

    repo: str
    name: str
    patterns: tuple[str, ...]


# The inventory.  Every block of the design's prompt table is here, followed by the code
# files from which model-facing text is extracted (X1) and the code files whose data or
# logic the core package ports (C).  ``*`` does not cross a ``/``; ``**`` does.
BLOCKS: tuple[Block, ...] = (
    Block("gsd-core", "licence", ("LICENSE",)),
    Block("gsd-core", "agents", ("agents/**",)),
    Block("gsd-core", "commands", ("commands/gsd/**",)),
    Block("gsd-core", "workflows", ("gsd-core/workflows/**",)),
    Block("gsd-core", "references", ("gsd-core/references/**",)),
    Block("gsd-core", "templates", ("gsd-core/templates/**",)),
    Block("gsd-core", "contexts", ("gsd-core/contexts/**",)),
    Block("gsd-core", "capabilities", ("capabilities/**",)),
    Block("gsd-core", "skills", ("skills/**",)),
    Block("gsd-core", "hooks", ("hooks/**",)),
    Block("gsd-core", "code", ("src/*.cts",)),
    Block(
        "gsd-core",
        "code",
        (
            "gsd-core/bin/gsd-tools.cjs",
            "gsd-core/bin/shared/config-defaults.manifest.json",
            "gsd-core/bin/shared/config-schema.manifest.json",
            "gsd-core/bin/shared/model-catalog.json",
            "gsd-core/bin/lib/loop-host-contract.cjs",
        ),
    ),
    Block("gsd-pi", "licence", ("LICENSE",)),
    Block("gsd-pi", "pi-prompts", (f"{PIX}/prompts/**",)),
    Block("gsd-pi", "pi-templates", (f"{PIX}/templates/**",)),
    Block("gsd-pi", "pi-agents", ("src/resources/agents/**",)),
    Block("gsd-pi", "pi-workflow-templates", (f"{PIX}/workflow-templates/**",)),
    Block(
        "gsd-pi",
        "pi-other",
        ("src/resources/GSD-WORKFLOW.md", f"{PIX}/skills/gsd-headless/**"),
    ),
    Block("gsd-pi", "pi-skills", ("src/resources/skills/**",)),
    Block(
        "gsd-pi",
        "code",
        (
            f"{PIX}/gate-registry.ts",
            f"{PIX}/skill-manifest.ts",
            f"{PIX}/skill-activation.ts",
            f"{PIX}/guided-unit-completion.ts",
            f"{PIX}/tools/*.ts",
            f"{PIX}/bootstrap/db-tools.ts",
            f"{PIX}/commands-extract-learnings.ts",
            f"{PIX}/prompt-loader.ts",
            f"{PIX}/skill-discovery.ts",
            "packages/pi-coding-agent/src/core/skills.ts",
            "packages/pi-coding-agent/src/core/tools/read.ts",
            "packages/pi-coding-agent/src/core/tools/write.ts",
            "packages/pi-coding-agent/src/core/tools/edit.ts",
            "packages/pi-coding-agent/src/core/tools/find.ts",
            "packages/pi-coding-agent/src/core/tools/grep.ts",
            "packages/pi-coding-agent/src/core/tools/bash.ts",
            "packages/pi-coding-agent/src/core/tools/ls.ts",
            "src/resources/extensions/ask-user-questions.ts",
            "src/resources/extensions/shared/question-routing.ts",
            "src/resources/extensions/subagent/index.ts",
        ),
    ),
    # The prompt assembly of the gsd-pi units: every builder and the helpers whose text reaches a model.
    Block(
        "gsd-pi",
        "code",
        (
            f"{PIX}/auto-prompts.ts",
            f"{PIX}/files.ts",
            f"{PIX}/reopen-reason.ts",
            f"{PIX}/work-checkpoint.ts",
            f"{PIX}/phase-anchor.ts",
            f"{PIX}/context-budget.ts",
            f"{PIX}/context-store.ts",
            f"{PIX}/structured-data-formatter.ts",
            f"{PIX}/guided-flow.ts",
            f"{PIX}/question-transport.ts",
            f"{PIX}/unit-context-composer.ts",
            f"{PIX}/workflow-protocol.ts",
            f"{PIX}/vision-ask.ts",
            f"{PIX}/preferences.ts",
            f"{PIX}/bootstrap/system-context.ts",
            f"{PIX}/auto-post-unit.ts",
            f"{PIX}/git-service.ts",
            f"{PIX}/auto/unit-phase.ts",
            f"{PIX}/verification-gate.ts",
            f"{PIX}/auto-verification.ts",
            f"{PIX}/auto/phase-helpers.ts",
            "packages/gsd-agent-core/src/system-prompt.ts",
        ),
    ),
    # The .gsd/ projection of the rows and the closure of the quality gates: the renderers, the
    # formatters whose text they write, and the code that records a closed gate's rationale.
    Block(
        "gsd-pi",
        "code",
        (
            f"{PIX}/markdown-renderer.ts",
            f"{PIX}/workflow-projections.ts",
            f"{PIX}/milestone-summary-projection.ts",
            f"{PIX}/db-writer.ts",
            f"{PIX}/captures.ts",
            f"{PIX}/overrides.ts",
            f"{PIX}/state/derive/from-db.ts",
            f"{PIX}/strip-id-prefix.ts",
            f"{PIX}/requirements-backlog.ts",
            f"{PIX}/quality-gate-closure.ts",
            f"{PIX}/milestone-validation-gates.ts",
        ),
    ),
)


def _glob_match(path: str, pattern: str) -> bool:
    """Match ``path`` against ``pattern`` where ``*`` stays within one segment and ``**`` does not."""
    if pattern.endswith("/**"):
        return path.startswith(pattern[:-2])
    if "*" not in pattern:
        return path == pattern
    head, _, tail = pattern.rpartition("/")
    path_head, _, path_tail = path.rpartition("/")
    return path_head == head and fnmatch.fnmatchcase(path_tail, tail)


def _tracked(checkout: Path) -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(checkout), "ls-files", "-z"], check=True, capture_output=True
    ).stdout.decode()
    return sorted(p for p in out.split("\0") if p)


def _head(checkout: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()


def select(repo: str, tracked: list[str]) -> list[tuple[str, str]]:
    """Return ``(path, block)`` for every tracked file that the inventory selects, in path order."""
    chosen: dict[str, str] = {}
    for block in BLOCKS:
        if block.repo != repo:
            continue
        for path in tracked:
            if path in chosen:
                continue
            if any(_glob_match(path, pat) for pat in block.patterns):
                chosen[path] = block.name
    return sorted(chosen.items())


def describe(data: bytes) -> tuple[int, int, str]:
    """Bytes, lines (newline count, plus one for an unterminated last line) and sha256."""
    lines = data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)
    return len(data), lines, hashlib.sha256(data).hexdigest()


def fetch(core: Path, pi: Path) -> int:
    rows: list[str] = ["repo\tpath\tblock\tbytes\tlines\tsha256"]
    for repo, checkout in (("gsd-core", core), ("gsd-pi", pi)):
        head = _head(checkout)
        if head != PINS[repo]:
            print(f"{repo}: checkout is at {head}, expected {PINS[repo]}", file=sys.stderr)
            return 1
        target_root = UPSTREAM / repo
        if target_root.exists():
            shutil.rmtree(target_root)
        for path, block in select(repo, _tracked(checkout)):
            source = checkout / path
            if source.is_symlink() or not source.is_file():
                continue
            data = source.read_bytes()
            target = target_root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            size, lines, digest = describe(data)
            rows.append(f"{repo}\t{path}\t{block}\t{size}\t{lines}\t{digest}")
    INVENTORY.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"wrote {len(rows) - 1} rows to {INVENTORY.relative_to(ROOT)}")
    return 0


def read_inventory() -> list[dict[str, str]]:
    """Rows of ``upstream/INVENTORY.tsv`` as dicts keyed by the header."""
    lines = INVENTORY.read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    return [dict(zip(header, line.split("\t"), strict=True)) for line in lines[1:] if line]


def check() -> int:
    """Verify that every inventoried file exists with its recorded sha256 and nothing else is there."""
    problems: list[str] = []
    listed: set[str] = set()
    for row in read_inventory():
        rel = f"{row['repo']}/{row['path']}"
        listed.add(rel)
        path = UPSTREAM / rel
        if not path.is_file():
            problems.append(f"missing: {rel}")
            continue
        size, lines, digest = describe(path.read_bytes())
        if digest != row["sha256"] or str(size) != row["bytes"] or str(lines) != row["lines"]:
            problems.append(f"changed: {rel}")
    for repo in PINS:
        for path in sorted((UPSTREAM / repo).rglob("*")):
            if path.is_file() and str(path.relative_to(UPSTREAM)) not in listed:
                problems.append(f"not inventoried: {path.relative_to(UPSTREAM)}")
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--core", type=Path, help="local checkout of open-gsd/gsd-core at the pin")
    parser.add_argument("--pi", type=Path, help="local checkout of open-gsd/gsd-pi at the pin")
    parser.add_argument("--check", action="store_true", help="verify upstream/ against the inventory")
    args = parser.parse_args(argv)
    if args.check:
        return check()
    if not args.core or not args.pi:
        parser.error("--core and --pi are required unless --check is given")
    return fetch(args.core.resolve(), args.pi.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
