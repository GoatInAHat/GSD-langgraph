#!/usr/bin/env python3
"""Generate ``src/gsd_langgraph/prompts/data/`` from ``upstream/`` and the manifests in ``prompts/``.

Every prompt the package sends is produced here from a verbatim upstream file by declared,
mechanical changes.  A manifest (``prompts/<package>.toml``) has three kinds of entry:

``[[file]]`` carries an upstream file (or a span of it) to a target under ``prompts/data/``::

    [[file]]
    source  = "gsd-core/agents/gsd-planner.md"        # under upstream/
    target  = "core/agents/gsd-planner.md"            # under src/gsd_langgraph/prompts/data/
    codes   = ["A1", "R1", "R2"]                      # the codes of section 4.1 that apply
    extract = { from_line = 760, to_line = 958 }      # S2: only this span (optional)
    notes   = "..."                                   # where the design was wrong about the file (optional)

    [[file.change]]                                   # a text change: find occurs exactly `count` times
    code = "T1"; reason = "..."; find = "{phase}"; replace = "{{phase}}"; count = 1

    [[file.change]]                                   # a line change: lines of the upstream file, inclusive
    code = "S1"; reason = "..."; cut = { from_line = 782, to_line = 789 }
    node = "gsd_langgraph.core.plan:assemble_planning_context"   # who now does what was cut
    replace = "..."                                   # optional text put in place of the cut lines

``[[omit]]`` claims an inventoried file that is not carried (``path``, ``code``, ``reason``,
optional ``module``).  ``[[x1]]`` extracts a model-facing string from an upstream code file into a
data file::

    [[x1]]
    target = "core/guards.toml"; key = "write_guard.block"
    source = "gsd-core/hooks/gsd-write-guard.js"; line = 120; end_line = 124
    parts  = ["first literal fragment", "second fragment"]   # each occurs in the span, in order
    reason = "..."

The X1 text is the concatenation of ``parts`` (string concatenation in the source is split into
parts; a ``text`` key may stand for a single part).  With ``join`` (for example ``join = "\n"``)
the parts are joined with it instead: that is how an array of lines that the source joins
(``[...].join("\n")``) is carried as one text.  Line changes are resolved against the
upstream line numbers first, then text changes are applied in order.

Usage::

    python tools/vendor_prompts.py            # write the generated files
    python tools/vendor_prompts.py --check    # regenerate in memory and fail on any difference
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = ROOT / "upstream"
MANIFESTS = ROOT / "prompts"
DATA = ROOT / "src" / "gsd_langgraph" / "prompts" / "data"

FILE_CODES = frozenset({"V", "A1", "K1", "R1", "R2", "T1", "S1", "S2", "P1", "P2", "P3", "P4", "X1", "C"})
CHANGE_CODES = frozenset({"K1", "R1", "R2", "T1", "S1", "S2", "P2"})
OMIT_CODES = frozenset({"C", "O-H", "O-P", "O-X", "O-D"})
HAND_WRITTEN_DIRS = ("glue/",)
HAND_WRITTEN_PARTS = ("/questions/",)


class ManifestError(ValueError):
    """A manifest entry that cannot be applied."""


@dataclass
class Manifest:
    """One parsed manifest file."""

    path: Path
    files: list[dict[str, Any]] = field(default_factory=list)
    omits: list[dict[str, Any]] = field(default_factory=list)
    x1: list[dict[str, Any]] = field(default_factory=list)


def load_manifests(directory: Path = MANIFESTS) -> list[Manifest]:
    """Every ``*.toml`` manifest under ``directory``, sorted by name."""
    out: list[Manifest] = []
    for path in sorted(directory.glob("*.toml")):
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        out.append(
            Manifest(path, list(data.get("file", [])), list(data.get("omit", [])), list(data.get("x1", [])))
        )
    return out


def _where(manifest: Manifest, entry: Mapping[str, Any]) -> str:
    return f"{manifest.path.name}: {entry.get('source') or entry.get('path') or entry.get('key')}"


def _upstream_lines(source: str) -> list[str]:
    path = UPSTREAM / source
    if not path.is_file():
        raise ManifestError(f"upstream file not found: {source}")
    return path.read_text(encoding="utf-8").splitlines(keepends=True)


def apply_file(entry: Mapping[str, Any], *, where: str = "") -> str:
    """The generated text of one ``[[file]]`` entry."""
    for key in ("source", "target", "codes"):
        if key not in entry:
            raise ManifestError(f"{where}: [[file]] lacks {key!r}")
    unknown = set(entry["codes"]) - FILE_CODES
    if unknown:
        raise ManifestError(f"{where}: unknown codes {sorted(unknown)}")
    lines = _upstream_lines(entry["source"])
    first, last = 1, len(lines)
    if "extract" in entry:
        first = int(entry["extract"]["from_line"])
        last = int(entry["extract"]["to_line"])
        if not 1 <= first <= last <= len(lines):
            raise ManifestError(f"{where}: extract {first}-{last} outside 1-{len(lines)}")
    keep: dict[int, str] = {n: lines[n - 1] for n in range(first, last + 1)}
    insert_before: dict[int, str] = {}
    changes = list(entry.get("change", []))
    for change in changes:
        if not change.get("code") or not change.get("reason"):
            raise ManifestError(f"{where}: every change needs a code and a reason")
        if change["code"] not in CHANGE_CODES:
            raise ManifestError(f"{where}: unknown change code {change['code']!r}")
    for change in changes:
        if "cut" not in change:
            continue
        a, b = int(change["cut"]["from_line"]), int(change["cut"]["to_line"])
        if not first <= a <= b <= last:
            raise ManifestError(f"{where}: cut {a}-{b} outside {first}-{last}")
        if change["code"] == "S1" and not change.get("node"):
            raise ManifestError(f"{where}: an S1 cut must name the node that performs it")
        for n in range(a, b + 1):
            if n not in keep:
                raise ManifestError(f"{where}: cut {a}-{b} overlaps another cut")
            del keep[n]
        if change.get("replace"):
            insert_before[a] = str(change["replace"])
    out: list[str] = []
    for n in range(first, last + 1):
        if n in insert_before:
            out.append(insert_before[n])
        if n in keep:
            out.append(keep[n])
    text = "".join(out)
    for change in changes:
        if "cut" in change:
            continue
        if "find" not in change:
            raise ManifestError(f"{where}: a change needs find/replace or cut")
        find = str(change["find"])
        count = int(change.get("count", 1))
        found = text.count(find)
        if found != count:
            raise ManifestError(f"{where}: find {find[:60]!r} occurs {found} times, expected {count}")
        text = text.replace(find, str(change.get("replace", "")))
    return text


def x1_text(entry: Mapping[str, Any], *, where: str = "") -> str:
    """The text of one ``[[x1]]`` entry, after checking each part against its upstream span."""
    for key in ("target", "key", "source", "line", "reason"):
        if key not in entry:
            raise ManifestError(f"{where}: [[x1]] lacks {key!r}")
    parts = list(entry.get("parts") or ([entry["text"]] if "text" in entry else []))
    if not parts:
        raise ManifestError(f"{where}: [[x1]] needs parts or text")
    lines = _upstream_lines(entry["source"])
    a = int(entry["line"])
    b = int(entry.get("end_line", a))
    if not 1 <= a <= b <= len(lines):
        raise ManifestError(f"{where}: x1 span {a}-{b} outside the file")
    span = "".join(lines[a - 1 : b])
    pos = 0
    for part in parts:
        idx = span.find(part, pos)
        if idx < 0:
            raise ManifestError(f"{where}: x1 part {part[:60]!r} not found in {entry['source']}:{a}-{b}")
        pos = idx + len(part)
    return str(entry.get("join", "")).join(parts)


def _dump_x1(target: str, entries: list[tuple[str, str, str, int]]) -> str:
    table = {key: {"text": text, "source": f"{source}:{line}"} for key, text, source, line in sorted(entries)}
    if target.endswith(".json"):
        return json.dumps(table, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    if target.endswith(".toml"):
        import tomli_w

        return tomli_w.dumps(table)
    raise ManifestError(f"x1 target must be .toml or .json: {target}")


def generate(manifests: Iterable[Manifest]) -> dict[str, str]:
    """Target path (under ``prompts/data``) -> generated text, for every manifest entry."""
    out: dict[str, str] = {}
    owners: dict[str, str] = {}
    x1_groups: dict[str, list[tuple[str, str, str, int]]] = {}
    for manifest in manifests:
        for entry in manifest.files:
            where = _where(manifest, entry)
            target = str(entry["target"])
            if target in owners:
                raise ManifestError(f"{where}: target {target} is also written by {owners[target]}")
            owners[target] = manifest.path.name
            out[target] = apply_file(entry, where=where)
        for entry in manifest.x1:
            where = _where(manifest, entry)
            text = x1_text(entry, where=where)
            x1_groups.setdefault(str(entry["target"]), []).append(
                (str(entry["key"]), text, str(entry["source"]), int(entry["line"]))
            )
            owner = owners.setdefault(f"x1:{entry['target']}", manifest.path.name)
            if owner != manifest.path.name:
                raise ManifestError(f"{where}: x1 target {entry['target']} is also written by {owner}")
    for target, entries in x1_groups.items():
        if target in out:
            raise ManifestError(f"x1 target {target} is also a [[file]] target")
        keys = [k for k, *_ in entries]
        if len(keys) != len(set(keys)):
            raise ManifestError(f"x1 target {target} has duplicate keys")
        out[target] = _dump_x1(target, entries)
    return out


def _hand_written(rel: str) -> bool:
    return rel.startswith(HAND_WRITTEN_DIRS) or any(part in f"/{rel}" for part in HAND_WRITTEN_PARTS)


def existing_generated(data: Path = DATA) -> set[str]:
    """Files under ``prompts/data`` that the generator owns (everything except hand-written glue and questions)."""
    if not data.is_dir():
        return set()
    return {
        p.relative_to(data).as_posix()
        for p in data.rglob("*")
        if p.is_file()
        and not p.name.startswith(".")
        and not _hand_written(p.relative_to(data).as_posix())
        and "__pycache__" not in p.parts
    }


def check(generated: Mapping[str, str], data: Path = DATA) -> list[str]:
    """Differences between ``generated`` and the files on disk."""
    problems: list[str] = []
    for target, text in sorted(generated.items()):
        path = data / target
        if not path.is_file():
            problems.append(f"missing: {target}")
        elif path.read_text(encoding="utf-8") != text:
            problems.append(f"differs: {target}")
    for stale in sorted(existing_generated(data) - set(generated)):
        problems.append(f"not produced by any manifest: {stale}")
    return problems


def write(generated: Mapping[str, str], data: Path = DATA) -> None:
    """Write the generated files; refuse, writing nothing, while a file under ``data`` is produced by no manifest."""
    stale = sorted(existing_generated(data) - set(generated))
    if stale:
        raise ManifestError(
            "not produced by any manifest (remove them or declare them in a manifest): " + ", ".join(stale)
        )
    for target, text in generated.items():
        path = data / target
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate prompt data from upstream/ and prompts/*.toml")
    parser.add_argument("--check", action="store_true", help="fail when the committed data differs")
    args = parser.parse_args(argv)
    try:
        generated = generate(load_manifests())
        if args.check:
            problems = check(generated)
            for problem in problems:
                print(problem, file=sys.stderr)
            return 1 if problems else 0
        write(generated)
    except ManifestError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"wrote {len(generated)} file(s) under {DATA.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
