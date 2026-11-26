"""Frontmatter: the fence, the guarded YAML read and the splice writer.

Port of upstream's ``frontmatter-fence``, ``frontmatter`` and ``frontmatter-splice`` modules.  The
reader keeps upstream's contract: every scalar is a string (YAML's FAILSAFE schema, which PyYAML's
``BaseLoader`` implements), an empty value reads as ``{}`` for a key and ``""`` inside a list, a
map inside a list is flattened to ``"k: v, k2: v2"`` for display, anchors, aliases and merge keys
are refused, and a block that is not YAML reads as an *unparseable* mapping that the caller can
recognise with :func:`is_unparseable`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict

from gsd_langgraph.planning.markdown import split_lines

CLOSING_FENCE_LINE = re.compile(r"^---[ \t]*$")
LENIENT_CLOSING_FENCE_LINE = re.compile(r"^-{4,}[ \t]*$")
UNTERMINATED_KEY_THRESHOLD = 2


@dataclass(frozen=True)
class Fence:
    """Where a document's frontmatter block is (offsets into the text)."""

    bom: str
    eol: str
    open_end: int
    closed: bool
    closing_start: int
    closing_fence_end: int
    body_end: int


def locate_fence(text: str, *, allow_preamble: bool = False) -> Fence | None:
    """Find the frontmatter fence of ``text`` (upstream ``locateFrontmatterFence``).

    The opening ``---`` must be on the first line (after an optional BOM).  The closing fence is
    a line of ``---`` (trailing blanks allowed); failing that, a line of four or more dashes.
    """
    bom = "\ufeff" if text.startswith("\ufeff") else ""

    def opening_eol(at: int) -> str | None:
        if text.startswith("---\r\n", at):
            return "\r\n"
        if text.startswith("---\n", at):
            return "\n"
        return None

    start = len(bom)
    found = opening_eol(start)
    if found is None and allow_preamble:
        newline = text.find("\n", start)
        while newline != -1:
            found = opening_eol(newline + 1)
            if found is not None:
                start = newline + 1
                break
            newline = text.find("\n", newline + 1)
    if found is None:
        return None
    eol = found
    open_end = start + 3 + len(eol)

    def closed_at(line_start: int, line_end: int) -> Fence:
        body_end = open_end
        if line_start > open_end:
            body_end = line_start - 1
            if body_end > open_end and text[body_end - 1] == "\r":
                body_end -= 1
        return Fence(bom, eol, open_end, True, line_start, line_end, body_end)

    lenient: tuple[int, int] | None = None
    line_start = open_end
    while line_start <= len(text):
        newline = text.find("\n", line_start)
        if newline == -1:
            line_end = len(text)
        elif newline > line_start and text[newline - 1] == "\r":
            line_end = newline - 1
        else:
            line_end = newline
        line = text[line_start:line_end]
        if CLOSING_FENCE_LINE.match(line):
            return closed_at(line_start, line_end)
        if lenient is None and LENIENT_CLOSING_FENCE_LINE.match(line):
            lenient = (line_start, line_end)
        if newline == -1:
            break
        line_start = newline + 1
    if lenient is not None:
        return closed_at(*lenient)
    return Fence(bom, eol, open_end, False, -1, -1, len(text))


class Frontmatter(dict[str, Any]):
    """A parsed frontmatter mapping; ``unparseable`` is true when the block was not YAML."""

    unparseable: bool = False


def is_unparseable(fm: Mapping[str, Any]) -> bool:
    """True when ``fm`` came from a frontmatter block that is not YAML."""
    return bool(getattr(fm, "unparseable", False))


@dataclass(frozen=True)
class _Region:
    region: str
    terminated: bool
    content: str


def _region(content: str) -> _Region | None:
    fence = locate_fence(content)
    if fence is None:
        return None
    stripped = content[len(fence.bom) :]
    if not fence.closed:
        return _Region(content[fence.open_end :], False, stripped)
    return _Region(content[fence.open_end : fence.body_end], True, stripped)


def frontmatter_block(content: str) -> tuple[str, str, str] | None:
    """``(bom, block, rest)`` of the closed frontmatter block, with ``bom + block + rest == content``."""
    fence = locate_fence(content)
    if fence is None or not fence.closed:
        return None
    return fence.bom, content[len(fence.bom) : fence.closing_fence_end], content[fence.closing_fence_end :]


class FrontmatterRefused(ValueError):
    """The YAML region holds an anchor, alias or merge key, which the reader refuses."""


class _Loader(yaml.BaseLoader):
    """YAML's failsafe reading: every scalar a string; an empty plain scalar is null."""


def _construct_str(loader: yaml.BaseLoader, node: yaml.Node) -> Any:
    if isinstance(node, yaml.ScalarNode) and node.value == "" and node.style is None:
        return None
    return loader.construct_scalar(node)  # type: ignore[arg-type]


_Loader.add_constructor("tag:yaml.org,2002:str", _construct_str)


def _refuse_anchors(text: str) -> None:
    for event in yaml.parse(text, Loader=yaml.BaseLoader):
        if isinstance(event, yaml.AliasEvent) or getattr(event, "anchor", None):
            raise FrontmatterRefused("anchors and aliases are not allowed in frontmatter")
        if (
            isinstance(event, yaml.ScalarEvent)
            and event.value == "<<"
            and event.implicit
            and event.style is None
        ):
            raise FrontmatterRefused("merge keys are not allowed in frontmatter")


_AMBIGUOUS_COLON = re.compile(r"^([A-Za-z0-9_][A-Za-z0-9_-]*):[ \t](.+)$")


def _repair_ambiguous_colon(text: str) -> str:
    out = []
    for line in split_lines(text):
        m = _AMBIGUOUS_COLON.match(line)
        if m:
            key, value = m.groups()
            if not re.match(r"^[\"'\[{]", value) and re.search(r":(?:[ \t]|$)", value):
                escaped = value.replace("\\", "\\\\").replace('"', '\\"')
                line = f'{key}: "{escaped}"'
        out.append(line)
    return "\n".join(out)


def _load(text: str) -> Any:
    """Refuse anchors, aliases and merge keys, then load; an ambiguous ``key: a: b`` line is quoted and retried."""
    try:
        _refuse_anchors(text)
        return yaml.load(text, Loader=_Loader)
    except yaml.YAMLError as first:
        repaired = _repair_ambiguous_colon(text)
        if repaired == text:
            raise
        try:
            _refuse_anchors(repaired)
            return yaml.load(repaired, Loader=_Loader)
        except (yaml.YAMLError, FrontmatterRefused):
            raise first from None


def _display(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return "[" + ", ".join(_display(v) for v in value) + "]"
    if isinstance(value, dict):
        return _flatten_item(value)
    return str(value)


def _flatten_item(item: Mapping[str, Any]) -> str:
    return ", ".join(f"{k}: {_display(v)}" for k, v in item.items())


def _normalize(value: Any, in_array: bool) -> Any:
    if value is None:
        return "" if in_array else {}
    if isinstance(value, list):
        out: list[Any] = []
        for item in value:
            if isinstance(item, dict):
                out.append(_flatten_item(item))
            elif isinstance(item, list):
                out.append(_display(item))
            else:
                out.append(_normalize(item, True))
        return out
    if isinstance(value, dict):
        return {k: _normalize(v, False) for k, v in value.items()}
    return value


def parse_region(yaml_text: str) -> Frontmatter:
    """Parse a frontmatter region; raises ``yaml.YAMLError`` or :class:`FrontmatterRefused`."""
    raw = _load(yaml_text)
    normalized = _normalize(raw, False)
    fm = Frontmatter(normalized if isinstance(normalized, dict) else {})
    return fm


def _unparseable() -> Frontmatter:
    fm = Frontmatter()
    fm.unparseable = True
    return fm


def _frontmatter_shaped(region: str) -> bool:
    lines = [ln for ln in split_lines(region) if ln.strip()]
    if not lines:
        return False
    return all(
        re.match(r"^\s*[a-zA-Z0-9_-]+:", ln) or re.match(r"^\s*-\s+", ln) or re.match(r"^\s+\S", ln)
        for ln in lines
    )


def count_keys_before_truncation(region: str) -> int:
    """A lower bound of the keys of an unterminated region (upstream ``countKeysBeforeTruncation``)."""
    lines = split_lines(region)
    best = 0
    for end in range(len(lines), 0, -1):
        try:
            parsed = _load("\n".join(lines[:end]))
        except yaml.YAMLError:
            continue
        if isinstance(parsed, dict):
            best = len(parsed)
            break
    raw = sum(1 for ln in lines if re.match(r"^[^\s#][^:]*:(?:\s|$)", ln))
    return max(best, raw)


def extract_frontmatter(content: str) -> Frontmatter:
    """The frontmatter of ``content`` as a mapping of strings, lists and maps.

    No frontmatter, or an unterminated block, reads as ``{}``; a block that is not YAML reads as an
    empty mapping for which :func:`is_unparseable` is true.
    """
    found = _region(content)
    if found is None:
        return Frontmatter()
    if not found.terminated:
        return Frontmatter()
    try:
        return parse_region(found.region)
    except (yaml.YAMLError, FrontmatterRefused):
        return _unparseable()


def is_truncated_frontmatter(content: str) -> bool:
    """True for a block that was opened and never closed but whose lines are all frontmatter-shaped (#1882)."""
    found = _region(content)
    if found is None or found.terminated:
        return False
    return count_keys_before_truncation(found.region) >= UNTERMINATED_KEY_THRESHOLD and _frontmatter_shaped(
        found.region
    )


def raw_frontmatter_field(content: str, key: str) -> tuple[Any] | None:
    """``(value,)`` of a top-level key, verbatim (maps inside lists stay maps), or ``None``."""
    found = _region(content)
    if found is None or not found.terminated:
        return None
    try:
        parsed = _load(found.region)
    except (yaml.YAMLError, FrontmatterRefused):
        return None
    if not isinstance(parsed, dict) or key not in parsed:
        return None
    return (parsed[key],)


def frontmatter_list_entries(content: str, key: str) -> list[Any] | None:
    """The entries of a top-level array key, verbatim; ``None`` when there is no such array."""
    field = raw_frontmatter_field(content, key)
    if field is None or not isinstance(field[0], list):
        return None
    return list(field[0])


def frontmatter_key_block_text(content: str, key: str) -> str:
    """The raw text of one top-level key: the rest of its line and every blank or indented line after it."""
    found = _region(content)
    if found is None or not found.terminated:
        return ""
    m = re.search(rf"^{re.escape(key)}\s*:(.*)$", found.region, re.M)
    if not m:
        return ""
    rest = re.split(r"\r?\n", found.region[m.end() + 1 :])
    block = [m.group(1) or ""]
    for line in rest:
        if line == "" or re.match(r"\s", line):
            block.append(line)
        else:
            break
    return "\n".join(block)


def frontmatter_key_has_value(content: str, key: str, value: str) -> bool:
    """True when the closed block has a line ``key: value`` (matched literally)."""
    found = _region(content)
    if found is None or not found.terminated:
        return False
    return re.search(rf"^{re.escape(key)}:\s*{re.escape(value)}\s*$", found.region, re.M) is not None


def strip_frontmatter(content: str, *, once: bool = False) -> str:
    """``content`` without its frontmatter block(s) (stacked blocks from a botched merge are all removed)."""
    result = content
    unindented = content.lstrip()
    if unindented != content:
        fence = locate_fence(unindented)
        if fence is not None and fence.closed:
            result = unindented
    while True:
        fence = locate_fence(result)
        if fence is None or not fence.closed:
            break
        result = result[fence.closing_fence_end :].lstrip()
        if once:
            break
    return result


def _coerce_must_haves_value(value: Any, continuation: bool) -> Any:
    if not isinstance(value, str) or not continuation:
        return value
    t = value.strip()
    return int(t) if re.fullmatch(r"\d+", t) else t


def parse_must_haves_block(content: str, block: str) -> list[Any]:
    """``must_haves.<block>`` (``truths``, ``artifacts`` or ``key_links``) with object items kept as maps."""
    found = _region(content)
    if found is None or not found.terminated:
        return []
    try:
        parsed = _load(found.region)
    except (yaml.YAMLError, FrontmatterRefused):
        return []
    if not isinstance(parsed, dict):
        return []
    must = parsed.get("must_haves")
    if not isinstance(must, dict):
        return []
    items = must.get(block)
    if not isinstance(items, list):
        return []
    out: list[Any] = []
    for item in items:
        if isinstance(item, dict):
            out.append({k: _coerce_must_haves_value(v, i > 0) for i, (k, v) in enumerate(item.items())})
        else:
            out.append(item)
    return out


# -- writing -----------------------------------------------------------------------------------


class FrontmatterWriteRefused(ValueError):
    """The writer would not change the block (no block, an unparseable block, or the read-back differs)."""


def _scalar_needs_quoting(s: str) -> bool:
    if s == "":
        return True
    if re.search(r"[\"\\\x00-\x1f\x7f]", s):
        return True
    if re.match(r"^[,\[\]{}#&*!|>'\"%@`]", s) or re.match(r"^\s|\s$", s):
        return True
    if re.match(r"^[-?:](\s|$)", s):
        return True
    if re.search(r":(\s|$)", s) or " #" in s:
        return True
    return bool(re.search("[\u2028\u2029]", s))


def quote_scalar(s: str) -> str:
    """A YAML double-quoted scalar for ``s``."""
    body = (
        s.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{body}"'


def render_scalar(s: str) -> str:
    """``s`` as a YAML scalar, quoted only when it must be."""
    return quote_scalar(s) if _scalar_needs_quoting(s) else s


class _BlockDumper(yaml.SafeDumper):
    """A safe dumper that indents a list under its key, as the planning templates write lists of mappings."""

    def increase_indent(self, flow: bool = False, indentless: bool = False) -> None:
        super().increase_indent(flow, False)


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    return value


def render_field(key: str, value: Any) -> str:
    """The lines of one top-level key: a scalar, a flow-free list, a list of mappings or a nested mapping of scalars."""
    if isinstance(value, list):
        if not value:
            return f"{key}: []"
        if any(isinstance(item, Mapping) for item in value):
            dumped = yaml.dump(
                {key: _plain(value)},
                Dumper=_BlockDumper,
                sort_keys=False,
                allow_unicode=True,
                default_flow_style=False,
                width=1 << 30,
            )
            return str(dumped).rstrip("\n")
        lines = [f"{key}:"]
        for item in value:
            lines.append(f"  - {render_scalar(str(item))}")
        return "\n".join(lines)
    if isinstance(value, Mapping):
        if not value:
            return f"{key}:"
        lines = [f"{key}:"]
        for k, v in value.items():
            lines.append(f"  {render_field(str(k), v).replace(chr(10), chr(10) + '  ')}")
        return "\n".join(lines)
    return f"{key}: {render_scalar(str(value))}"


def _segments(region: str) -> list[tuple[str | None, list[str]]]:
    """Split a region into ``(key, lines)`` segments (key ``None`` for leading comments)."""
    segments: list[tuple[str | None, list[str]]] = []
    current_key: str | None = None
    current: list[str] = []
    started = False
    for line in split_lines(region):
        m = re.match(r"^([^\s#\-][^:]*?|\"[^\"]*\"|'[^']*'):(?:\s|$)", line)
        if m:
            if started or current:
                segments.append((current_key, current))
            current_key = m.group(1).strip("\"'")
            current = [line]
            started = True
        else:
            current.append(line)
    segments.append((current_key, current))
    return segments


def splice_frontmatter_field(content: str, key: str, value: Any) -> str:
    """Set (or add) one top-level key, leaving every other line of the block as written.

    The write is refused (``FrontmatterWriteRefused``) when there is no closed block, the block is
    not YAML, or reading the result back does not give ``value`` for ``key`` and the old values for
    the others.
    """
    block = frontmatter_block(content)
    if block is None:
        raise FrontmatterWriteRefused("document has no closed frontmatter block")
    rest = block[2]
    fence = locate_fence(content)
    assert fence is not None
    before = extract_frontmatter(content)
    if is_unparseable(before):
        raise FrontmatterWriteRefused("frontmatter is not parseable YAML")
    region = content[fence.open_end : fence.body_end] if fence.body_end > fence.open_end else ""
    eol = fence.eol
    new_text = render_field(key, value)
    segs = _segments(region)
    replaced = False
    out_lines: list[str] = []
    for seg_key, lines in segs:
        if seg_key == key and not replaced:
            tail: list[str] = []
            while lines and (lines[-1].strip() == "" or lines[-1].startswith("#")):
                tail.insert(0, lines.pop())
            out_lines.extend(new_text.split("\n"))
            out_lines.extend(tail)
            replaced = True
        else:
            out_lines.extend(lines)
    if not replaced:
        while out_lines and out_lines[-1].strip() == "":
            out_lines.pop()
        out_lines.extend(new_text.split("\n"))
    new_region = eol.join(out_lines)
    opening = content[len(fence.bom) : fence.open_end]
    closing = content[fence.closing_start : fence.closing_fence_end]
    new_block = opening + new_region + (eol if new_region else "") + closing
    result = fence.bom + new_block + rest
    after = extract_frontmatter(result)
    expected = _normalize(_load(render_field(key, value)), False) if value != "" else {key: ""}
    if is_unparseable(after) or after.get(key) != (
        expected.get(key) if isinstance(expected, dict) else expected
    ):
        raise FrontmatterWriteRefused(f"read-back of {key!r} differs from the value written")
    for k, v in before.items():
        if k != key and after.get(k) != v:
            raise FrontmatterWriteRefused(f"writing {key!r} changed {k!r}")
    return result


class PlanFrontmatter(BaseModel):
    """The fields of a PLAN's frontmatter that the scheduler reads."""

    model_config = ConfigDict(extra="allow")

    phase: str | None = None
    plan: str | None = None
    type: str | None = None
    wave: int | None = None
    depends_on: list[str] = []
    files_modified: list[str] = []
    autonomous: bool = True
    gap_closure: bool = False
    agent_hint: str | None = None


PLAN_REQUIRED_FIELDS = (
    "phase",
    "plan",
    "type",
    "wave",
    "depends_on",
    "files_modified",
    "autonomous",
    "must_haves",
)

FRONTMATTER_SCHEMAS: dict[str, dict[str, Any]] = {
    "plan": {"required": list(PLAN_REQUIRED_FIELDS)},
    "plan-gap-closure": {
        "required": [*PLAN_REQUIRED_FIELDS, "gap_closure"],
        "required_values": {"gap_closure": "true"},
    },
    "summary": {"required": ["phase", "plan", "subsystem", "tags", "duration", "completed"]},
    "verification": {"required": ["phase", "verified", "status", "score"]},
}


def validate_frontmatter(content: str, schema: str) -> dict[str, Any]:
    """Check ``content`` against a named schema (upstream ``frontmatter validate``).

    Returns ``{"valid", "missing", "present", "schema"}`` (plus ``wrong_values`` for a schema that
    pins a value, as ``plan-gap-closure`` pins ``gap_closure: true``).
    """
    if schema not in FRONTMATTER_SCHEMAS:
        raise KeyError(f"unknown schema: {schema}; known: {', '.join(FRONTMATTER_SCHEMAS)}")
    spec = FRONTMATTER_SCHEMAS[schema]
    fm = extract_frontmatter(content)
    required: list[str] = spec["required"]
    missing = [f for f in required if f not in fm]
    present = [f for f in required if f in fm]
    wrong = {k: fm.get(k) for k, v in spec.get("required_values", {}).items() if k in fm and fm.get(k) != v}
    result: dict[str, Any] = {
        "valid": not missing and not wrong,
        "missing": missing,
        "present": present,
        "schema": schema,
    }
    if wrong:
        result["wrong_values"] = wrong
    return result
