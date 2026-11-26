"""Markdown helpers shared by the planning-file readers.

Ports of the pieces of upstream's ``markdown-sectionizer`` that the readers need: fenced-code
stripping, tagged blocks (``<task>...</task>``), heading-bounded sections and markdown tables.
Every function is pure text in, text out.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass

_FENCE_OPEN = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")
_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)[ \t]*#*[ \t]*$")


def split_lines(text: str) -> list[str]:
    """Split on ``\\n``, ``\\r\\n`` and a lone ``\\r``."""
    return re.split(r"\r\n|\n|\r", text)


def normalize_line_endings(text: str) -> str:
    """Replace ``\\r\\n`` and lone ``\\r`` with ``\\n``."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def strip_fenced_code(content: str) -> tuple[str, bool]:
    """Remove fenced code blocks.  Returns ``(text, unterminated)``.

    A fence opened with three or more backticks or tildes closes on a line of the same character
    at least as long.  The blank lines that replace the fenced lines keep line numbers stable.
    """
    out: list[str] = []
    fence: str | None = None
    for line in content.split("\n"):
        if fence is None:
            m = _FENCE_OPEN.match(line)
            if m:
                fence = m.group(1)
                out.append("")
                continue
            out.append(line)
        else:
            stripped = line.strip()
            if stripped and set(stripped) == {fence[0]} and len(stripped) >= len(fence):
                fence = None
            out.append("")
    return "\n".join(out), fence is not None


def mask_fenced_lines(content: str) -> list[bool]:
    """For each line of ``content``, whether it is inside (or on the edge of) a fenced block."""
    flags: list[bool] = []
    fence: str | None = None
    for line in content.split("\n"):
        if fence is None:
            m = _FENCE_OPEN.match(line)
            if m:
                fence = m.group(1)
                flags.append(True)
            else:
                flags.append(False)
        else:
            flags.append(True)
            stripped = line.strip()
            if stripped and set(stripped) == {fence[0]} and len(stripped) >= len(fence):
                fence = None
    return flags


def tagged_block_pattern(tag: str, *, allow_attributes: bool = False) -> re.Pattern[str]:
    """The block regex of upstream ``taggedBlockPattern``.

    The body ends at the next opening of the same tag (so an unclosed opener cannot swallow the
    rest of the document), or at the closing tag.
    """
    t = re.escape(tag)
    opener = rf"<{t}(?=[\s>])[^>]{{0,200}}>" if allow_attributes else rf"<{t}>"
    return re.compile(rf"{opener}((?:(?!{opener})[\s\S])*?)</{t}>")


def extract_tagged_blocks(content: str, tag: str, allow_attributes: bool = False) -> list[str]:
    """The inner text of every ``<tag>...</tag>`` block, in document order."""
    if not content or not tag:
        return []
    return [
        m.group(1) for m in tagged_block_pattern(tag, allow_attributes=allow_attributes).finditer(content)
    ]


def strip_tagged_blocks(content: str, tag: str, allow_attributes: bool = False) -> str:
    """``content`` with every ``<tag>...</tag>`` block removed."""
    if not content or not tag:
        return content
    return tagged_block_pattern(tag, allow_attributes=allow_attributes).sub("", content)


def extract_xml_tag_bodies(content: str) -> str:
    """The bodies of the plan tags whose text is scanned for decision citations.

    ``<objective>``, ``<tasks>``, ``<task>``, ``<action>``, ``<read_first>``, ``<behavior>``,
    ``<verify>``, ``<acceptance_criteria>`` and ``<done>`` (the list of upstream's decision
    coverage message).
    """
    parts: list[str] = []
    for tag in (
        "objective",
        "tasks",
        "task",
        "action",
        "read_first",
        "behavior",
        "verify",
        "acceptance_criteria",
        "done",
    ):
        parts.extend(extract_tagged_blocks(content, tag, allow_attributes=True))
    return "\n".join(parts)


@dataclass(frozen=True)
class Heading:
    """An ATX heading: its level (1-6), text and the character offset of its line."""

    level: int
    text: str
    line: int
    offset: int


def tokenize_headings(content: str) -> list[Heading]:
    """ATX headings of ``content`` outside fenced code, in order."""
    out: list[Heading] = []
    offset = 0
    flags = mask_fenced_lines(content)
    for index, line in enumerate(content.split("\n")):
        if not flags[index]:
            m = _HEADING.match(line)
            if m:
                out.append(Heading(len(m.group(1)), m.group(2).strip(), index + 1, offset))
        offset += len(line) + 1
    return out


@dataclass(frozen=True)
class Section:
    """A heading and the text under it up to the next heading of the same or a higher level."""

    heading: Heading
    body: str
    start: int
    end: int


def collect_sections(
    content: str, predicate: Callable[[Heading], bool], *, level_bounded: bool = True
) -> list[Section]:
    """Sections whose heading satisfies ``predicate``."""
    heads = tokenize_headings(content)
    lines = content.split("\n")
    out: list[Section] = []
    for i, h in enumerate(heads):
        if not predicate(h):
            continue
        start = h.offset + len(lines[h.line - 1]) + 1
        end = len(content)
        for nxt in heads[i + 1 :]:
            if not level_bounded or nxt.level <= h.level:
                end = nxt.offset
                break
        start = min(start, len(content))
        out.append(Section(h, content[start : max(start, end)], start, max(start, end)))
    return out


def collect_section(
    content: str,
    predicate: Callable[[Heading], bool],
    *,
    level_bounded: bool = True,
    strip_fences: bool = False,
) -> Section | None:
    """The first section whose heading satisfies ``predicate``."""
    text = strip_fenced_code(content)[0] if strip_fences else content
    found = collect_sections(text, predicate, level_bounded=level_bounded)
    return found[0] if found else None


# -- tables ------------------------------------------------------------------------------------

_SEP_CELL = re.compile(r"^:?-{1,}:?$")


def split_table_row(line: str) -> list[str]:
    """Cells of a ``| a | b |`` row (outer pipes optional, ``\\|`` kept inside a cell)."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    cells = re.split(r"(?<!\\)\|", s)
    return [c.strip() for c in cells]


def is_separator_row(line: str) -> bool:
    """True for ``|---|:--:|`` rows."""
    if "|" not in line and "-" not in line:
        return False
    cells = [c for c in split_table_row(line) if c != ""]
    return bool(cells) and all(_SEP_CELL.match(c) for c in cells)


@dataclass(frozen=True)
class Table:
    """A parsed markdown table: its columns, rows keyed by column and the line span in the source."""

    columns: list[str]
    rows: list[dict[str, str]]
    header_line: int
    last_line: int
    row_lines: list[int]


def parse_markdown_table(text: str, start_line: int = 0) -> Table | None:
    """Parse the table whose header is on line ``start_line`` of ``text``; ``None`` when it is not one."""
    lines = text.split("\n")
    if (
        start_line + 1 >= len(lines)
        or "|" not in lines[start_line]
        or not is_separator_row(lines[start_line + 1])
    ):
        return None
    columns = split_table_row(lines[start_line])
    rows: list[dict[str, str]] = []
    row_lines: list[int] = []
    last = start_line + 1
    for i in range(start_line + 2, len(lines)):
        line = lines[i]
        if "|" not in line or not line.strip():
            break
        cells = split_table_row(line)
        rows.append({col: (cells[j] if j < len(cells) else "") for j, col in enumerate(columns)})
        row_lines.append(i)
        last = i
    return Table(columns, rows, start_line, last, row_lines)


def find_tables(text: str, *, required: tuple[str, ...] = ()) -> Iterator[Table]:
    """Every table of ``text`` (outside fenced code) that has the ``required`` columns."""
    lines = text.split("\n")
    flags = mask_fenced_lines(text)
    i = 0
    while i < len(lines) - 1:
        if not flags[i] and "|" in lines[i] and is_separator_row(lines[i + 1]) and not flags[i + 1]:
            table = parse_markdown_table(text, i)
            if table is not None:
                if all(c in table.columns for c in required):
                    yield table
                i = table.last_line + 1
                continue
        i += 1


def render_row(columns: list[str], values: dict[str, str]) -> str:
    """One table row from per-column values."""
    return "| " + " | ".join(values.get(c, "") for c in columns) + " |"


def update_table_cell(
    text: str,
    table: Table,
    row_index: int,
    column: str,
    value: str | Callable[[str], str],
) -> str:
    """Rewrite one cell of ``table`` (a table of ``text``), leaving the other cells byte for byte."""
    lines = text.split("\n")
    line_no = table.row_lines[row_index]
    line = lines[line_no]
    has_outer = line.strip().startswith("|")
    body = line.strip()
    if has_outer:
        body = body[1:]
    trailing = body.endswith("|") and not body.endswith("\\|")
    if trailing:
        body = body[:-1]
    cells = re.split(r"(?<!\\)\|", body)
    idx = table.columns.index(column)
    if idx >= len(cells):
        return text
    current = cells[idx]
    new = value(current) if callable(value) else value
    if not new.startswith(" ") and not callable(value):
        new = f" {new} "
    cells[idx] = new
    rebuilt = ("|" if has_outer else "") + "|".join(cells) + ("|" if trailing else "")
    indent = line[: len(line) - len(line.lstrip())]
    lines[line_no] = indent + rebuilt
    return "\n".join(lines)


def escape_regex(text: str) -> str:
    """Escape ``text`` for use in a regular expression."""
    return re.escape(text)
