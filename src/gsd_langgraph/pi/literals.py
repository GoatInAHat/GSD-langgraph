"""The upstream string literals of the gsd-pi prompt assembly, rendered.

``prompts/data/pi/builders.toml`` holds each literal as it stands in the TypeScript source
(``prompts/pi-builders.toml`` names the file and line of each).  A literal keeps its escapes
(``\\n``, ``\\```) and its ``${...}`` placeholders; :func:`lit` fills the placeholders in the order
they occur and resolves the escapes, so the text the model sees is the text upstream's code built.
"""

from __future__ import annotations

import weakref
from collections.abc import Mapping
from typing import Any

from gsd_langgraph.prompts.registry import PromptRegistry

DATA_KEY = "pi/builders.toml"
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "0": "\0"}
_CACHE: weakref.WeakKeyDictionary[PromptRegistry, Mapping[str, Any]] = weakref.WeakKeyDictionary()


def _table(prompts: PromptRegistry) -> Mapping[str, Any]:
    table = _CACHE.get(prompts)
    if table is None:
        table = prompts.data(DATA_KEY)
        _CACHE[prompts] = table
    return table


def _skip_expr(text: str, j: int) -> int:
    """Index just past the ``}`` that closes the ``${`` whose body starts at ``j``."""
    depth = 1
    while j < len(text):
        c = text[j]
        if c in "\"'`":
            q = c
            j += 1
            while j < len(text) and text[j] != q:
                j += 2 if text[j] == "\\" else 1
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    raise ValueError(f"unterminated ${{ in literal: {text!r}")


def render_literal(raw: str, values: tuple[object, ...], *, key: str = "") -> str:
    """``raw`` with its placeholders filled by ``values`` in order and its escapes resolved."""
    out: list[str] = []
    i = 0
    n = 0
    while i < len(raw):
        c = raw[i]
        if c == "\\" and i + 1 < len(raw):
            nxt = raw[i + 1]
            out.append(_ESCAPES.get(nxt, nxt))
            i += 2
            continue
        if c == "$" and raw[i + 1 : i + 2] == "{":
            if n >= len(values):
                raise ValueError(f"literal {key!r} has more placeholders than the {len(values)} values given")
            out.append("" if values[n] is None else str(values[n]))
            n += 1
            i = _skip_expr(raw, i + 2)
            continue
        out.append(c)
        i += 1
    if n != len(values):
        raise ValueError(f"literal {key!r} has {n} placeholders, {len(values)} values given")
    return "".join(out)


def lit(prompts: PromptRegistry, key: str, *values: object) -> str:
    """The literal ``key`` of ``pi/builders.toml`` in ``prompts``, with ``values`` in its placeholders."""
    entry = _table(prompts)[key]
    return render_literal(str(entry["text"]), values, key=key)


__all__ = ["DATA_KEY", "lit", "render_literal"]
