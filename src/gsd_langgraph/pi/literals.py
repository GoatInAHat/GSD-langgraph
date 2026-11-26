"""The upstream string literals of the gsd-pi prompt assembly and of the ``.gsd/`` projection, rendered.

``prompts/data/pi/builders.toml`` holds each literal of the prompt assembly and
``prompts/data/pi/render.toml`` each literal of the projection and of the gate closure, as it stands
in the TypeScript source (``prompts/pi-builders.toml`` and ``prompts/pi-render.toml`` name the file
and line of each).  A literal keeps its escapes (``\\n``, ``\\```, ``\\u2014``) and its ``${...}``
placeholders; :func:`lit` and :func:`projection_lit` fill the placeholders in the order they occur and
resolve the escapes, so the text the model sees is the text upstream's code built.
"""

from __future__ import annotations

import re
import weakref
from collections.abc import Mapping
from typing import Any

from gsd_langgraph.prompts.registry import PromptRegistry

DATA_KEY = "pi/builders.toml"
RENDER_KEY = "pi/render.toml"
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "0": "\0"}
_CACHE: weakref.WeakKeyDictionary[PromptRegistry, dict[str, Mapping[str, Any]]] = weakref.WeakKeyDictionary()


def _table(prompts: PromptRegistry, data_key: str = DATA_KEY) -> Mapping[str, Any]:
    tables = _CACHE.setdefault(prompts, {})
    table = tables.get(data_key)
    if table is None:
        table = prompts.data(data_key)
        tables[data_key] = table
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
            if nxt == "u" and re.fullmatch(r"[0-9A-Fa-f]{4}", raw[i + 2 : i + 6]):
                out.append(chr(int(raw[i + 2 : i + 6], 16)))
                i += 6
                continue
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
    return "".join(out).encode("utf-16", "surrogatepass").decode("utf-16")


def lit(prompts: PromptRegistry, key: str, *values: object) -> str:
    """The literal ``key`` of ``pi/builders.toml`` in ``prompts``, with ``values`` in its placeholders."""
    entry = _table(prompts)[key]
    return render_literal(str(entry["text"]), values, key=key)


def projection_lit(prompts: PromptRegistry, key: str, *values: object) -> str:
    """The literal ``key`` of ``pi/render.toml`` in ``prompts``, with ``values`` in its placeholders."""
    entry = _table(prompts, RENDER_KEY)[key]
    return render_literal(str(entry["text"]), values, key=key)


__all__ = ["DATA_KEY", "RENDER_KEY", "lit", "projection_lit", "render_literal"]
