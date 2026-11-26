"""The prompt renderer: literal ``{{name}}`` substitution with strict placeholders and ``{{#if}}`` blocks.

Semantics, ported from gsd-pi's ``prompt-loader.ts``:

* ``{{name}}`` (a letter, then letters, digits or ``_``) is replaced literally: no format
  semantics, so ``$&``, braces in code samples and ``{%`` in the template or in a value stay inert.
  Substitution is a single pass, so a value is never itself rendered.
* Before substitution every placeholder the template declares must have a value, else
  :class:`MissingPlaceholder` (upstream checks the template, not the result, so a placeholder
  inside an inlined value is never a false positive).

The one addition, for the conditionals that gsd-core wrote as ``${COND ? '…' : ''}`` and that a
declared change ``T1`` converts: ``{{#if name}}…{{else}}…{{/if}}`` keeps the first branch when
``name`` is truthy, else the ``{{else}}`` branch (or nothing).  Blocks nest.  ``name`` must have a
value like any placeholder; the false strings ``""``, ``"false"``, ``"0"``, ``"no"`` and
``"none"`` (any case) count as false.  Placeholders inside a branch that is not kept are not
required.  No other syntax exists.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

PLACEHOLDER_RE = re.compile(r"\{\{([a-zA-Z][a-zA-Z0-9_]*)\}\}")
_BLOCK_RE = re.compile(r"\{\{(#if [a-zA-Z][a-zA-Z0-9_]*|else|/if)\}\}")
_FALSE = frozenset({"", "false", "0", "no", "none"})


class MissingPlaceholder(KeyError):
    """A template declares placeholders that were given no value."""

    def __init__(self, names: list[str], template_name: str | None = None) -> None:
        self.names = names
        self.template_name = template_name
        where = f"{template_name}: " if template_name else ""
        joined = "}}, {{".join(names)
        super().__init__(f"{where}template declares {{{{{joined}}}}} but no value was provided")

    def __str__(self) -> str:
        return str(self.args[0])


class TemplateSyntaxError(ValueError):
    """An unbalanced ``{{#if}}``/``{{else}}``/``{{/if}}``."""


def _truthy(value: object) -> bool:
    if value is None or value is False:
        return False
    return str(value).strip().lower() not in _FALSE


def _resolve_conditionals(template: str, values: Mapping[str, object], missing: set[str]) -> str:
    out: list[str] = []
    # Stack frames: (keep_this_frame, in_else, parent_keeping)
    stack: list[tuple[bool, bool, bool]] = []
    keeping = True
    pos = 0
    for match in _BLOCK_RE.finditer(template):
        if keeping:
            out.append(template[pos : match.start()])
        pos = match.end()
        token = match.group(1)
        if token.startswith("#if "):
            name = token[4:]
            if keeping and name not in values:
                missing.add(name)
            condition = _truthy(values.get(name)) if keeping else False
            stack.append((condition, False, keeping))
            keeping = keeping and condition
        elif token == "else":
            if not stack or stack[-1][1]:
                raise TemplateSyntaxError("{{else}} without an open {{#if}}")
            condition, _, parent = stack.pop()
            stack.append((condition, True, parent))
            keeping = parent and not condition
        else:
            if not stack:
                raise TemplateSyntaxError("{{/if}} without an open {{#if}}")
            _, _, parent = stack.pop()
            keeping = parent
    if stack:
        raise TemplateSyntaxError("{{#if}} without a closing {{/if}}")
    if keeping:
        out.append(template[pos:])
    return "".join(out)


def declared_placeholders(template: str) -> set[str]:
    """Every placeholder name the template mentions, conditional names included."""
    names = set(PLACEHOLDER_RE.findall(template)) - {"else"}  # ``{{else}}`` is syntax, not a placeholder
    names.update(t[4:] for t in _BLOCK_RE.findall(template) if t.startswith("#if "))
    return names


def render(
    template: str,
    values: Mapping[str, object],
    *,
    name: str | None = None,
    trim: bool = False,
) -> str:
    """Render ``template`` with ``values`` (module docstring).  ``trim`` strips the result, as gsd-pi does."""
    missing: set[str] = set()
    body = _resolve_conditionals(template, values, missing) if "{{" in template else template
    missing.update(n for n in PLACEHOLDER_RE.findall(body) if n not in values)
    if missing:
        raise MissingPlaceholder(sorted(missing), name)

    def substitute(match: re.Match[str]) -> str:
        value = values[match.group(1)]
        return "" if value is None else str(value)

    result = PLACEHOLDER_RE.sub(substitute, body)
    return result.strip() if trim else result
