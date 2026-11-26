"""Named-argument parsing of the ``gsd-tools`` verbs.

A port of upstream's ``command-arg-projection`` (``parseNamedArgs`` and its spec).  A verb declares
the flags it accepts in an :class:`ArgSpec`; :func:`parse_named` refuses undeclared flags, stray
positionals and missing values the way upstream does, and extracts every declared flag.  The specs
of the verbs are in :mod:`gsd_langgraph.planning.cli.surface`, a port of upstream's ``cli-surface``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

SHORT_FLAG_RE = re.compile(r"^-[A-Za-z]")

ParsedArgs = dict[str, Any]


@dataclass(frozen=True)
class ArgSpec:
    """The flags and positionals of one verb (upstream's ``NamedArgSpec``).

    ``positionals`` counts the leading argv slots the verb owns, *including* the verb tokens
    (``frontmatter get <file>`` is 3); ``None`` stands for upstream's ``"rest"``.
    """

    positionals: int | None
    value_flags: tuple[str, ...] = ()
    required_flags: tuple[str, ...] = ()
    boolean_flags: tuple[str, ...] = ()
    optional_value_flags: tuple[str, ...] = ()
    eq_flags: tuple[str, ...] = ()
    non_empty_flags: tuple[str, ...] = ()
    empty_value_flags: tuple[str, ...] = ()
    empty_eq_flags: tuple[str, ...] = ()
    trim_eq_flags: tuple[str, ...] = ()
    eq_reject_prefix: Mapping[str, str] = field(default_factory=dict)
    blank_is_missing_flags: tuple[str, ...] = ()
    missing_value_message: str | None = None
    bare_empty_flags: tuple[str, ...] = ()
    repeatable_flags: tuple[str, ...] = ()
    list_flags: tuple[str, ...] = ()
    multiword_flags: tuple[str, ...] = ()
    passthrough_after: str | None = None
    free_positionals: bool = False
    reject_short_flags: bool = False
    unknown_flag_message: str | None = None


class InvalidArgs(Exception):
    """The argv does not match the spec; ``message`` is upstream's wording and ``reason`` its typed code."""

    def __init__(self, message: str, reason: str = "usage") -> None:
        super().__init__(message)
        self.message = message
        self.reason = reason


def is_flag_token(token: str) -> bool:
    """True for a ``--flag`` token."""
    return token.startswith("--")


def diagnostic_token(value: str) -> str:
    """``value`` as one JSON-quoted line with invisible and bidirectional characters escaped (``formatDiagnosticToken``)."""
    text = json.dumps(value, ensure_ascii=False)
    return re.sub(
        "[\u007f-\u009f  ​-‏‪-‮⁦-⁩﻿]",
        lambda m: f"\\u{ord(m.group(0)):04x}",
        text,
    )


@dataclass(frozen=True)
class _Occurrence:
    index: int
    inline: str | None


def _index_occurrences(args: list[str], eq: set[str]) -> dict[str, list[_Occurrence]]:
    out: dict[str, list[_Occurrence]] = {}
    for index, token in enumerate(args):
        if not is_flag_token(token):
            continue
        eq_at = token.find("=")
        eq_name = token[2:eq_at] if eq_at > 2 else None
        is_eq = eq_name is not None and eq_name in eq
        name = eq_name if is_eq and eq_name is not None else token[2:]
        out.setdefault(name, []).append(_Occurrence(index, token[eq_at + 1 :] if is_eq else None))
    return out


def _occurrence_value(args: list[str], spec: ArgSpec, flag: str, occ: _Occurrence) -> str | None:
    if occ.inline is not None:
        inline = occ.inline.strip() if flag in spec.trim_eq_flags else occ.inline
        return None if inline == "" and flag not in spec.empty_eq_flags else inline
    nxt = args[occ.index + 1] if occ.index + 1 < len(args) else None
    return nxt if nxt is not None and not is_flag_token(nxt) else None


def _lacks_value(args: list[str], spec: ArgSpec, flag: str, occ: _Occurrence) -> bool:
    blank_missing = flag in spec.blank_is_missing_flags
    if occ.inline is not None:
        prefix = spec.eq_reject_prefix.get(flag)
        if prefix is not None and occ.inline.startswith(prefix):
            return True
        return occ.inline.strip() == "" and (blank_missing or flag not in spec.empty_eq_flags)
    nxt = args[occ.index + 1] if occ.index + 1 < len(args) else None
    if nxt is None or is_flag_token(nxt):
        return True
    if blank_missing and nxt.strip() == "":
        return True
    return nxt == "" and flag not in spec.empty_value_flags


def _advance_over_flag(args: list[str], i: int, spec: ArgSpec) -> int | None:
    token = args[i]
    eq_at = token.find("=")
    if eq_at > 2 and token[2:eq_at] in spec.eq_flags:
        return 1
    name = token[2:]
    nxt = args[i + 1] if i + 1 < len(args) else None
    has_value = nxt is not None and not is_flag_token(nxt)
    if name in spec.value_flags or name in spec.optional_value_flags:
        return 2 if has_value else 1
    if name in spec.boolean_flags or name in spec.list_flags:
        return 1
    if name in spec.multiword_flags:
        n = 1
        while i + n < len(args) and not is_flag_token(args[i + n]):
            n += 1
        return n
    return None


def _accepted(spec: ArgSpec) -> list[str]:
    return [
        *[f"--{f} <value>" for f in spec.value_flags],
        *[f"--{f}" for f in spec.boolean_flags],
        *[f"--{f} [value]" for f in spec.optional_value_flags],
        *[f"--{f} <values...>" for f in spec.list_flags],
        *[f"--{f} <words...>" for f in spec.multiword_flags],
    ]


def _unknown_flag(token: str, spec: ArgSpec) -> InvalidArgs:
    if spec.unknown_flag_message is not None:
        return InvalidArgs(spec.unknown_flag_message.replace("{flag}", token))
    accepted = _accepted(spec)
    if accepted:
        return InvalidArgs(f"unknown flag {diagnostic_token(token)}; accepted: {', '.join(accepted)}")
    return InvalidArgs(f"unknown flag {diagnostic_token(token)}; this command accepts no flags")


def _walk_tokens(args: list[str], spec: ArgSpec) -> None:
    in_list_run = False
    i = spec.positionals or 0
    while i < len(args):
        token = args[i]
        if spec.reject_short_flags and SHORT_FLAG_RE.match(token):
            raise _unknown_flag(token, spec)
        if in_list_run and token == "--":
            i += 1
            continue
        if is_flag_token(token):
            advance = _advance_over_flag(args, i, spec)
            if advance is None:
                raise _unknown_flag(token, spec)
            if token[2:] in spec.list_flags:
                in_list_run = True
            i += advance
            continue
        if not in_list_run and not spec.free_positionals:
            raise InvalidArgs(f"unexpected positional argument {diagnostic_token(token)}")
        i += 1


def parse_multiword(args: list[str], flag: str) -> str | None:
    """The words after ``--flag`` up to the next flag, joined by spaces (``parseMultiwordArg``)."""
    try:
        idx = args.index(f"--{flag}")
    except ValueError:
        return None
    words: list[str] = []
    for token in args[idx + 1 :]:
        if token.startswith("--"):
            break
        words.append(token)
    return " ".join(words) if words else None


def _collect_list(args: list[str], flag: str, stops: set[str], spec: ArgSpec) -> list[str]:
    values: list[str] = []
    for i, token in enumerate(args):
        if token != f"--{flag}":
            continue
        j = i + 1
        while j < len(args):
            b = args[j]
            if b in stops:
                break
            if is_flag_token(b):
                j += _advance_over_flag(args, j, spec) or 1
                continue
            values.append(b)
            j += 1
    return values


def parse_named(args: list[str], spec: ArgSpec) -> ParsedArgs:
    """Parse ``args`` (the verb tokens included) against ``spec``; raise :class:`InvalidArgs` as upstream fails."""
    head, tail = list(args), []
    if spec.passthrough_after is not None:
        start = spec.positionals or 0
        try:
            at = args.index(spec.passthrough_after, start)
            head, tail = args[:at], args[at + 1 :]
        except ValueError:
            pass
    occurrences = _index_occurrences(head, set(spec.eq_flags))
    data: ParsedArgs = {}
    for flag in spec.value_flags:
        occs = occurrences.get(flag, [])
        if flag in spec.repeatable_flags:
            data[flag] = [
                v for o in occs if (v := _occurrence_value(head, spec, flag, o)) is not None and v != ""
            ]
        elif not occs:
            data[flag] = None
        else:
            value = _occurrence_value(head, spec, flag, occs[0])
            bare_empty = flag in spec.bare_empty_flags and occs[0].inline is None
            data[flag] = "" if value is None and bare_empty else value
    for flag in (*spec.boolean_flags, *spec.optional_value_flags):
        data[flag] = flag in occurrences
    stops = {f"--{f}" for f in spec.list_flags}
    for flag in spec.list_flags:
        data[flag] = _collect_list(head, flag, stops, spec)
    for flag in spec.multiword_flags:
        data[flag] = parse_multiword(head, flag)
    if spec.passthrough_after is not None:
        data["--"] = tail
    if spec.positionals is not None:
        _walk_tokens(head, spec)
    for flag in spec.non_empty_flags:
        found = occurrences.get(flag)
        if not found:
            continue
        occ = found[-1] if flag in spec.repeatable_flags else found[0]
        if _lacks_value(head, spec, flag, occ):
            message = (
                spec.missing_value_message.replace("{flag}", f"--{flag}")
                if spec.missing_value_message is not None
                else f"Missing value for --{flag}"
            )
            raise InvalidArgs(message)
    for flag in spec.required_flags:
        value = data.get(flag)
        if value is None or value == "" or (isinstance(value, list) and not value):
            raise InvalidArgs(f"missing required flag --{flag} <value>")
    return data


def positional_words(args: list[str], spec: ArgSpec, start: int = 1) -> list[str]:
    """The free positional words of ``args[start:]``: non-flag tokens that are not a declared flag's value."""
    valued = {*spec.value_flags, *spec.optional_value_flags}
    words: list[str] = []
    i = start
    while i < len(args):
        token = args[i]
        if not is_flag_token(token):
            words.append(token)
            i += 1
            continue
        eq_at = token.find("=")
        if eq_at > 2 and token[2:eq_at] in spec.eq_flags:
            i += 1
            continue
        nxt = args[i + 1] if i + 1 < len(args) else None
        if token[2:] in valued and nxt is not None and not is_flag_token(nxt):
            i += 1
        i += 1
    return words
