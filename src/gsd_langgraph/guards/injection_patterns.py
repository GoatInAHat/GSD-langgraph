"""The shared prompt-injection pattern list (port of ``hooks/lib/injection-patterns.js``).

Upstream keeps one list for two surfaces so that they cannot drift: the prompt guard (writes into
``.planning/``) and the read-injection scanner (content returned by Read, WebFetch, WebSearch).  The
pattern sources are carried verbatim as data (``core/guards.toml``, keys ``injection_patterns.<n>``
and ``summarisation_patterns.<n>``); this module compiles them with the case-insensitive flag
upstream gives each one and renders the bounded label that both guards use for a finding.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

INJECTION_KEY_PREFIX = "injection_patterns."
SUMMARISATION_KEY_PREFIX = "summarisation_patterns."

INVISIBLE_UNICODE = re.compile("[​-‏ - ﻿­]")
"""Zero-width and bidirectional characters, soft hyphen, BOM (the prompt guard's set)."""

INVISIBLE_UNICODE_WIDE = re.compile("[​-‏ - ﻿­⁠-⁩]")
"""The read-injection scanner's wider set, which adds the word joiner and isolates."""

UNICODE_TAG_BLOCK = re.compile("[\U000e0000-\U000e007f]")
"""The Unicode tag block, an invisible instruction-injection vector."""


class Pattern:
    """One carried pattern: its source as upstream wrote it, and the compiled expression."""

    __slots__ = ("regex", "source")

    def __init__(self, source: str) -> None:
        self.source = source
        self.regex = re.compile(source, re.IGNORECASE)

    def search(self, text: str) -> bool:
        """True when the pattern occurs in ``text`` (upstream's ``pattern.test``)."""
        return self.regex.search(text) is not None

    def describe(self) -> str:
        """A short single-line label: ``\\s+`` becomes ``-``, parentheses and backslashes go, 50 characters at most."""
        return re.sub(r"[()\\]", "", self.source.replace("\\s+", "-"))[:50]


def _numbered(data: Mapping[str, Mapping[str, str]], prefix: str) -> list[Pattern]:
    keys = sorted((k for k in data if k.startswith(prefix)), key=lambda k: int(k[len(prefix) :]))
    return [Pattern(data[k]["text"]) for k in keys]


def injection_patterns(data: Mapping[str, Mapping[str, str]]) -> list[Pattern]:
    """The standard injection signatures (``INJECTION_PATTERNS``), in upstream's order."""
    return _numbered(data, INJECTION_KEY_PREFIX)


def summarisation_patterns(data: Mapping[str, Mapping[str, str]]) -> list[Pattern]:
    """The read scanner's patterns for instructions meant to survive context compression."""
    return _numbered(data, SUMMARISATION_KEY_PREFIX)
