"""The prompt registry: every text the package sends to a model, by key, overridable entry by entry.

Keys are the paths of the generated files under ``prompts/data/`` without ``.md``
(``core/agents/gsd-planner``, ``pi/prompts/plan-slice``); a data file keeps its suffix in its key
and is parsed by :meth:`PromptRegistry.data` (``core/guards.toml`` or ``core/guards``).  The data
is generated from the verbatim upstream files by ``tools/vendor_prompts.py`` (see ``NOTICE``).

Upstream roles reach other files in two ways, and the registry serves both:

* ``@``-lines of commands and workflows are expanded before the model sees them
  (:meth:`PromptRegistry.expand_includes`), as the original runtime expanded them;
* paths that an agent is told to read are served by the ``Read`` tool from package data, under
  every form upstream uses (:meth:`PromptRegistry.resolve_virtual`):
  ``@~/.claude/gsd-core/references/x.md``, ``$HOME/.claude/gsd-core/...``,
  ``~/.claude/gsd-core/templates/...``, ``~/.claude/agents/...`` and the install-relative
  ``gsd-core/references/x.md``; gsd-pi's ``~/.gsd/agent/extensions/gsd/...``,
  ``~/.gsd/agent/agents/...`` and ``~/.gsd/agent/skills/...``.
"""

from __future__ import annotations

import functools
import json
import re
import tomllib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from gsd_langgraph.config import parse_frontmatter
from gsd_langgraph.prompts.render import render as render_template

if TYPE_CHECKING:
    from gsd_langgraph.interaction import Question

DATA_ROOT = Path(__file__).resolve().parent / "data"

_TEXT_SUFFIXES = frozenset(
    {".md", ".txt", ".sh", ".json", ".toml", ".yaml", ".yml", ".tsv", ".csv", ".xml", ".html"}
)

# Installer path prefixes (after ``~``/``$HOME`` expansion to ``~``) -> registry key prefixes.
_VIRTUAL_PREFIXES: tuple[tuple[str, str], ...] = (
    ("~/.claude/gsd-core/", "core/"),
    ("~/.claude/agents/", "core/agents/"),
    ("~/.claude/commands/gsd/", "core/commands/"),
    ("~/.claude/capabilities/", "core/capabilities/"),
    ("~/.gsd/agent/extensions/gsd/", "pi/"),
    ("~/.gsd/agent/agents/", "pi/agents/"),
    ("~/.gsd/agent/skills/", "pi/skills/"),
    ("gsd-core/", "core/"),
)
_HOME_FORMS = ("$HOME/", "${HOME}/", "~/")
_REFERENCE_RE = re.compile(
    r"(?:@|(?<![\w/.-]))((?:~|\$HOME|\$\{HOME\})/\.(?:claude|gsd)/[A-Za-z0-9_./-]+\.(?:md|json|toml|yaml|sh)"
    r"|(?<![\w/.-])gsd-core/(?:references|templates|workflows|contexts)/[A-Za-z0-9_./-]+\.(?:md|json))"
)
_INCLUDE_RE = re.compile(r"^(?P<indent>[ \t]*)@(?P<path>\S+?)[ \t]*$", re.MULTILINE)


class PromptNotFound(KeyError):
    """No prompt or data file has the requested key."""


@dataclass(frozen=True)
class RoleSpec:
    """An agent definition: its frontmatter and its body (the system prompt the model sees)."""

    key: str
    name: str
    description: str
    tools: tuple[str, ...]
    body: str
    frontmatter: Mapping[str, Any] = field(default_factory=dict)

    @property
    def color(self) -> str | None:
        """The frontmatter ``color``, kept for completeness."""
        value = self.frontmatter.get("color")
        return str(value) if value is not None else None


@dataclass(frozen=True)
class QuestionSpec:
    """A question carried verbatim from upstream: id, text with placeholders, options, recommended option."""

    id: str
    text: str
    options: tuple[tuple[str, str], ...] = ()
    recommended: str | None = None
    header: str = ""
    multi_select: bool = False
    free_text: bool = True
    source: str = ""
    stage: str = ""

    def to_question(
        self,
        values: Mapping[str, object] | None = None,
        *,
        data: Mapping[str, Any] | None = None,
        phase: str | None = None,
        stage: str | None = None,
        options: Sequence[tuple[str, str]] | None = None,
    ) -> Question:
        """Build an :class:`~gsd_langgraph.interaction.Question`, rendering placeholders in text and options."""
        from gsd_langgraph.interaction import Option, Question

        vals = dict(values or {})
        opts = options if options is not None else self.options
        return Question(
            id=self.id,
            text=render_template(self.text, vals, name=self.id),
            header=self.header,
            options=tuple(
                Option(
                    label=render_template(label, vals, name=self.id),
                    description=render_template(desc, vals, name=self.id),
                    recommended=(self.recommended is not None and label == self.recommended),
                )
                for label, desc in opts
            ),
            multi_select=self.multi_select,
            free_text=self.free_text,
            stage=stage if stage is not None else self.stage,
            phase=phase,
            source=self.source,
            data=dict(data or {}),
        )


def _home_normalise(path: str) -> str:
    path = path.strip().strip("`'\"").lstrip("@")
    for form in _HOME_FORMS:
        if path.startswith(form):
            return "~/" + path[len(form) :]
    # An absolute path into a home directory's installer tree.
    for marker in ("/.claude/", "/.gsd/agent/"):
        idx = path.find(marker)
        if path.startswith("/") and idx >= 0:
            return "~" + path[idx:]
    if path.startswith("./.claude/"):
        return "~/" + path[2:]
    return path


def _key_of(rel: str) -> str:
    return rel[:-3] if rel.endswith(".md") else rel


@functools.cache
def _load_directory(root: str) -> Mapping[str, str]:
    """Key -> text for every text file under ``root`` (a pure function of the package data)."""
    base = Path(root)
    out: dict[str, str] = {}
    if base.is_dir():
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.suffix in _TEXT_SUFFIXES and "__pycache__" not in path.parts:
                rel = path.relative_to(base).as_posix()
                out[_key_of(rel)] = path.read_text(encoding="utf-8")
    return MappingProxyType(out)


class PromptRegistry:
    """Immutable mapping of keys to texts, with overrides, roles, questions, data and virtual paths."""

    def __init__(self, texts: Mapping[str, str], overrides: Mapping[str, str] | None = None) -> None:
        self._base = texts
        self._overrides: Mapping[str, str] = MappingProxyType(dict(overrides or {}))

    # -- construction -----------------------------------------------------------------------
    @classmethod
    def default(cls) -> PromptRegistry:
        """The registry of the package data shipped in the wheel."""
        return cls(_load_directory(str(DATA_ROOT)))

    @classmethod
    def from_directory(cls, root: str | Path) -> PromptRegistry:
        """A registry over another data directory laid out like ``prompts/data``."""
        return cls(_load_directory(str(Path(root).resolve())))

    def with_override(self, key: str, text: str) -> PromptRegistry:
        """A new registry in which ``key`` has ``text``; every other entry is unchanged."""
        return PromptRegistry(self._base, {**self._overrides, _key_of(key): text})

    def with_overrides(self, overrides: Mapping[str, str]) -> PromptRegistry:
        """A new registry with several entries overridden."""
        return PromptRegistry(
            self._base, {**self._overrides, **{_key_of(k): v for k, v in overrides.items()}}
        )

    # -- texts ------------------------------------------------------------------------------
    def keys(self) -> Iterator[str]:
        """Every key, base and overrides."""
        yield from sorted(set(self._base) | set(self._overrides))

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        key = _key_of(key)
        return key in self._overrides or key in self._base

    def has(self, key: str) -> bool:
        """True when ``key`` exists."""
        return key in self

    def text(self, key: str, *, compact: bool = False) -> str:
        """The text of ``key``; with ``compact``, its ``.compact`` variant when one exists.

        A caller's override wins over the variant choice: an override of ``<key>.compact`` serves
        compact requests, and an override of ``<key>`` alone serves every request for ``key``,
        compact or not, since the caller replaced the role and the upstream compact text no longer
        describes it.
        """
        key = _key_of(key)
        if compact:
            compact_key = f"{key}.compact"
            if compact_key in self._overrides:
                return self._overrides[compact_key]
            if key in self._overrides:
                return self._overrides[key]
            if compact_key in self._base:
                key = compact_key
        if key in self._overrides:
            return self._overrides[key]
        try:
            return self._base[key]
        except KeyError:
            raise PromptNotFound(key) from None

    def render(
        self, key: str, values: Mapping[str, object], *, compact: bool = False, trim: bool = False
    ) -> str:
        """Render ``key`` with ``values`` (strict placeholders; see :mod:`gsd_langgraph.prompts.render`)."""
        return render_template(self.text(key, compact=compact), values, name=key, trim=trim)

    # -- roles ------------------------------------------------------------------------------
    def role(self, key: str, *, compact: bool = False) -> RoleSpec:
        """The agent definition at ``key``: frontmatter fields and the body."""
        meta, body = parse_frontmatter(self.text(key, compact=compact))
        tools_raw = meta.get("tools", ())
        if isinstance(tools_raw, str):
            tools = tuple(t.strip() for t in tools_raw.split(",") if t.strip())
        elif isinstance(tools_raw, list | tuple):
            tools = tuple(str(t).strip() for t in tools_raw if str(t).strip())
        else:
            tools = ()
        return RoleSpec(
            key=_key_of(key),
            name=str(meta.get("name") or key.rsplit("/", 1)[-1]),
            description=str(meta.get("description") or ""),
            tools=tools,
            body=body.lstrip("\n"),
            frontmatter=MappingProxyType(dict(meta)),
        )

    def system_prompt(
        self,
        role: str,
        *,
        compact: bool = False,
        contributions: Sequence[str] = (),
        context_profile: str | None = None,
        language: str | None = None,
    ) -> str:
        """The system prompt of an agent role, in upstream's order.

        The context profile (``core/contexts/<profile>``, chosen by ``config.context``), the agent
        body, the fragments contributed into the role by hooks, and, when ``language`` is set, the
        response-language directive followed by ``response_language: <language>``, the line
        upstream passes into every spawned subagent prompt.
        """
        parts: list[str] = []
        if context_profile:
            profile_key = f"core/contexts/{context_profile}"
            if profile_key in self:
                parts.append(self.text(profile_key).strip())
        body = self.role(role, compact=compact).body
        if _key_of(role).startswith(("core/workflows/", "core/commands/")):
            # A session-model role: the runtime expanded the @-lines of a workflow or command before the
            # model saw it (agent definitions are read as written, and their references through Read).
            body = self.expand_includes(body, compact=compact)
        parts.append(body.strip())
        parts.extend(c.strip() for c in contributions if c and c.strip())
        if language:
            directive = "core/references/response-language-directive"
            if directive in self:
                parts.append(self.text(directive).strip())
            parts.append(f"response_language: {language}")
        return "\n\n".join(parts) + "\n"

    # -- questions and data -------------------------------------------------------------------
    @functools.cached_property
    def _questions(self) -> Mapping[str, QuestionSpec]:
        out: dict[str, QuestionSpec] = {}
        for key in self.keys():
            if not key.endswith(".toml") or "/questions/" not in key:
                continue
            parsed = tomllib.loads(self.text(key))
            stage = key.rsplit("/", 1)[-1][: -len(".toml")]
            for entry in parsed.get("question", []):
                options: list[tuple[str, str]] = []
                for opt in entry.get("options", []):
                    if isinstance(opt, str):
                        options.append((opt, ""))
                    else:
                        options.append((str(opt["label"]), str(opt.get("description", ""))))
                spec = QuestionSpec(
                    id=str(entry["id"]),
                    text=str(entry["text"]),
                    options=tuple(options),
                    recommended=entry.get("recommended"),
                    header=str(entry.get("header", "")),
                    multi_select=bool(entry.get("multi_select", False)),
                    free_text=bool(entry.get("free_text", True)),
                    source=str(entry.get("source", "")),
                    stage=str(entry.get("stage", stage)),
                )
                if spec.id in out:
                    raise ValueError(f"question id {spec.id!r} is defined twice")
                out[spec.id] = spec
        return MappingProxyType(out)

    def question(self, qid: str) -> QuestionSpec:
        """The carried question ``qid`` (from ``core/questions/*.toml`` or ``pi/questions/*.toml``)."""
        try:
            return self._questions[qid]
        except KeyError:
            raise PromptNotFound(qid) from None

    def questions(self) -> Mapping[str, QuestionSpec]:
        """Every carried question by id."""
        return self._questions

    def data(self, key: str) -> Any:
        """Parsed data carried as TOML or JSON (``core/guards.toml`` or ``core/guards``)."""
        for candidate in (key, f"{key}.toml", f"{key}.json"):
            if candidate in self:
                text = self.text(candidate)
                return tomllib.loads(text) if candidate.endswith(".toml") else json.loads(text)
        raise PromptNotFound(key)

    # -- virtual installer paths ---------------------------------------------------------------
    def resolve_virtual(self, path: str) -> str | None:
        """The key served at an upstream installer path, or ``None`` when the path is not one."""
        norm = _home_normalise(path)
        for prefix, key_prefix in _VIRTUAL_PREFIXES:
            if norm.startswith(prefix):
                key = _key_of(key_prefix + norm[len(prefix) :])
                return key if key in self else None
        return None

    def virtual_files(self) -> Mapping[str, str]:
        """Canonical installer path -> key, for every carried file under a virtual root."""
        out: dict[str, str] = {}
        for key in self.keys():
            if key.endswith(".compact"):
                continue
            suffix = "" if Path(key).suffix in _TEXT_SUFFIXES else ".md"
            if key.startswith("core/"):
                out[f"~/.claude/gsd-core/{key[5:]}{suffix}"] = key
            elif key.startswith("pi/"):
                out[f"~/.gsd/agent/extensions/gsd/{key[3:]}{suffix}"] = key
        return MappingProxyType(out)

    def expand_includes(self, text: str, *, compact: bool = False, _depth: int = 0) -> str:
        """Replace each ``@path`` line that names a carried file by that file's text, recursively."""
        if _depth > 8:
            return text

        def replace(match: re.Match[str]) -> str:
            key = self.resolve_virtual(match.group("path"))
            if key is None:
                return match.group(0)
            body = self.text(key, compact=compact)
            return self.expand_includes(body, compact=compact, _depth=_depth + 1).rstrip("\n")

        return _INCLUDE_RE.sub(replace, text)


def find_references(text: str) -> list[str]:
    """Upstream installer paths and install-relative paths that a text refers to, in order, deduplicated."""
    seen: dict[str, None] = {}
    for match in _REFERENCE_RE.finditer(text):
        seen.setdefault(match.group(1).rstrip(".,;:)"), None)
    return list(seen)
