"""Chat models by role: a default, overrides per role and per upstream phase type, fallbacks.

The caller chooses models; any LangChain chat model works.  :meth:`ModelRegistry.for_role`
returns a plain ``BaseChatModel``, because ``langchain.agents.create_agent`` binds tools to it;
fallbacks reach agents as ``ModelFallbackMiddleware`` (see :mod:`gsd_langgraph.agents`) and
plain typed calls as ``model.with_structured_output(M).with_fallbacks([...])``.

:data:`PHASE_TYPES` is upstream's agent-to-phase-type table (``gsd-core/bin/shared/model-catalog.json``,
``agents.*.phaseType``), so a caller can tune by phase type ("one model for planning, another
for verification") without learning the role names, as upstream's ``models.<phase_type>`` does.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase

from langchain_core.language_models import BaseChatModel

PHASE_TYPE_NAMES: tuple[str, ...] = (
    "planning",
    "discuss",
    "research",
    "execution",
    "verification",
    "completion",
)
"""Upstream's phase types (``model-catalog.json`` ``phaseTypes``)."""

PHASE_TYPES: Mapping[str, str] = {
    "gsd-planner": "planning",
    "gsd-roadmapper": "planning",
    "gsd-executor": "execution",
    "gsd-phase-researcher": "research",
    "gsd-project-researcher": "research",
    "gsd-research-synthesizer": "research",
    "gsd-debugger": "execution",
    "gsd-codebase-mapper": "research",
    "gsd-verifier": "verification",
    "gsd-plan-checker": "verification",
    "gsd-integration-checker": "verification",
    "gsd-nyquist-auditor": "verification",
    "gsd-pattern-mapper": "planning",
    "gsd-ui-researcher": "research",
    "gsd-ui-checker": "verification",
    "gsd-ui-auditor": "verification",
    "gsd-doc-writer": "execution",
    "gsd-doc-verifier": "verification",
    "gsd-dom-verifier": "verification",
    "gsd-advisor-researcher": "research",
    "gsd-ai-researcher": "research",
    "gsd-assumptions-analyzer": "discuss",
    "gsd-code-fixer": "execution",
    "gsd-code-reviewer": "verification",
    "gsd-debug-session-manager": "execution",
    "gsd-doc-classifier": "research",
    "gsd-doc-synthesizer": "research",
    "gsd-domain-researcher": "research",
    "gsd-eval-auditor": "verification",
    "gsd-eval-planner": "planning",
    "gsd-framework-selector": "planning",
    "gsd-intel-updater": "research",
    "gsd-mempalace-curator": "research",
    "gsd-security-auditor": "verification",
    "gsd-user-profiler": "research",
}
"""Agent name -> upstream phase type, from ``model-catalog.json`` (``agents.<name>.phaseType``)."""

ROUTING_TIERS: Mapping[str, str] = {
    "gsd-planner": "heavy",
    "gsd-roadmapper": "heavy",
    "gsd-executor": "standard",
    "gsd-phase-researcher": "standard",
    "gsd-project-researcher": "standard",
    "gsd-research-synthesizer": "light",
    "gsd-debugger": "heavy",
    "gsd-codebase-mapper": "light",
    "gsd-verifier": "standard",
    "gsd-plan-checker": "light",
    "gsd-integration-checker": "light",
    "gsd-nyquist-auditor": "light",
    "gsd-pattern-mapper": "light",
    "gsd-ui-researcher": "standard",
    "gsd-ui-checker": "light",
    "gsd-ui-auditor": "light",
    "gsd-doc-writer": "standard",
    "gsd-doc-verifier": "light",
    "gsd-dom-verifier": "light",
    "gsd-advisor-researcher": "standard",
    "gsd-ai-researcher": "standard",
    "gsd-assumptions-analyzer": "heavy",
    "gsd-code-fixer": "standard",
    "gsd-code-reviewer": "standard",
    "gsd-debug-session-manager": "heavy",
    "gsd-doc-classifier": "light",
    "gsd-doc-synthesizer": "standard",
    "gsd-domain-researcher": "standard",
    "gsd-eval-auditor": "standard",
    "gsd-eval-planner": "heavy",
    "gsd-framework-selector": "heavy",
    "gsd-intel-updater": "light",
    "gsd-mempalace-curator": "light",
    "gsd-security-auditor": "heavy",
    "gsd-user-profiler": "heavy",
}
"""Agent name -> upstream routing tier (``agents.<name>.routingTier``), for callers that route by tier."""


def role_name(role: str) -> str:
    """The bare role name of a registry key: ``core/agents/gsd-planner`` -> ``gsd-planner``."""
    return role.rstrip("/").rsplit("/", 1)[-1]


CATCH_ALL = "*"
"""The key of :attr:`ModelRegistry.fallbacks` that applies to every role with no list of its own."""

_PATTERN_CHARS = frozenset("*?[")


def is_role_pattern(key: str) -> bool:
    """True when a registry key is an ``fnmatch`` pattern (it holds ``*``, ``?`` or ``[``)."""
    return not _PATTERN_CHARS.isdisjoint(key)


def _lookup[T](table: Mapping[str, T], role: str, *, skip: frozenset[str] = frozenset()) -> T | None:
    """The entry of ``role``: its key, its bare name, then the first pattern (in insertion order) matching either."""
    bare = role_name(role)
    found = table.get(role) or table.get(bare)
    if found:
        return found
    for key, value in table.items():
        if (
            value
            and key not in skip
            and is_role_pattern(key)
            and (fnmatchcase(role, key) or fnmatchcase(bare, key))
        ):
            return value
    return None


@dataclass(frozen=True)
class ModelRegistry:
    """Models by role.

    Resolution of :meth:`for_role`: the role key as given (``"core/agents/gsd-planner"``), then its
    bare name (``"gsd-planner"``), then the first key that is an ``fnmatch`` pattern matching either
    (``"gsd-*-researcher"``, ``"pi:*"``, ``"reviewer:*"``; in insertion order), then the role's phase
    type (given, or from :data:`PHASE_TYPES`), then ``default``.  Fallbacks are resolved the same way
    through their keys, and ``"*"`` applies last, to every role with no list of its own.
    """

    default: BaseChatModel
    roles: Mapping[str, BaseChatModel] = field(default_factory=dict)
    phase_types: Mapping[str, BaseChatModel] = field(default_factory=dict)
    fallbacks: Mapping[str, Sequence[BaseChatModel]] = field(default_factory=dict)

    def phase_type_of(self, role: str, phase_type: str | None = None) -> str | None:
        """The phase type used for ``role``: the one given, else upstream's table entry."""
        return phase_type or PHASE_TYPES.get(role_name(role))

    def for_role(
        self, role: str, *, phase_type: str | None = None, max_output_tokens: int | None = None
    ) -> BaseChatModel:
        """The chat model for ``role`` (a plain ``BaseChatModel``).

        ``max_output_tokens`` is applied to models that declare a ``max_tokens`` field, by copying
        the model; other models are returned unchanged.
        """
        model = _lookup(self.roles, role)
        if model is None:
            pt = self.phase_type_of(role, phase_type)
            model = self.phase_types.get(pt) if pt else None
        model = model or self.default
        return limit_output(model, max_output_tokens)

    def fallbacks_for(self, role: str, *, max_output_tokens: int | None = None) -> Sequence[BaseChatModel]:
        """Fallback models for ``role``: its own list (by key, bare name or pattern), else the ``"*"`` list, else ``()``."""
        found = (
            _lookup(self.fallbacks, role, skip=frozenset({CATCH_ALL})) or self.fallbacks.get(CATCH_ALL) or ()
        )
        return tuple(limit_output(m, max_output_tokens) for m in found)

    def with_role(self, role: str, model: BaseChatModel) -> ModelRegistry:
        """A new registry with ``role`` mapped to ``model``."""
        return ModelRegistry(self.default, {**self.roles, role: model}, self.phase_types, self.fallbacks)


def limit_output(model: BaseChatModel, max_output_tokens: int | None) -> BaseChatModel:
    """Copy ``model`` with ``max_tokens`` set when it declares that field; otherwise return it unchanged."""
    if max_output_tokens is None:
        return model
    fields = getattr(type(model), "model_fields", {})
    for name in ("max_tokens", "max_output_tokens", "num_predict"):
        if name in fields:
            return model.model_copy(update={name: max_output_tokens})
    return model
