"""Skill activation per unit and the ``<available_skills>`` catalogue of the gsd-pi edition.

Ports ``buildSkillActivationBlock`` and ``buildSkillDiscoveryVars`` (``skill-activation.ts``), the
per-unit-type allowlist of ``skill-manifest.ts``, and ``formatSkillsForPrompt``
(``pi-coding-agent/src/core/skills.ts``).  The texts are upstream's, carried as X1 data in
``prompts/data/pi/skills.toml``.  The catalogue lists the carried skills, the project skills under
``.agents/skills/``, ``.claude/skills/`` and ``.gsd/skills/`` and the caller's skills; for a unit
type with a manifest entry it is scoped to that allowlist (``skill-activation.ts:305``).

Upstream's recommendations block is never rendered at the pinned commit: the guard
``resolveSkillManifest(unitType) === null`` (``skill-activation.ts:309``) leaves it an empty list
for every unit type, with or without a manifest.  The port keeps that behaviour.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

from gsd_langgraph.config import PiConfig
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.skills import Skill, SkillCatalog

SAFE_SKILL_NAME = re.compile(r"^[a-z0-9][a-z0-9-]*$")


def _data(prompts: PromptRegistry) -> dict[str, Any]:
    data: dict[str, Any] = prompts.data("pi/skills.toml")
    return data


def _unescape(raw: str) -> str:
    """Undo the template-literal escapes of a ``.raw`` X1 entry."""
    return raw.replace("\\`", "`").replace('\\"', '"')


def manifest_for(prompts: PromptRegistry, unit_type: str | None) -> list[str] | None:
    """The allowlist of a unit type (``resolveSkillManifest``), or ``None`` (every skill)."""
    if not unit_type:
        return None
    entry = _data(prompts).get(f"manifest.{unit_type}")
    if entry is None:
        return None
    return [name.strip().lower() for name in re.findall(r'"([^"]+)"', entry["text"])]


def normalize_reference(ref: str) -> str:
    """``normalizeSkillReference`` (``skill-activation.ts:20``)."""
    normalized = ref.replace("\\", "/").strip()
    base = normalized.rsplit("/", 1)[-1]
    base = re.sub(r"\.md$", "", base, flags=re.IGNORECASE)
    if re.fullmatch(r"SKILL", base, flags=re.IGNORECASE):
        stripped = re.sub(r"/SKILL(?:\.md)?$", "", normalized, flags=re.IGNORECASE)
        base = stripped.rsplit("/", 1)[-1]
    return base.strip().lower()


def tokenize_context(*parts: str | None) -> set[str]:
    """``tokenizeSkillContext`` (``skill-activation.ts:29``)."""
    tokens: set[str] = set()

    def add(raw: str) -> None:
        value = raw.strip().lower()
        if not value or len(value) < 2:
            return
        tokens.add(value)
        tokens.add(re.sub(r"[-_]+", " ", value))
        tokens.add(re.sub(r"\s+", "-", value))
        tokens.add(re.sub(r"\s+", "", value))

    for part in parts:
        if not part:
            continue
        for match in re.findall(r"[a-z0-9][a-z0-9+.#/_-]{1,}", part.lower()):
            add(match)
            for piece in re.split(r"[^a-z0-9+.#]+", match):
                if len(piece) >= 3:
                    add(piece)
    return tokens


def _tokenize_unit_type(unit_type: str | None) -> set[str]:
    value = (unit_type or "").strip().lower()
    if not value:
        return set()
    return {value, re.sub(r"[-_]+", " ", value), re.sub(r"[-_\s]+", "", value)}


def _skill_matches(skill: Skill, tokens: set[str]) -> bool:
    hay = [skill.name.lower(), re.sub(r"[-_]+", " ", skill.name.lower()), skill.description.lower()]
    return any(len(t) >= 3 and any(t in h for h in hay) for t in tokens)


def _rule_matches(when: str, tokens: set[str], unit_type: str | None) -> bool:
    when_tokens = tokenize_context(when)
    if any(t in tokens or any(t in c or c in t for c in tokens) for t in when_tokens):
        return True
    return any(t in when_tokens for t in _tokenize_unit_type(unit_type))


def _names(refs: Iterable[Any]) -> list[str]:
    return [normalize_reference(str(r)) for r in refs if str(r).strip()]


def skill_activation_block(
    prompts: PromptRegistry,
    catalog: SkillCatalog,
    config: PiConfig,
    *,
    unit_type: str | None,
    context: Sequence[str | None] = (),
    skills_used: Sequence[str] = (),
) -> str:
    """``{{skillActivation}}`` of a unit (``buildSkillActivationBlock``), or ``""`` when nothing applies.

    Activated: ``always_use_skills``; ``skill_rules`` whose ``when`` matches the unit's context or
    type (with their ``avoid``); ``prefer_skills`` that match the context; the task plan's
    ``skills_used``; and with ``skill_discovery: auto`` the manifest-scoped skills matching the
    context.  Avoided and uninstalled skills are dropped; names are sorted.
    """
    tokens = tokenize_context(*context)
    visible = list(catalog.skills)
    installed = {normalize_reference(s.name): s for s in visible}
    allow = manifest_for(prompts, unit_type)
    scoped = visible if allow is None else [s for s in visible if s.name.strip().lower() in set(allow)]
    avoided = set(_names(config.avoid_skills))
    matched: set[str] = set(_names(config.always_use_skills))
    for rule in config.skill_rules:
        if not isinstance(rule, dict) or not _rule_matches(str(rule.get("when", "")), tokens, unit_type):
            continue
        matched.update(_names([*rule.get("use", []), *rule.get("prefer", [])]))
        avoided.update(_names(rule.get("avoid", [])))
    preferred = set(_names(config.prefer_skills))
    for skill in visible:
        name = normalize_reference(skill.name)
        if name in preferred and _skill_matches(skill, tokens):
            matched.add(name)
    matched.update(normalize_reference(s) for s in skills_used)
    if (config.skill_discovery or "suggest") == "auto":
        for skill in scoped:
            name = normalize_reference(skill.name)
            if name not in matched and name not in avoided and _skill_matches(skill, tokens):
                matched.add(name)
    ordered = sorted(n for n in matched if n in installed and n not in avoided)
    safe = [n for n in ordered if SAFE_SKILL_NAME.match(n)]
    if not safe:
        return ""
    data = _data(prompts)
    policy = " ".join(data[f"activation.read_policy.{i}"]["text"] for i in range(1, 6))
    reads = ". ".join(
        f"{data['activation.read']['text']}`{_escape_xml(installed[n].location)}`" for n in safe
    )
    return f"<skill_activation>{policy} {reads}.</skill_activation>"


def skill_discovery_vars(prompts: PromptRegistry, config: PiConfig) -> dict[str, str]:
    """``{{skillDiscoveryMode}}`` and ``{{skillDiscoveryInstructions}}`` (``buildSkillDiscoveryVars``)."""
    mode = config.skill_discovery or "suggest"
    data = _data(prompts)
    if mode == "off":
        return {"skillDiscoveryMode": "off", "skillDiscoveryInstructions": data["discovery.off"]["text"]}
    key = "discovery.auto.raw" if mode == "auto" else "discovery.suggest.raw"
    return {"skillDiscoveryMode": mode, "skillDiscoveryInstructions": "\n" + _unescape(data[key]["text"])}


def _escape_xml(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def available_skills_block(
    prompts: PromptRegistry, catalog: SkillCatalog, unit_type: str | None = None
) -> str:
    """``formatSkillsForPrompt`` over the catalogue, scoped to the unit type's manifest when it has one."""
    allow = manifest_for(prompts, unit_type)
    skills = [s for s in catalog.skills if allow is None or s.name.strip().lower() in set(allow)]
    if not skills:
        return ""
    data = _data(prompts)
    lines = [
        "",
        "",
        data["catalog.intro.1"]["text"],
        data["catalog.intro.2"]["text"],
        data["catalog.intro.3"]["text"],
        "",
        "<available_skills>",
    ]
    for skill in skills:
        lines += [
            "  <skill>",
            f"    <name>{_escape_xml(skill.name)}</name>",
            f"    <description>{_escape_xml(skill.description)}</description>",
            f"    <location>{_escape_xml(skill.location)}</location>",
            "  </skill>",
        ]
    lines.append("</available_skills>")
    return "\n".join(lines)


__all__ = [
    "available_skills_block",
    "manifest_for",
    "normalize_reference",
    "skill_activation_block",
    "skill_discovery_vars",
    "tokenize_context",
]
