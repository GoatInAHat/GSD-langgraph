"""The configuration schema and flat view the verbs share: valid keys, value validation, ``loadConfig``'s flat keys.

The valid keys and the dynamic key patterns are upstream's ``config-schema.manifest.json``, carried as
data (``core/cli.toml``, X1).  The flat view (:func:`flat_config`) is what upstream's ``loadConfig``
returns and what ``state load`` prints: nested keys are lifted to the flat names the workflows read
(``branching_strategy``, ``plan_checker``, ``sub_repos`` ...), each with upstream's default.
"""

from __future__ import annotations

import functools
import json
import re
import tomllib
from collections.abc import Mapping
from typing import Any

from gsd_langgraph.config import GSDConfig
from gsd_langgraph.planning.cli import core
from gsd_langgraph.planning.cli.core import Ctx

CONFIG_KEY_SUGGESTIONS = {
    "workflow.nyquist_validation_enabled": "workflow.nyquist_validation",
    "agents.nyquist_validation_enabled": "workflow.nyquist_validation",
    "nyquist.validation_enabled": "workflow.nyquist_validation",
    "hooks.research_questions": "workflow.research_before_questions",
    "workflow.research_questions": "workflow.research_before_questions",
    "workflow.codereview": "workflow.code_review",
    "workflow.review_command": "workflow.code_review_command",
    "workflow.review": "workflow.code_review",
    "workflow.code_review_level": "workflow.code_review_depth",
    "workflow.review_depth": "workflow.code_review_depth",
    "review.model": "review.models.<cli-name>",
    "sub_repos": "planning.sub_repos",
    "plan_checker": "workflow.plan_check",
}

SECRET_KEYS = frozenset(
    {"brave_search", "firecrawl", "exa_search", "tavily_search", "ref_search", "perplexity", "jina"}
)
VALID_PROFILES = ("quality", "balanced", "budget", "adaptive", "inherit")
VALID_GRANULARITIES = ("coarse", "standard", "fine")
VALID_REPO_TAGGING = ("single", "per_repo")
VALID_PHASE_ID_CONVENTIONS = ("sequential", "milestone-prefixed", "bracket")
KNOWN_REVIEWER_SLUGS = ("gemini", "claude", "codex", "coderabbit", "opencode", "qwen", "cursor", "kilo")


@functools.cache
def cli_data() -> Mapping[str, Any]:
    """The X1 data of this package (``core/cli.toml``)."""
    from gsd_langgraph.prompts import DATA_ROOT

    return tomllib.loads((DATA_ROOT / "core" / "cli.toml").read_text(encoding="utf-8"))


def cli_text(key: str) -> str:
    """One carried text of ``core/cli.toml``."""
    return str(cli_data()[key]["text"])


@functools.cache
def valid_keys() -> frozenset[str]:
    """Upstream's ``VALID_CONFIG_KEYS``."""
    return frozenset(json.loads("[" + cli_text("config_schema.valid_keys") + "]"))


@functools.cache
def dynamic_patterns() -> tuple[tuple[str, re.Pattern[str]], ...]:
    """Upstream's ``DYNAMIC_KEY_PATTERNS`` as ``(top level key, compiled regex)``."""
    items = json.loads("[" + cli_text("config_schema.dynamic_key_patterns") + "]")
    return tuple((p["topLevel"], re.compile(p["source"])) for p in items)


def capability_config_schema() -> dict[str, Any]:
    """The ``config`` sections of the carried capability manifests: key -> ``{type, default, values}``."""
    from gsd_langgraph.capabilities import carried_manifests
    from gsd_langgraph.prompts import PromptRegistry

    schema: dict[str, Any] = {}
    try:
        for manifest in carried_manifests(PromptRegistry.default()):
            config = manifest.get("config")
            if isinstance(config, dict):
                schema.update(config)
    except Exception:
        return schema
    return schema


def is_valid_key(key: str) -> bool:
    """True for a key upstream accepts in ``config-set``: a valid key, a dynamic one or a capability's."""
    if key in valid_keys() or key in capability_config_schema():
        return True
    return any(p.search(key) for _, p in dynamic_patterns())


def has_child_keys(key: str) -> bool:
    """True when ``key`` is a section: some valid key lies under it."""
    prefix = key + "."
    if any(k.startswith(prefix) for k in valid_keys()):
        return True
    if any(top == key for top, _ in dynamic_patterns()):
        return True
    return any(k.startswith(prefix) for k in capability_config_schema())


def assert_known_key(ctx: Ctx, key: str) -> None:
    """Refuse an unknown key with upstream's message."""
    suggested = CONFIG_KEY_SUGGESTIONS.get(key)
    if suggested:
        ctx.error(f"Unknown config key: {key}. Did you mean {suggested}?", core.CONFIG_INVALID_KEY)
    if not is_valid_key(key):
        listing = ", ".join(sorted(valid_keys()))
        ctx.error(
            f'Unknown config key: "{key}". Valid keys: {listing}, agent_skills.<agent-type>, '
            "features.<feature_name>, phase_commit_docs.<phase-id>",
            core.CONFIG_INVALID_KEY,
        )


def is_secret_key(key: str) -> bool:
    """True for the keys whose value is a credential flag (shown masked)."""
    return key in SECRET_KEYS


def mask_secret(value: Any) -> Any:
    """A secret value as ``****<last four>`` (booleans are not secrets)."""
    if value is None or isinstance(value, bool):
        return value
    text = str(value)
    return "****" + text[-4:] if len(text) > 4 else "****"


def _enum(ctx: Ctx, value: Any, raw: str, allowed: tuple[str, ...], label: str) -> None:
    if not isinstance(value, str) or value not in allowed:
        ctx.error(f"Invalid {label} '{raw}'. Valid values: {', '.join(allowed)}")


def _bool(ctx: Ctx, key: str, value: Any, raw: str) -> None:
    if not isinstance(value, bool):
        ctx.error(f"Invalid {key} '{raw}'. Must be a boolean (true or false).")


def validate_value(ctx: Ctx, key: str, value: Any, raw: str) -> Any:
    """Upstream's ``validateConfigValue``: refuse a value that is wrong for ``key``; return the value to store."""
    if key == "project_code" and not isinstance(value, str):
        ctx.error(f"Invalid project_code '{raw}'. Must be a string identifier, e.g. \"PROJ\".")
    if key == "context":
        _enum(ctx, value, raw, ("dev", "research", "review"), "context value")
    if key == "mode":
        _enum(ctx, value, raw, ("interactive", "yolo"), "mode")
    if key == "phase_id_convention":
        _enum(ctx, value, raw, VALID_PHASE_ID_CONVENTIONS, "phase_id_convention")
    if key == "workflow.drift_action":
        _enum(ctx, value, raw, ("warn", "auto-remap"), key)
    if key == "workflow.drift_threshold" and (
        not isinstance(value, int) or isinstance(value, bool) or value < 1
    ):
        ctx.error(f"Invalid workflow.drift_threshold '{raw}'. Must be a positive integer.")
    if key == "context_window" and (not isinstance(value, int) or isinstance(value, bool) or value < 1):
        ctx.error(f"Invalid context_window '{raw}'. Must be a positive integer (token count).", core.USAGE)
    if key == "workflow.smart_zone_tokens" and (
        not isinstance(value, int) or isinstance(value, bool) or value < 1
    ):
        ctx.error(
            f"Invalid workflow.smart_zone_tokens '{raw}'. Must be a positive integer (token count).",
            core.USAGE,
        )
    for bool_key in (
        "workflow.post_planning_gaps",
        "workflow.compact_content",
        "workflow.agent_hint_routing",
        "planner.stall_detection_enabled",
        "audit.enabled",
        "git.create_tag",
        "statusline.show_context_tokens",
        "statusline.show_git",
        "plan_review.source_grounding",
    ):
        if key == bool_key:
            _bool(ctx, key, value, raw)
    if key == "git.repo_tagging":
        _enum(ctx, value, raw, VALID_REPO_TAGGING, key)
    if key == "git.protected_branches" and not (
        isinstance(value, list) and value and all(isinstance(b, str) and b.strip() for b in value)
    ):
        ctx.error(
            f"Invalid git.protected_branches '{raw}'. Must be a non-empty array of non-empty branch names."
        )
    if key == "workflow.human_verify_mode":
        _enum(ctx, value, raw, ("mid-flight", "end-of-phase"), key)
    if key == "workflow.context_guard_mode":
        _enum(ctx, value, raw, ("auto", "warn", "off"), key)
    if key == "statusline.context_position":
        _enum(ctx, value, raw, ("front", "end"), key)
    if key == "statusline.state_format":
        _enum(ctx, value, raw, ("full", "compact"), key)
    if key in ("hooks.context_warning_threshold", "hooks.context_critical_threshold"):
        if not isinstance(value, int | float) or isinstance(value, bool) or value < 0 or value > 100:
            ctx.error(
                f"Invalid {key} '{raw}'. Must be a number between 0 and 100 (percent of context window remaining)."
            )
        if key == "hooks.context_warning_threshold" and value == 0:
            ctx.error(
                f"Invalid {key} '{raw}'. 0 is in range but unusable: the monitor requires "
                "hooks.context_critical_threshold < hooks.context_warning_threshold, and no valid critical "
                "value is below 0, so a warning of 0 would always fall back to the 35/25 defaults. "
                "Use a value above 0."
            )
        if key == "hooks.context_critical_threshold" and value == 100:
            ctx.error(
                f"Invalid {key} '{raw}'. 100 is in range but unusable: the monitor requires "
                "hooks.context_critical_threshold < hooks.context_warning_threshold, and no valid warning "
                "value is above 100, so a critical of 100 would always fall back to the 35/25 defaults. "
                "Use a value below 100."
            )
    if key == "hooks.secret_read_exempt" and not (
        isinstance(value, list)
        and all(
            isinstance(e, str)
            and e
            and not e.startswith("/")
            and not re.match(r"^[A-Za-z]:", e)
            and ".." not in e.split("/")
            and not e.endswith("/")
            for e in value
        )
    ):
        ctx.error(
            f"Invalid hooks.secret_read_exempt '{raw}'. Must be an array of repo-relative file paths "
            "(no leading '/', drive prefix, '..' segment or trailing '/'), e.g. [\".env.production\"]."
        )
    if key == "code_quality.fallow.scope":
        _enum(ctx, value, raw, ("phase", "repo"), key)
    if key == "code_quality.fallow.profile":
        _enum(ctx, value, raw, ("minimal", "standard", "strict"), key)
    if key == "plan_review.source_grounding_authority":
        _enum(ctx, value, raw, ("grep", "intel", "treesitter", "lsp", "scip"), key)
    definition = capability_config_schema().get(key)
    if isinstance(definition, dict) and isinstance(definition.get("type"), str):
        kind = definition["type"]
        if kind == "enum" and isinstance(definition.get("values"), list):
            _enum(ctx, value, raw, tuple(str(v) for v in definition["values"]), key)
        elif kind == "boolean":
            _bool(ctx, key, value, raw)
        elif kind == "number" and (not isinstance(value, int | float) or isinstance(value, bool)):
            ctx.error(f"Invalid {key} '{raw}'. Must be a number.")
        elif kind == "string" and not isinstance(value, str):
            ctx.error(f"Invalid {key} '{raw}'. Must be a string.")
    if key == "workflow.security_asvs_level" and (
        not isinstance(value, int) or isinstance(value, bool) or value < 1 or value > 3
    ):
        ctx.error(f"Invalid workflow.security_asvs_level '{raw}'. Must be an integer 1, 2, or 3.")
    leaf = re.match(r"^review\.reviewer_instances\.([a-zA-Z0-9_-]+)\.(cli|model|agent)$", key)
    if leaf:
        name, field = leaf.groups()
        if not re.match(r"^[a-z0-9][a-z0-9-]*$", name):
            ctx.error(f"Invalid reviewer instance name '{name}'. Must match ^[a-z0-9][a-z0-9-]*$.")
        if name in KNOWN_REVIEWER_SLUGS:
            ctx.error(f"Reviewer instance name '{name}' must not equal a built-in reviewer slug.")
        if field == "cli":
            if not isinstance(value, str) or value not in KNOWN_REVIEWER_SLUGS:
                ctx.error(
                    f"Invalid reviewer_instances.{name}.cli '{raw}'. Must be a known reviewer adapter: "
                    f"{', '.join(KNOWN_REVIEWER_SLUGS)}."
                )
        elif not isinstance(value, str):
            ctx.error(f"Invalid reviewer_instances.{name}.{field} '{raw}'. Must be a string.")
    return value


def _get(data: Mapping[str, Any], key: str, section: str | None = None, field: str | None = None) -> Any:
    if data.get(key) is not None:
        return data[key]
    if section and isinstance(data.get(section), dict):
        return data[section].get(field)
    return None


def flat_config(data: Mapping[str, Any]) -> dict[str, Any]:
    """The flat configuration upstream's ``loadConfig`` returns: nested keys lifted, upstream's defaults applied."""
    defaults = GSDConfig.from_mapping({})

    def default(key: str) -> Any:
        return defaults.get(key)

    def nested(section: str, field: str) -> Any:
        value = data.get(section)
        return value.get(field) if isinstance(value, dict) else None

    def pick(value: Any, fallback: Any) -> Any:
        return fallback if value is None else value

    parallelization = data.get("parallelization")
    if isinstance(parallelization, dict) and "enabled" in parallelization:
        parallelization = parallelization["enabled"]
    elif not isinstance(parallelization, bool):
        parallelization = default("parallelization")
    git_default = "git."
    stall = nested("planner", "stall_detection_enabled")
    config: dict[str, Any] = {
        "model_profile": pick(data.get("model_profile"), default("model_profile")),
        "commit_docs": pick(_get(data, "commit_docs", "planning", "commit_docs"), default("commit_docs")),
        "search_gitignored": pick(
            _get(data, "search_gitignored", "planning", "search_gitignored"), default("search_gitignored")
        ),
        "branching_strategy": pick(
            _get(data, "branching_strategy", "git", "branching_strategy"),
            default(git_default + "branching_strategy"),
        ),
        "base_branch": _get(data, "base_branch", "git", "base_branch"),
        "protected_branches": nested("git", "protected_branches"),
        "allow_default_branch_commits": nested("git", "allow_default_branch_commits"),
        "repo_tagging": "per_repo" if nested("git", "repo_tagging") == "per_repo" else "single",
        "phase_branch_template": pick(
            _get(data, "phase_branch_template", "git", "phase_branch_template"),
            default(git_default + "phase_branch_template"),
        ),
        "milestone_branch_template": pick(
            _get(data, "milestone_branch_template", "git", "milestone_branch_template"),
            default(git_default + "milestone_branch_template"),
        ),
        "quick_branch_template": pick(
            _get(data, "quick_branch_template", "git", "quick_branch_template"),
            default(git_default + "quick_branch_template"),
        ),
        "research": pick(_get(data, "research", "workflow", "research"), default("workflow.research")),
        "plan_checker": pick(
            _get(data, "plan_checker", "workflow", "plan_check"), default("workflow.plan_check")
        ),
        "verifier": pick(_get(data, "verifier", "workflow", "verifier"), default("workflow.verifier")),
        "nyquist_validation": pick(
            _get(data, "nyquist_validation", "workflow", "nyquist_validation"),
            default("workflow.nyquist_validation"),
        ),
        "post_planning_gaps": pick(
            _get(data, "post_planning_gaps", "workflow", "post_planning_gaps"),
            default("workflow.post_planning_gaps"),
        ),
        "parallelization": parallelization,
        "brave_search": pick(data.get("brave_search"), default("brave_search")),
        "firecrawl": pick(data.get("firecrawl"), default("firecrawl")),
        "exa_search": pick(data.get("exa_search"), default("exa_search")),
        "mvp_mode": pick(_get(data, "mvp_mode", "workflow", "mvp_mode"), False),
        "tdd_mode": pick(nested("workflow", "tdd_mode"), False),
        "text_mode": pick(_get(data, "text_mode", "workflow", "text_mode"), default("workflow.text_mode")),
        "auto_advance": pick(_get(data, "auto_advance", "workflow", "auto_advance"), False),
        "_auto_chain_active": pick(_get(data, "_auto_chain_active", "workflow", "_auto_chain_active"), False),
        "mode": pick(data.get("mode"), "interactive"),
        "sub_repos": pick(_get(data, "sub_repos", "planning", "sub_repos"), default("planning.sub_repos")),
        "pr_strict": pick(_get(data, "pr_strict", "planning", "pr_strict"), default("planning.pr_strict")),
        "resolve_model_ids": pick(data.get("resolve_model_ids"), default("resolve_model_ids")),
        "context_window": pick(data.get("context_window"), default("context_window")),
        "phase_naming": pick(data.get("phase_naming"), default("phase_naming")),
        "project_code": pick(data.get("project_code"), default("project_code")),
        "subagent_timeout": pick(
            _get(data, "subagent_timeout", "workflow", "subagent_timeout"),
            default("workflow.subagent_timeout"),
        ),
        "planner_stall_detection_enabled": stall if isinstance(stall, bool) else True,
        "model_overrides": data.get("model_overrides") or None,
        "agent_tools": data.get("agent_tools") or None,
        "models": data.get("models") or None,
        "granularity": data.get("granularity") if "granularity" in data else None,
        "granularities": data.get("granularities") or None,
        "planning": data.get("planning") or None,
        "dynamic_routing": data.get("dynamic_routing") or None,
        "runtime": data.get("runtime") or None,
        "model_profile_overrides": data.get("model_profile_overrides") or None,
        "model_policy": data.get("model_policy") or None,
        "effort": data.get("effort") or None,
        "fast_mode": data.get("fast_mode") or None,
        "agent_skills": data.get("agent_skills") or {},
        "agent_skills_security": data.get("agent_skills_security") or None,
        "phase_commit_docs": data.get("phase_commit_docs") or {},
        "manager": data.get("manager") or {},
        "response_language": data.get("response_language") or None,
        "instruction_file": data.get("instruction_file") or default("instruction_file"),
        "claude_md_assembly": data.get("claude_md_assembly") or None,
        "phase_id_convention": data.get("phase_id_convention"),
        "review": {
            "max_prompt_tokens": pick(
                _get(data, "max_prompt_tokens", "review", "max_prompt_tokens"),
                default("review.max_prompt_tokens"),
            )
        },
    }
    for key in (
        "research_before_questions",
        "smart_zone_tokens",
        "inline_plan_threshold",
        "security_enforcement",
    ):
        config[key] = pick(_get(data, key, "workflow", key), default(f"workflow.{key}"))
    for key in (
        "security_asvs_level",
        "security_block_on",
        "compact_content",
        "ai_integration_phase",
        "api_coverage_gate",
    ):
        config[key] = pick(_get(data, key, "workflow", key), default(f"workflow.{key}"))
    return config
