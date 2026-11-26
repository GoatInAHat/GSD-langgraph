"""Configuration verbs: ``config-get``, ``config-set``, ``config-ensure-section``, ``config-new-project`` and the resolvers."""

from __future__ import annotations

import json
from typing import Any

from gsd_langgraph.config import GSDConfig
from gsd_langgraph.models import PHASE_TYPES, ROUTING_TIERS
from gsd_langgraph.planning.cli import core
from gsd_langgraph.planning.cli.args import is_flag_token
from gsd_langgraph.planning.cli.cfg import (
    VALID_GRANULARITIES,
    VALID_PROFILES,
    assert_known_key,
    dynamic_patterns,
    has_child_keys,
    is_secret_key,
    is_valid_key,
    mask_secret,
    validate_value,
)
from gsd_langgraph.planning.cli.core import Ctx, parse_config_value
from gsd_langgraph.planning.cli.dispatch import parse, parse_spec, verb
from gsd_langgraph.planning.cli.surface import spec_for
from gsd_langgraph.planning.cli.util import mapping

_PROTO = ("__proto__", "prototype", "constructor")
_EFFORTS = ("low", "medium", "high", "xhigh", "max")
_FAILURE_CLASSES = ("quota-exceeded", "classify-handoff-bug", "unknown-failure")


def _set_nested(ctx: Ctx, config: dict[str, Any], key_path: str, value: Any) -> Any:
    keys = key_path.split(".")
    current = config
    for key in keys[:-1]:
        if key in _PROTO:
            ctx.error(f"Invalid config key (prototype pollution guard): {key_path}", core.CONFIG_PARSE_FAILED)
        if not isinstance(current.get(key), dict):
            current[key] = {}
        current = current[key]
    last = keys[-1]
    if last in _PROTO:
        ctx.error(f"Invalid config key (prototype pollution guard): {key_path}", core.CONFIG_PARSE_FAILED)
    previous = current.get(last)
    current[last] = value
    return previous


def _unset_nested(ctx: Ctx, config: dict[str, Any], key_path: str) -> tuple[Any, bool]:
    keys = key_path.split(".")
    current = config
    for key in keys[:-1]:
        if key in _PROTO:
            ctx.error(f"Invalid config key (prototype pollution guard): {key_path}", core.CONFIG_PARSE_FAILED)
        if not isinstance(current.get(key), dict):
            return None, False
        current = current[key]
    last = keys[-1]
    if last in _PROTO:
        ctx.error(f"Invalid config key (prototype pollution guard): {key_path}", core.CONFIG_PARSE_FAILED)
    existed = last in current
    previous = current.pop(last, None)
    return previous, existed


def _emit_value(ctx: Ctx, key: str, value: Any, source: str | None = None) -> None:
    if is_secret_key(key):
        value = mask_secret(value)
        text = value
    else:
        text = source if source is not None else value
    ctx.output(value, "" if text is None else text)


@verb("config-get")
async def config_get(ctx: Ctx, args: list[str]) -> None:
    """``config-get <key.path> [--default v]``: the value of a config key."""
    key = args[1] if len(args) > 1 else None
    if not key:
        ctx.error("Usage: config-get <key.path> [--default <value>]")
    default = ctx.default

    async def absent(message: str, reason: str) -> None:
        if default is not None:
            _emit_value(ctx, key, parse_config_value(default), default)
            return
        schema_default = GSDConfig.from_mapping({}).get(key, _MISSING)
        if schema_default is not _MISSING and schema_default is not None:
            _emit_value(ctx, key, schema_default)
            return
        ctx.error(message, reason)

    data = await ctx.config_json()
    if data is None:
        await absent(f"No config.json found at {ctx.planning_path('config.json')}", core.CONFIG_NO_FILE)
        return
    current: Any = data
    for part in key.split("."):
        if not isinstance(current, dict) or part not in current:
            await absent(f"Key not found: {key}", core.CONFIG_KEY_NOT_FOUND)
            return
        current = current[part]
    _emit_value(ctx, key, current)


_MISSING: Any = object()


@verb("config-set")
async def config_set(ctx: Ctx, args: list[str]) -> None:
    """``config-set <key.path> <value> [--dry-run]``: set (or, for ``null``, unset) a config key."""
    parsed = parse(ctx, args, "config-set")
    dry_run = bool(parsed.get("dry-run"))
    if len(args) < 3 or not args[1]:
        ctx.error("Usage: config-set <key.path> <value>", core.USAGE)
    key, raw = args[1], args[2]
    assert_known_key(ctx, key)
    value = parse_config_value(raw)
    data = await ctx.config_json() or {}
    secret = is_secret_key(key)
    if value is None:
        previous, existed = _unset_nested(ctx, data, key)
        masked_prev = mask_secret(previous) if secret and previous is not None else previous
        if dry_run:
            payload = {
                "dry_run": True,
                "would_unset": True,
                "key": key,
                "value": None,
                "previousValue": masked_prev,
            }
            ctx.output({**payload, **({"masked": True} if secret else {})}, f"{key} unset (dry run)")
            return
        await ctx.write_config(data)
        result = {"updated": existed, "unset": True, "key": key, "value": None, "previousValue": masked_prev}
        ctx.output({**result, **({"masked": True} if secret else {})}, f"{key} unset")
        return
    if key == "project_code":
        value = raw
    value = validate_value(ctx, key, value, raw)
    shown = mask_secret(value) if secret else value
    previous = _set_nested(ctx, data, key, value)
    shown_prev = mask_secret(previous) if secret and previous is not None else previous
    if dry_run:
        ctx.output(
            {
                "dry_run": True,
                "would_update": True,
                "key": key,
                "value": shown,
                "previousValue": shown_prev,
                **({"masked": True} if secret else {}),
            },
            f"{key}={_str(shown)} (dry run)",
        )
        return
    await ctx.write_config(data)
    ctx.output(
        {
            "updated": True,
            "key": key,
            "value": shown,
            "previousValue": shown_prev,
            **({"masked": True} if secret else {}),
        },
        f"{key}={_str(shown)}",
    )


def _str(value: Any) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    if value is None:
        return "null"
    if isinstance(value, dict | list):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return str(value)


def _global_defaults(ctx: Ctx) -> dict[str, Any]:
    if ctx.home is None:
        return {}
    path = ctx.home / ".gsd" / "defaults.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _has_key(ctx: Ctx, env_name: str, file_name: str) -> bool:
    if ctx.env.get(env_name):
        return True
    return ctx.home is not None and (ctx.home / ".gsd" / file_name).exists()


def plan_new_project_config(ctx: Ctx, choices: dict[str, Any]) -> dict[str, Any]:
    """The ``config.json`` a new project gets: upstream's hard-coded defaults, global defaults, then ``choices``."""
    d = GSDConfig.from_mapping({})
    user = dict(_global_defaults(ctx))
    if "depth" in user and "granularity" not in user:
        user["granularity"] = {"quick": "coarse", "standard": "standard", "comprehensive": "fine"}.get(
            user["depth"], user["depth"]
        )
        del user["depth"]
    hardcoded: dict[str, Any] = {
        "model_profile": d.get("model_profile"),
        "commit_docs": d.get("commit_docs"),
        "parallelization": d.get("parallelization"),
        "search_gitignored": d.get("search_gitignored"),
        "brave_search": _has_key(ctx, "BRAVE_API_KEY", "brave_api_key"),
        "firecrawl": _has_key(ctx, "FIRECRAWL_API_KEY", "firecrawl_api_key"),
        "exa_search": _has_key(ctx, "EXA_API_KEY", "exa_api_key"),
        "tavily_search": _has_key(ctx, "TAVILY_API_KEY", "tavily_api_key"),
        "ref_search": _has_key(ctx, "REF_API_KEY", "ref_api_key"),
        "perplexity": _has_key(ctx, "PERPLEXITY_API_KEY", "perplexity_api_key"),
        "jina": _has_key(ctx, "JINA_API_KEY", "jina_api_key"),
        "git": {
            "branching_strategy": d.get("git.branching_strategy"),
            "create_tag": True,
            "repo_tagging": "single",
            "phase_branch_template": d.get("git.phase_branch_template"),
            "milestone_branch_template": d.get("git.milestone_branch_template"),
            "quick_branch_template": d.get("git.quick_branch_template"),
        },
        "workflow": {
            "research": True,
            "plan_check": True,
            "verifier": True,
            "nyquist_validation": True,
            "auto_advance": False,
            "node_repair": True,
            "node_repair_budget": 2,
            "ui_phase": True,
            "ui_safety_gate": True,
            "ai_integration_phase": True,
            "api_coverage_gate": True,
            "human_verify_mode": "end-of-phase",
            "context_guard_mode": "warn",
            "text_mode": False,
            "compact_content": False,
            "research_before_questions": False,
            "discuss_mode": "discuss",
            "skip_discuss": False,
            "code_review": True,
            "code_review_depth": "standard",
            "code_review_command": None,
            "pattern_mapper": True,
            "plan_bounce": False,
            "plan_bounce_script": None,
            "plan_bounce_passes": 2,
            "auto_prune_state": False,
            "post_planning_gaps": d.get("workflow.post_planning_gaps"),
            "security_enforcement": d.get("workflow.security_enforcement"),
            "security_asvs_level": d.get("workflow.security_asvs_level"),
            "security_block_on": d.get("workflow.security_block_on"),
        },
        "ship": {"pr_body_sections": []},
        "hooks": {"context_warnings": True},
        "project_code": None,
        "phase_naming": "sequential",
        "agent_skills": {},
        "instruction_file": d.get("instruction_file"),
        "plan_review": {"source_grounding": True, "source_grounding_authority": "grep"},
    }
    safe_user = {k: v for k, v in user.items() if k != "runtime"}
    config: dict[str, Any] = {**hardcoded, **safe_user, **choices}
    for section in ("git", "workflow", "ship", "hooks", "agent_skills", "plan_review"):
        config[section] = {
            **hardcoded[section],
            **mapping(user.get(section)),
            **mapping(choices.get(section)),
        }
    return config


@verb("config-ensure-section")
async def config_ensure_section(ctx: Ctx, args: list[str]) -> None:
    """``config-ensure-section``: create ``.planning/config.json`` with the defaults when there is none."""
    path = ctx.planning_path("config.json")
    if await ctx.exists(path):
        ctx.output({"created": False, "reason": "already_exists"}, "exists")
        return
    await ctx.write_config(plan_new_project_config(ctx, {}))
    ctx.output({"created": True, "path": ".planning/config.json"}, "created")


def _is_plain(value: Any) -> bool:
    return isinstance(value, dict)


def _validate_choices(ctx: Ctx, choices: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    checked: dict[str, Any] = {}
    for key, value in choices.items():
        kp = f"{prefix}.{key}" if prefix else key
        if key == "":
            assert_known_key(ctx, kp)
        if "." in key:
            head = f"{prefix}.{key.split('.', 1)[0]}" if prefix else key.split(".", 1)[0]
            inside_id = bool(prefix) and any(p.search(head) and p.search(kp) for _, p in dynamic_patterns())
            if not inside_id:
                ctx.error(
                    f'Invalid choice key "{key}" for config-new-project. Nest it instead of using a dotted key, '
                    'e.g. {"workflow":{"research":true}}.',
                    core.CONFIG_INVALID_KEY,
                )
        if _is_plain(value) and (not is_valid_key(kp) or has_child_keys(kp)):
            if not value and not is_valid_key(kp) and not has_child_keys(kp):
                assert_known_key(ctx, kp)
            section = _validate_choices(ctx, value, kp)
            if section:
                checked[key] = section
            continue
        if not is_valid_key(kp) and has_child_keys(kp):
            ctx.error(
                f'Invalid choice "{kp}" for config-new-project: it is a section, so its value must be an object '
                'of settings, e.g. {"workflow":{"research":true}}.',
                core.CONFIG_INVALID_KEY,
            )
        assert_known_key(ctx, kp)
        shown = value if isinstance(value, str) else json.dumps(value)
        stored = None if value is None else validate_value(ctx, kp, value, shown)
        if any(seg in _PROTO for seg in kp.split(".")):
            ctx.error(f"Invalid config key (prototype pollution guard): {kp}", core.CONFIG_PARSE_FAILED)
        if value is None:
            continue
        checked[key] = stored
    return checked


@verb("config-new-project")
async def config_new_project(ctx: Ctx, args: list[str]) -> None:
    """``config-new-project [choices-json] [--dry-run]``: create ``config.json`` from the user's choices."""
    parsed = parse(ctx, args, "config-new-project")
    positionals = [a for a in args[1:] if not is_flag_token(a)]
    if len(positionals) > 1:
        ctx.error(
            f"Unexpected argument for config-new-project: {positionals[1]}. "
            "Usage: config-new-project [choices-json] [--dry-run]",
            core.USAGE,
        )
    choices: dict[str, Any] = {}
    if positionals and positionals[0].strip():
        try:
            loaded = json.loads(positionals[0])
        except ValueError as exc:
            ctx.error(f"Invalid JSON for config-new-project: {exc}")
        if not isinstance(loaded, dict):
            ctx.error(
                "Invalid choices for config-new-project: expected a JSON object of config keys.", core.USAGE
            )
        choices = loaded
    checked = _validate_choices(ctx, choices)
    if await ctx.exists(ctx.planning_path("config.json")):
        ctx.output({"created": False, "reason": "already_exists"}, "exists")
        return
    config = plan_new_project_config(ctx, checked)
    if parsed.get("dry-run"):
        preview = {k: (mask_secret(v) if is_secret_key(k) else v) for k, v in config.items()}
        ctx.output(
            {"dry_run": True, "would_create": True, "path": ".planning/config.json", "config": preview},
            "would create (dry run)",
        )
        return
    await ctx.write_config(config)
    ctx.output({"created": True, "path": ".planning/config.json"}, "created")


@verb("config-path")
async def config_path(ctx: Ctx, args: list[str]) -> None:
    """``config-path``: the path of ``config.json``."""
    parse(ctx, args, "config-path")
    path = ctx.planning_path("config.json")
    ctx.output(path, path)


@verb("config-set-model-profile")
async def config_set_model_profile(ctx: Ctx, args: list[str]) -> None:
    """``config-set-model-profile <profile>``: record the model profile."""
    profile = args[1] if len(args) > 1 else None
    if not profile:
        ctx.error(f"Usage: config-set-model-profile <{'|'.join(VALID_PROFILES)}>")
    normalized = profile.lower().strip()
    if normalized not in VALID_PROFILES:
        ctx.error(f"Invalid profile '{profile}'. Valid profiles: {', '.join(VALID_PROFILES)}")
    data = await ctx.config_json()
    if data is None:
        data = plan_new_project_config(ctx, {})
    previous = _set_nested(ctx, data, "model_profile", normalized)
    await ctx.write_config(data)
    previous_profile = previous if isinstance(previous, str) else "balanced"
    changed = previous_profile != normalized
    rows = "\n".join(f"| {agent} | {phase} |" for agent, phase in sorted(PHASE_TYPES.items()))
    table = f"| Agent | Phase type |\n|---|---|\n{rows}"
    note = (
        f"✓ Model profile set to: {normalized} (was: {previous_profile})\n\nAgents will now use:\n\n{table}\n\n"
        "Next spawned agents will use the new profile."
        if changed
        else f"✓ Model profile is already set to: {normalized}\n\nAgents are using:\n\n{table}"
    )
    ctx.output(
        {
            "updated": True,
            "profile": normalized,
            "previousProfile": previous_profile,
            "agentToModelMap": {agent: "inherit" for agent in PHASE_TYPES},
        },
        note,
    )


@verb("resolve-model")
async def resolve_model(ctx: Ctx, args: list[str]) -> None:
    """``resolve-model <agent-type>``: ``{model, profile, effort, tier}``.

    The caller's ``ModelRegistry`` chooses the model of a role, so the model is always ``inherit``.
    """
    parse(ctx, args, "resolve-model")
    agent = args[1] if len(args) > 1 else None
    if not agent:
        ctx.error("agent-type required")
    config = await ctx.config()
    profile = config.get("model_profile") or "balanced"
    effort = await _effort(ctx, agent)
    tier = ROUTING_TIERS.get(agent, "standard")
    result: dict[str, Any] = {"model": "inherit", "profile": profile, "effort": effort, "tier": tier}
    if agent not in PHASE_TYPES:
        result["unknown_agent"] = True
    ctx.output(result, "inherit")


async def _effort(ctx: Ctx, agent: str, override: str | None = None) -> str:
    if override in _EFFORTS:
        return str(override)
    config = await ctx.config()
    for key in (f"effort.agent_overrides.{agent}",):
        value = config.get(key)
        if isinstance(value, str) and value in _EFFORTS:
            return value
    tier = ROUTING_TIERS.get(agent)
    if tier:
        value = config.get(f"effort.routing_tier_defaults.{tier}")
        if isinstance(value, str) and value in _EFFORTS:
            return value
    value = config.get("effort.default")
    return value if isinstance(value, str) and value in _EFFORTS else "high"


@verb("resolve-granularity")
async def resolve_granularity(ctx: Ctx, args: list[str]) -> None:
    """``resolve-granularity <phase-type> [--granularity g]``: ``{granularity, phase_type}``."""
    from gsd_langgraph.planning.cli.args import positional_words

    spec = spec_for("resolve-granularity")
    parsed = parse_spec(ctx, args, spec)
    words = positional_words(args, spec)
    phase_type = words[0] if words else None
    if not phase_type:
        ctx.error("phase-type required")
    override = parsed.get("granularity") or None
    if override and override not in VALID_GRANULARITIES:
        ctx.error(f"invalid granularity '{override}' (valid: {', '.join(VALID_GRANULARITIES)})")
    data = await ctx.config_json() or {}
    granularity = "standard"
    per_phase = (
        data.get("granularities", {}).get(phase_type) if isinstance(data.get("granularities"), dict) else None
    )
    if override:
        granularity = override
    elif per_phase in VALID_GRANULARITIES:
        granularity = per_phase
    elif data.get("granularity") not in (None, ""):
        granularity = data["granularity"]
    elif isinstance(data.get("planning"), dict) and data["planning"].get("granularity") not in (None, ""):
        granularity = data["planning"]["granularity"]
    result: dict[str, Any] = {"granularity": granularity, "phase_type": phase_type}
    from gsd_langgraph.models import PHASE_TYPE_NAMES

    if phase_type not in PHASE_TYPE_NAMES:
        result["unknown_phase_type"] = True
    ctx.output(result, granularity)


@verb("resolve-execution")
async def resolve_execution(ctx: Ctx, args: list[str]) -> None:
    """``resolve-execution <agent-type> [--effort e] [--fast-mode b] [--attempt n] [--failure-class c] [--host h]``."""
    from gsd_langgraph.planning.cli.args import positional_words

    spec = spec_for("resolve-execution")
    parsed = parse_spec(ctx, args, spec)
    failure = parsed.get("failure-class")
    if failure is not None and failure not in _FAILURE_CLASSES:
        ctx.error(f"--failure-class must be one of: {', '.join(_FAILURE_CLASSES)}", core.USAGE)
    attempt = parsed.get("attempt")
    if attempt is not None:
        try:
            if int(attempt) < 0:
                raise ValueError
        except ValueError:
            ctx.error("--attempt requires a non-negative integer", core.USAGE)
    words = positional_words(args, spec)
    if not words:
        ctx.error("agent-type required", core.USAGE)
    if len(words) > 1:
        ctx.error(
            f"resolve-execution requires exactly one agent-type argument; got: {', '.join(words)}", core.USAGE
        )
    agent = words[0]
    config = await ctx.config()
    effort = await _effort(ctx, agent, parsed.get("effort"))
    fast = parsed.get("fast-mode")
    fast_mode = (
        fast == "true" if fast in ("true", "false") else bool(config.get("fast_mode.enabled") or False)
    )
    result: dict[str, Any] = {
        "model": "inherit",
        "profile": config.get("model_profile") or "balanced",
        "effort": effort,
        "effort_rendered": effort,
        "effort_param": None,
        "effort_propagation": "none",
        "effort_requested": effort,
        "effort_clamped": False,
        "effort_clamp_reason": None,
        "effort_effective": effort,
        "effort_effective_source": "resolved",
        "fast_mode": fast_mode,
        "fast_mode_supported": False,
    }
    if parsed.get("host"):
        result["host"] = parsed["host"]
    if agent not in PHASE_TYPES:
        result["unknown_agent"] = True
    if failure is not None:
        result["escalation"] = {
            "class": failure,
            "escalated": False,
            "reason": "provider escalation is the caller's",
        }
    ctx.output(result, effort)
