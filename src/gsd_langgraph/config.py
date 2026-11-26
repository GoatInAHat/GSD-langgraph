"""Project configuration of both editions, with upstream's keys and defaults.

:class:`GSDConfig` is gsd-core's ``.planning/config.json``.  Its defaults are upstream's: the
canonical ``CONFIG_DEFAULTS`` (``gsd-core/bin/shared/config-defaults.manifest.json``), the keys
of the shipped template (``gsd-core/templates/config.json``), the defaults documented in
``gsd-core/references/planning-config.md`` and the ``config`` sections of the carried capability
manifests.  The port adds one key, ``instruction_file`` (default ``"CLAUDE.md"``, the name every carried prompt
gives the project's instruction file), the file the project's workflow guidance is written to and
that every agent of the core edition gets under ``# Project Context`` in its system prompt;
upstream derived it from the runtime in use.
``workflow.max_discuss_passes`` is kept although no workflow reads it at the pinned commit.

:class:`PiConfig` is gsd-pi's ``.gsd/PREFERENCES.md`` frontmatter, with the keys of upstream's
template.  Unset keys are ``None``, which means "upstream's default", resolved by the module
that reads the key.

Both models keep unknown keys (``extra="allow"``) and answer any dotted key through ``get``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from gsd_langgraph.workspace.protocol import Workspace

_MISSING: Any = object()


class _Section(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True, populate_by_name=True)


class Gates(_Section):
    """``gates.*``: confirmations the interactive mode asks for."""

    execute_next_plan: bool = True
    confirm_transition: bool = True
    confirm_milestone_scope: bool = True


class Git(_Section):
    """``git.*``: branching, tags and branch templates."""

    branching_strategy: Literal["none", "phase", "milestone"] | str = "none"
    create_tag: bool = True
    repo_tagging: Literal["single", "per_repo"] | str = "single"
    base_branch: str | None = None
    protected_branches: list[str] | None = None
    phase_branch_template: str = "gsd/phase-{phase}-{slug}"
    milestone_branch_template: str = "gsd/{milestone}-{slug}"
    quick_branch_template: str | None = None


class Workflow(_Section):
    """``workflow.*``: the method's switches, including the capability keys of the carried manifests."""

    research: bool = True
    plan_check: bool = True
    verifier: bool = True
    nyquist_validation: bool = True
    ai_integration_phase: bool = True
    api_coverage_gate: bool = True
    agent_hint_routing: bool = True
    human_verify_mode: str = "end-of-phase"
    auto_advance: bool = False
    auto_chain_active: bool = Field(default=False, alias="_auto_chain_active")
    node_repair: bool = True
    node_repair_budget: int = 2
    smart_zone_tokens: int = 100_000
    ui_phase: bool = True
    ui_safety_gate: bool = True
    ui_review: bool = True
    ui_interaction_capture: bool = False
    text_mode: bool = False
    compact_content: bool = False
    research_before_questions: bool = False
    discuss_mode: Literal["discuss", "assumptions"] | str = "discuss"
    skip_discuss: bool = False
    max_discuss_passes: int = 3
    subagent_timeout: int = 300_000
    context_coverage_gate: bool = True
    code_review: bool = True
    code_review_depth: Literal["quick", "standard", "deep"] | str = "standard"
    code_review_depth_overrides: list[Any] = Field(default_factory=list)
    code_review_command: str | None = None
    code_review_point: Literal["execute:post", "execute:wave:post"] | str = "execute:post"
    pattern_mapper: bool = True
    plan_bounce: bool = False
    plan_bounce_script: str | None = None
    plan_bounce_passes: int = 2
    plan_chunked: bool = False
    specless_probe_fallback: bool = True
    inline_plan_threshold: int = 2
    auto_prune_state: bool = False
    post_planning_gaps: bool = True
    security_enforcement: bool = True
    security_asvs_level: int = 1
    security_block_on: Literal["critical", "high", "medium", "low", "none"] | str = "high"
    context_guard_mode: Literal["auto", "warn", "off"] | str = "warn"
    cross_ai_execution: bool = False
    cross_ai_command: str = ""
    cross_ai_timeout: int = 300
    test_gate_timeout: int = 600
    use_worktrees: bool = True
    test_command: str | None = None
    build_command: str | None = None
    mvp_mode: bool = False
    tdd_mode: bool = False
    assumption_delta: bool = True
    windows_enforce: bool = False
    drift_threshold: int = 3
    drift_action: Literal["warn", "auto-remap"] | str = "warn"
    schema_drift_gate: bool = True
    plan_drift_precheck: bool = True
    context_drift_precheck: bool = True
    context_drift_action: Literal["warn", "block"] | str = "warn"
    schema_push_detection: bool = True
    live_dom_uat: bool = False


class Planning(_Section):
    """``planning.*``: where planning documents go and whether they are committed."""

    commit_docs: bool = True
    pr_strict: bool = False
    search_gitignored: bool = False
    sub_repos: list[str] = Field(default_factory=list)
    granularity: Literal["coarse", "standard", "fine"] | str = "standard"
    chunked_parallel: bool = False


class Planner(_Section):
    """``planner.*``."""

    stall_detection_enabled: bool = True


class Hooks(_Section):
    """``hooks.*``: the tool guards that are opt-in, and the context monitor's thresholds."""

    context_warnings: bool = True
    context_warning_threshold: int = 35
    context_critical_threshold: int = 25
    workflow_guard: bool = False
    community: bool = False
    # Kept as given: upstream tolerates a list holding non-strings (filtered) and a value that is not a list
    # (treated as empty); the guards that read these keys do the filtering (validate_commit, secret_read).
    commit_types: Any = None
    secret_read_exempt: Any = None


class Ship(_Section):
    """``ship.*``."""

    pr_body_sections: list[Any] = Field(default_factory=list)


class Graphify(_Section):
    """``graphify.*``."""

    enabled: bool = False
    auto_update: bool = False


class Features(_Section):
    """``features.*``."""

    thinking_partner: bool = False
    global_learnings: bool = False


class Learnings(_Section):
    """``learnings.*``."""

    max_inject: int = 10


class Intel(_Section):
    """``intel.*``."""

    enabled: bool = False


class ManagerFlags(_Section):
    """``manager.flags.*``."""

    discuss: str = ""
    plan: str = ""
    execute: str = ""


class Manager(_Section):
    """``manager.*``."""

    flags: ManagerFlags = Field(default_factory=ManagerFlags)


class Effort(_Section):
    """``effort.*``."""

    default: str = "high"
    routing_tier_defaults: dict[str, str] = Field(
        default_factory=lambda: {"light": "low", "standard": "high", "heavy": "xhigh"}
    )
    agent_overrides: dict[str, str] = Field(default_factory=dict)


class FastMode(_Section):
    """``fast_mode.*``."""

    enabled: bool = False
    routing_tier_defaults: dict[str, bool] = Field(
        default_factory=lambda: {"light": True, "standard": False, "heavy": False}
    )
    agent_overrides: dict[str, bool] = Field(default_factory=dict)


class PlanReview(_Section):
    """``plan_review.*``."""

    source_grounding: bool = True
    source_grounding_authority: str = "grep"


class Review(_Section):
    """``review.*``."""

    max_prompt_tokens: int | None = None


class Capabilities(_Section):
    """``capabilities.*``."""

    strict_known_registries: Any = None
    auto_update: bool = False


class Security(_Section):
    """``security.*``."""

    injection_blocking: bool = False


class Refactor(_Section):
    """``refactor.*`` (refactor-trigger capability)."""

    trigger_enabled: bool = False
    complexity_threshold: int = 15
    complexity_jump_delta: int = 5
    trigger_strict: bool = False


class GSDConfig(BaseModel):
    """gsd-core's ``.planning/config.json`` with upstream's defaults (module docstring).

    Build it with :meth:`from_mapping` (deep-merges a parsed ``config.json`` over the defaults,
    migrating ``depth`` to ``granularity`` as upstream does) or :meth:`load` (reads the file from
    a workspace).  ``get("workflow.code_review")`` answers any dotted key, including keys the
    model does not declare.
    """

    model_config = ConfigDict(extra="allow", frozen=True, populate_by_name=True)

    _explicit: dict[str, Any] = PrivateAttr(default_factory=dict)

    model_profile: Literal["quality", "balanced", "budget", "adaptive", "inherit"] | str = "balanced"
    mode: Literal["interactive", "yolo"] | str = "interactive"
    granularity: Literal["coarse", "standard", "fine"] | str = "standard"
    commit_docs: bool = True
    parallelization: bool | dict[str, Any] = True
    search_gitignored: bool = False
    brave_search: bool = False
    firecrawl: bool = False
    exa_search: bool = False
    resolve_model_ids: bool | str = False
    context_window: int = 200_000
    phase_naming: Literal["sequential", "custom"] | str = "sequential"
    project_code: str | None = None
    phase_id_convention: str | None = None
    claude_md_path: str = "./.claude/CLAUDE.md"
    response_language: str | None = None
    context: Literal["dev", "research", "review"] | str | None = None
    agent_skills: dict[str, str | list[str]] = Field(default_factory=dict)
    model_overrides: dict[str, str] | None = None
    instruction_file: str | None = "CLAUDE.md"
    gates: Gates = Field(default_factory=Gates)
    git: Git = Field(default_factory=Git)
    workflow: Workflow = Field(default_factory=Workflow)
    planning: Planning = Field(default_factory=Planning)
    planner: Planner = Field(default_factory=Planner)
    hooks: Hooks = Field(default_factory=Hooks)
    ship: Ship = Field(default_factory=Ship)
    graphify: Graphify = Field(default_factory=Graphify)
    features: Features = Field(default_factory=Features)
    learnings: Learnings = Field(default_factory=Learnings)
    intel: Intel = Field(default_factory=Intel)
    manager: Manager = Field(default_factory=Manager)
    effort: Effort = Field(default_factory=Effort)
    fast_mode: FastMode = Field(default_factory=FastMode)
    plan_review: PlanReview = Field(default_factory=PlanReview)
    review: Review = Field(default_factory=Review)
    capabilities: Capabilities = Field(default_factory=Capabilities)
    security: Security = Field(default_factory=Security)
    refactor: Refactor = Field(default_factory=Refactor)

    # -- construction ---------------------------------------------------------------------
    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> GSDConfig:
        """Validate a parsed ``config.json`` (missing keys take upstream's defaults)."""
        raw = dict(data or {})
        raw.pop("_comment", None)
        if "depth" in raw and "granularity" not in raw:
            raw["granularity"] = {"quick": "coarse", "standard": "standard", "comprehensive": "fine"}.get(
                str(raw["depth"]), raw["depth"]
            )
        config = cls.model_validate(raw)
        config._explicit = _deep_copy(raw)
        return config

    @classmethod
    async def load(cls, workspace: Workspace, path: str = ".planning/config.json") -> GSDConfig:
        """Read ``path`` from ``workspace``; an absent or unparsable file gives the defaults."""
        if not await workspace.exists(path):
            return cls.from_mapping({})
        try:
            data = json.loads(await workspace.read_text(path))
        except (ValueError, OSError):
            return cls.from_mapping({})
        return cls.from_mapping(data if isinstance(data, dict) else {})

    # -- access ---------------------------------------------------------------------------
    @property
    def explicit(self) -> Mapping[str, Any]:
        """The keys that were present in the loaded file, as given."""
        return self._explicit

    def get(self, key: str, default: Any = None) -> Any:
        """The value of a dotted key (``"workflow.code_review"``), or ``default`` when unknown."""
        value = _walk(self.model_dump(by_alias=True), key)
        return default if value is _MISSING else value

    def is_set(self, key: str) -> bool:
        """True when the dotted key was present in the loaded file."""
        return _walk(self.explicit, key) is not _MISSING

    @property
    def parallelization_enabled(self) -> bool:
        """``parallelization`` normalised to a boolean (upstream accepts ``true`` or ``{"enabled": true}``)."""
        value = self.parallelization
        if isinstance(value, dict):
            return bool(value.get("enabled", True))
        return bool(value)

    @property
    def effective_commit_docs(self) -> bool:
        """Top-level ``commit_docs`` when the file set it, else ``planning.commit_docs`` (upstream's alias rule)."""
        if self.is_set("commit_docs"):
            return bool(self.commit_docs)
        return bool(self.planning.commit_docs)

    @property
    def effective_search_gitignored(self) -> bool:
        """Top-level ``search_gitignored`` when set, else ``planning.search_gitignored``."""
        if self.is_set("search_gitignored"):
            return bool(self.search_gitignored)
        return bool(self.planning.search_gitignored)

    def with_values(self, values: Mapping[str, Any]) -> GSDConfig:
        """A new config with dotted keys set (``{"workflow.research": False}``)."""
        merged = _deep_copy(self.explicit)
        for key, value in values.items():
            _assign(merged, key, value)
        return GSDConfig.from_mapping(merged)


class PiPhases(_Section):
    """``phases.*`` of gsd-pi's preferences."""

    skip_research: bool | None = None
    skip_reassess: bool | None = None
    reassess_after_slice: bool | None = None
    skip_slice_research: bool | None = None
    require_slice_discussion: bool | None = None


class PiConfig(BaseModel):
    """gsd-pi's ``.gsd/PREFERENCES.md`` frontmatter, keys as in upstream's template.

    ``None`` means "not set": the module that reads a key applies upstream's default for it.
    ``headless`` is the port's own key: it selects the non-interactive variants of the guided
    units (upstream chose them by how the harness was started).
    """

    model_config = ConfigDict(extra="allow", frozen=True, populate_by_name=True)

    version: int | None = 1
    mode: str | None = None
    always_use_skills: list[str] = Field(default_factory=list)
    prefer_skills: list[str] = Field(default_factory=list)
    avoid_skills: list[str] = Field(default_factory=list)
    skill_rules: list[Any] = Field(default_factory=list)
    custom_instructions: list[str] = Field(default_factory=list)
    models: dict[str, Any] = Field(default_factory=dict)
    skill_discovery: str | None = None
    skill_staleness_days: int | None = None
    git: dict[str, Any] = Field(default_factory=dict)
    unique_milestone_ids: bool | None = None
    token_profile: str | None = None
    phases: PiPhases = Field(default_factory=PiPhases)
    planning_depth: Literal["light", "deep"] | None = None
    parallel: dict[str, Any] = Field(default_factory=dict)
    reactive_execution: dict[str, Any] = Field(default_factory=dict)
    gate_evaluation: dict[str, Any] = Field(default_factory=dict)
    verification_commands: list[str] = Field(default_factory=list)
    verification_auto_fix: bool | None = None
    verification_max_retries: int | None = None
    uat_dispatch: bool | None = None
    context_window_override: int | None = None
    discussion: dict[str, Any] = Field(default_factory=dict)
    language: str | None = None
    post_unit_hooks: list[Any] = Field(default_factory=list)
    pre_dispatch_hooks: list[Any] = Field(default_factory=list)
    headless: bool = False

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> PiConfig:
        """Validate parsed frontmatter; keys left empty in the file (YAML null) are dropped."""
        cleaned = {k: v for k, v in dict(data or {}).items() if v is not None}
        if isinstance(cleaned.get("phases"), dict):
            cleaned["phases"] = {k: v for k, v in cleaned["phases"].items() if v is not None}
        for key in ("git", "parallel", "reactive_execution", "gate_evaluation", "discussion", "models"):
            if key in cleaned and not isinstance(cleaned[key], dict):
                cleaned.pop(key)
        return cls.model_validate(cleaned)

    @classmethod
    def from_markdown(cls, text: str) -> PiConfig:
        """Parse the YAML frontmatter of a ``PREFERENCES.md``."""
        return cls.from_mapping(parse_frontmatter(text)[0])

    @classmethod
    async def load(cls, workspace: Workspace, path: str = ".gsd/PREFERENCES.md") -> PiConfig:
        """Read ``path`` from ``workspace``; an absent file gives the defaults."""
        if not await workspace.exists(path):
            return cls.from_mapping({})
        return cls.from_markdown(await workspace.read_text(path))

    def get(self, key: str, default: Any = None) -> Any:
        """The value of a dotted key, or ``default`` when unknown or unset."""
        value = _walk(self.model_dump(by_alias=True), key)
        return default if value is _MISSING or value is None else value


_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Split YAML frontmatter from a markdown document: ``(data, body)``; no frontmatter gives ``({}, text)``."""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    try:
        data = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError:
        return {}, text
    return (data if isinstance(data, dict) else {}), text[match.end() :]


def _walk(data: Any, key: str) -> Any:
    current = data
    for part in key.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return _MISSING
        current = current[part]
    return current


def _assign(data: dict[str, Any], key: str, value: Any) -> None:
    parts = key.split(".")
    current = data
    for part in parts[:-1]:
        nxt = current.get(part)
        if not isinstance(nxt, dict):
            nxt = current[part] = {}
        current = nxt
    current[parts[-1]] = value


def _deep_copy(data: Mapping[str, Any]) -> dict[str, Any]:
    copied: dict[str, Any] = json.loads(json.dumps(data, default=str))
    return copied
