"""The flag surface of every ``gsd-tools`` verb: a port of upstream's ``cli-surface`` registry.

One declaration of every flag a verb accepts, keyed by the canonical verb (``state.load``,
``frontmatter.get``; ``<host>.<sub>`` for a router that switches on a subcommand).  Global flags
(``--raw``, ``--pick``, ``--default``, ``--cwd``, ``--project-dir``, ``--ws``, ``--json-errors``) are
consumed before dispatch and are never declared here.
"""

from __future__ import annotations

from gsd_langgraph.planning.cli.args import ArgSpec

GLOBAL_VALUE_FLAGS = ("cwd", "default", "pick", "project-dir", "ws")
GLOBAL_BOOLEAN_FLAGS = ("json-errors", "raw")
GLOBAL_EQ_FLAGS = ("cwd", "exit-contract", "project-dir")
HELP_TOKENS = ("-h", "--help", "-?", "--h", "--usage")
REJECTED_TOKENS = ("--version", "-v")

DRY_RUN = ("dry-run",)
JSON_FLAG = ("json",)
RUN_LANE_COMMON = ("run-dir", "repo-root", "selected")

CLI_SURFACE: dict[str, ArgSpec] = {
    "resolve-model": ArgSpec(positionals=2),
    "resolve-granularity": ArgSpec(positionals=1, free_positionals=True, value_flags=("granularity",)),
    "resolve-execution": ArgSpec(
        positionals=1,
        free_positionals=True,
        value_flags=("attempt", "effort", "failure-class", "fast-mode", "host"),
        eq_flags=("attempt", "effort", "failure-class", "fast-mode"),
        non_empty_flags=("attempt", "effort", "failure-class", "fast-mode", "host"),
        empty_value_flags=("attempt", "effort", "failure-class", "fast-mode", "host"),
        empty_eq_flags=("attempt", "effort", "failure-class", "fast-mode"),
        reject_short_flags=True,
        unknown_flag_message="Unknown flag for resolve-execution: {flag}",
    ),
    "config-set": ArgSpec(positionals=3, boolean_flags=DRY_RUN),
    "config-new-project": ArgSpec(
        positionals=1,
        free_positionals=True,
        boolean_flags=DRY_RUN,
        reject_short_flags=True,
        unknown_flag_message="Unknown flag for config-new-project: {flag}",
    ),
    "config-path": ArgSpec(positionals=1),
    "migrate-config": ArgSpec(positionals=1),
    "research-store.get": ArgSpec(positionals=3, value_flags=("kind",)),
    "research-store.put": ArgSpec(
        positionals=3,
        value_flags=("confidence", "content", "kind", "provider", "source"),
        required_flags=("confidence", "content", "kind", "provider", "source"),
    ),
    "research-plan": ArgSpec(positionals=1, value_flags=("input",), required_flags=("input",)),
    "stamp-codebase-map": ArgSpec(positionals=1, value_flags=("files",), bare_empty_flags=("files",)),
    "select-revert-commits": ArgSpec(
        positionals=1, value_flags=("phase", "plan", "range"), required_flags=("range",)
    ),
    "commit": ArgSpec(
        positionals=1,
        free_positionals=True,
        boolean_flags=("amend", "no-verify"),
        list_flags=("files", "files-removed"),
    ),
    "check-commit": ArgSpec(positionals=1),
    "project-context": ArgSpec(positionals=1),
    "commit-docs-guard.disable": ArgSpec(positionals=2),
    "commit-docs-guard.enable": ArgSpec(positionals=2),
    "commit-to-subrepo": ArgSpec(positionals=2, list_flags=("files",)),
    "pr-subrepo": ArgSpec(positionals=1, free_positionals=True, value_flags=("branch", "repo")),
    "verify-summary": ArgSpec(positionals=2, value_flags=("check-count",)),
    "template.select": ArgSpec(positionals=3),
    "template.fill": ArgSpec(positionals=3, value_flags=("fields", "name", "phase", "plan", "type", "wave")),
    "frontmatter.get": ArgSpec(positionals=3, free_positionals=True, value_flags=("field",)),
    "frontmatter.set": ArgSpec(positionals=3, value_flags=("field", "value")),
    "frontmatter.merge": ArgSpec(positionals=3, value_flags=("data",)),
    "frontmatter.validate": ArgSpec(positionals=3, value_flags=("schema",)),
    "current-timestamp": ArgSpec(positionals=2),
    "runtime-identity": ArgSpec(positionals=1),
    "project-instruction-file": ArgSpec(
        positionals=1, free_positionals=True, value_flags=("runtime",), eq_flags=("runtime",)
    ),
    "list-todos": ArgSpec(positionals=2),
    "list-seeds": ArgSpec(positionals=2),
    "verify-path-exists": ArgSpec(positionals=2),
    "quick-tasks-append": ArgSpec(
        positionals=1, free_positionals=True, value_flags=("directory", "quick-id", "slug", "status", "task")
    ),
    "quick-tasks-migrate": ArgSpec(positionals=1),
    "normalize-test-command": ArgSpec(positionals=2),
    "resolve-package-manager": ArgSpec(positionals=2),
    "dispatch-should-flatten": ArgSpec(positionals=1, boolean_flags=JSON_FLAG),
    "dispatch-isolation": ArgSpec(
        positionals=1,
        value_flags=("cwd-target", "force-isolation", "phase", "plan", "prompt"),
        boolean_flags=JSON_FLAG,
    ),
    "dispatch-capacity": ArgSpec(positionals=1, boolean_flags=JSON_FLAG),
    "inspect-dispatch-isolation": ArgSpec(
        positionals=1,
        value_flags=("cwd-target", "force-isolation", "phase", "plan", "prompt"),
        bare_empty_flags=("force-isolation", "phase", "plan"),
        boolean_flags=JSON_FLAG,
    ),
    "record-dispatch-isolation": ArgSpec(
        positionals=1,
        value_flags=("harness-flag", "isolation", "phase", "plan"),
        eq_flags=("harness-flag",),
        boolean_flags=("json", "worktree"),
    ),
    "resolve-dispatch-type": ArgSpec(positionals=1, value_flags=("requested",), boolean_flags=JSON_FLAG),
    "resolve-agent": ArgSpec(positionals=1, value_flags=("name",), boolean_flags=JSON_FLAG),
    "agent-skills": ArgSpec(positionals=1, free_positionals=True, boolean_flags=("json", "skills-only")),
    "history-digest": ArgSpec(positionals=1),
    "assumption-delta.scan": ArgSpec(
        positionals=2, free_positionals=True, value_flags=("terms",), boolean_flags=JSON_FLAG
    ),
    "milestone.archive-quick": ArgSpec(positionals=3, boolean_flags=DRY_RUN),
    "milestone.complete": ArgSpec(
        positionals=3,
        boolean_flags=("archive-phases", "archive-quick", "confirm", "dry-run", "force", "no-archive-phases"),
        value_flags=("release-map",),
        bare_empty_flags=("release-map",),
        multiword_flags=("name",),
    ),
    "progress.bar": ArgSpec(positionals=2),
    "stats.json": ArgSpec(positionals=2),
    "uat.classify-coverage": ArgSpec(positionals=2, value_flags=("file", "summary")),
    "uat.complete-session": ArgSpec(positionals=3, value_flags=("message",)),
    "uat.render-checkpoint": ArgSpec(positionals=2, value_flags=("file",)),
    "todo.complete": ArgSpec(
        positionals=3,
        free_positionals=True,
        boolean_flags=DRY_RUN,
        reject_short_flags=True,
        unknown_flag_message="Unknown flag for todo complete: {flag}",
    ),
    "todo.match-phase": ArgSpec(positionals=3),
    "scaffold": ArgSpec(positionals=2, value_flags=("phase",), multiword_flags=("name",)),
    "loop.render-hooks": ArgSpec(
        positionals=3,
        value_flags=("active-cap", "after-fingerprint", "config-dir", "runtime"),
        eq_flags=("active-cap", "after-fingerprint", "config-dir", "runtime"),
        non_empty_flags=("active-cap", "after-fingerprint", "config-dir", "runtime"),
        trim_eq_flags=("active-cap", "after-fingerprint", "config-dir", "runtime"),
    ),
    "phase-plan-index": ArgSpec(positionals=2, boolean_flags=JSON_FLAG),
    "state-snapshot": ArgSpec(positionals=1),
    "summary-extract": ArgSpec(positionals=2, value_flags=("fields",)),
    "websearch": ArgSpec(positionals=2, value_flags=("freshness", "limit")),
    "workstream.complete": ArgSpec(positionals=3),
    "workstream.create": ArgSpec(positionals=3, value_flags=("migrate-name",), boolean_flags=("no-migrate",)),
    "workstream.get": ArgSpec(positionals=2),
    "workstream.list": ArgSpec(positionals=2),
    "workstream.progress": ArgSpec(positionals=2),
    "workstream.set": ArgSpec(positionals=3),
    "workstream.status": ArgSpec(positionals=3),
    "learnings.copy": ArgSpec(positionals=2),
    "learnings.delete": ArgSpec(positionals=3),
    "learnings.list": ArgSpec(positionals=2),
    "learnings.prune": ArgSpec(positionals=2, value_flags=("older-than",), required_flags=("older-than",)),
    "learnings.query": ArgSpec(positionals=2, value_flags=("tag",), required_flags=("tag",)),
    "teams-status": ArgSpec(positionals=1, boolean_flags=("active",)),
    "detect-custom-files": ArgSpec(
        positionals=1, value_flags=("config-dir",), required_flags=("config-dir",)
    ),
    "restore-custom-files": ArgSpec(
        positionals=1,
        value_flags=("config-dir",),
        repeatable_flags=("config-dir",),
        non_empty_flags=("config-dir",),
        required_flags=("config-dir",),
        boolean_flags=("apply",),
    ),
    "prompt-budget": ArgSpec(
        positionals=1,
        value_flags=(
            "budget",
            "context-file",
            "instructions-file",
            "output-metadata",
            "output-prompt",
            "plan-file",
            "project-file",
            "project-md-head-lines",
            "requirements-file",
            "research-file",
            "roadmap-file",
            "safety-margin-pct",
        ),
        repeatable_flags=("plan-file",),
        required_flags=(
            "budget",
            "instructions-file",
            "roadmap-file",
            "plan-file",
            "output-prompt",
            "output-metadata",
        ),
    ),
    "context-predicates": ArgSpec(
        positionals=1,
        value_flags=("class", "contains", "prefix"),
        eq_flags=("class", "contains", "prefix"),
        non_empty_flags=("class", "contains", "prefix"),
        blank_is_missing_flags=("class", "contains", "prefix"),
        eq_reject_prefix={"class": "=", "contains": "=", "prefix": "="},
        missing_value_message="context-predicates: {flag} requires a non-empty value",
    ),
    "update-context": ArgSpec(
        positionals=1,
        value_flags=("config-dir", "runtime"),
        eq_flags=("config-dir", "runtime"),
        non_empty_flags=("config-dir", "runtime"),
        empty_value_flags=("config-dir", "runtime"),
        empty_eq_flags=("config-dir", "runtime"),
        boolean_flags=JSON_FLAG,
    ),
    "classify-confidence": ArgSpec(
        positionals=1,
        value_flags=("ecosystem", "package", "provider"),
        required_flags=("provider",),
        boolean_flags=("verified",),
    ),
    "package-legitimacy.check": ArgSpec(
        positionals=2, free_positionals=True, value_flags=("ecosystem",), required_flags=("ecosystem",)
    ),
    "effort.sync": ArgSpec(
        positionals=2,
        boolean_flags=("apply", "dry-run"),
        value_flags=("config-dir", "runtime"),
        eq_flags=("config-dir", "runtime"),
        non_empty_flags=("config-dir", "runtime"),
        empty_eq_flags=("config-dir", "runtime"),
    ),
    "user-story.validate": ArgSpec(positionals=2, value_flags=("story",)),
    "drift-guard.authority": ArgSpec(positionals=2),
    "drift-guard.phase-status": ArgSpec(positionals=2, value_flags=("phase",)),
    "drift-guard.severity": ArgSpec(
        positionals=2, value_flags=("authority", "status"), required_flags=("status",)
    ),
    "skills-root": ArgSpec(positionals=2),
    "review-lane.availability": ArgSpec(positionals=2, value_flags=RUN_LANE_COMMON),
    "review-lane.dispatch-step": ArgSpec(
        positionals=2, value_flags=(*RUN_LANE_COMMON, "base-sha", "cap-id", "depth", "explicit", "point")
    ),
    "review-lane.explicit-from-argv": ArgSpec(
        positionals=2, value_flags=RUN_LANE_COMMON, passthrough_after="--"
    ),
    "review-lane.flags": ArgSpec(positionals=2, value_flags=RUN_LANE_COMMON),
    "review-lane.invoke": ArgSpec(
        positionals=2,
        value_flags=(*RUN_LANE_COMMON, "agent", "as", "model", "prompt-file", "slug"),
        boolean_flags=("explicit", "json"),
        required_flags=("slug",),
    ),
    "review-lane.plan": ArgSpec(positionals=2, value_flags=RUN_LANE_COMMON),
    "review-lane.sections": ArgSpec(positionals=2, value_flags=RUN_LANE_COMMON),
}


def spec_for(verb: str) -> ArgSpec:
    """The declared spec of ``verb`` (upstream ``specFor``); an undeclared verb is a programming error."""
    try:
        return CLI_SURFACE[verb]
    except KeyError:
        raise KeyError(f"cli-surface: verb {verb!r} has no declared flag spec") from None
