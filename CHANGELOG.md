# Changelog

All notable changes to this package are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- gsd-pi: `commit_unit_work` and `unit_commit_message`, the loop's commit of a unit's work and its message, for a hook
  that judges committed work; `LIFECYCLE_ONLY_UNITS` and `CALLER_RETRY_UNITS`.
- gsd-pi: a further milestone of an existing project from a specification (`new_milestone` with `spec`), as upstream's
  headless `new-milestone --context`.
- gsd-pi: the owner's re-validation (`validate_milestone`), as upstream's `/gsd validate-milestone`, which keeps the
  recorded validation for the validator to read; `park_milestone` and `unpark_milestone`, as `/gsd park` and
  `/gsd unpark`; the `rows` input accepts a list of row operations.
- gsd-pi: `derive_position`'s helpers `milestone_order`, `milestone_complete` and `validation_verdict` from
  `gsd_langgraph.pi`.

### Fixed

- gsd-pi: the tasks of `reactive-execute` get the contributions and hooks of `execute-task`, and each task's work is
  committed in its isolated workspace before the integration, so that a git-worktree isolation no longer drops it.

## [0.1.0]

First release: a LangGraph port of GSD, with the prompts adapted from
[gsd-core](https://github.com/open-gsd/gsd-core) at commit `d668c307be153e86f63e1eb23366094a648d8854` and
[gsd-pi](https://github.com/open-gsd/gsd-pi) at commit `b5fec6ed4d8cdd91defabed3d02a03959d15c484` (both MIT,
Copyright (c) 2026 Open GSD).

### Added

- The gsd-core edition (`gsd_langgraph.core`): 34 stage factories that return compiled graphs, from project entry
  (`build_new_project_graph`, `build_onboard_graph`, `build_map_codebase_graph`, `build_new_milestone_graph`) through
  discuss, spec, plan, plan review, execute, verify, UAT, diagnosis, debug, code review, security, validation, UI and AI
  capabilities, transition, ship and the milestone lifecycle, to the quick paths.
- The autonomous driver: `build_phase_graph` (one phase: discuss, plan, execute, code review and fix, the routing on the
  verification status, the blocker with its retry ceiling) and `build_project_graph` (the whole flow with the `from`,
  `to` and `only` filters, deferred phases, and the lifecycle audit, complete and cleanup).
- The gsd-pi edition (`gsd_langgraph.pi`): the auto loop, its dispatch rules, quality gates, units and the `gsd_*` tools.
- A context schema (`GSDContext`, `Limits`), a workspace protocol with `LocalWorkspace`, `SharedWorkspaceFactory`,
  `GitWorktreeFactory` and `BackendWorkspace`, a model registry by role, phase type and fallback, questions as
  interrupts with answer policies, hooks at upstream's loop points, tool guards as middleware, skills, and prompts as
  package data in a registry that a caller overrides entry by entry.
- The planning-file library and the `gsd-tools` command line (also installed as `gsd_run`) that the carried prompts call.
- The verbatim upstream files under `upstream/`, the vendoring manifests under `prompts/`, `tools/vendor_prompts.py` and
  the generated [docs/ADAPTATIONS.md](docs/ADAPTATIONS.md).
- `gsd_langgraph.serde`: a checkpoint serializer whose msgpack allow-list is every type the package defines.
- The `api-coverage.verify-pre` gate with upstream's detector and coverage-matrix validator, and the
  `estimate-calibrate` verb.
- A scripted chat model and a test harness (`gsd_langgraph.testing`), a quick start (`examples/quickstart.py`), a
  whole-flow test on the real stages with a stop-and-resume from the in-memory and SQLite savers, and a Postgres resume
  test that runs when `GSD_TEST_POSTGRES_URL` is set.
