# Architecture

This page describes the method as the two upstream repositories define it, and how the package builds it. The upstream
text is the authority: where this page and a carried prompt differ, the prompt is right. Every deliberate difference
between the package and upstream is in [ADAPTATIONS.md](ADAPTATIONS.md).

## 1. The method

GSD takes a project from discussion to verified work by keeping its state in planning files and giving each step to an
agent in a fresh context. The two upstream repositories state the method twice, and the package ports both as two flows
over one shared core, so that each prompt stays in the flow it was written for.

| Concept | gsd-core (`gsd_langgraph.core`) | gsd-pi (`gsd_langgraph.pi`) |
|---|---|---|
| State directory | `.planning/` (markdown and `config.json`) | `.gsd/` (markdown rendered from typed rows) |
| Project | `PROJECT.md`, `REQUIREMENTS.md` (REQ-IDs), `STATE.md`, `config.json` | `PROJECT.md`, `REQUIREMENTS.md` (`R###`), `DECISIONS.md`, `KNOWLEDGE.md`, `PREFERENCES.md` |
| Milestone | a version `vX.Y` of `ROADMAP.md`, archived at completion | `M001` with context, roadmap, research, summary and validation files |
| Increment of the roadmap | phase `N` (decimal inserts `N.1`) in `.planning/phases/NN-slug/` | slice `S01` (risk-ordered, demoable, with `depends`) |
| Unit of execution | plan `NN-MM-PLAN.md` of 2-3 tasks, with `wave`, `depends_on`, `files_modified`, `must_haves` | task `T01` with its task plan |
| Parallelism | the plans of a wave run in parallel, each in an isolated workspace | tasks of a slice one at a time; reactive execution runs ready independent tasks in parallel |
| Checking a plan | `gsd-plan-checker`, a revision loop of at most 3 checks | deterministic pre-execution checks and the optional gates Q3 and Q4 |
| Checking the result | `gsd-verifier` (goal-backward), UAT with the person, diagnosis, gap plans | slice verification, UAT by mode, validation of the milestone by three reviewers |

### 1.1 gsd-core as a state machine

A project moves through these stages. "Asks" is a question to the person: an `interrupt` that a policy may answer.

1. **New project**: setup checks, brownfield detection (offer to map the codebase with four mapper lanes), prior spike and
   sketch findings, deep questioning, workflow preferences written to `config.json`, sub-repository detection, the
   research decision and **project research** (four researcher lanes, then a synthesizer), **requirements**, the project
   structure mode (vertical MVP or horizontal layers), the **roadmap** by `gsd-roadmapper` (the person approves or asks for
   a revision), and the project instruction file.
2. **Per phase of the roadmap, in order.** **Discuss** (loads prior context, scouts the codebase, resolves gray areas with
   the person, writes `NN-CONTEXT.md` with locked decisions and `NN-DISCUSSION-LOG.md`; flags are overlays, and every
   discussion is a single pass). **Spec** (optional: an ambiguity-scored interview with edge and prohibition probes).
   **Plan** (closed-phase gate, PRD express path, context check, drift pre-check, research, validation strategy,
   `plan:pre` hooks, pattern mapper, the planner (standard, or chunked by outline row), the checker in a fresh context, the
   revision loop of at most 3 checker runs with a stall rule and a conflict rule, optional plan bounce, the requirements
   coverage gate and the decision coverage gate, bookkeeping, `plan:post` hooks). **Plan review** (optional cross-reviewer
   convergence). **Execute** (gates, the plan index with waves from `depends_on`, `execute:pre` hooks, waves in order with
   the plans of a wave in parallel in isolated workspaces, merge in plan order, the post-merge build and test gate, the
   spot-check of every summary and commit, checkpoints answered by the person and continued by a fresh executor, then the
   **verification of the phase goal** with code review, the regression gate and `gsd-verifier`, whose report has the
   status `passed`, `gaps_found` or `human_needed`). **UAT** (verify-work: one test at a time with the person, diagnosis by
   one debugger per gap, gap plans). **Code review** and fix, **security**, **validation**, the **UI** and **AI**
   capabilities, **transition** (evolve `PROJECT.md`, the graduation scan, the next phase), and **ship**.
3. **Milestone end.** **Audit** (three-source requirement coverage, integration check, tech debt), **complete** (open
   artefacts, archive, retrospective, learnings, tag, cleanup), **new milestone**.

The **autonomous driver** runs stage 2 for every incomplete phase and then stage 3: smart discuss, the UI design contract,
plan (or plan-review convergence), execute without transition, code review and fix, and a routing on the verification
status in which the person decides about human verification and about gaps (one gap-closure attempt), after which the phase
transitions. Every failure goes to the **blocker**: Fix and retry (at most three failed retries of one step, then
`needs_human`), Skip this phase, or Stop. Skip is the only answer by which the run goes on to the next phase.

Side paths: **quick** (a task outside the roadmap), **fast** (a trivial task done inline), **quick batch**, and **debug**
(a persistent debug session driven by `gsd-debug-session-manager`, with automatic resumes bounded at three).

**Capability hooks.** Every point named `discuss:pre|post`, `plan:pre|post`, `execute:pre`, `execute:wave:pre|post`,
`execute:post`, `verify:pre|post`, `ship:pre|post` runs the hooks of the active capabilities (`capabilities/*/capability.json`):
a **step** (a skill, agent or command run at the point), a **gate** (a named check or a declarative predicate with
`blocking` and `onError`; a check that cannot read its evidence is never a pass), or a **contribution** (a prompt fragment
injected into a role). The first-party capabilities are research, pattern-mapper, intel, drift, security, nyquist,
code-review, tdd, gap-analysis, assumption-delta, schema-gate, ui, ai-integration, broken-windows and refactor-trigger.

### 1.2 gsd-pi as a state machine

The state is derived from stored rows on every iteration: `needs-discussion`, `pre-planning`, `planning`, `refining`,
`evaluating-gates`, `executing`, `replanning-slice`, `escalating-task`, `summarizing`, `validating-milestone`,
`completing-milestone`, `complete`. An ordered rule table picks the next unit, and the first match wins: an unresolved
escalation, rewrite of the documents, commit repair, completing a slice, running UAT, reassessing the roadmap, discussing the
milestone (or the project and its requirements under deep planning), research, planning the milestone and its slices,
slice discussion and research, refining a sketch, planning a slice, gate evaluation, replanning, task recovery, reactive
execution, executing a task, validating the milestone, completing it. After each unit the loop verifies the unit's
artefacts (re-dispatching at most 3 times), runs the pre-execution checks after planning (at most 2 retries), runs the task's
verification gate after a task, and handles commit-hook repair and pending captures. Every unit runs in a fresh session with
`system.md` as its system prompt; units never write planning files directly but call `gsd_*` tools, which validate, write
the rows and render the markdown. The quality gates Q3 to Q8 and MV01 to MV04 are owned by several units, and each unit must
save a verdict for each of its pending gates.

### 1.3 Roles

The roles of the gsd-core edition are the agent definitions of `agents/` (codebase mapper, project researcher, research
synthesizer, roadmapper, assumptions analyzer, advisor researcher, phase researcher, pattern mapper, planner, plan checker,
executor, verifier, debugger, debug session manager, code reviewer, code fixer, security auditor, Nyquist auditor,
integration checker, intel updater, the UI roles and the AI roles), plus the **session-model roles**: a workflow span that
the model itself performs (questioning, requirements, discussion, UAT, the milestone files). The roles of the gsd-pi
edition are its unit prompts and the subagents `scout`, `tester`, `worker`, `reviewer`, `security` and `planner`.

### 1.4 Limits that upstream states

Plan revision: 3 checker runs, stall re-entry 2, conflict returns 3. Plan bounce passes 2. Executor auto-fix attempts 3 per
task. Node repair budget 2, decompose into at most 3. Code-review fix iterations 3. Nyquist debug iterations 3. Debug
session auto-resumes 3, with a stop after two consecutive resumes whose `next_action` is unchanged. Autonomous blocker
retries 3 per phase and step; gap closure 1 retry in the autonomous driver. For gsd-pi: artefact re-dispatch 3,
pre-execution retries 2, verification retries 2, UAT attempts 3, rewrite attempts 3, slice count 1-10, a task ceiling by
context window, reactive parallelism 2, ready-phrase rejections 2 and empty-turn nudges 2 in a guided unit. The package keeps
them at these values. Where upstream leaves a loop unbounded the package adds a bound and ends it with upstream's own
escalation question.

## 2. The package

```
src/gsd_langgraph/
  context.py        GSDContext (what a run is given), Limits
  config.py         GSDConfig (gsd-core config.json), PiConfig (PREFERENCES.md)
  models.py         ModelRegistry: default, per role, per phase type, fallbacks
  interaction.py    Question, Answer, AnswerPolicy and its policies, ask(), ask_many()
  hooks.py          LoopPoint, Step, Gate, Contribution, HookRegistry
  capabilities.py   registers the first-party capabilities from their carried manifests
  agents.py         AgentSpec, run_agent(), the agent middleware, the conversation loop
  skills.py         SkillSource and the skill catalogue
  guards/           upstream's tool guards as tool middleware
  workspace/        the Workspace protocol, LocalWorkspace, SharedWorkspaceFactory, GitWorktreeFactory, BackendWorkspace
  tools/            the tools of the roles: files, shell, ask, delegate, skill
  prompts/          the registry, the renderer, and data/ (the carried prompts, generated)
  planning/         the planning-file model (parsers, mutations, gates) and cli/ (the gsd-tools verbs the prompts call)
  core/             the gsd-core edition: one module per stage, flow.py for the drivers
  pi/               the gsd-pi edition
  testing/          the scripted chat model and the test harness
```

The package keeps no module-level state: registries are immutable values passed in the context, and there are no globals
and no caches outside `functools.cache` on pure functions of package data.

### 2.1 The context

`GSDContext` is the context schema of every graph. A node reads it as `runtime.context`; a router reads
`get_runtime(GSDContext).context`. It holds the `models` (a `ModelRegistry`), the `workspace` and the `workspaces`
factory, the `prompts` registry, the `hooks`, the `guards`, the `policy`, the `config` and `pi_config` (read from the
workspace when not given), the `limits`, extra `tools`, `skills`, the `executors` that map a plan's `agent_hint`, and the
response `language`. Nothing of a run lives anywhere else, so one compiled graph serves runs that differ in all of these.

### 2.2 Workspaces

Agents read and write files and run commands through the `Workspace` protocol, whose methods are coroutines
(`read_text`, `write_text`, `exists`, `glob`, `remove`, `run`). `GitWorkspace` adds `head`, `diff` and `commit`;
`ShipWorkspace` adds `push` and `open_pull_request`. The planning-file library (`planning/`) needs only the core methods, so
a remote sandbox or a container works. Isolation by key is `WorkspaceFactory`.

### 2.3 Prompts and provenance

The prompts under `prompts/data/` are generated by `tools/vendor_prompts.py` from the verbatim upstream files under
`upstream/` and the manifests under `prompts/`. A change to a carried file has a code (the list is in
[ADAPTATIONS.md](ADAPTATIONS.md)) and a reason, and a test fails if a file differs from what its manifest produces, if an
upstream file is neither carried nor declared not carried, or if a reference inside a carried file does not resolve. Text
that upstream keeps in a code file (the questions of a gate registry, the messages of a guard) is extracted with its file and
line. The registry serves a prompt by key, applies overrides entry by entry, serves upstream's installer paths
(`~/.claude/gsd-core/...`) as virtual files, and expands `@`-includes as the runtime did. Placeholders are `{{name}}`,
substituted literally in one pass, and a missing value raises.

### 2.4 Questions and interrupts

`ask` and `ask_many` apply, in order, upstream's mode rules, the policy, and one `interrupt` for what is left; the resume
value is validated into an `Answer`. A node that asks does nothing else, because a node starts again from its beginning
when an interrupt resumes. Agents ask through their question tool, which calls the same mechanism, so a question that an
agent asks reaches the same policy.

### 2.5 Agents

`run_agent` runs one agent built with `langchain.agents.create_agent`: the role's text as the system prompt (the context
profile, the body, the fragments contributed by hooks, the language directive), the tools the role's frontmatter names
intersected with what the context provides, the guards as middleware, call limits, retry middleware for transient errors,
summarisation near the context window, and model fallbacks. A result model is a `ToolStrategy`; a role that ends in plain
text despite having one returns an `AgentReply`, so that a stage can treat it as an empty return. A limit reached is a value
(`AgentLimitReached`), not an exception, and the stage routes on it. Agents commit as upstream tells them to.

`conversation_graph` runs the conversational roles: one agent turn per node, and when a turn ends in plain text the text goes
to the person as a free-text question and the answer continues the same history. It ends on the role's result, on a
completion check, or after a bound. The two recoveries of gsd-pi's guided units (the ready phrase before the artefacts exist,
an announced action without a tool call) are ported with their caps.

### 2.6 Hooks and capabilities

A loop point is a node of a stage graph. The edge into it is a router that reads the run's hooks and goes straight on when
the point has nothing active. At a point the active contributions are collected first, then the steps run in registration
order, then the gates; a blocking gate that blocks sends the stage to its `blocked` exit. `HookRegistry.default()` registers
every first-party capability from its carried `capability.json` with upstream's activation rules.

### 2.7 The graphs

Every stage is a factory that returns a compiled graph with a typed state, an input and an output schema, and the context
schema `GSDContext`. State channels shared by the stages are in `core/state.py` (`StageState`: phase, mode, answers,
contributions, hook reports, blocked). Fixed fan-outs of upstream (four project researchers, four codebase mappers, the
executors of a wave, the debuggers per gap, the planners per outline row) are `Send`, each child a fresh agent. Deterministic
nodes carry a retry policy for transient I/O; agent nodes carry none, because an agent retries inside itself and a node
that is retried would repeat model calls.

**The drivers** are in `core/flow.py`.

*`build_phase_graph`* is the autonomous step for one phase: `init` → `discuss` → `check_context` → `ui_contract` →
`plan` → `check_plans` → `execute` (without transition) → `review_fix` → `route`. `route` reads the verification report:
`passed` goes to `transition` and `ui_review`; `human_needed` asks whether to validate now, and "Validation result?" decides
between marking the report passed and the blocker; `gaps_found` asks Run gap closure / Continue without fixing / Stop, runs
one gap-closure attempt, and asks again if the gaps persist. A deferral is recorded in `STATE.md` under Deferred
Verification and goes to the blocker. A status outside the closed set, or a report that cannot be read, goes to the blocker
with the report's `next_action`. The blocker asks Fix and retry / Skip this phase / Stop; the third failed retry of one
step ends in `needs_human` with a row in `STATE.md`. The output is the phase's `outcome`: `passed`, `deferred_human`,
`deferred_gaps`, `skipped`, `needs_human` or `stopped`.

*`build_project_graph`* is the whole flow: `route_entry` (no project: new project, or onboard; no roadmap: stop) → `next` →
`run_phase` → `next` … → `audit` → `complete` → `cleanup` → `finish` → `offer_next`. `next` re-reads the roadmap after every
phase, applies `from_phase`, `to_phase` and `only_phase`, drops the phases that `STATE.md` records as deferred and the phases
skipped in this run, and checks `STATE.md` for blockers. A current milestone that is already archived (its roadmap under
`milestones/`, or the newest shipped entry of `MILESTONES.md`) queues nothing: with `next_milestone` the run goes to
`new_milestone` and then the new milestone's phases, else it ends with `nothing_to_do`. The run is bounded by
`limits.flow_iterations`.

Each stage is called from a node with `ainvoke` and the run's context, so an interrupt inside it reaches the caller and a
resume continues the stage from its own checkpoint. Every stage of the drivers can be replaced by a compiled graph
(`PhaseOverrides`, `FlowOverrides`).

### 2.8 Resume

The caller's checkpointer holds the state. A resume does not run a completed node or a completed `Send` task again; an agent
interrupted by a question resumes at that question; an agent interrupted by a crash resumes after its last completed step.
`WorkspaceFactory.isolate` is idempotent, so a plan that is run again finds its own worktree. Use `durability="sync"` so
that every step is persisted before the next begins.

## 3. Where a person is asked

Every question that upstream asks is a point of `interrupt`, and its text, options and recommended option are carried as
data (`prompts/data/core/questions/<stage>.toml`, one entry per question, with the upstream file and line). The questions
of the autonomous driver are in `flow.toml`: the validation and gap decisions, the blocker, the audit decisions, and the offer
of the next milestone. Questions that an agent asks through its question tool have ids of the form `<role>.tool.<hash>`.
