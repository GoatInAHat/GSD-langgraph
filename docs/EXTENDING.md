# Extending gsd-langgraph

Every extension point is public, and none needs a fork. This page gives a recipe for each. The recipes are generic: they
say what to pass and what the package promises, not who uses it. Names such as `GSDContext` and `HookRegistry` are
exported by `gsd_langgraph`; the stage factories are in `gsd_langgraph.core`.

| Extension point | Mechanism |
|---|---|
| Answers in place of a person | `GSDContext.policy`, an asynchronous `AnswerPolicy` |
| The idea and the requirements from documents | the `documents` input of the project and milestone graphs |
| Parallel isolation per plan or task | `GSDContext.workspaces`, a `WorkspaceFactory` |
| A workspace of your own, and proof that it keeps the contract | `Workspace`, and `gsd_langgraph.testing.contract` |
| Who owns history | the factory's `integrate`, and `commit_docs` and `sub_repos` |
| Gates between steps | `Gate` at a loop point |
| Extra work between steps | `Step` at a loop point |
| Replacing a built-in step or stage | `Step(replaces=...)`, or a factory's `overrides` |
| A plan's own executor | `agent_hint` and `GSDContext.executors` |
| Prompt text | `PromptRegistry.with_override`, and `Contribution` |
| Tool guards | `GSDContext.guards` |
| Skills | `GSDContext.skills` and the project's skill directories |
| Reading the planning files | the readers of `gsd_langgraph.planning` |
| Models | `ModelRegistry` |
| Limits for slow or small models | `Limits` |
| Persistence and resume | the checkpointer and store, and `durability` |
| Tracing | LangChain callbacks in the run config |

## Answers in place of a person

Where upstream asks the person, the graph asks a `Question`: an `id`, the upstream `text`, `options` (each with a `label`,
a `description` and whether upstream marks it `recommended`), `free_text`, `multi_select` and `data` (what the asker
shows with the question: the issues, a plan table, the findings). Ids are stable, so an answer can be written for one.
Questions that an agent asks through its question tool have ids of the form `<role>.tool.<hash>`; a turn of a
conversational role has the id `<role>.conversation`.

A policy is any object with an asynchronous `answer(question, *, state, workspace)` that returns an `Answer` or `None`.
`None` leaves the question to the next policy and, in the end, to the person, who is reached by an `interrupt`:

```python
from gsd_langgraph import Answer, CallablePolicy, ChainPolicy, GSDContext, RecommendedPolicy


async def from_documents(question, *, state, workspace):
    if not question.options:  # a free-text question: ask your own model, or your own queue
        text = await my_model_answers(question.text, question.data)
        return Answer(text=text) if text else None
    return None


ctx = GSDContext(
    models=models,
    workspace=workspace,
    policy=ChainPolicy([CallablePolicy(from_documents), RecommendedPolicy()]),
)
```

The order is fixed: upstream's mode rules, then the policy, then one interrupt for what is left. An answer given by the
policy is recorded with `by="policy"`. `validate_answer(question, value)` is the check the graph applies to an answer
and to a resume value: it returns the `Answer` that is recorded (a label is matched to its option regardless of case) or
raises `InvalidAnswer`; a policy answer that it refuses goes on to the interrupt. On a resume the resume value is
authoritative: an answer that the policy would give differently the second time is never used, so answers are stable
across replay. A call with several questions asks the policy for each and interrupts once, with the policy's answers as
`proposed`.

The blocker of the phase driver (`core.flow.blocker`) offers Fix and retry, Skip this phase and Stop. Where no person
fixes anything, an answer can carry the fix: `Answer(choice="Fix and retry", text=...)` contributes the text, verbatim,
to the roles of the step the driver returns to (the roles of upstream's loop host contract for discuss, plan or
execute, and the verifier of execute), for that retry only; the next step and the next phase do not see it.

```python
async def decide(question, *, state, workspace):
    if question.id == "core.flow.blocker" and question.data["attempt"] < 2:
        return Answer(
            choice="Fix and retry", text=f"The previous attempt failed: {question.data['description']}"
        )
    return None
```

## The idea and the requirements from documents

`build_new_project_graph` and `build_project_graph` take `documents` (workspace paths, or the text itself) and `auto=True`.
In auto mode the idea and the requirements come from the documents, as upstream's `--auto @file` does, and the questions
that upstream skips under auto are not asked. Every other question goes to the policy.

```python
out = await graph.ainvoke(
    {"documents": ["docs/brief.md"], "auto": True}, config, context=ctx, durability="sync"
)
```

A later milestone takes its goals from upstream's `.planning/MILESTONE-CONTEXT.md`, which new-milestone reads in its
first steps and consumes. `build_new_milestone_graph` takes `documents` (paths or text) and writes them to that file;
`build_project_graph` gives the next milestone `milestone_documents`, with `auto`, when `next_milestone` is set or the
person starts it; the entry's `documents` go to the first milestone only. A run on a project whose milestone is already
completed and archived starts with the next milestone when `next_milestone` is set, and never runs an archived phase
again; without it, the run ends with the status `nothing_to_do`.

```python
out = await graph.ainvoke(
    {
        "documents": ["docs/brief.md"],
        "auto": True,
        "next_milestone": "v2",
        "milestone_documents": ["docs/v2.md"],
    },
    config,
    context=ctx,
)
```

### A further milestone, re-validation and park in the gsd-pi edition

`build_auto_graph` starts a further milestone of an existing project from a specification, as upstream's headless
`new-milestone --context` does: invoke the project's thread with `{"spec": text, "new_milestone": True}`. The headless
discussion writes the next milestone, and the loop runs it. `spec`, `new_milestone` and `validate_milestone` act on the
invocation that carries them only.

`park_milestone(rows, milestone_id, reason=...)` and `unpark_milestone(rows, milestone_id)` return the row operations of
upstream's `/gsd park` and `/gsd unpark` (a `ValueError` where upstream refuses). Pass them as the `rows` input, which
applies a list of operations to the thread's rows; a parked milestone is skipped by the derivation. To read the rows
as the loop does: `derive_position(rows)`, `milestone_order(rows)`, `milestone_complete(milestone)` and
`validation_verdict(milestone)`, all from `gsd_langgraph.pi`.

```python
from gsd_langgraph.pi import park_milestone

rows = (await graph.aget_state(config)).values["rows"]
await graph.ainvoke({"rows": park_milestone(rows, "M002", "waits for the API")}, config, context=ctx)
await graph.ainvoke({"spec": open("docs/v3.md").read(), "new_milestone": True}, config, context=ctx)
```

## Parallel isolation per plan or task

The plans of a wave run in parallel when the context's `workspaces` factory says so. A factory implements three
idempotent operations by key: `isolate(base, key)` returns the isolated workspace (the same one for a key it has seen),
`integrate(base, keys)` brings the work of the keys into the base in the order given (conflicts are reported, never
resolved), and `discard(base, key)` drops an isolation. A `Send` carries only the key, never a workspace, because its
argument is checkpointed; the child calls `isolate` itself, which is why a child that is run again after a crash finds
its own work.

`GitWorktreeFactory` is shipped: a git worktree per key, on a branch per key. To create your own isolation, subclass it
or implement the protocol:

```python
from gsd_langgraph import GitWorktreeFactory, LocalWorkspace


class MyWorktrees(GitWorktreeFactory):
    parallel = True

    async def isolate(self, base, key):
        # create the worktree for `key` your way, once; return the same one on every later call
        return await super().isolate(base, key)


ctx = GSDContext(models=models, workspace=LocalWorkspace("./app"), workspaces=MyWorktrees())
```

A container or a remote sandbox is another implementation of `Workspace` (and of the factory that creates one per key);
`BackendWorkspace` adapts a Deep Agents sandbox backend. A workspace raises `WorkspaceError` for an operation it refuses,
such as a path outside its root.

### Proving a workspace of your own

`gsd_langgraph.testing.contract` ships the tests of what the protocols promise and the graphs rely on, and nothing
about one host: the six core methods (text written reads back, a missing file raises `FileNotFoundError`, `exists` for
files and directories, `glob` sorted and root-relative with only `**` crossing directories, `remove` of an absent file
is no error, a path that escapes the root raises `WorkspaceError`, `run` in the root with its exit code, output,
environment and a timeout that ends as `timed_out`), `head`, `diff` and `commit` of a `GitWorkspace`, and the factory's
idempotent `isolate`, `integrate` (in the order given, a second time a no-op, the first conflict reported and the rest
pending) and `discard`. Each class takes one fixture that you supply: `workspace` (a writable `Workspace` for one
test), `git_workspace` (a `GitWorkspace` on a repository with a commit and a clean tree) and `workspace_factory` (a
`WorkspaceFactory`, which isolates from `workspace`). The tests work under `gsd-contract/` of the root and need
`pytest-asyncio`.

```python
# tests/test_my_workspace.py
import pytest

from gsd_langgraph.testing.contract import TestWorkspaceContract, TestWorkspaceFactoryContract


@pytest.fixture
def workspace(tmp_path):
    return MyContainerWorkspace.start(image="python:3.12", root=tmp_path)


@pytest.fixture
def workspace_factory():
    return MyContainerFactory()
```

`from gsd_langgraph.testing.contract import *` imports all three classes and so needs all three fixtures. A factory that
shares the base workspace (no isolation) skips the tests that need isolation.

The carried prompts tell agents to run `gsd-tools` (as `gsd_run query …`, often inside `$(…)` with `2>/dev/null || echo …`).
The shell tools serve those calls in process against the workspace, so they work in a sandbox that has no Python: a plain
call, and every call inside a longer command whose arguments the shell would not expand, run in the package and their
output takes their place in the command. A call whose arguments hold a shell expansion (`"${PHASE}"`) or whose input is
piped must run in the workspace's own shell, where it needs a `gsd-tools` command on `PATH`: install the package in the
sandbox, or the call fails with "gsd-tools is not available in this workspace". `LocalWorkspace` puts this interpreter's
console scripts on `PATH`. The graph code itself calls `gsd-tools` only in process.

## Who owns history

Agents commit as upstream tells them to: the executor commits per task and commits its summary, inside the workspace it
was given. In the gsd-pi edition the loop commits after each unit that changed files outside `.gsd/`, as upstream's
`autoCommitUnit` does; register a `Step(replaces="pi_commit")` (at `unit:execute-task:post`, for example) to commit
yourself instead. `commit_unit_work(unit, rows, workspace, prompts)` commits a unit's changes outside `.gsd/` with the
loop's message (`unit_commit_message(rows, unit, prompts)`); it raises `WorkspaceError` when a commit hook refuses, and
the loop's own commit after the unit then finds nothing to commit. The tasks of `reactive-execute` run in the
workspaces the factory isolates, and each task's work is committed there, through that workspace's
`GitWorkspace.commit`, before `integrate`, so that a factory that merges branches carries it; a workspace that is not a
`GitWorkspace` is integrated as the factory does it. Planning files are committed when `commit_docs` holds (and with `planning.sub_repos`, in the sub-repository
that owns them), through `GitWorkspace.commit`, which a workspace may implement as it likes. What reaches the base branch is
decided by the factory's `integrate`: merge, squash, rebase, or re-commit each plan's branch with your own messages.

```python
class SquashingWorktrees(GitWorktreeFactory):
    async def integrate(self, base, keys):
        report = ...  # squash or re-commit the branch of each key, in the order given
        return report  # an IntegrationReport: merged, already_merged, conflicts, skipped, pending
```

Integrating an already integrated key must be a no-op, and the first conflict stops the integration and reports the
remaining keys as pending, so that the order is kept.

## Gates between steps

A `Gate` is a check at a loop point. It returns a `GateVerdict` whose outcome is `pass`, `block`, `advisory`,
`unavailable` or `skip`. A blocking gate that blocks stops the stage and routes to its `blocked` exit with the message;
an advisory gate is reported and the stage goes on. A gate that cannot read its evidence answers `unavailable`, which is
never read as a pass.

```python
from gsd_langgraph import Gate, GateVerdict, HookRegistry


async def no_new_dependencies(hook_input, runtime):
    changed = await runtime.context.workspace.run("git diff --name-only HEAD~1")
    if "package.json" in changed.stdout:
        return GateVerdict("block", "a dependency changed; record the reason first")
    return GateVerdict("pass")


hooks = HookRegistry.default().register(
    "execute:wave:post", Gate(name="no-new-dependencies", check=no_new_dependencies, blocking=True)
)
ctx = GSDContext(models=models, workspace=workspace, hooks=hooks)
```

The loop points are upstream's: `discuss:pre`, `discuss:post`, `plan:pre`, `plan:post`, `execute:pre`,
`execute:wave:pre`, `execute:wave:post`, `execute:post`, `verify:pre`, `verify:post`, `ship:pre` and `ship:post`
(`gsd_langgraph.hooks.LOOP_POINTS`). The package adds points of its own where upstream has none
(`gsd_langgraph.hooks.PORT_POINTS`); no upstream capability uses them.

`verify:verdict` is one of them, not an upstream point: the verify stage runs it after it has read the verifier's
report, for a caller that owns acceptance (its own test runs and checks). Its hooks see the status
(`hook_input.state["status"]`: `passed`, `gaps_found` or `human_needed`) and the report's path
(`hook_input.paths["verification"]`). A gate there that blocks does not stop the stage: its gaps are appended to the
report's frontmatter `gaps` in the verifier's schema and the status becomes `gaps_found`, so the phase driver's own gap
closure runs, and on the next verification the gate is asked again. A verdict lowers a status and never raises one.

```python
async def acceptance(hook_input, runtime):
    failures = await run_my_suite(hook_input.phase)
    if not failures:
        return GateVerdict("pass")
    gaps = [
        {"truth": f.expectation, "reason": f.error, "artifacts": [f.file], "missing": [f.fix]}
        for f in failures
    ]
    return GateVerdict("block", f"{len(failures)} acceptance checks fail", {"gaps": gaps})


hooks = hooks.register("verify:verdict", Gate(name="acceptance", check=acceptance))
```

A gap is `truth` (required), `reason`, `status` (`failed` or `partial`; `failed` when absent), `artifacts` (paths, or
`{"path", "issue"}`) and `missing`. A block without gaps, an unavailable gate that halts and a step that halts each
become one gap that states the message. A point with nothing active is a no-op that costs no superstep and no checkpoint
write. `HookRegistry.default()` holds the first-party capabilities; `HookRegistry.empty()` holds nothing; `without(name)`
removes a hook or a whole capability.

In the gsd-pi edition every unit has the points `unit:<type>:pre` and `unit:<type>:post`, and a gate there that blocks
pauses the loop with its message. At two of them a caller that owns acceptance can send its verdict into upstream's own
repair routes instead: a blocking gate that blocks with `GateVerdict("block", message, {"retry": True})`.

* At `unit:execute-task:post` the block is a failed verification of the task. It counts against the verification
  retries (`verification_max_retries`, 2 when unset), and the task goes back with upstream's retry prompt
  (`**VERIFICATION FAILED — AUTO-FIX ATTEMPT n**` ...) whose failure context is the message, unless the post-execution
  checks found a blocking failure, whose summary comes first as upstream orders it. When the retries are spent, or
  `verification_auto_fix` is off, the loop stops as for an exhausted verification gate. The gate is asked only about a
  task that completed without reporting a blocker, as the verification gate is.
* At `unit:validate-milestone:post` the recorded verdict becomes `needs-remediation` and the message joins its
  `remediationPlan`, which `VALIDATION.md` renders and the next validation reads as the previous one. A verdict is
  lowered and never raised: a `needs-remediation` stays and gains the finding. Upstream's post-unit check then reads
  the lowered verdict: with no open slice it stores the re-validation ("call `gsd_reassess_roadmap` to add remediation
  slices") and the loop stops on the blocked milestone, as upstream does, because upstream adds remediation slices only
  from inside a validate-milestone unit. The milestone does not complete. The owner's re-validation is upstream's
  `/gsd validate-milestone`: invoke the graph with `{"validate_milestone": "M001"}` (`""` for the active milestone).
  The lowered validation stays recorded, so the validator reads it, with the gate's finding, as the previous
  validation; the stored retry and its budget are released. Withdrawing the verdict by hand discards that previous
  validation.

`gsd_langgraph.pi.CALLER_RETRY_UNITS` names the units whose retry gate is honoured. The tasks of `reactive-execute`
have the points of `execute-task`: each task gets the contributions and steps of `unit:execute-task:pre` and the hooks
of `unit:execute-task:post`, run with the task's isolated workspace as `runtime.context.workspace`, and a retry gate
sends that task back as it does after an `execute-task` unit. A gate that wants committed work commits it first:

```python
from gsd_langgraph.pi import commit_unit_work


async def acceptance_on_commits(hook_input, runtime):
    state = hook_input.state
    await commit_unit_work(state["unit"], state["rows"], runtime.context.workspace, runtime.context.prompts)
    failures = await run_my_suite_on_head(runtime.context.workspace)
    return GateVerdict("block", failures, {"retry": True}) if failures else GateVerdict("pass")
```

```python
async def acceptance(hook_input, runtime):
    unit = hook_input.state["unit"]
    failures = await run_my_suite(unit.milestone, unit.slice, unit.task)
    if not failures:
        return GateVerdict("pass")
    return GateVerdict("block", "\n".join(f.report for f in failures), {"retry": True})


hooks = (
    HookRegistry.default()
    .register("unit:execute-task:post", Gate(name="acceptance", check=acceptance))
    .register("unit:validate-milestone:post", Gate(name="milestone-acceptance", check=acceptance))
)
```

## Extra work between steps

A `Step` is work at a loop point: an asynchronous callable `(hook_input, runtime)`, or a compiled graph, which runs as a
subgraph and receives `{"phase", "hook_point", "paths"}` plus the step's `inputs`. A step is advisory: an error is reported
and the stage goes on, unless the step says `on_error="halt"`.

```python
async def write_acceptance_tests(
    hook_input, runtime
): ...  # run an agent, or any code, over the workspace; hook_input.phase and hook_input.paths say where


from gsd_langgraph import Step

hooks = hooks.register(
    "plan:post", Step(name="acceptance-tests", run=write_acceptance_tests, on_error="halt")
)
```

`when` limits a hook to a configuration (`when_key("workflow.some_flag")`), `produces` and `consumes` name the artefacts a
step writes and reads, and a `Contribution` adds a fragment of text to a role's system prompt (see Prompt text).

## Replacing a built-in step or stage

A `Step` with `replaces="<node>"` makes the stage skip that node. The step itself runs where you register it, at the
loop point you give it, so register it at a point that the stage hosts. The nodes a caller may replace are named in the
docstring of the stage that has them: `code_review_gate` (the verify stage, which hosts `verify:post` just before it, as upstream's `verify-phase-goal.md` runs the `verify:post` dispatch and the security gate first; `verify:pre` belongs to the UAT stage),
`review_fix` (the phase graph), `cross_ai`, `post_merge_gate` and `spot_check` (the execute stage), and the lifecycle
nodes of the milestone stages.

```python
from gsd_langgraph import Step

hooks = hooks.register(
    "verify:post", Step(name="review-panel", run=run_my_panel, replaces="code_review_gate")
)
```

To replace a whole stage, pass a compiled graph with the stage's input and output schema in the factory's `overrides`:

```python
from gsd_langgraph.core import build_phase_graph, build_project_graph
from gsd_langgraph.core.flow import FlowOverrides, PhaseOverrides

phase = build_phase_graph(overrides=PhaseOverrides(plan=my_plan_graph, code_review=my_review_graph))
project = build_project_graph(checkpointer=saver, overrides=FlowOverrides(phase=phase))
```

## A plan's own executor

A plan's `agent_hint` frontmatter names a specialist executor when `workflow.agent_hint_routing` is on, as upstream's
per-plan executor routing does. `GSDContext.executors` maps a hint to an `AgentSpec` or to a compiled graph (which runs as a
subgraph with the same input); an unmapped hint falls back to `gsd-executor`, as upstream's resolution does.

```python
from gsd_langgraph import AgentSpec

ctx = GSDContext(
    models=models,
    workspace=workspace,
    executors={
        "db-migrations": AgentSpec(role="core/agents/gsd-executor", model_role="db-executor", into="executor")
    },
)
```

## Prompt text

Prompts are package data in a `PromptRegistry`, which is an immutable value: `with_override(key, text)` returns a new
registry with one entry replaced, and `with_overrides({...})` replaces several. Keys are the carried paths without the
extension (`core/agents/gsd-planner`, `core/references/revision-loop`). An agent definition keeps its frontmatter, whose
`tools:` decides the tools the role gets.

```python
from gsd_langgraph import PromptRegistry

prompts = PromptRegistry.default()
prompts = prompts.with_override("core/agents/gsd-plan-checker", my_checker_text)
ctx = GSDContext(models=models, workspace=workspace, prompts=prompts)
```

A `Contribution` adds a fragment to a role's system prompt without replacing it; it is registered at a loop point and names
the role it goes into (`planner`, `executor`, `verifier`, `orchestrator`, `code reviewer`):

```python
from gsd_langgraph import Contribution

hooks = hooks.register(
    "plan:pre", Contribution(name="house-rules", into="planner", text="Every plan names its tests.")
)
```

## Tool guards

Upstream's tool guards are tool middleware, on by default where upstream installs them by default: the write guard (a
catastrophic shrink of a curated planning file), the secret-read guard, the read-before-edit advisory, the prompt-injection
advisory on writes to `.planning/`, and the injection scanner on read content. The guards that are opt-in upstream (the
workflow guard, conventional-commit validation, the phase-boundary reminder) are behind their config keys.

```python
from gsd_langgraph import GuardSet

ctx = GSDContext(models=models, workspace=workspace, guards=GuardSet.default().without("secret_read"))
ctx = GSDContext(models=models, workspace=workspace, guards=GuardSet.none())
ctx = GSDContext(
    models=models, workspace=workspace, guards=GuardSet.default().with_middleware("mine", make_middleware)
)
```

`GuardSet.default().names()` lists the guards. A middleware of your own is a LangChain agent middleware, usually a
`wrap_tool_call`.

## Skills

`GSDContext.skills` takes `SkillSource` values (a name and its files); `SkillSource.from_directory(path)` reads one from a
directory. Project skills under `.agents/skills/`, `.claude/skills/` and `.gsd/skills/` of the workspace are found as well.
The `Skill` tool serves them to the agents of the gsd-core edition, and the gsd-pi edition lists them in its
`<available_skills>` catalogue.

## Reading the planning files

A policy, a gate or an adapter that decides from the project's state reads `.planning/` with the readers that
`gsd_langgraph.planning` exports. They only read, through any `Workspace`, and return the same types the graphs use.

| Reader | Returns |
|---|---|
| `PlanningTree(workspace, planning=".planning")` | the handle every reader takes |
| `await analyze_roadmap(tree, *, state_milestone=None)` | `RoadmapAnalysis`: per phase an `AnalyzedPhase` with its `disk_status` (`no_directory`, `empty`, `discussed`, `researched`, `planned`, `partial`, `executed` or `complete`), the current and the next phase, the progress |
| `parse_roadmap(text, *, state_milestone=None)` | `Roadmap`: the active milestone's `RoadmapPhase` sections, checklist and progress rows |
| `phase_key(number)` | the canonical key of a phase number (`"5"`, `"05"` and `"005"` are one key) |
| `parse_deferred_verification(state_text)` | the phases of STATE.md's Deferred Verification, phase to state |
| `await milestone_info(tree, version=None)` | the current milestone's version label and name, from STATE.md or the open roadmap milestone, or `(None, None)` |

```python
from gsd_langgraph import Gate, GateVerdict
from gsd_langgraph.planning import PlanningTree, parse_deferred_verification


async def nothing_awaits_verification(hook_input, runtime):
    tree = PlanningTree(runtime.context.workspace)
    deferred = parse_deferred_verification(await tree.read_planning("STATE.md") or "")
    if deferred:
        return GateVerdict("block", f"phases await verification: {', '.join(deferred)}")
    return GateVerdict("pass")


hooks = hooks.register("ship:pre", Gate(name="nothing-deferred", check=nothing_awaits_verification))
```

## Models

`ModelRegistry(default=..., roles={...}, phase_types={...}, fallbacks={...})`: a role resolves to its own model, else to
the first key that is an `fnmatch` pattern matching its key or bare name (in insertion order: `"gsd-*-researcher"`,
`"pi:*"`, `"reviewer:*"`), else to the model of its upstream phase type (`planning`, `discuss`, `research`, `execution`,
`verification`, `completion`), else to the default. `fallbacks` (per role, per pattern, or `"*"` for every role without
a list of its own) are tried by LangChain's model-fallback middleware.
`registry.with_role(role, model)` returns a copy with one role changed. Reviewer lanes of plan review are roles named
`reviewer:<name>`.

## Limits for slow or small models

`Limits` bounds a run: `context_window` (prompt assembly stays within it), `max_output_tokens`, `agent_model_calls` and
`agent_tool_calls` (per agent run; reaching one ends the agent with a value the stage routes on), `summarize_at` (the
fraction of the window at which an agent's history is summarised), `node_timeout`, `model_retries`, `tool_retries` and the
retry policy of deterministic nodes. `Limits(compact_content=True)` selects upstream's compact agent texts. Calls are
bounded; nothing in the package sleeps or loops of its own.

```python
from gsd_langgraph import Limits

ctx = GSDContext(
    models=models,
    workspace=workspace,
    limits=Limits(context_window=200_000, agent_model_calls=40, node_timeout=900),
)
```

## Persistence and resume

The caller owns persistence: pass a checkpointer (and a store, which the package uses only for global learnings and your
own hooks) at compile time, and `durability="sync"` per call for a resume that is exact to the step. Postgres:

```python
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

async with AsyncPostgresSaver.from_conn_string(DB_URL) as saver:
    await saver.setup()
    graph = build_project_graph(checkpointer=saver)
    out = await graph.ainvoke(None, {"configurable": {"thread_id": "myapp"}}, context=ctx, durability="sync")
```

A resume never runs a completed node or a completed `Send` task again, and an agent interrupted by a crash resumes after
its last completed step; only the step in flight runs again.

## Tracing

Tracing is LangChain's: put your callback handler in `config["callbacks"]`. Roles appear in run names, tags and metadata.
Progress events arrive on the custom stream (`stream_mode="custom"`).
