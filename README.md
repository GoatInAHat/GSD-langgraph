# gsd-langgraph

A LangGraph port of GSD, [Open GSD](https://github.com/open-gsd)'s method by which coding agents take a software
project from discussion to verified, shipped phases. The agent flow and the prompts of the original are carried over
from its source; only what a LangGraph setting requires is changed, and every change is declared with its reason in
[docs/ADAPTATIONS.md](docs/ADAPTATIONS.md).

The package ports both editions of the method that the upstream repositories define:

* **The phase loop of gsd-core** (`gsd_langgraph.core`, state in `.planning/`). A project has a roadmap of phases. Each
  phase is discussed with the person, researched, planned (a plan checker in a fresh context and a bounded revision
  loop), executed in waves of plans, verified goal-backward, reviewed, put to the person for acceptance, and
  transitioned. At the end of the milestone it is audited, completed and cleaned up. The autonomous driver of gsd-core
  runs the whole loop (`build_project_graph`) or one phase (`build_phase_graph`).
* **The auto loop of gsd-pi** (`gsd_langgraph.pi`, state in `.gsd/`). A milestone is a list of demoable slices, each
  researched, planned into tasks, executed task by task, closed, checked by UAT and reassessed; the milestone is
  validated by three reviewers and closed. The loop derives its position from typed state on every iteration and picks
  the next unit from an ordered rule table (`build_auto_graph`, `build_unit_graph`).

Every stage of the method is a factory that returns a compiled LangGraph graph. It runs alone or is mounted as a
subgraph of a larger graph. The package keeps no persistence of its own: the caller supplies the checkpointer and the
store, and a run resumes from a checkpoint with no completed step done twice.

## Install

```
uv add gsd-langgraph          # or: pip install gsd-langgraph
uv add "gsd-langgraph[postgres]"    # AsyncPostgresSaver for crash-exact resume
uv add "gsd-langgraph[deepagents]"  # a Deep Agents sandbox backend as a workspace
```

Python 3.12 or later. The models are any LangChain chat model that supports tool calling.

## Quick start

A whole project, from an idea to a completed milestone, with any chat model, a local workspace, an in-memory
checkpointer, and every pending question answered by its interrupt id:

```python
import asyncio

from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from gsd_langgraph import GSDContext, LocalWorkspace, ModelRegistry
from gsd_langgraph.core import build_project_graph
from gsd_langgraph.serde import serializer
from gsd_langgraph.testing import resume_value

ctx = GSDContext(
    models=ModelRegistry(default=ChatOpenAI(model="...")),
    workspace=LocalWorkspace("./myapp"),
)


def answer(question: dict) -> dict:
    # `question` is a Question payload: id, text, options (label, description, recommended), free_text, data
    recommended = next((o["label"] for o in question["options"] if o["recommended"]), None)
    return {"choice": recommended} if recommended else {"text": input(question["text"] + "\n> ")}


async def main() -> None:
    graph = build_project_graph(checkpointer=InMemorySaver(serde=serializer()))
    config = {"configurable": {"thread_id": "myapp"}}
    out = await graph.ainvoke(
        {"idea": "A CLI that renames photos by EXIF date"}, config, context=ctx, durability="sync"
    )
    while out.get("__interrupt__"):
        # several interrupts can be pending at once (the plans of a wave): answer each by its id;
        # an interrupt that asks several questions at once carries them as {"questions": [...]}
        resume = {i.id: resume_value(i.value, answer) for i in out["__interrupt__"]}
        out = await graph.ainvoke(Command(resume=resume), config, context=ctx, durability="sync")


asyncio.run(main())
```

To let upstream's recommended options answer wherever upstream marks one, give the context a policy:

```python
from gsd_langgraph import RecommendedPolicy

ctx = GSDContext(models=..., workspace=..., policy=RecommendedPolicy())
```

[`examples/quickstart.py`](examples/quickstart.py) runs the same mechanics without a model server: the discuss stage
of a one-phase project against a scripted model, which asks the person one question and is resumed by interrupt id. The
test suite runs it (`tests/test_public_api.py`), and `tests/core/test_flow_e2e.py` runs the whole flow above, every
stage real, from an idea to an archived and tagged milestone on a scripted model and the real `gsd-tools` commands.

```
uv run python examples/quickstart.py
```

## The flow

The state machine of gsd-core, with the factory of each stage (all in `gsd_langgraph.core`):

1. **Project entry**: `build_new_project_graph` (questioning, configuration, research by four lanes, requirements,
   roadmap), `build_onboard_graph` and `build_map_codebase_graph` for an existing codebase, `build_new_milestone_graph`
   for the next version.
2. **Per phase**: `build_discuss_graph` (single pass; flags for auto, chain, power, text, batch, analyze),
   `build_spec_graph`, `build_mvp_graph`, `build_plan_graph` (research, pattern mapping, planner, checker and revision
   loop, coverage gates), `build_plan_review_graph` (cross-reviewer convergence), `build_execute_graph` and
   `build_execute_plan_graph` (waves, isolation, merge, post-merge gate, spot-check), `build_verify_graph`,
   `build_uat_graph`, `build_diagnose_graph`, `build_code_review_graph`, `build_secure_graph`, `build_validate_graph`,
   `build_add_tests_graph`, `build_ui_graph`, `build_ui_review_graph`, `build_ai_integration_graph`,
   `build_eval_review_graph`, `build_transition_graph`, `build_ship_graph`.
3. **Milestone end**: `build_audit_milestone_graph`, `build_complete_milestone_graph`.
4. **Side paths**: `build_debug_graph`, `build_quick_graph`, `build_fast_graph`, `build_quick_batch_graph`.
5. **Drivers**: `build_phase_graph` (the autonomous step for one phase: discuss, plan, execute, code review and fix,
   routing on the verification status, the blocker) and `build_project_graph` (entry, the phase queue with its
   `from_phase` / `to_phase` / `only_phase` filters, the lifecycle).

| Upstream command | Factory |
|---|---|
| `/gsd:new-project` | `build_new_project_graph` |
| `/gsd:onboard`, `/gsd:map-codebase` | `build_onboard_graph`, `build_map_codebase_graph` |
| `/gsd:new-milestone` | `build_new_milestone_graph` |
| `/gsd:discuss-phase`, `/gsd:spec-phase`, `/gsd:mvp-phase` | `build_discuss_graph`, `build_spec_graph`, `build_mvp_graph` |
| `/gsd:plan-phase` | `build_plan_graph` |
| `/gsd:review`, `/gsd:plan-review-convergence` | `build_plan_review_graph` |
| `/gsd:execute-phase` | `build_execute_graph` (one plan: `build_execute_plan_graph`) |
| `/gsd:verify-work` | `build_uat_graph` (diagnosis: `build_diagnose_graph`) |
| `/gsd:debug` | `build_debug_graph` |
| `/gsd:code-review` | `build_code_review_graph` |
| `/gsd:secure-phase`, `/gsd:validate-phase`, `/gsd:add-tests` | `build_secure_graph`, `build_validate_graph`, `build_add_tests_graph` |
| `/gsd:ui-phase`, `/gsd:ui-review` | `build_ui_graph`, `build_ui_review_graph` |
| `/gsd:ai-integration-phase`, `/gsd:eval-review` | `build_ai_integration_graph`, `build_eval_review_graph` |
| `/gsd:ship` | `build_ship_graph` |
| `/gsd:audit-milestone`, `/gsd:complete-milestone` | `build_audit_milestone_graph`, `build_complete_milestone_graph` |
| `/gsd:quick`, `/gsd:fast`, quick batch | `build_quick_graph`, `build_fast_graph`, `build_quick_batch_graph` |
| `/gsd:autonomous` | `build_project_graph` (one phase: `build_phase_graph`) |
| gsd-pi `/gsd auto` | `gsd_langgraph.pi.build_auto_graph` (one unit: `build_unit_graph`) |

Commands that a person starts around the flow and that no step reaches (todos, seeds, notes, threads, workstreams,
progress, settings and the like) are not carried; see [docs/ADAPTATIONS.md](docs/ADAPTATIONS.md).

Every factory has the same shape:

```python
def build_plan_graph(
    *, checkpointer=None, store=None, overrides=None, name="gsd_plan"
) -> CompiledStateGraph: ...
```

`checkpointer` has LangGraph's meaning: `None` inherits the parent's when the graph is mounted, a saver is for standalone
use. Input and output schemas are TypedDicts, state is a TypedDict with reducers, and every structured model result is
a pydantic model. Nodes are `async def`, so a run uses `ainvoke` or `astream`.

## Questions and policies

Where upstream asks the person, the graph calls `interrupt` with the upstream question text and options. The payload
(`Question.payload()`) carries `id`, `text`, `options` (`label`, `description`, `recommended`), `free_text`, `multi_select`
and `data`; the id is stable, so an answer can be written for it. A caller-supplied `AnswerPolicy` may answer in the
person's place:

```python
from gsd_langgraph import Answer, CallablePolicy, ChainPolicy, RecommendedPolicy, StaticPolicy


async def decide(question, *, state, workspace):
    if question.id == "core.flow.blocker":
        return Answer(choice="Skip this phase")
    return None  # leave it to the next policy, and in the end to the person


policy = ChainPolicy([StaticPolicy({"core.plan.research_decision": "Skip research"}), CallablePolicy(decide)])
```

The order is fixed: upstream's own mode rules (auto mode takes the recommended option of a question, approves a
human-verify checkpoint, and so on), then the policy, then one `interrupt` for what is left. A policy answer is recorded
with `by="policy"`; on a resume the resume value is authoritative, so an answer is stable across replay. With a store
(`compile(store=...)`) the policy is consulted once per interrupt: its answers are kept in the store until the resume
value is read. Without one the policy is consulted again on the replay, so it should then be cheap and give the same
answers. An answer to `core.flow.blocker` that chooses "Fix and retry" with a `text` gives that text to the roles of
the retried step, for that retry only.

Resume with `Command(resume=value)` for one pending question, or `Command(resume={interrupt_id: value})` for several.
A value is an answer dict (`{"choice": label}` or `{"text": words}`), a label or words as a plain string, or a list of
labels for a multi-select. When one call asks several questions at once (an agent's `AskUserQuestion` with a list),
the payload is `{"questions": [question, ...]}`, each with the answer a rule or the policy proposed under `proposed`,
and the resume value is a mapping from question id to answer; `gsd_langgraph.testing.resume_value(payload, answers)`
builds it from a mapping or a callable, for either form. `validate_answer(question, value)` turns a value into the
`Answer` the graph would record, and raises `InvalidAnswer` when the value does not answer the question (a label that is
not an option of a question without free text, several labels for a single choice), so a caller can check an answer
before it resumes.

Roles that upstream lets talk to the person in plain text (questioning, discussion, UAT) run in a conversation loop:
one agent turn per node, and when a turn ends in plain text the text goes to the person as a free-text question and the
answer is appended to the role's own message history.

### The gsd-pi edition

`gsd_langgraph.pi.build_auto_graph` derives the position from its typed rows on every iteration and dispatches the next
unit. Each unit's model is the registry role `pi:<unit-type>` (`pi:plan-slice`, `pi:execute-task`, ...); the subagents
are `pi:scout`, `pi:tester` and `pi:reviewer`. Its own interrupts are `pi.escalation` (an unresolved task
escalation), `pi.slice_discussion` (a slice that requires discussion), `pi.blocked` (a unit that could not complete
within its retry caps) and `<unit>.conversation` (a plain-text turn of a conversational unit). Preferences come from
`.gsd/PREFERENCES.md` or `GSDContext.pi_config`.

The input of `build_auto_graph` starts or resumes a project: `spec` (a headless start, or with `new_milestone=True`
a further milestone of an existing project, as upstream's headless `new-milestone --context`), `vision`, `rows` (the
rows, or a list of row operations applied to the thread's rows), `captures`, `overrides`, and `validate_milestone` (a
milestone validated now, as upstream's `/gsd validate-milestone`). `park_milestone` and `unpark_milestone` return the
row operations of upstream's `/gsd park` and `/gsd unpark`. `derive_position`, `milestone_order`,
`milestone_complete` and `validation_verdict` read the rows as the loop does.

## Workspaces

Agents read and write files and run commands through a small protocol, `Workspace` (`read_text`, `write_text`, `exists`,
`glob`, `remove`, `run`). `LocalWorkspace(root)` is the default. A workspace may also implement `GitWorkspace` (`head`,
`diff`, `commit`) and `ShipWorkspace` (`push`, `open_pull_request`); a step that needs git reports that it was skipped
when the workspace has none. `BackendWorkspace` adapts a Deep Agents sandbox backend (extra `deepagents`), and any
class that implements the protocol, over a container or a remote sandbox, works the same. A workspace refuses an
operation (a path outside its root, a failed git command) by raising `WorkspaceError`. `gsd_langgraph.testing.contract`
ships the contract tests of the protocols, for a workspace or factory of your own to run with its own fixtures
([docs/EXTENDING.md](docs/EXTENDING.md)); the package runs them on `LocalWorkspace`, `SharedWorkspaceFactory`,
`GitWorktreeFactory` and `BackendWorkspace`.

Parallel work (the plans of a wave) is isolated by key through a `WorkspaceFactory` (`isolate`, `integrate`,
`discard`, all idempotent). `SharedWorkspaceFactory` runs plans one at a time in the shared workspace;
`GitWorktreeFactory` gives each plan a git worktree and merges them in plan order:

```python
from gsd_langgraph import GitWorktreeFactory

ctx = GSDContext(models=..., workspace=LocalWorkspace("./myapp"), workspaces=GitWorktreeFactory())
```

Agents commit as upstream tells them to, inside the workspace they were given. `integrate` decides what reaches the base
branch (merge, squash, rebase, a re-commit with your own messages): subclass the factory to own history. The gsd-pi
loop commits after each unit as upstream's `autoCommitUnit` does; a `Step(replaces="pi_commit")` takes that over, and
`gsd_langgraph.pi.commit_unit_work` commits a unit's work with the loop's message (`unit_commit_message`) from a hook. An
execute-plan graph built with `ExecutePlanOverrides(check_commits=False)` (or its own `self_check`) does not look for the
executor's commits, for an orchestrator that commits itself.

## Models

`ModelRegistry(default=model, roles={...}, phase_types={...}, fallbacks={...})` resolves a model for a role by, in
order, the role name, the first `fnmatch` pattern among the keys that matches it (`"gsd-*-researcher"`, `"pi:*"`), the
role's upstream phase type (`planning`, `discuss`, `research`, `execution`, `verification`, `completion`) and the
default; fallbacks resolve the same way, with `"*"` last, and reach an agent as LangChain's model-fallback middleware.

```python
models = ModelRegistry(
    default=ChatOpenAI(model="small"),
    roles={"gsd-planner": ChatOpenAI(model="large"), "gsd-*-researcher": ChatOpenAI(model="medium")},
    phase_types={"verification": ChatOpenAI(model="medium")},
    fallbacks={"*": [ChatOpenAI(model="backup")]},
)
```

Agents use `langchain.agents.create_agent`: a model must support tool calling, and structured results are tool calls
(`ToolStrategy`), validated by pydantic. `Limits` bounds a run for slow or small models (`context_window`,
`max_output_tokens`, `agent_model_calls`, `agent_tool_calls`, `node_timeout`, retries, the summarisation threshold),
and `Limits(compact_content=True)` selects upstream's compact agent texts.

## Extending

[docs/EXTENDING.md](docs/EXTENDING.md) gives a recipe for each extension point. In short:

* **Hooks at loop points.** `Step` (work at a point, a callable or a compiled graph), `Gate` (a check, blocking or
  advisory) and `Contribution` (a fragment injected into a role) registered in a `HookRegistry` at any of upstream's
  points (`plan:post`, `execute:wave:pre`, `verify:post`, ...). A step with `replaces="code_review_gate"` (verify) or
  `replaces="review_fix"` (the phase driver) takes the place of a built-in node, so a review of your own replaces
  upstream's code review. What a step returns is kept in the stage's `hook_outputs` channel under its name. The
  package's own point `verify:verdict` takes a caller's acceptance verdict after verification: a gate that blocks
  there turns its gaps into the report's gaps, and the phase goes through upstream's gap closure. In the gsd-pi
  edition a gate at `unit:execute-task:post` or `unit:validate-milestone:post` that blocks with `{"retry": True}`
  sends the task back as a failed verification instead of pausing the loop, or lowers the milestone's verdict to
  `needs-remediation`, which stops the loop on upstream's remediation block instead of completing the milestone
  (`gsd_langgraph.pi.CALLER_RETRY_UNITS`). The tasks of `reactive-execute` have the points of `execute-task`.
* **Replacing a stage.** Every factory takes `overrides`, compiled graphs with the stage's input and output schema.
* **A plan's own executor.** The plan's `agent_hint` frontmatter and `GSDContext.executors`.
* **Prompt text.** `PromptRegistry.default().with_override(key, text)`, entry by entry.
* **Tool guards.** `GSDContext.guards`: `GuardSet.default()`, `.without(name)`, `.none()`, or your own middleware.
* **Skills.** `GSDContext.skills` and the project's skill directories.
* **Reading the planning files.** `gsd_langgraph.planning` exports the stable readers of `.planning/` for a policy, a
  hook or an adapter: `PlanningTree(workspace)`, `analyze_roadmap(tree)` (a `RoadmapAnalysis` of `AnalyzedPhase`),
  `parse_roadmap(text)` (a `Roadmap` of `RoadmapPhase`), `phase_key(number)`, `parse_deferred_verification(text)` and
  `milestone_info(tree)`.

## Persistence and resume

Pass a checkpointer and, for a crash-exact resume, `durability="sync"`:

```python
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

async with AsyncPostgresSaver.from_conn_string(DB_URL) as saver:
    await saver.setup()
    saver.serde = serializer()
    graph = build_project_graph(checkpointer=saver)
    config = {"configurable": {"thread_id": "myapp"}}
    out = await graph.ainvoke({"idea": "..."}, config, context=ctx, durability="sync")
    # after a crash, in a new process, with the same thread id:
    out = await graph.ainvoke(None, config, context=ctx, durability="sync")
```

A resume never runs a completed node or a completed `Send` task again. An agent interrupted by a question resumes at that
question. An agent interrupted by a crash resumes after its last completed step, and only the step in flight runs again.
A workspace factory's `isolate` is idempotent, so a plan that is run again finds its own worktree.

The graph state holds the package's own pydantic models, dataclasses and enums (`PhaseRef`, `PlanRef`, `PiRows`, ...).
LangGraph's checkpoint serializer restores such a type only when it is on its allow-list (it warns today and will
refuse in a future version). `gsd_langgraph.serde.serializer()` is a `JsonPlusSerializer` whose allow-list is every type
the package defines; pass it as the saver's `serde`, add types of your own hooks with `serializer(extra=[...])`, or
merge `gsd_langgraph.serde.allowed_msgpack_modules()` into a serializer you already have.

## Tracing

Tracing is LangChain's own: pass callbacks in the run config, and the roles appear in run names, tags and metadata.

```python
out = await graph.ainvoke(..., {"callbacks": [handler], "configurable": {"thread_id": "myapp"}}, context=ctx)
```

Progress (the banners upstream prints) is emitted as events on the custom stream (`stream_mode="custom"`); nothing is
printed.

## Prompts and fidelity

The prompts are upstream's. Agent definitions, references, templates, workflow spans that a model performs, capability
fragments and skills are generated from the verbatim upstream files, which are kept unchanged under `upstream/`, by
changes that are declared in the manifests under `prompts/`, each with a code and a reason. `tools/vendor_prompts.py
--check` fails when a file under `src/gsd_langgraph/prompts/data/` differs from what its manifest produces, and the test
suite checks that every upstream file is either carried or declared not carried. The orchestration of the upstream
workflows is rewritten as graph code, because checkpointing, `Send` and `interrupt` exist only if the orchestration is
code; what a model reads is carried. That includes the text upstream's code writes around a prompt: the gsd-pi unit
prompts are assembled from the string literals of `auto-prompts.ts` and the helpers it calls, each carried verbatim
with its file and line (`prompts/pi-builders.toml`), and a test fails when a builder writes a heading or sentence of its
own. The same holds for the `.gsd/` files that a prompt inlines: the roadmap, plans, summaries, UAT, validation and
registers rendered from the rows, and the rationale a closed quality gate records, are written from the string literals of
gsd-pi's renderers (`markdown-renderer.ts` and the functions it projects through) and of `quality-gate-closure.ts`
(`prompts/pi-render.toml`).

[docs/ADAPTATIONS.md](docs/ADAPTATIONS.md) (generated) lists every adaptation of the flow, every change to a carried file
and every omitted file with its reason. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) describes the method as upstream
defines it and the package's structure.

Prompts are package data, one file per role, loaded through `PromptRegistry`; a caller overrides an entry with
`with_override(key, text)` (or `with_overrides({...})` for several), and `PromptRegistry.from_directory(path)` builds a
registry from a directory of your own texts.

## Development

```
uv sync --all-extras --dev
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run python tools/vendor_prompts.py --check
uv run python tools/generate_adaptations.py --check
```

The tests run without a network, on a scripted chat model (`gsd_langgraph.testing`) and on temporary directories. The
whole-flow test stops a run in the middle and resumes it from its checkpoint, with the in-memory saver and with the
SQLite saver, and checks that no model call, commit or stage before the stop runs again.
`tests/integration/test_postgres_resume.py` kills a run in the middle of an agent with Postgres and resumes it in a new
process; it runs only when `GSD_TEST_POSTGRES_URL` is set.

## Licence and credit

MIT. GSD is by [Open GSD](https://github.com/open-gsd), also MIT; the prompts of this package are adapted from
[gsd-core](https://github.com/open-gsd/gsd-core) and [gsd-pi](https://github.com/open-gsd/gsd-pi). See [LICENSE](LICENSE)
and [NOTICE](NOTICE).
