"""The discuss, spec and MVP stages: flag resolution, the conversation, a single pass, the carried texts.

Models are scripted; the prompts are the carried upstream texts (the real registry), so a test that reads the
system prompt reads the workflow the model would read.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from gsd_langgraph import (
    Answer,
    Contribution,
    Gate,
    GateVerdict,
    GSDConfig,
    GSDContext,
    HookRegistry,
    LocalWorkspace,
    PromptRegistry,
    StaticPolicy,
)
from gsd_langgraph.core.discuss import (
    DISCUSS_FLAGS,
    build_discuss_graph,
    build_mvp_graph,
    build_spec_graph,
    context_path,
    edge_probe_tool,
    mvp_status,
    phase_facts,
    render_arguments,
    resolve_mode,
    result_models,
)
from gsd_langgraph.testing import (
    ScriptedChatModel,
    git_init,
    make_context,
    returns,
    run_until_interrupt,
    says,
    seed,
    tool_call,
    write_file,
)

MODES = "core/workflows/discuss-phase/modes"
PHASE_DIR = ".planning/phases/01-auth"
CONTEXT = f"{PHASE_DIR}/01-CONTEXT.md"
CONTEXT_TEXT = "# Phase 1: Auth - Context\n\n<domain>\n## Phase Boundary\n\nSign in.\n</domain>\n\n<decisions>\n- **D-01:** Cookies\n</decisions>\n"
ROADMAP = """# Roadmap

## Phases

- [ ] **Phase 1: Auth**

### Phase 1: Auth

**Goal:** Users can sign in
**Requirements**: AUTH-01

### Phase 2: Billing

**Goal:** Users can pay
"""
STATE = "# State\n\n**Last session:** none\n**Stopped At:** none\n**Resume File:** None\n"


def real_prompts() -> dict[str, str]:
    registry = PromptRegistry.default()
    return {key: registry.text(key) for key in registry.keys()}


def project(root: Path, **extra: str) -> LocalWorkspace:
    files = {
        ".planning/ROADMAP.md": ROADMAP,
        ".planning/PROJECT.md": "# Project\n",
        ".planning/STATE.md": STATE,
        **extra,
    }
    return seed(root / "project", files)


def make(ws: LocalWorkspace, script: Mapping[str, Any], **kw: Any) -> GSDContext:
    return make_context(ws, script, prompts=real_prompts(), **kw)


def role_model(ctx: GSDContext, role: str) -> ScriptedChatModel:
    model = ctx.models.roles[role]
    assert isinstance(model, ScriptedChatModel)
    return model


def system_prompt(model: ScriptedChatModel, call: int = 0) -> str:
    first = model.calls[call][0]
    assert isinstance(first, SystemMessage)
    return str(first.content)


def first_user_message(model: ScriptedChatModel) -> str:
    human = next(m for m in model.calls[0] if isinstance(m, HumanMessage))
    return str(human.content)


def done(outcome: str = "written") -> Any:
    return returns(result_models().discuss(outcome=outcome))


def graph() -> Any:
    return build_discuss_graph(checkpointer=InMemorySaver())


# -- flag resolution -----------------------------------------------------------------------------------------
def keys(*names: str) -> tuple[str, ...]:
    return tuple(f"{MODES}/{n}" for n in names)


@pytest.mark.parametrize(
    ("flags", "kwargs", "kind", "texts", "advance"),
    [
        ((), {}, "standard", ("default",), False),
        (("auto",), {}, "standard", ("auto", "chain"), True),
        (("chain",), {}, "standard", ("default", "chain"), True),
        (("all",), {}, "standard", ("default", "all"), False),  # all is not an advance trigger
        (("all", "auto"), {}, "standard", ("auto", "all", "chain"), True),
        (("all", "chain"), {}, "standard", ("default", "all", "chain"), True),
        (("power", "auto"), {}, "power", ("power",), False),  # power wins over auto
        (("power", "chain"), {}, "power", ("power", "chain"), True),
        (("text", "batch", "analyze"), {}, "standard", ("default", "analyze", "batch", "text"), False),
        (("auto", "text", "batch", "analyze"), {}, "standard", ("auto", "chain", "analyze"), True),
        (("batch",), {"batch_size": 3}, "standard", ("default", "batch"), False),
        ((), {"text_mode": True}, "standard", ("default", "text"), False),
        (("auto",), {"text_mode": True}, "standard", ("auto", "chain"), True),
        (("advisor",), {}, "standard", ("advisor",), False),
        ((), {"advisor_profile": True}, "standard", ("advisor",), False),
        (("advisor", "auto"), {}, "standard", ("advisor", "auto", "chain"), True),
        ((), {"discuss_mode": "assumptions"}, "assumptions", (), False),
        (("text",), {"discuss_mode": "assumptions"}, "assumptions", ("text",), False),
        (("advisor",), {"discuss_mode": "assumptions"}, "assumptions", (), False),
        (("smart",), {}, "smart", (), False),
        (("smart",), {"discuss_mode": "assumptions"}, "smart", (), False),
        (("power", "smart"), {}, "power", ("power",), False),
        ((), {"auto_advance": True}, "standard", ("default",), True),
    ],
)
def test_flags_resolve_by_upstreams_table_and_combination_rules(
    flags: tuple[str, ...], kwargs: dict[str, Any], kind: str, texts: tuple[str, ...], advance: bool
) -> None:
    mode = resolve_mode("7", flags, **kwargs)
    assert mode.kind == kind
    assert mode.texts == keys(*texts)
    assert mode.advance is advance


def test_arguments_are_rendered_in_the_fixed_order_and_batch_keeps_its_size() -> None:
    assert render_arguments("7", {"text", "auto", "analyze"}) == "7 --auto --analyze --text"
    assert render_arguments("7", {"batch"}, 3) == "7 --batch=3"
    assert render_arguments("7", {"smart", "advisor"}) == "7 --advisor"
    assert set(DISCUSS_FLAGS) >= {
        "auto",
        "chain",
        "all",
        "text",
        "batch",
        "analyze",
        "power",
        "advisor",
        "smart",
    }


# -- facts of the init step ------------------------------------------------------------------------------------
async def test_phase_facts_are_what_init_phase_op_reports(tmp_path: Path) -> None:
    ws = project(
        tmp_path,
        **{
            f"{PHASE_DIR}/01-CONTEXT.md": CONTEXT_TEXT,
            f"{PHASE_DIR}/01-SPEC.md": "# spec\n",
            f"{PHASE_DIR}/01-UI-SPEC.md": "# ui\n",
            f"{PHASE_DIR}/01-01-PLAN.md": "---\nphase: 01\nplan: 01\n---\n",
        },
    )
    ctx = make(ws, {})
    facts = await phase_facts(ctx, "1")
    assert facts["phase_found"] is True
    assert (facts["padded_phase"], facts["phase_name"], facts["phase_slug"]) == ("01", "Auth", "auth")
    assert facts["phase_dir"] == PHASE_DIR
    assert facts["has_context"] is True and facts["has_plans"] is True and facts["plan_count"] == 1
    assert facts["spec_path"] == f"{PHASE_DIR}/01-SPEC.md"  # never the UI-SPEC
    assert facts["goal"] == "Users can sign in"
    missing = await phase_facts(ctx, "2")
    assert missing["phase_dir"] is None and missing["expected_phase_dir"].endswith("02-billing")
    assert (await phase_facts(ctx, "9"))["phase_found"] is False


# -- one pass: a mode reaches CONTEXT.md --------------------------------------------------------------------
async def test_standard_discussion_reaches_context_in_one_pass_with_its_prompts(tmp_path: Path) -> None:
    ws = project(tmp_path)
    script = {"discuss-phase": [write_file(CONTEXT, CONTEXT_TEXT), done()]}
    ctx = make(ws, script)
    run = await run_until_interrupt(graph(), {"phase": "1", "flags": ["text"]}, ctx)
    assert run.output["status"] == "written" and run.output["advance"] is False
    assert run.output["context_path"] == CONTEXT
    model = role_model(ctx, "discuss-phase")
    system = system_prompt(model)
    assert system.startswith("<!-- gsd:loop-host")
    assert "<purpose>" in system and "Default mode — interactive discuss-phase" in system
    assert "--text mode — plain-text overlay" in system
    # the lazy-loading and checkpoint machinery of the original is gone, the discussion rules are not
    assert "progressive_disclosure" not in system and "DISCUSS-CHECKPOINT" not in system
    assert "No scope creep" in system and "Canonical ref accumulation" in system
    assert len(model.calls) == 2  # the Write call and the result call: one conversation turn
    assert "AskUserQuestion" not in model.bound_tools  # text overlay: no question tool
    assert "Write" in model.bound_tools and "Agent" in model.bound_tools
    first = first_user_message(model)
    assert "<arguments>1 --text</arguments>" in first
    assert "The orchestrator has assembled these inputs for you:" in first
    assert '"padded_phase": "01"' in first and "ADVISOR_MODE: false" in first


async def test_the_question_tool_is_bound_without_the_text_overlay(tmp_path: Path) -> None:
    ws = project(tmp_path)
    ctx = make(ws, {"discuss-phase": [write_file(CONTEXT, CONTEXT_TEXT), done()]})
    await run_until_interrupt(graph(), {"phase": "1"}, ctx)
    assert "AskUserQuestion" in role_model(ctx, "discuss-phase").bound_tools


@pytest.mark.parametrize(
    ("flags", "role", "marker", "advance"),
    [
        (["auto"], "discuss-phase", "--auto mode — fully autonomous discuss-phase", True),
        (["chain"], "discuss-phase", "--chain mode — interactive discuss, then auto-advance", True),
        (["all"], "discuss-phase", "--all mode — auto-select ALL gray areas", False),
        (["advisor"], "discuss-phase", "Advisor mode — research-backed comparison tables", False),
        (["power"], "discuss-phase-power", "Power user mode for discuss-phase", False),
        (["power", "auto"], "discuss-phase-power", "Power user mode for discuss-phase", False),
        (["smart"], "autonomous-smart-discuss", "Smart Discuss — Autonomous Mode", False),
    ],
)
async def test_every_mode_reaches_context_in_one_pass(
    tmp_path: Path, flags: list[str], role: str, marker: str, advance: bool
) -> None:
    ws = project(tmp_path)
    ctx = make(ws, {role: [write_file(CONTEXT, CONTEXT_TEXT), done()]})
    run = await run_until_interrupt(graph(), {"phase": "1", "flags": flags}, ctx)
    assert run.output["status"] == "written"
    assert run.output["advance"] is advance
    assert marker in system_prompt(role_model(ctx, role))
    assert run.interrupts == []  # no question: the model asked nothing, and a single pass is all there is


async def test_assumptions_mode_follows_the_config(tmp_path: Path) -> None:
    ws = project(
        tmp_path, **{".planning/config.json": json.dumps({"workflow": {"discuss_mode": "assumptions"}})}
    )
    ctx = make(ws, {"discuss-phase-assumptions": [write_file(CONTEXT, CONTEXT_TEXT), done()]})
    run = await run_until_interrupt(graph(), {"phase": "1", "flags": ["auto"]}, ctx)
    assert run.output["status"] == "written" and run.output["advance"] is True
    system = system_prompt(role_model(ctx, "discuss-phase-assumptions"))
    assert "Assumptions mode philosophy" in system
    # the analyzer spawn stays in the text as the role's own Agent call, with the harness parts removed
    assert 'subagent_type="gsd-assumptions-analyzer"' in system
    assert "ANALYZER_MODEL" not in system and "AGENT_SKILLS_ANALYZER" not in system
    assert "auto-advance-dispatch" not in system and "CODEX RUNTIME" not in system


async def test_advisor_mode_follows_a_user_profile_file(tmp_path: Path) -> None:
    ws = project(tmp_path, **{".planning/USER-PROFILE.md": "learning_style: guided\n"})
    ctx = make(ws, {"discuss-phase": [write_file(CONTEXT, CONTEXT_TEXT), done()]})
    await run_until_interrupt(graph(), {"phase": "1"}, ctx)
    model = role_model(ctx, "discuss-phase")
    assert "Advisor mode — research-backed comparison tables" in system_prompt(model)
    assert "ADVISOR_MODE: true" in first_user_message(model)
    assert "ADVISOR_MODEL" not in system_prompt(model) and "AGENT_SKILLS_ADVISOR" not in system_prompt(model)


# -- the discussion is a conversation loop ---------------------------------------------------------------------
async def test_the_discussion_is_a_conversation_whose_plain_text_turns_go_to_the_person(
    tmp_path: Path,
) -> None:
    ws = project(tmp_path)
    script = {
        "discuss-phase": [
            says("Which gray areas matter to you?"),
            says("And how should sessions expire?"),
            write_file(CONTEXT, CONTEXT_TEXT),
            done(),
        ]
    }
    ctx = make(ws, script)
    answers = {"discuss-phase.conversation": lambda q: f"answer to turn {q['data']['turn']}"}
    run = await run_until_interrupt(graph(), {"phase": "1"}, ctx, answers)
    assert run.question_ids == ["discuss-phase.conversation"] * 2
    assert run.output["status"] == "written"
    model = role_model(ctx, "discuss-phase")
    history = [str(m.content) for m in model.calls[-1] if isinstance(m, HumanMessage)]
    assert history[-2:] == ["answer to turn 1", "answer to turn 2"]  # the answers continue one history
    assert len(model.calls) == 4  # no turn ran twice across the two resumes


async def test_a_policy_may_answer_in_the_persons_place(tmp_path: Path) -> None:
    ws = project(tmp_path)
    ctx = make(
        ws,
        {"discuss-phase": [says("Anything to add?"), write_file(CONTEXT, CONTEXT_TEXT), done()]},
        policy=StaticPolicy({"discuss-phase.conversation": Answer(text="no")}),
    )
    run = await run_until_interrupt(graph(), {"phase": "1"}, ctx)
    assert run.interrupts == [] and run.output["status"] == "written"
    assert [
        a.by
        for a in (await graph().aget_state({"configurable": {"thread_id": "x"}})).values.get("answers", [])
    ] == []


async def test_a_plain_turn_after_the_context_was_written_ends_the_conversation(tmp_path: Path) -> None:
    """The artefact check: CONTEXT.md written and changed, the role says its summary and stops."""
    ws = project(tmp_path)
    ctx = make(
        ws,
        {
            "discuss-phase": [
                write_file(CONTEXT, CONTEXT_TEXT),
                says("Created: CONTEXT.md. Next: plan-phase."),
            ]
        },
    )
    run = await run_until_interrupt(graph(), {"phase": "1"}, ctx)
    assert run.output["status"] == "written" and run.interrupts == []


# -- a missing CONTEXT.md ends the stage blocked; a retry is offered only when the caller opts in -------------
async def test_missing_context_blocks_without_asking(tmp_path: Path) -> None:
    ws = project(tmp_path)
    ctx = make(ws, {"discuss-phase": [done()]})  # says it is done, writes nothing
    run = await run_until_interrupt(graph(), {"phase": "1"}, ctx)
    assert run.question_ids == []
    assert run.output["status"] == "blocked" and run.output["context_path"] is None
    assert len(role_model(ctx, "discuss-phase").calls) == 1


async def test_opt_in_retry_asks_retry_or_stop_and_stop_blocks(tmp_path: Path) -> None:
    ws = project(tmp_path)
    ctx = make(ws, {"discuss-phase": [done()]})
    run = await run_until_interrupt(
        graph(), {"phase": "1", "retry_on_missing_context": True}, ctx, {"core.discuss.no_context": "Stop"}
    )
    assert run.question_ids == ["core.discuss.no_context"]
    assert run.interrupts[0]["text"] == (
        "Phase 1 (Auth) encountered an issue: Discuss for phase 1 did not produce CONTEXT.md."
    )
    assert [o["label"] for o in run.interrupts[0]["options"]] == ["Fix and retry", "Stop"]
    assert run.output["status"] == "blocked" and run.output["context_path"] is None


async def test_opt_in_retry_re_enters_the_role_once_and_a_second_failure_ends_without_asking_again(
    tmp_path: Path,
) -> None:
    ws = project(tmp_path)
    ctx = make(ws, {"discuss-phase": [done(), done()]})
    run = await run_until_interrupt(
        graph(),
        {"phase": "1", "retry_on_missing_context": True},
        ctx,
        {"core.discuss.no_context": "Fix and retry"},
    )
    assert run.question_ids == ["core.discuss.no_context"]  # asked once; the second failure does not ask
    assert run.output["status"] == "blocked"
    assert len(role_model(ctx, "discuss-phase").calls) == 2  # one pass, one retry, nothing more


async def test_opt_in_retry_that_writes_the_context_succeeds(tmp_path: Path) -> None:
    ws = project(tmp_path)
    script = {"discuss-phase": [done(), write_file(CONTEXT, CONTEXT_TEXT), done()]}
    ctx = make(ws, script)
    run = await run_until_interrupt(
        graph(),
        {"phase": "1", "retry_on_missing_context": True},
        ctx,
        {"core.discuss.no_context": "Fix and retry"},
    )
    assert run.output["status"] == "written"
    assert await ws.read_text(CONTEXT) == CONTEXT_TEXT
    assert len(role_model(ctx, "discuss-phase").calls) == 3


async def test_opt_in_retry_is_off_under_auto(tmp_path: Path) -> None:
    ws = project(tmp_path)
    ctx = make(ws, {"discuss-phase": [done()]})
    run = await run_until_interrupt(
        graph(), {"phase": "1", "flags": ["auto"], "retry_on_missing_context": True}, ctx
    )
    assert run.question_ids == []
    assert run.output["status"] == "blocked"


async def test_the_person_exiting_with_skip_is_not_a_failure(tmp_path: Path) -> None:
    ws = project(tmp_path, **{CONTEXT: CONTEXT_TEXT})
    ctx = make(ws, {"discuss-phase": [done("exited")]})
    run = await run_until_interrupt(graph(), {"phase": "1", "flags": ["chain"]}, ctx)
    assert run.interrupts == []
    # the existing context stands, and exiting the workflow does not auto-advance, even under --chain
    assert run.output == {"context_path": CONTEXT, "status": "skipped", "advance": False}


async def test_exit_without_a_context_is_skipped_and_does_not_advance(tmp_path: Path) -> None:
    ws = project(tmp_path)
    ctx = make(ws, {"discuss-phase": [done("exited")]})
    run = await run_until_interrupt(graph(), {"phase": "1", "flags": ["auto"]}, ctx)
    assert run.output == {"context_path": None, "status": "skipped", "advance": False}


async def test_a_missing_phase_blocks_without_calling_the_model(tmp_path: Path) -> None:
    ws = project(tmp_path)
    ctx = make(ws, {})
    run = await run_until_interrupt(graph(), {"phase": "9"}, ctx)
    assert run.output["status"] == "blocked" and run.output["context_path"] is None
    assert ctx.models.default.calls == []  # type: ignore[attr-defined]


# -- skip_discuss writes the minimal context ------------------------------------------------------------------------
async def test_skip_discuss_writes_the_minimal_context_for_the_autonomous_driver(tmp_path: Path) -> None:
    ws = project(tmp_path)
    config = GSDConfig.from_mapping({"workflow": {"skip_discuss": True}})
    ctx = make(ws, {}, config=config)
    run = await run_until_interrupt(graph(), {"phase": "1", "flags": ["smart"]}, ctx)
    assert run.output["status"] == "skipped" and run.output["context_path"] == CONTEXT
    text = await ws.read_text(CONTEXT)
    assert text.startswith("# Phase 1: Auth - Context")
    assert "**Mode:** Auto-generated (discuss skipped via workflow.skip_discuss)" in text
    assert "Users can sign in" in text and "{{" not in text
    assert "Claude's Discretion" in text


async def test_skip_discuss_does_not_skip_a_discussion_the_person_asked_for(tmp_path: Path) -> None:
    ws = project(tmp_path)
    config = GSDConfig.from_mapping({"workflow": {"skip_discuss": True}})
    ctx = make(ws, {"discuss-phase": [write_file(CONTEXT, CONTEXT_TEXT), done()]}, config=config)
    run = await run_until_interrupt(graph(), {"phase": "1"}, ctx)
    assert run.output["status"] == "written"
    assert await ws.read_text(CONTEXT) == CONTEXT_TEXT
    run2 = await run_until_interrupt(
        graph(), {"phase": "2", "skip_configured": True}, make(ws, {}, config=config)
    )
    assert run2.output["status"] == "skipped"


# -- hooks ------------------------------------------------------------------------------------------------------
async def test_hooks_run_at_discuss_pre_and_their_contributions_reach_the_role(tmp_path: Path) -> None:
    ws = project(tmp_path)
    hooks = HookRegistry.empty().register(
        "discuss:pre",
        Contribution(name="house-rule", into="orchestrator", text="HOUSE RULE: one gray area at a time."),
    )
    ctx = make(ws, {"discuss-phase": [write_file(CONTEXT, CONTEXT_TEXT), done()]}, hooks=hooks)
    await run_until_interrupt(graph(), {"phase": "1"}, ctx)
    system = system_prompt(role_model(ctx, "discuss-phase"))
    assert "HOUSE RULE: one gray area at a time." in system
    assert system.index("Default mode — interactive discuss-phase") < system.index("HOUSE RULE")


async def test_a_blocking_gate_at_discuss_pre_blocks_before_the_model_runs(tmp_path: Path) -> None:
    ws = project(tmp_path)

    async def check(_input: Any, _runtime: Any) -> GateVerdict:
        return GateVerdict(outcome="block", message="not yet")

    hooks = HookRegistry.empty().register("discuss:pre", Gate(name="hold", check=check))
    ctx = make(ws, {"discuss-phase": []}, hooks=hooks)
    run = await run_until_interrupt(graph(), {"phase": "1"}, ctx)
    assert run.output["status"] == "blocked"
    assert role_model(ctx, "discuss-phase").calls == []


async def test_discuss_post_hooks_run_before_the_commit(tmp_path: Path) -> None:
    ws = git_init(
        tmp_path / "repo",
        files={".planning/ROADMAP.md": ROADMAP, ".planning/PROJECT.md": "# P\n", ".planning/STATE.md": STATE},
    )
    seen: list[str] = []

    async def step(input: Any, runtime: Any) -> None:
        seen.append(
            subprocess.run(["git", "log", "--oneline"], cwd=ws.root, capture_output=True, text=True).stdout
        )

    from gsd_langgraph import Step

    hooks = HookRegistry.empty().register("discuss:post", Step(name="observe", run=step))
    ctx = make(ws, {"discuss-phase": [write_file(CONTEXT, CONTEXT_TEXT), done()]}, hooks=hooks)
    run = await run_until_interrupt(graph(), {"phase": "1"}, ctx)
    assert run.output["status"] == "written"
    assert "capture phase context" not in seen[0]  # the step ran first
    log = subprocess.run(["git", "log", "--format=%s"], cwd=ws.root, capture_output=True, text=True).stdout
    assert "docs(01): capture phase context" in log
    assert "docs(state): record phase 1 context session" in log
    assert "Phase 1 context gathered" in await ws.read_text(".planning/STATE.md")


async def test_assumptions_mode_commits_with_its_own_message(tmp_path: Path) -> None:
    ws = git_init(
        tmp_path / "repo",
        files={
            ".planning/ROADMAP.md": ROADMAP,
            ".planning/STATE.md": STATE,
            ".planning/config.json": json.dumps({"workflow": {"discuss_mode": "assumptions"}}),
        },
    )
    ctx = make(ws, {"discuss-phase-assumptions": [write_file(CONTEXT, CONTEXT_TEXT), done()]})
    await run_until_interrupt(graph(), {"phase": "1"}, ctx)
    log = subprocess.run(["git", "log", "--format=%s"], cwd=ws.root, capture_output=True, text=True).stdout
    assert "docs(01): capture phase context (assumptions mode)" in log


# -- the carried texts -------------------------------------------------------------------------------------------
GENERATED_VERBS = re.compile(
    r"gsd_run (?:query )?(init[ .]\S+|loop render-hooks|resolve-model|agent-skills|check auto-mode|resolve-dispatch-type)"
)
CARRIED = [
    "core/workflows/discuss-phase",
    "core/workflows/discuss-phase-assumptions",
    "core/workflows/discuss-phase-power",
    "core/workflows/spec-phase",
    "core/workflows/mvp-phase",
    "core/commands/discuss-phase",
    "core/commands/spec-phase",
    "core/commands/mvp-phase",
    *(
        f"{MODES}/{m}"
        for m in ("default", "auto", "all", "analyze", "batch", "text", "chain", "power", "advisor")
    ),
]


def test_no_carried_text_calls_an_orchestration_verb_the_graph_replaced() -> None:
    registry = PromptRegistry.default()
    for key in CARRIED:
        assert not GENERATED_VERBS.search(registry.text(key)), key


def test_the_carried_workflows_do_not_point_at_files_that_are_not_carried() -> None:
    registry = PromptRegistry.default()
    for key in CARRIED:
        for ref in re.findall(
            r"@?(~/\.claude/gsd-core/[A-Za-z0-9_./-]+\.md|gsd-core/(?:references|workflows)/[A-Za-z0-9_./-]+\.md)",
            registry.text(key),
        ):
            assert registry.resolve_virtual(ref) is not None, (key, ref)


def test_the_commands_render_with_the_typed_input_and_include_what_upstream_included() -> None:
    registry = PromptRegistry.default()
    spec = registry.expand_includes(registry.render("core/commands/spec-phase", {"arguments": "3 --auto"}))
    assert "<arguments>3 --auto</arguments>" in spec
    assert "Ambiguity Report" in spec  # the SPEC template (an @-line of the execution context) stays included
    assert "workflows/spec-phase.md" not in spec.split("<process>")[0]  # the workflow is the system prompt
    mvp = registry.expand_includes(registry.render("core/commands/mvp-phase", {"arguments": "2"}))
    assert "SPIDR" in mvp and "As a " in mvp
    assert "workflows/mvp-phase.md" in mvp  # the process line names the workflow
    assert "# SPIDR" in mvp or "SPIDR" in mvp.split("<process>")[0]


def test_the_questions_of_the_stage_are_carried_with_their_sources() -> None:
    registry = PromptRegistry.default()
    ids = [
        qid for qid in registry.questions() if qid.startswith(("core.discuss.", "core.spec.", "core.mvp."))
    ]
    assert (
        "core.discuss.no_context" in ids
        and "core.spec.gate_passed" in ids
        and "core.mvp.apply_roadmap" in ids
    )
    for qid in ids:
        assert registry.question(qid).source.startswith("gsd-core/"), qid


def test_the_result_tools_carry_the_glue_description() -> None:
    from gsd_langgraph.results import tool_schema

    models = result_models()
    registry = PromptRegistry.default()
    schema = tool_schema(models.discuss, registry)
    assert schema["title"] == "DiscussionDone" and "CONTEXT.md" in schema["description"]
    assert "SPEC.md" in tool_schema(models.spec, registry)["description"]
    assert "ROADMAP.md" in tool_schema(models.mvp, registry)["description"]


# -- the spec stage ----------------------------------------------------------------------------------------------
SPEC_TEXT = "# Phase 1: Auth - Specification\n\n## Requirements\n\n1. **R1:** A user can sign in.\n"


def spec_done(outcome: str = "written") -> Any:
    return returns(result_models().spec(outcome=outcome))


async def test_the_spec_role_probes_edges_through_the_tool_and_writes_the_spec(tmp_path: Path) -> None:
    ws = project(tmp_path)
    reqs = [{"id": "R1", "text": "Round the amount to two decimals and sort the list"}]
    script = {
        "spec-phase": [
            tool_call("edge_probe", requirements=reqs),
            write_file(f"{PHASE_DIR}/01-SPEC.md", SPEC_TEXT),
            spec_done(),
        ]
    }
    ctx = make(ws, script)
    graph_ = build_spec_graph(checkpointer=InMemorySaver())
    run = await run_until_interrupt(graph_, {"phase": "1", "auto": True}, ctx)
    assert run.output == {"spec_path": f"{PHASE_DIR}/01-SPEC.md", "status": "written"}
    model = role_model(ctx, "spec-phase")
    assert "edge_probe" in model.bound_tools and "AskUserQuestion" in model.bound_tools
    system = system_prompt(model)
    assert "<ambiguity_model>" in system and "call the `edge_probe` tool" in system
    assert "edge-probe.cjs" not in system and "EDGE_PROBE_JS" not in system
    reply = next(m for m in model.calls[-1] if isinstance(m, ToolMessage) and m.name == "edge_probe")
    report = json.loads(str(reply.content))
    assert report["coverage"]["applicable"] >= 2 and {"items", "coverage"} <= set(report)
    first = first_user_message(model)
    assert "<arguments>1 --auto</arguments>" in first
    assert "Ambiguity" in first or "ambiguity" in first  # the command's objective and success criteria


async def test_the_edge_probe_tool_refuses_what_the_workflows_guards_refused() -> None:
    """The refusal is the tool's result (the tool handles its own errors), so the role sees the reason."""
    tool = edge_probe_tool()
    for bad in (
        [],
        [{"id": "R1", "text": "<replace: requirement text from the SPEC>"}],
        [{"id": "R1", "text": " "}],
    ):
        reply = str(await tool.ainvoke({"requirements": bad}, config={}))
        assert "empty/invalid" in reply or "empty or invalid" in reply, reply
        assert not reply.lstrip().startswith("{")
    reply = str(
        await tool.ainvoke({"requirements": [{"id": "R1", "text": "x", "shapes": ["bogus"]}]}, config={})
    )
    assert "invalid shape" in reply and "never proceed with empty coverage" in reply
    out = json.loads(await tool.ainvoke({"requirements": [{"id": "R2", "text": "Hello"}]}, config={}))
    assert (
        out["coverage"]["unclassified"] == out["coverage"]["applicable"] == 1
    )  # no cue: surfaced, not dropped


async def test_the_spec_stage_ends_skipped_when_the_person_exits(tmp_path: Path) -> None:
    ws = project(tmp_path, **{f"{PHASE_DIR}/01-SPEC.md": SPEC_TEXT})
    ctx = make(ws, {"spec-phase": [spec_done("exited")]})
    run = await run_until_interrupt(build_spec_graph(checkpointer=InMemorySaver()), {"phase": "1"}, ctx)
    assert run.output["status"] == "skipped"
    missing = await run_until_interrupt(build_spec_graph(checkpointer=InMemorySaver()), {"phase": "7"}, ctx)
    assert missing.output["status"] == "blocked"


# -- the MVP stage -----------------------------------------------------------------------------------------------
async def test_mvp_status_follows_the_disk(tmp_path: Path) -> None:
    ws = project(tmp_path, **{f"{PHASE_DIR}/01-01-PLAN.md": "---\nphase: 01\nplan: 01\n---\n"})
    ctx = make(ws, {})
    assert (await mvp_status(ctx, "1"))[1] == "in_progress"
    assert (await mvp_status(ctx, "2"))[1] == "not_started"


async def test_the_mvp_role_gets_the_facts_and_the_graph_reads_the_roadmap_afterwards(tmp_path: Path) -> None:
    ws = project(tmp_path)
    story = "As a visitor, I want to sign in, so that I can see my account."
    new_roadmap = ROADMAP.replace("**Goal:** Users can sign in", f"**Goal:** {story}\n**Mode:** mvp")
    script = {
        "mvp-phase": [
            write_file(".planning/ROADMAP.md", new_roadmap),
            returns(result_models().mvp(outcome="applied")),
        ]
    }
    ctx = make(ws, script)
    run = await run_until_interrupt(build_mvp_graph(checkpointer=InMemorySaver()), {"phase": "1"}, ctx)
    assert run.output == {"status": "applied", "roadmap_mode": "mvp", "goal": story, "plan_phase": True}
    model = role_model(ctx, "mvp-phase")
    first = first_user_message(model)
    assert "STATUS: not_started" in first and "PHASE_GOAL: Users can sign in" in first
    assert "PHASE_FOUND: true" in first
    system = system_prompt(model)
    assert "Status guard" in system and "SPIDR splitting check" in system
    assert "Delegate to /gsd:plan-phase" not in system  # step 7 is the caller's
    assert "SPIDR" in first  # the references of the command's execution context are included


async def test_the_mvp_stage_reports_exited_when_the_roadmap_is_unchanged(tmp_path: Path) -> None:
    ws = project(tmp_path)
    ctx = make(ws, {"mvp-phase": [returns(result_models().mvp(outcome="exited"))]})
    run = await run_until_interrupt(build_mvp_graph(checkpointer=InMemorySaver()), {"phase": "1"}, ctx)
    assert run.output["status"] == "exited" and run.output["plan_phase"] is False
    missing = await run_until_interrupt(build_mvp_graph(checkpointer=InMemorySaver()), {"phase": "8"}, ctx)
    assert missing.output["status"] == "blocked"


# -- mounted as a subgraph ---------------------------------------------------------------------------------------
async def test_the_discuss_graph_mounts_as_a_subgraph_with_the_parents_checkpointer(tmp_path: Path) -> None:
    from langgraph.graph import END, START, StateGraph
    from typing_extensions import TypedDict

    class Parent(TypedDict, total=False):
        phase: str
        flags: list[str]
        context_path: str | None
        status: str
        advance: bool

    builder = StateGraph(Parent, context_schema=GSDContext)
    builder.add_node("discuss", build_discuss_graph())
    builder.add_edge(START, "discuss")
    builder.add_edge("discuss", END)
    parent = builder.compile(checkpointer=InMemorySaver())
    ws = project(tmp_path)
    ctx = make(ws, {"discuss-phase": [says("Tell me more?"), write_file(CONTEXT, CONTEXT_TEXT), done()]})
    run = await run_until_interrupt(
        parent, {"phase": "1", "flags": []}, ctx, {"discuss-phase.conversation": "ok"}
    )
    assert run.output["status"] == "written" and run.output["context_path"] == CONTEXT
    assert context_path({"phase_dir": PHASE_DIR, "padded_phase": "01", "expected_phase_dir": "x"}) == CONTEXT
    assert run.question_ids == ["discuss-phase.conversation"]


# -- power mode is the conversation (its wait loop) ----------------------------------------------------------------
async def test_power_mode_waits_in_the_conversation_and_finalizes_on_the_persons_word(tmp_path: Path) -> None:
    ws = project(tmp_path)
    script = {
        "discuss-phase-power": [
            write_file(f"{PHASE_DIR}/01-QUESTIONS.json", '{"sections": []}'),
            says('Questions ready for Phase 1: Auth. When ready, tell me: "refresh" or "finalize".'),
            write_file(CONTEXT, CONTEXT_TEXT),
            done(),
        ]
    }
    ctx = make(ws, script)
    run = await run_until_interrupt(
        graph(),
        {"phase": "1", "flags": ["power", "auto"]},
        ctx,
        {"discuss-phase-power.conversation": "finalize"},
    )
    assert run.question_ids == ["discuss-phase-power.conversation"]
    assert run.output == {"context_path": CONTEXT, "status": "written", "advance": False}
    history = [
        str(m.content)
        for m in role_model(ctx, "discuss-phase-power").calls[-1]
        if isinstance(m, HumanMessage)
    ]
    assert history[-1] == "finalize"


# -- config text mode -----------------------------------------------------------------------------------------------
async def test_workflow_text_mode_takes_the_question_tool_away(tmp_path: Path) -> None:
    ws = project(tmp_path)
    config = GSDConfig.from_mapping({"workflow": {"text_mode": True}})
    ctx = make(ws, {"discuss-phase": [write_file(CONTEXT, CONTEXT_TEXT), done()]}, config=config)
    await run_until_interrupt(graph(), {"phase": "1"}, ctx)
    model = role_model(ctx, "discuss-phase")
    assert "AskUserQuestion" not in model.bound_tools
    assert "--text mode — plain-text overlay" in system_prompt(model)


# -- resume: no step is done twice ---------------------------------------------------------------------------------
async def test_a_crash_inside_the_discussion_resumes_after_the_last_completed_step(tmp_path: Path) -> None:
    from langgraph.types import Command

    from gsd_langgraph.testing import InjectedCrash, crash

    ws = project(tmp_path)
    script = {
        "discuss-phase": [
            says("Which areas matter?"),
            crash(),
            write_file(CONTEXT, CONTEXT_TEXT),
            done(),
        ]
    }
    ctx = make(ws, script)
    g = graph()
    cfg = {"configurable": {"thread_id": "crash"}, "recursion_limit": 100}
    out = await g.ainvoke({"phase": "1"}, cfg, context=ctx, durability="sync")
    (pending,) = out["__interrupt__"]
    assert pending.value["id"] == "discuss-phase.conversation"
    with pytest.raises(InjectedCrash):
        await g.ainvoke(Command(resume="the cookies one"), cfg, context=ctx, durability="sync")
    out = await g.ainvoke(None, cfg, context=ctx, durability="sync")
    assert out["status"] == "written"
    model = role_model(ctx, "discuss-phase")
    # the first turn is not repeated: the question, the call that crashed, then the Write and the result
    assert len(model.calls) == 4
    asked = [
        m
        for call in model.calls
        for m in call
        if isinstance(m, HumanMessage) and m.content == "the cookies one"
    ]
    assert asked  # the person's answer was kept across the crash, and is not asked for again


# -- input forms and unused keys ------------------------------------------------------------------------------------
async def test_flags_may_be_given_as_a_frozenset_and_survive_the_checkpoint(tmp_path: Path) -> None:
    ws = project(tmp_path)
    ctx = make(ws, {"discuss-phase": [write_file(CONTEXT, CONTEXT_TEXT), done()]})
    run = await run_until_interrupt(graph(), {"phase": 1, "flags": frozenset({"auto", "all"})}, ctx)
    assert run.output["status"] == "written" and run.output["advance"] is True
    assert "<arguments>1 --auto --all</arguments>" in first_user_message(role_model(ctx, "discuss-phase"))


def test_max_discuss_passes_stays_an_unused_config_key() -> None:
    assert GSDConfig.from_mapping({}).workflow.max_discuss_passes == 3
    source = (Path(__file__).resolve().parents[2] / "src/gsd_langgraph/core/discuss.py").read_text()
    assert source.count("max_discuss_passes") == 1  # named in the module docstring only: nothing reads it
