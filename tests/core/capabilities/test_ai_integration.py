"""The ai-integration and eval-review graphs, and the completeness check of AI-SPEC.md."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from gsd_langgraph.config import GSDConfig
from gsd_langgraph.core.capabilities.ai_integration import (
    FrameworkRecommendation,
    build_ai_integration_graph,
    build_eval_review_graph,
    parse_eval_review,
    validate_ai_spec,
)
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.testing import returns, run_until_interrupt, says, tool_call, write_file

PHASE_DIR = ".planning/phases/01-foo"
AI_SPEC = f"{PHASE_DIR}/01-AI-SPEC.md"
EVAL_REVIEW = f"{PHASE_DIR}/01-EVAL-REVIEW.md"
TEMPLATE = PromptRegistry.default().text("core/templates/AI-SPEC")
RECOMMENDATION = FrameworkRecommendation(
    primary="LlamaIndex v0.10",
    rationale="fits RAG",
    alternative="LangChain",
    alternative_reason="more abstraction",
    system_type="RAG",
    model_provider="Anthropic",
    eval_concerns="faithfulness, retrieval",
)


def complete_spec() -> str:
    """The template, filled where step 10 looks."""
    text = TEMPLATE.replace("{N}", "1").replace("{phase_name}", "foo")
    text = text.replace(
        "**Selected Framework:** <!-- e.g., LlamaIndex v0.10.x -->",
        "**Selected Framework:** LlamaIndex v0.10",
    )
    text = text.replace(
        "<!-- Format: Dimension / Good (expert accepts) / Bad (expert flags) / Stakes / Source -->",
        "| Dimension | Good | Bad | Stakes | Source |\n| Faithfulness | cites the policy | invents a clause | High | counsel |",
    )
    text = text.replace(
        "# Minimal working example for this system type", "index = VectorStoreIndex.from_documents(docs)"
    )
    text = text.replace(
        "# Pydantic output model for this system type", "class Answer(BaseModel):\n    text: str"
    )
    text = text.replace(
        "| | | Code / LLM Judge / Human | Critical / High / Medium |",
        "| Faithfulness | 1-5 | LLM Judge | Critical |",
    )
    text = text.replace("| | | Block / Escalate / Flag |", "| PII | email pattern | Block |")
    return (
        text.replace("- [ ] System type classified", "- [x] System type classified")
        .replace("- [ ] Framework selected", "- [x] Framework selected")
        .replace("- [ ] Online guardrails defined", "- [x] Online guardrails defined")
    )


def graph() -> Any:
    return build_ai_integration_graph(checkpointer=InMemorySaver())


def test_the_completeness_check_names_every_missing_section_and_passes_a_filled_spec() -> None:
    missing = validate_ai_spec(TEMPLATE, TEMPLATE)
    assert [m.split(":")[0] for m in missing] == [
        "Section 2",
        "Section 1b",
        "Section 3",
        "Section 4b",
        "Section 5",
        "Section 6",
        "The checklist at the end",
    ]
    assert validate_ai_spec(complete_spec(), TEMPLATE) == []
    na = (
        complete_spec()
        .replace("| PII | email pattern | Block |", "| | | |")
        .replace("### Online (Real-Time)", "### Online (Real-Time)\n\nN/A for internal tool")
    )
    assert validate_ai_spec(na, TEMPLATE) == []


async def test_the_four_agents_run_in_upstreams_order_and_the_selector_interviews_the_person(
    make: Any, project: Any, h: Any
) -> None:
    order: list[str] = []

    def step(name: str, message: Any) -> Any:
        def turn(_messages: Any) -> AIMessage:
            order.append(name)
            return message

        return turn

    question = {
        "question": "What type of AI system are you building?",
        "header": "System Type",
        "options": [
            {"label": "RAG / Document Q&A", "description": ""},
            {"label": "Multi-Agent Workflow", "description": ""},
        ],
        "multiSelect": False,
    }
    script = {
        "gsd-framework-selector": [
            step("selector", tool_call("AskUserQuestion", questions=[question])),
            step("selector", returns(RECOMMENDATION)),
        ],
        "gsd-ai-researcher": [step("researcher", says("sections 3, 4 and 4b written"))],
        "gsd-domain-researcher": [step("domain", says("section 1b written"))],
        "gsd-eval-planner": [
            step("planner", write_file(AI_SPEC, complete_spec())),
            step("planner", says("sections 5, 6, 7 written")),
        ],
    }
    ctx = make(script)
    run = await run_until_interrupt(graph(), {"phase": "1"}, ctx, answers=lambda q: "RAG / Document Q&A")
    out = run.output
    assert (out["status"], out["framework"], out["ai_spec_path"]) == ("complete", "LlamaIndex v0.10", AI_SPEC)
    assert order == [
        "selector",
        "selector",
        "researcher",
        "domain",
        "planner",
        "planner",
    ]  # steps 7 and 8 are sequential
    assert run.interrupts[0]["header"] == "System Type" and run.interrupts[0]["id"].startswith(
        "gsd-framework-selector.tool."
    )
    selector = h.tasks(ctx, "gsd-framework-selector")[0]
    assert (
        "Select the right AI framework for Phase 01: foo" in selector and "Goal: Build the foo." in selector
    )
    assert (
        "framework: LlamaIndex v0.10" in h.tasks(ctx, "gsd-ai-researcher")[0]
        and "Use the Edit tool exclusively" in h.tasks(ctx, "gsd-domain-researcher")[0]
    )
    assert "Write Sections 5, 6, and 7 of AI-SPEC.md" in h.tasks(ctx, "gsd-eval-planner")[0]
    assert (
        h.git_log(project)[0]
        == "docs(foo): generate AI-SPEC.md — LlamaIndex v0.10 + domain context + eval strategy"
    )
    assert any("AI-SPEC COMPLETE" in m and "◆ Domain:" in m for m in out["messages"])


async def test_the_template_header_is_filled_from_the_selection(make: Any, project: Any) -> None:
    script = {
        "gsd-framework-selector": [returns(RECOMMENDATION)],
        "gsd-ai-researcher": [says("x")],
        "gsd-domain-researcher": [says("x")],
        "gsd-eval-planner": [says("x")],
    }
    run = await run_until_interrupt(
        graph(), {"phase": "1"}, make(script), answers={"core.ai.validation_failed": "Continue anyway"}
    )
    text = await project.read_text(AI_SPEC)
    assert (
        text.startswith("# AI-SPEC — Phase 01: foo")
        and "**System Type:** RAG" in text
        and "**Selected Framework:** LlamaIndex v0.10" in text
    )
    assert "| LangChain | more abstraction |" in text
    assert run.question_ids == ["core.ai.validation_failed"] and "Section 1b" in run.interrupts[0]["text"]
    assert run.output["status"] == "complete"


async def test_a_failed_validation_can_rerun_the_step_that_owns_the_missing_section(make: Any) -> None:
    complete_domain = complete_spec()
    incomplete = complete_domain.replace(
        "| Dimension | Good | Bad | Stakes | Source |\n| Faithfulness | cites the policy | invents a clause | High | counsel |",
        "",
    )
    script = {
        "gsd-framework-selector": [returns(RECOMMENDATION)],
        "gsd-ai-researcher": [says("x")],
        "gsd-domain-researcher": [
            says("first try"),
            write_file(AI_SPEC, complete_domain),
            says("second try"),
        ],
        "gsd-eval-planner": [write_file(AI_SPEC, incomplete), says("x")],
    }
    ctx = make(script)
    run = await run_until_interrupt(
        graph(), {"phase": "1"}, ctx, answers={"core.ai.validation_failed": "Re-run the specific step"}
    )
    assert run.output["status"] == "complete" and run.question_ids == ["core.ai.validation_failed"]
    assert (
        ctx.models.roles["gsd-domain-researcher"].remaining == 0
    )  # Section 1b belongs to the domain researcher: it ran again


async def test_reruns_are_bounded(make: Any) -> None:
    script = {
        "gsd-framework-selector": [returns(RECOMMENDATION)],
        "gsd-ai-researcher": [says("x")] * 3,
        "gsd-domain-researcher": [says("x")] * 3,
        "gsd-eval-planner": [says("x")] * 3,
    }
    run = await run_until_interrupt(
        graph(),
        {"phase": "1"},
        make(script),
        answers={"core.ai.validation_failed": "Re-run the specific step"},
    )
    assert run.output["status"] == "complete" and len(run.question_ids) == 2
    assert any("after two re-runs" in m for m in run.output["messages"])


async def test_an_empty_selection_stops_with_upstreams_message(make: Any) -> None:
    ctx = make({"gsd-framework-selector": [says("I could not decide")]})
    out = (await run_until_interrupt(graph(), {"phase": "1"}, ctx)).output
    assert out["status"] == "failed" and out["messages"][-1].startswith(
        "Framework selection failed. Re-run /gsd:ai-integration-phase 01 or answer the framework question in /gsd:discuss-phase 01 first."
    )
    assert "gsd-ai-researcher" not in ctx.models.roles


async def test_an_existing_spec_asks_and_under_auto_it_is_kept(make: Any, project: Any) -> None:
    await project.write_text(AI_SPEC, "# existing\n")
    run = await run_until_interrupt(graph(), {"phase": "1", "auto": True}, make({}))
    assert (
        run.output["status"] == "skipped"
        and "[auto] AI-SPEC exists — reusing as-is." in run.output["messages"]
    )
    out = (
        await run_until_interrupt(
            graph(),
            {"phase": "1"},
            make({}),
            answers={"core.ai.existing_spec": "View — display current AI-SPEC and exit"},
        )
    ).output
    assert out["status"] == "viewed"
    script = {
        "gsd-framework-selector": [returns(RECOMMENDATION)],
        "gsd-ai-researcher": [says("x")],
        "gsd-domain-researcher": [says("x")],
        "gsd-eval-planner": [says("x")],
    }
    run = await run_until_interrupt(
        graph(),
        {"phase": "1"},
        make(script),
        answers={
            "core.ai.existing_spec": "Update — re-run with existing as baseline",
            "core.ai.validation_failed": "Continue anyway",
        },
    )
    assert (
        await project.read_text(AI_SPEC)
    ) == "# existing\n"  # the baseline is not overwritten by the template


async def test_the_capability_off_and_no_context_warns(make: Any, project: Any) -> None:
    off = make({}, config=GSDConfig.from_mapping({"workflow": {"ai_integration_phase": False}}))
    out = (await run_until_interrupt(graph(), {"phase": "1"}, off)).output
    assert (
        out["status"] == "skipped"
        and out["messages"][-1] == "AI phase is disabled in config. Enable via /gsd:settings."
    )
    await project.remove(f"{PHASE_DIR}/01-CONTEXT.md")
    out = (
        await run_until_interrupt(graph(), {"phase": "1"}, make({"gsd-framework-selector": [says("")]}))
    ).output
    assert any("No CONTEXT.md found for Phase 01." in m for m in out["messages"])


# -- eval-review -------------------------------------------------------------------------------
EVAL_TEXT = (
    "# EVAL-REVIEW — Phase 1: foo\n\n**Overall Score:** 62/100\n**Verdict:** NEEDS WORK\n\n## Critical Gaps\n\n"
    "- no reference dataset\n- no CI integration\n\n## Remediation\n\n- do things\n"
)


def eval_graph() -> Any:
    return build_eval_review_graph(checkpointer=InMemorySaver())


def test_the_eval_review_is_parsed_for_score_verdict_and_critical_gaps() -> None:
    assert parse_eval_review(EVAL_TEXT) == {
        "overall_score": 62,
        "verdict": "NEEDS WORK",
        "critical_gap_count": 2,
    }
    assert parse_eval_review("nothing") == {
        "overall_score": None,
        "verdict": None,
        "critical_gap_count": None,
    }
    table = "**Overall Score:** 10/100\n**Verdict:** **SIGNIFICANT GAPS**\n## Critical Gaps\n| Dimension | Status |\n|---|---|\n| faithfulness | MISSING |\n"
    assert (
        parse_eval_review(table)["critical_gap_count"] == 1
        and parse_eval_review(table)["verdict"] == "SIGNIFICANT GAPS"
    )


async def test_the_eval_auditor_writes_the_review_and_the_stage_reads_and_commits_it(
    make: Any, project: Any, h: Any
) -> None:
    await project.write_text(AI_SPEC, "# spec\n")
    ctx = make({"gsd-eval-auditor": [write_file(EVAL_REVIEW, EVAL_TEXT), says("written")]})
    out = (await run_until_interrupt(eval_graph(), {"phase": "1"}, ctx)).output
    assert (out["status"], out["overall_score"], out["verdict"], out["critical_gap_count"]) == (
        "reviewed",
        62,
        "NEEDS WORK",
        2,
    )
    task = h.tasks(ctx, "gsd-eval-auditor")[0]
    assert (
        "Audit against AI-SPEC.md evaluation plan." in task
        and "state: A" in task
        and f"ai_spec_path: {AI_SPEC}" in task
    )
    assert h.git_log(project)[0] == "docs(foo): add EVAL-REVIEW.md — score 62/100 (NEEDS WORK)"
    assert any(
        "Address critical gaps in EVAL-REVIEW.md, then re-run /gsd:eval-review 01" in m
        for m in out["messages"]
    )


async def test_without_an_ai_spec_the_audit_is_against_general_practice_and_warns(make: Any) -> None:
    ctx = make({"gsd-eval-auditor": [write_file(EVAL_REVIEW, EVAL_TEXT), says("written")]})
    out = (await run_until_interrupt(eval_graph(), {"phase": "1"}, ctx)).output
    assert any("No AI-SPEC.md found for Phase 01." in m for m in out["messages"])
    assert (
        "Audit against general AI eval best practices."
        in ctx.models.roles["gsd-eval-auditor"].calls[0][-1].content
        and "state: B" in ctx.models.roles["gsd-eval-auditor"].calls[0][-1].content
    )


async def test_an_auditor_that_wrote_nothing_is_a_failed_audit(make: Any) -> None:
    out = (
        await run_until_interrupt(eval_graph(), {"phase": "1"}, make({"gsd-eval-auditor": [says("done")]}))
    ).output
    assert out["status"] == "failed" and out["overall_score"] is None


async def test_an_existing_eval_review_is_viewed_under_auto_and_state_c_exits(
    make: Any, project: Any
) -> None:
    await project.write_text(EVAL_REVIEW, EVAL_TEXT)
    out = (await run_until_interrupt(eval_graph(), {"phase": "1", "auto": True}, make({}))).output
    assert out["status"] == "viewed" and "[auto] EVAL-REVIEW.md exists — reusing as-is." in out["messages"]
    await project.remove(f"{PHASE_DIR}/01-01-SUMMARY.md")
    out = (
        await run_until_interrupt(
            eval_graph(),
            {"phase": "1"},
            make({}),
            answers={"core.eval.existing": "Re-audit — run fresh audit"},
        )
    ).output
    assert out["status"] == "not_executed"
