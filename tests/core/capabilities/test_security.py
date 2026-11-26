"""The security graph: the short-circuit rules, the threat plan, the auditor, the enforcing gate."""

from __future__ import annotations

from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from gsd_langgraph import StaticPolicy
from gsd_langgraph.config import GSDConfig
from gsd_langgraph.core.capabilities.security import (
    OpenThreats,
    RecordDone,
    Secured,
    SecurityBlocked,
    SecurityEscalate,
    Threat,
    ThreatRegister,
    blocking_open,
    build_secure_graph,
)
from gsd_langgraph.testing import returns, run_until_interrupt, says, write_file

PHASE_DIR = ".planning/phases/01-foo"
SECURITY = f"{PHASE_DIR}/01-SECURITY.md"


def sec_file(open_threats: int) -> str:
    return f"---\nthreats_open: {open_threats}\n---\n# Security\n"


def register(*, status: str = "OPEN", severity: str = "high", authored: bool = True) -> ThreatRegister:
    return ThreatRegister(
        threats=[
            Threat(
                threat_id="T-01",
                category="Tampering",
                severity=severity,
                status=status,
                files_to_check=["src/app.py"],
            )
        ],
        register_authored_at_plan_time=authored,
    )


def record_turns(open_threats: int = 0) -> list[Any]:
    return [write_file(SECURITY, sec_file(open_threats)), returns(RecordDone(path=SECURITY))]


def graph() -> Any:
    return build_secure_graph(checkpointer=InMemorySaver())


def test_blocking_open_counts_the_threats_at_or_above_the_threshold() -> None:
    reg = ThreatRegister(
        threats=[
            Threat(threat_id="a", severity="low"),
            Threat(threat_id="b", severity="high"),
            Threat(threat_id="c", severity="critical", status="CLOSED"),
        ]
    )
    assert [t.threat_id for t in blocking_open(reg, "high")] == ["b"]
    assert [t.threat_id for t in blocking_open(reg, "low")] == ["a", "b"]
    assert blocking_open(reg, "none") == []


async def test_an_open_threat_goes_to_the_person_then_the_auditor_then_the_write(
    make: Any, project: Any, h: Any
) -> None:
    script = {
        "secure-phase:discovery": [returns(register())],
        "gsd-security-auditor": [returns(Secured(body="## SECURED\n\nall closed", threats_open=0))],
        "secure-phase:record": record_turns(0),
    }
    ctx = make(script)
    run = await run_until_interrupt(
        graph(), {"phase": "1"}, ctx, answers={"core.secure.threat_plan": "Verify all open threats"}
    )
    out = run.output
    assert (out["status"], out["threats_open"], out["security_path"]) == ("secured", 0, SECURITY)
    assert run.question_ids == ["core.secure.threat_plan"]
    assert "| T-01 | Tampering |" in run.interrupts[0]["text"]
    assert [o["label"] for o in run.interrupts[0]["options"]] == [
        "Verify all open threats",
        "Accept all open — document in accepted risks log",
        "Cancel",
    ]
    auditor = h.tasks(ctx, "gsd-security-auditor")[0]
    assert (
        "asvs_level: 1, block_on: high" in auditor and "src/app.py" in auditor and "01-01-PLAN.md" in auditor
    )
    assert "Verify mitigations exist — do not scan for new threats." in auditor
    assert h.git_log(project)[0] == "docs(phase-01): add/update security threat verification"
    assert any("THREAT-SECURE" in m for m in out["messages"])


async def test_no_open_threat_at_asvs_level_1_skips_the_auditor(make: Any, h: Any) -> None:
    ctx = make(
        {
            "secure-phase:discovery": [returns(register(status="CLOSED"))],
            "secure-phase:record": record_turns(0),
        }
    )
    run = await run_until_interrupt(graph(), {"phase": "1"}, ctx)
    assert run.output["status"] == "secured" and run.interrupts == []
    assert "gsd-security-auditor" not in ctx.models.roles


async def test_at_asvs_level_2_a_clean_register_still_gets_the_auditor(make: Any) -> None:
    config = GSDConfig.from_mapping({"workflow": {"security_asvs_level": 2}})
    script = {
        "secure-phase:discovery": [returns(register(status="CLOSED"))],
        "gsd-security-auditor": [returns(Secured(body="ok"))],
        "secure-phase:record": record_turns(0),
    }
    ctx = make(script, config=config)
    run = await run_until_interrupt(graph(), {"phase": "1"}, ctx)
    assert run.output["status"] == "secured" and ctx.models.roles["gsd-security-auditor"].remaining == 0
    assert "asvs_level: 2" in ctx.models.roles["gsd-security-auditor"].calls[0][-1].content


async def test_a_register_authored_after_the_fact_runs_the_auditor_in_retroactive_stride_mode(
    make: Any, h: Any
) -> None:
    script = {
        "secure-phase:discovery": [returns(register(status="CLOSED", authored=False))],
        "gsd-security-auditor": [returns(Secured(body="ok"))],
        "secure-phase:record": record_turns(0),
    }
    ctx = make(script)
    await run_until_interrupt(graph(), {"phase": "1"}, ctx)
    task = h.tasks(ctx, "gsd-security-auditor")[0]
    assert "Retroactive-STRIDE: build a STRIDE register from implementation files first" in task
    assert "Verify mitigations exist — do not scan for new threats." not in task


async def test_open_threats_ask_accept_or_block_and_a_block_stops_before_the_commit(
    make: Any, project: Any, h: Any
) -> None:
    script = {
        "secure-phase:discovery": [returns(register())],
        "gsd-security-auditor": [
            returns(OpenThreats(body="## OPEN_THREATS\n\n| T-01 | open |", threats_open=1))
        ],
        "secure-phase:record": record_turns(1),
    }
    ctx = make(script)
    answers = {"core.secure.threat_plan": "Verify all open threats", "core.secure.open_threats": "Block"}
    run = await run_until_interrupt(graph(), {"phase": "1"}, ctx, answers=answers)
    out = run.output
    assert out["status"] == "blocked" and out["threats_open"] == 1
    assert out["blocked"].point == "verify:post" and "1 blocking threats open" in out["blocked"].message
    assert any(
        "PHASE 01 SECURITY BLOCKED" in m and "phase advancement blocked until threats_open: 0" in m
        for m in out["messages"]
    )
    assert h.git_log(project) == ["initial"]  # "Stop here": no commit, no routing
    assert run.question_ids == ["core.secure.threat_plan", "core.secure.open_threats"]


async def test_run_as_a_loop_step_a_block_is_raised_so_the_steps_on_error_halt_applies(make: Any) -> None:
    script = {
        "secure-phase:discovery": [returns(register())],
        "gsd-security-auditor": [returns(OpenThreats(body="x", threats_open=1))],
        "secure-phase:record": record_turns(1),
    }
    ctx = make(script)
    answers = {"core.secure.threat_plan": "Verify all open threats", "core.secure.open_threats": "Block"}
    with pytest.raises(SecurityBlocked) as caught:
        await run_until_interrupt(graph(), {"phase": "1", "hook_point": "verify:post"}, ctx, answers=answers)
    assert caught.value.blocked.data["threats_open"] == 1


async def test_accepting_all_open_threats_skips_the_auditor_and_records_them_closed(make: Any) -> None:
    script = {"secure-phase:discovery": [returns(register())], "secure-phase:record": record_turns(0)}
    ctx = make(script)
    run = await run_until_interrupt(
        graph(),
        {"phase": "1"},
        ctx,
        answers={"core.secure.threat_plan": "Accept all open — document in accepted risks log"},
    )
    assert run.output["status"] == "secured" and "gsd-security-auditor" not in ctx.models.roles
    record_task = ctx.models.roles["secure-phase:record"].calls[0][-1].content
    assert "chose to accept all open threats without a verification" in record_task


async def test_cancel_ends_the_stage_and_a_policy_answers_in_the_persons_place(make: Any) -> None:
    ctx = make({"secure-phase:discovery": [returns(register())]})
    out = (
        await run_until_interrupt(graph(), {"phase": "1"}, ctx, answers={"core.secure.threat_plan": "Cancel"})
    ).output
    assert out["status"] == "cancelled"
    script = {
        "secure-phase:discovery": [returns(register())],
        "gsd-security-auditor": [returns(Secured(body="ok"))],
        "secure-phase:record": record_turns(0),
    }
    ctx = make(script, policy=StaticPolicy({"core.secure.threat_plan": "Verify all open threats"}))
    run = await run_until_interrupt(graph(), {"phase": "1"}, ctx)
    assert run.interrupts == [] and run.output["answers"][0].by == "policy"


async def test_an_escalation_is_presented_and_recorded(make: Any) -> None:
    script = {
        "secure-phase:discovery": [returns(register())],
        "gsd-security-auditor": [
            returns(SecurityEscalate(body="## ESCALATE\n\nT-01: cannot find the router"))
        ],
        "secure-phase:record": record_turns(1),
    }
    ctx = make(script)
    run = await run_until_interrupt(
        graph(), {"phase": "1"}, ctx, answers={"core.secure.threat_plan": "Verify all open threats"}
    )
    assert run.output["status"] == "blocked" and any(
        "cannot find the router" in m for m in run.output["messages"]
    )


async def test_an_auditor_that_returns_no_marker_fails_the_stage(make: Any) -> None:
    script = {
        "secure-phase:discovery": [returns(register())],
        "gsd-security-auditor": [says("I looked and it seems fine")],
    }
    ctx = make(script)
    run = await run_until_interrupt(
        graph(), {"phase": "1"}, ctx, answers={"core.secure.threat_plan": "Verify all open threats"}
    )
    assert run.output["status"] == "failed" and any(
        "returned no verdict" in m for m in run.output["messages"]
    )


async def test_a_file_without_threats_open_is_never_read_as_a_pass(make: Any) -> None:
    script = {
        "secure-phase:discovery": [returns(register(status="CLOSED"))],
        "secure-phase:record": [write_file(SECURITY, "no frontmatter\n"), returns(RecordDone(path=SECURITY))],
    }
    ctx = make(script)
    out = (await run_until_interrupt(graph(), {"phase": "1"}, ctx)).output
    assert out["status"] == "failed" and out["threats_open"] is None


async def test_enforcement_off_and_state_c(make: Any, project: Any) -> None:
    ctx = make({}, config=GSDConfig.from_mapping({"workflow": {"security_enforcement": False}}))
    out = (await run_until_interrupt(graph(), {"phase": "1"}, ctx)).output
    assert (
        out["status"] == "skipped"
        and out["messages"][-1] == "Security enforcement disabled. Enable via /gsd:settings."
    )
    await project.remove(f"{PHASE_DIR}/01-01-SUMMARY.md")
    out = (await run_until_interrupt(graph(), {"phase": "1"}, make({}))).output
    assert (
        out["status"] == "not_executed"
        and out["messages"][-1] == "Phase 01 not executed. Run /gsd:execute-phase 01 first."
    )


async def test_the_default_phase_is_the_last_executed_one(make: Any) -> None:
    script = {
        "secure-phase:discovery": [returns(register(status="CLOSED"))],
        "secure-phase:record": record_turns(0),
    }
    out = (await run_until_interrupt(graph(), {}, make(script))).output
    assert out["status"] == "secured"
