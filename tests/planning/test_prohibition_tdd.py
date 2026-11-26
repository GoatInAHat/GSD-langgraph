"""The prohibition probe, RED evidence and TDD applicability."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gsd_langgraph.planning.edge_probe import ProbeError, Resolution, validate_resolution
from gsd_langgraph.planning.prohibition import (
    CheckDescriptor,
    FailFirstProof,
    default_runners,
    descriptor_from_projection,
    disposition_for_prohibition,
    disposition_for_unverifiable_truth,
    eslint_file_result_count,
    eslint_has_fatal_error,
    eslint_json_has_rule,
    is_non_vacuous_node_test_pass,
    is_non_vacuous_node_test_red,
    parse_node_test_summary,
    project_prohibitions,
    project_truths,
    run_prohibition_enforcement,
    tap_failed_test_names,
    tap_test_names,
    truth_verification,
    validate_prohibition_resolution,
)
from gsd_langgraph.planning.report_parser import parse_test_report
from gsd_langgraph.planning.tdd import classify_red_evidence, tdd_applicable

from .conftest import MemoryWorkspace, plan_text

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "upstream" / "prohibition-probe-fixtures"


@pytest.mark.parametrize("name", sorted(p.name for p in FIXTURES.iterdir()))
def test_prohibition_fixture_shapes_survive_the_projection(name: str) -> None:
    expected = json.loads((FIXTURES / name / "expected.json").read_text())
    items = expected["items"]
    projected = project_prohibitions(items)
    assert [p["statement"] for p in projected] == [i["statement"] for i in items]
    cov = expected["coverage"]
    assert cov["applicable"] == len(items) and cov["resolved"] + cov["unresolved"] == len(items)
    assert cov["byVerification"]["judgment"] == sum(1 for i in items if i.get("verification") == "judgment")
    for i in items:  # every expected item is a valid resolution under the prohibition tiers
        if i["status"] == "resolved":
            assert validate_prohibition_resolution(
                Resolution(
                    requirement_id=i["requirement_id"],
                    category=i["category"],
                    status="resolved",
                    verification=i["verification"],
                )
            )


def test_projection_keeps_only_a_well_formed_check() -> None:
    items = [
        {
            "statement": "MUST NOT x",
            "status": "resolved",
            "verification": "test",
            "check_kind": "lint-rule",
            "check_target": "src/",
            "check_rule": "no-x",
            "check_violation_fixture": "v.js",
        },
        {"statement": "MUST NOT y", "check_kind": "lint-rule", "check_target": "  "},
        "junk",
    ]
    p = project_prohibitions(items)
    assert p[0] == {
        "statement": "MUST NOT x",
        "status": "resolved",
        "verification": "test",
        "check_kind": "lint-rule",
        "check_target": "src/",
        "check_rule": "no-x",
        "check_violation_fixture": "v.js",
    }
    assert (
        p[1] == {"statement": "MUST NOT y", "status": "unresolved"}
        and len(p) == 2
        and project_prohibitions("x") == []
    )


def test_dispositions_fail_closed() -> None:
    assert disposition_for_prohibition({"verification": "test"}).status == "unverified"
    assert (
        disposition_for_prohibition({"verification": "test"}).flagged
        and "fail-closed" in disposition_for_prohibition({"verification": "test"}).reason
    )
    assert disposition_for_prohibition({"verification": "test"}, enforcement_evidence=[{}]).status == "green"
    j = disposition_for_prohibition({"verification": "judgment"}, enforcement_evidence=[{}])
    assert j.status == "unverified" and "judgment review" in j.reason  # never a silent green
    assert disposition_for_prohibition(None).tier is None


def test_backstop_truths_abstain_without_evidence() -> None:
    backstop = {"statement": "s", "verification": ' "backstop" '}
    assert truth_verification(backstop) == "backstop"
    d = disposition_for_unverifiable_truth(backstop)
    assert d.status == "unverified" and d.reason == "insufficient_spec"
    assert disposition_for_unverifiable_truth(backstop, evidence=["held-out test passed"]).status == "green"
    assert disposition_for_unverifiable_truth("plain truth").status == "green"
    assert project_truths(
        [
            "a",
            {"statement": "b", "verification": "backstop"},
            {"statement": "c", "verification": "explicit"},
            {"verification": "x"},
        ]
    ) == ["a", {"statement": "b", "verification": "backstop"}, "c"]


def test_prohibition_resolution_tiers() -> None:
    assert validate_prohibition_resolution(
        Resolution(requirement_id="R", category="values", status="resolved", verification="judgment")
    )
    with pytest.raises(ProbeError):
        validate_prohibition_resolution(
            Resolution(requirement_id="R", category="values", status="resolved", verification="explicit")
        )
    _ = validate_resolution


TAP_PASS = (
    "TAP version 13\nok 1 - adds\nok 2 - subtracts\n1..2\n# tests 2\n# pass 2\n# fail 0\n# cancelled 0\n"
)
TAP_RED = "TAP version 13\nnot ok 1 - adds\n  ---\n  error: 'boom'\n  ...\nok 2 - subtracts\n1..2\n# tests 2\n# pass 1\n# fail 1\n# cancelled 0\n"


def test_tap_summaries_and_vacuity() -> None:
    assert parse_node_test_summary(TAP_PASS) == {"tests": 2, "pass": 2, "fail": 0, "cancelled": 0}
    assert tap_test_names(TAP_RED) == ["adds", "subtracts"] and tap_failed_test_names(TAP_RED) == ["adds"]
    assert is_non_vacuous_node_test_pass(TAP_PASS, "tests/x.test.js")
    only_file = "TAP version 13\nok 1 - tests/x.test.js\n# tests 1\n# pass 1\n# fail 0\n# cancelled 0\n"
    assert not is_non_vacuous_node_test_pass(
        only_file, "tests/x.test.js"
    )  # the file itself passing is vacuous
    assert is_non_vacuous_node_test_red(TAP_RED, "tests/x.test.js") and not is_non_vacuous_node_test_red(
        TAP_PASS, "tests/x.test.js"
    )
    assert "skipped" not in " ".join(tap_test_names("ok 1 - a # SKIP why\nok 2 - b\n"))


def test_eslint_json_parsers_fail_closed() -> None:
    fired = json.dumps([{"messages": [{"ruleId": "no-x"}], "suppressedMessages": []}])
    assert eslint_json_has_rule(fired, "no-x") and not eslint_json_has_rule(fired, "other")
    suppressed = json.dumps([{"messages": [], "suppressedMessages": [{"ruleId": "no-x"}]}])
    assert eslint_json_has_rule(suppressed, "no-x")
    assert (
        eslint_json_has_rule("not json", "no-x")
        and eslint_has_fatal_error("not json")
        and eslint_file_result_count("not json") == 0
    )
    assert eslint_has_fatal_error(json.dumps([{"fatalErrorCount": 1}])) and not eslint_has_fatal_error(
        json.dumps([{"messages": []}])
    )
    assert eslint_file_result_count(fired) == 1


def test_descriptor_from_projection() -> None:
    d = descriptor_from_projection(
        {
            "check_kind": "lint-rule",
            "check_target": "src",
            "check_rule": "r",
            "check_violation_fixture": "v",
            "check_clean_fixture": "c",
        }
    )
    assert d == CheckDescriptor(
        kind="lint-rule", target="src", rule="r", violation_fixture="v", clean_fixture="c"
    )
    assert descriptor_from_projection({"statement": "x"}) is None and descriptor_from_projection(None) is None


async def test_enforcement_is_green_only_with_a_proven_fail_first_and_a_passing_run() -> None:
    check = {"kind": "node-test", "target": "tests/x.test.js"}

    def runners(proven: bool, ran: bool):  # type: ignore[no-untyped-def]
        async def run(c: CheckDescriptor) -> bool:
            return ran

        async def prove(c: CheckDescriptor) -> FailFirstProof:
            return FailFirstProof(proven_fail_first=proven, method="violation-fixture")

        return run, prove

    p = {"verification": "test", "statement": "MUST NOT x"}
    run, prove = runners(True, True)
    green = await run_prohibition_enforcement(p, check, run_check=run, prove_fail_first=prove, mode="verify")
    assert (
        green.status == "green"
        and green.located
        and green.evidence[0].fail_first_proof == "violation-fixture"
        and green.mode == "verify"
    )
    for proven, ran in ((False, True), (True, False), (False, False)):
        run, prove = runners(proven, ran)
        r = await run_prohibition_enforcement(p, check, run_check=run, prove_fail_first=prove)
        assert r.status == "unverified" and r.flagged and r.located and r.evidence == []
    # a malformed or absent check is not located, and an exception in a runner is a failed run
    run, prove = runners(True, True)
    for bad in (
        None,
        {"kind": "bash", "target": "x"},
        {"kind": "node-test", "target": " "},
        {"kind": "lint-rule", "target": "src"},
    ):
        assert not (await run_prohibition_enforcement(p, bad, run_check=run, prove_fail_first=prove)).located

    async def boom(c: CheckDescriptor) -> bool:
        raise RuntimeError("x")

    assert (
        await run_prohibition_enforcement(p, check, run_check=boom, prove_fail_first=prove)
    ).status == "unverified"


async def test_the_default_runners_go_through_the_workspace_and_fail_closed() -> None:
    ws = MemoryWorkspace(
        {"fixtures/bad.js": "x", "fixtures/ok.js": "y"},
        commands={"node --test": (0, TAP_PASS, "")},
    )
    run, prove = default_runners(ws)
    node = CheckDescriptor(
        kind="node-test",
        target="tests/x.test.js",
        violation_fixture="fixtures/bad.js",
        clean_fixture="fixtures/ok.js",
    )
    assert await run(node)
    assert (await prove(node)).proven_fail_first is False  # the violation fixture did not make it red
    ws.commands = {"node --test": (1, TAP_RED, "")}
    assert (
        await prove(
            CheckDescriptor(kind="node-test", target="tests/x.test.js", violation_fixture="fixtures/bad.js")
        )
    ).proven_fail_first is False  # no clean fixture: not proven
    lint = CheckDescriptor(kind="lint-rule", target="src", rule="no-x")
    ws.commands = {"npx": (127, "", "not found")}
    assert (
        not await run(lint)
        and not (
            await prove(CheckDescriptor(kind="lint-rule", target="s", rule="r", violation_fixture="v"))
        ).proven_fail_first
    )  # eslint absent: fail closed


# -- RED evidence -----------------------------------------------------------------------------


def red(**kw):  # type: ignore[no-untyped-def]
    base = dict(command="node --test", exit_code=1, output=TAP_RED, target_test="adds", target_file=None)
    base.update(kw)
    return classify_red_evidence(**base)


def test_red_evidence_accepts_an_intentional_target_failure() -> None:
    r = red()
    assert (r.verdict, r.reason, r.evidence.matched_test, r.evidence.fail) == (
        "RED_EVIDENCE_OK",
        "target_test_failed",
        "adds",
        1,
    )


@pytest.mark.parametrize(
    "kw,reason",
    [
        ({"exit_code": 0}, "unexpected_green"),
        ({"output": "TAP version 13\n1..0\n# tests 0\n"}, "zero_tests_discovered"),
        ({"target_test": "multiplies"}, "no_target_test_failure"),
        ({"output": "garbage"}, "invalid_record"),
        ({"command": ""}, "invalid_record"),
        ({"exit_code": -1}, "invalid_record"),
        ({"exit_code": "1"}, "invalid_record"),
        ({"target_test": "  "}, "invalid_record"),
        ({"output": TAP_PASS}, "nonzero_exit_without_test_failure"),
    ],
)
def test_red_evidence_rejects(kw: dict, reason: str) -> None:
    r = red(**kw)
    assert (r.verdict, r.reason) == ("INVALID_RED", reason)


def test_a_failing_test_file_is_a_load_failure_not_a_red_test() -> None:
    out = "TAP version 13\nnot ok 1 - tests/x.test.js\n  ---\n  error: 'test failed'\n  code: 'ERR_TEST_FAILURE'\n  ...\n1..1\n# tests 1\n# pass 0\n# fail 1\n"
    assert red(output=out, target_test="tests/x.test.js").reason == "fixture_or_load_failure"


def test_go_junit_unittest_and_swift_reports() -> None:
    go = "--- FAIL: TestAdd (0.00s)\nFAIL\nFAIL\tpkg/add\t0.002s\n"
    r = classify_red_evidence(command="go test ./...", exit_code=1, output=go, target_test="TestAdd")
    assert (r.verdict, r.evidence.format) == ("RED_EVIDENCE_OK", "go-test")
    build = "FAIL\tpkg/add [build failed]\n"
    assert (
        classify_red_evidence(command="go test", exit_code=2, output=build, target_test="X").reason
        == "build_failure"
    )
    junit = '<testsuite tests="2"><testcase classname="pkg.A" name="adds"><failure>x</failure></testcase><testcase classname="pkg.A" name="subs"/></testsuite>'
    assert (
        classify_red_evidence(command="mvn", exit_code=1, output=junit, target_test="adds").verdict
        == "RED_EVIDENCE_OK"
    )
    assert (
        classify_red_evidence(
            command="mvn", exit_code=1, output=junit.replace('tests="2"', 'tests="3"'), target_test="adds"
        ).reason
        == "invalid_record"
    )
    assert parse_test_report('<!DOCTYPE x [<!ENTITY a "b">]><testsuite/>').valid is False  # no DTD
    ut = "F\n======\nFAIL: test_a (tests.T.test_a)\n------\nAssertionError\n\n------\nRan 2 tests in 0.001s\n\nFAILED (failures=1)\n"
    assert (
        classify_red_evidence(
            command="python -m unittest", exit_code=1, output=ut, target_test="test_a"
        ).verdict
        == "RED_EVIDENCE_OK"
    )
    assert parse_test_report("nothing recognisable").format == "unknown"


def test_a_tap_report_without_its_plan_is_invalid() -> None:
    assert not parse_test_report("TAP version 13\nnot ok 1 - adds\n").valid
    assert not parse_test_report("TAP version 13\nok 1 - a\n1..2\n").valid


# -- applicability ----------------------------------------------------------------------------


def test_tdd_applicability_precedence() -> None:
    plain = plan_text()
    assert tdd_applicable(plain).applicable is False and tdd_applicable(plain).source == "none"
    assert tdd_applicable(plain, config_tdd_mode=True).source == "config"
    task_attr = plain.replace('<task type="auto">', '<task type="auto" tdd="true">')
    assert tdd_applicable(task_attr, config_tdd_mode=True).source == "task_attribute"
    typed = plan_text(extra="").replace("type: execute", "type: tdd")
    assert tdd_applicable(typed, config_tdd_mode=True).source == "plan_frontmatter"
    assert (
        tdd_applicable(typed, cli_flag=True).source == "cli_flag"
        and tdd_applicable(plain, cli_flag=True).applicable
    )
    assert tdd_applicable(typed).plan_type == "tdd"
