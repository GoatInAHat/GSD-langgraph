"""TDD: RED evidence and applicability.

Port of upstream ``tdd-red-evidence`` and ``cmdPhaseTddApplicable``.  GREEN is authorized only by an
*intentional failure of the target test*: a record of ``command``, ``exitCode``, ``output`` and
``targetTest`` is classified ``RED_EVIDENCE_OK`` or ``INVALID_RED`` with a reason (an unexpected
green, zero tests discovered, a failure that is not a test, a fixture or load failure, a build
failure, no failure of the named target, an invalid record).
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from gsd_langgraph.planning.plans import parse_plan_document
from gsd_langgraph.planning.report_parser import parse_test_report

RedVerdict = Literal["RED_EVIDENCE_OK", "INVALID_RED"]
RED_REASONS = {
    "target_failed": "target_test_failed",
    "green": "unexpected_green",
    "empty": "zero_tests_discovered",
    "no_failure": "nonzero_exit_without_test_failure",
    "load_failure": "fixture_or_load_failure",
    "no_target": "no_target_test_failure",
    "invalid": "invalid_record",
    "unreadable": "unreadable_record",
    "build_failure": "build_failure",
}


class RedEvidence(BaseModel):
    """What the report showed."""

    command: str = ""
    exit_code: int | None = None
    target_test: str = ""
    tests: int = 0
    passed: int = Field(0, alias="pass")
    fail: int = 0
    failing_tests: list[str] = Field(default_factory=list)
    matched_test: str | None = None
    format: str = "unknown"
    report_errors: list[str] = Field(default_factory=list)

    model_config = {"populate_by_name": True}


class RedEvidenceResult(BaseModel):
    """Verdict, reason and evidence."""

    verdict: RedVerdict
    reason: str
    evidence: RedEvidence


def _base(p: object) -> str:
    return re.split(r"[\\/]", p)[-1] if isinstance(p, str) else ""


def classify_red_evidence(
    *, command: Any, exit_code: Any, output: Any, target_test: Any, target_file: Any = None
) -> RedEvidenceResult:
    """Classify a RED run (upstream ``classifyRedEvidence``)."""
    cmd = command if isinstance(command, str) else ""
    out = output if isinstance(output, str) else ""
    target = target_test.strip() if isinstance(target_test, str) else ""
    code = (
        exit_code
        if isinstance(exit_code, int) and not isinstance(exit_code, bool) and exit_code >= 0
        else None
    )
    if not cmd or not target or code is None:
        return RedEvidenceResult(
            verdict="INVALID_RED", reason=RED_REASONS["invalid"], evidence=RedEvidence(command=cmd)
        )
    report = parse_test_report(out)
    failures = [t for t in report.tests if t.status == "failed"]
    evidence = RedEvidence(
        command=cmd,
        exit_code=code,
        target_test=target,
        tests=len(report.tests),
        passed=sum(1 for t in report.tests if t.status == "passed"),
        fail=len(failures),
        failing_tests=[t.name for t in failures],
        format=report.format,
        report_errors=report.issues,
    )

    def invalid(reason: str) -> RedEvidenceResult:
        return RedEvidenceResult(verdict="INVALID_RED", reason=RED_REASONS[reason], evidence=evidence)

    if code == 0:
        return invalid("green")
    if report.build_failed:
        return invalid("build_failure")
    if not report.valid:
        return invalid("invalid")
    if not report.tests:
        return invalid("empty")
    if not failures:
        return invalid("no_failure")
    target_base = _base(target_file)
    distinct = [
        t for t in failures if not t.load_failure and (not target_base or _base(t.name) != target_base)
    ]
    if not distinct:
        return invalid("load_failure")
    real = [t for t in report.tests if not t.load_failure]
    exact = [t for t in real if target in t.identities]
    grouped = [t for t in real if target in t.group_identities]
    if (
        not exact
        and not grouped
        and any(
            t.load_failure and (target in t.identities or target in t.group_identities) for t in report.tests
        )
    ):
        return invalid("load_failure")
    targets = exact or grouped
    unambiguous = len(exact) == 1 if exact else len({t.group for t in grouped}) == 1
    failure = next((t for t in distinct if t in targets), None)
    if not unambiguous or failure is None:
        return invalid("no_target")
    evidence.matched_test = failure.name
    return RedEvidenceResult(
        verdict="RED_EVIDENCE_OK", reason=RED_REASONS["target_failed"], evidence=evidence
    )


def build_red_evidence_record(
    result: RedEvidenceResult, *, expected: Any = None, actual: Any = None
) -> dict[str, Any]:
    """The record the executor stores next to its RED commit."""
    return {
        "command": result.evidence.command,
        "exit_code": result.evidence.exit_code,
        "failing_test": result.evidence.matched_test,
        "target_test": result.evidence.target_test,
        "expected": expected if isinstance(expected, str) else None,
        "actual": actual if isinstance(actual, str) else None,
        "verdict": result.verdict,
        "reason": result.reason,
    }


class TddApplicability(BaseModel):
    """Whether the TDD RED/GREEN/REFACTOR gate applies to a plan, and by which precedence rule."""

    applicable: bool
    source: Literal["cli_flag", "plan_frontmatter", "task_attribute", "config", "none"]
    plan_type: str | None = None
    config_tdd_mode: bool = False
    cli_flag_present: bool = False


def tdd_applicable(
    plan_text: str, *, config_tdd_mode: bool = False, cli_flag: bool = False
) -> TddApplicability:
    """Precedence: an explicit flag, then the plan's ``type: tdd``, then any task with ``tdd="true"``, then ``workflow.tdd_mode``."""
    doc = parse_plan_document(plan_text)
    task_attr = any(t.tdd == "true" for t in doc.tasks)
    if cli_flag:
        applicable, source = True, "cli_flag"
    elif doc.type == "tdd":
        applicable, source = True, "plan_frontmatter"
    elif task_attr:
        applicable, source = True, "task_attribute"
    elif config_tdd_mode:
        applicable, source = True, "config"
    else:
        applicable, source = False, "none"
    return TddApplicability(
        applicable=applicable,
        source=source,
        plan_type=doc.type,
        config_tdd_mode=config_tdd_mode,
        cli_flag_present=cli_flag,
    )  # type: ignore[arg-type]
