"""Test-report parsing for the TDD RED evidence gate.

Port of upstream ``report-parser``: TAP (flat and nested subtests, strict plan check), JUnit XML (no
DTD), Go ``go test``, Python ``unittest`` and Swift Testing.  A report is *valid* only when it is
complete and consistent; an invalid report is never evidence.  The TAP reader is a compact parser of
the grammar the upstream tests exercise (a ``TAP version`` line, ``ok`` / ``not ok`` assertions with
optional ``# SKIP`` / ``# TODO`` directives, nested indented subtests, a ``1..N`` plan, ``Bail out!``)
and is not a general TAP implementation.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Literal

from pydantic import BaseModel, Field

ReportFormat = Literal["tap", "junit", "swift-testing", "unittest", "go-test", "unknown"]
TestStatus = Literal["passed", "failed", "skipped", "todo"]
_TEST_FILE_NAME = re.compile(r"\.[cm]?[jt]sx?$")
_JEST_SUITE_FAILED = "Test suite failed to run"


class TestReportCase(BaseModel):
    """One test of a report."""

    __test__ = False
    name: str
    identities: list[str] = Field(default_factory=list)
    group: str | None = None
    group_identities: list[str] = Field(default_factory=list)
    status: TestStatus
    load_failure: bool = False


class TestReport(BaseModel):
    """A parsed report."""

    __test__ = False
    format: ReportFormat
    valid: bool
    tests: list[TestReportCase] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    build_failed: bool = False


_ASSERT = re.compile(r"^(?P<indent>[ ]*)(?P<not>not )?ok(?: (?P<num>\d+))?(?: -)?(?: (?P<rest>.*))?$")
_PLAN = re.compile(r"^(?P<indent>[ ]*)(?P<start>\d+)\.\.(?P<end>\d+)(?:\s*#.*)?$")


def _parse_tap(output: str) -> TestReport:
    report = TestReport(format="tap", valid=True)
    plans: dict[int, tuple[int, int]] = {}
    counts: dict[int, int] = {}
    parents: list[tuple[int, str]] = []
    saw_bailout = False
    saw_data = False
    for line in output.split("\n"):
        if not line.strip():
            continue
        if line.startswith("TAP version"):
            saw_data = True
            continue
        if re.match(r"^\s*#", line):
            continue
        if re.match(r"^\s*Bail out!", line):
            saw_bailout = True
            continue
        m = _PLAN.match(line)
        if m:
            indent = len(m.group("indent"))
            plans[indent] = (int(m.group("start")), int(m.group("end")))
            continue
        m = _ASSERT.match(line)
        if m:
            saw_data = True
            indent = len(m.group("indent"))
            counts[indent] = counts.get(indent, 0) + 1
            rest = m.group("rest") or ""
            skipped = bool(re.search(r"#\s*SKIP\b", rest, re.I))
            todo = bool(re.search(r"#\s*TODO\b", rest, re.I))
            name = re.sub(r"\s+#\s.*$", "", rest).strip()
            ok = m.group("not") is None
            while parents and parents[-1][0] >= indent:
                parents.pop()
            fullname = " > ".join([p[1] for p in parents] + [name])
            # a line with a deeper indent is a subtest result that belongs to the parent assertion that follows
            nested_children = False
            _ = nested_children
            parents.append((indent, name))
            status: TestStatus = "skipped" if skipped else "todo" if todo else "passed" if ok else "failed"
            report.tests.append(
                TestReportCase(
                    name=name,
                    identities=list(dict.fromkeys([name, fullname])),
                    status=status,
                    load_failure=(not ok and bool(_TEST_FILE_NAME.search(name))),
                )
            )
            continue
        if re.match(r"^\s+(?:---|\.\.\.|[a-zA-Z_]+:)", line):
            continue  # YAML diagnostics
        report.issues.append("Non-TAP data in report")
    # drop the subtest result rows that only summarise their children (an assertion with deeper rows after it is a group)
    report.tests = _drop_group_rows(output, report.tests)
    top = plans.get(0)
    if top is None or top[0] != 1 or counts.get(0, 0) != top[1]:
        report.issues.append("Missing or incomplete TAP plan")
    if saw_bailout:
        report.issues.append("TAP bailout")
    if not saw_data:
        report.issues.append("Incomplete TAP stream")
    report.issues = list(dict.fromkeys(report.issues))
    report.valid = not report.issues
    return report


def _drop_group_rows(output: str, tests: list[TestReportCase]) -> list[TestReportCase]:
    """node:test prints subtests (indented) before their parent's summary row; the parent row is not a test."""
    indents: list[int] = []
    for ln in output.split("\n"):
        m = _ASSERT.match(ln)
        if m:
            indents.append(len(m.group("indent")))
    keep: list[TestReportCase] = []
    for i, case in enumerate(tests):
        is_group = 0 < i < len(indents) and indents[i - 1] > indents[i]
        if not is_group:
            keep.append(case)
    return keep


def _parse_junit(output: str) -> TestReport:
    report = TestReport(format="junit", valid=True)
    if re.search(r"<!DOCTYPE", output, re.I):
        report.issues.append("JUnit reports must not declare a DTD")
        report.valid = False
        return report
    try:
        root = ET.fromstring(output)
    except ET.ParseError:
        report.issues.append("Malformed XML")
        report.valid = False
        return report
    if root.tag not in ("testsuite", "testsuites"):
        report.issues.append("Not a JUnit report")

    def walk_suite(suite: ET.Element) -> None:
        first = len(report.tests)
        for child in suite:
            if child.tag in ("testsuite", "testsuites"):
                walk_suite(child)
            elif child.tag == "testcase":
                name = child.get("name", "")
                cls = child.get("classname", "")
                qualified = f"{cls}#{name}" if cls else name
                if not name:
                    report.issues.append("Unnamed test case")
                status: TestStatus = "passed"
                for sub in child:
                    if sub.tag in ("failure", "error"):
                        if status == "skipped":
                            report.issues.append("Contradictory JUnit status")
                        status = "failed"
                    elif sub.tag == "skipped":
                        if status == "failed":
                            report.issues.append("Contradictory JUnit status")
                        status = "skipped"
                report.tests.append(
                    TestReportCase(
                        name=qualified,
                        identities=list(dict.fromkeys([name, qualified])),
                        group=cls or None,
                        group_identities=[cls, cls.split(".")[-1]] if cls else [],
                        status=status,
                        load_failure=cls == _JEST_SUITE_FAILED
                        or (name == cls and bool(_TEST_FILE_NAME.search(name))),
                    )
                )
        planned = suite.get("tests")
        if planned is not None:
            if not re.fullmatch(r"\d+", planned):
                report.issues.append("Invalid JUnit test count")
            elif int(planned) != len(report.tests) - first:
                report.issues.append("Incomplete JUnit test suite")

    walk_suite(root)
    report.issues = list(dict.fromkeys(report.issues))
    report.valid = not report.issues
    return report


_SWIFT_AGGREGATE = re.compile(
    r"^[ \t]*[✘✔━×√-][ \t]*Test run with (\d+) tests?(?: in \d+ suites?)? (passed|failed)\b", re.M
)
_SWIFT_RESULT = re.compile(
    r"^[ \t]*[✘✔━➜×√-][ \t]*Test (?:\"([^\"]+)\"(?: \(aka '([^']+)'\))?|([^\s\"]\S*\)))(?: with \d+ test cases?)? "
    r"(?:(failed|passed|was cancelled) after [\d.]+ seconds?(?: with \d+ [^\n]*?)?(?:\.|: \"[^\n]*\")|(skipped)(?:\.|: \"[^\n]*\"))$",
    re.M,
)


def _parse_swift(output: str) -> TestReport:
    report = TestReport(format="swift-testing", valid=True)
    declared, run_passed = 0, True
    for m in _SWIFT_AGGREGATE.finditer(output):
        declared += int(m.group(1))
        run_passed = run_passed and m.group(2) == "passed"
    for m in _SWIFT_RESULT.finditer(output):
        fn = m.group(2) or m.group(3)
        status: TestStatus = (
            "failed" if m.group(4) == "failed" else "passed" if m.group(4) == "passed" else "skipped"
        )
        ids = [i for i in (m.group(1), fn, re.sub(r"\(.*\)$", "", fn or "")) if i]
        report.tests.append(
            TestReportCase(name=m.group(1) or m.group(3), identities=list(dict.fromkeys(ids)), status=status)
        )
    if len(report.tests) != declared:
        report.issues.append("Incomplete swift-testing report")
    if run_passed and any(t.status == "failed" for t in report.tests):
        report.issues.append("Contradictory swift-testing status")
    report.valid = not report.issues
    return report


_UNITTEST_RAN = re.compile(r"^Ran (\d+) tests? in [\d.]+s$", re.M)
_UNITTEST_HEADER = re.compile(r"^(?:FAIL|ERROR): (\S+)(?: \(([^)]*)\))?", re.M)


def _parse_unittest(output: str) -> TestReport:
    report = TestReport(format="unittest", valid=True)
    runs = list(_UNITTEST_RAN.finditer(output))
    if len(runs) != 1:
        report.issues.append("Expected exactly one unittest summary")
        report.valid = False
        return report
    ran = int(runs[0].group(1))
    outcome = re.search(r"^(OK|FAILED)(?: \(([^)]*)\))?$", output[runs[0].end() :], re.M)
    counts: dict[str, int] = {}
    if outcome and outcome.group(2):
        for part in outcome.group(2).split(", "):
            k, _, v = part.partition("=")
            counts[k] = int(v) if v.isdigit() else 0
    if not outcome or any(
        k not in ("failures", "errors", "skipped", "expected failures", "unexpected successes")
        for k in counts
    ):
        report.issues.append("Unsupported unittest outcome")
    headers = 0
    failed_ids: set[str] = set()
    for m in _UNITTEST_HEADER.finditer(output):
        headers += 1
        ident = m.group(2) or ""
        key = f"{m.group(1)} {ident}"
        if key in failed_ids:
            continue
        failed_ids.add(key)
        if "_FailedTest" in ident:
            report.issues.append("unittest module failed to load")
            continue
        report.tests.append(
            TestReportCase(
                name=m.group(1),
                identities=[i for i in dict.fromkeys([m.group(1), ident]) if i],
                status="failed",
            )
        )
    failed = counts.get("failures", 0) + counts.get("errors", 0)
    skipped = counts.get("skipped", 0)
    run_failed = failed > 0 or counts.get("unexpected successes", 0) > 0
    if (
        headers != failed
        or ((outcome.group(1) == "FAILED") if outcome else False) != run_failed
        or len(failed_ids) + skipped > ran
    ):
        report.issues.append("Incomplete unittest report")
    report.tests += [TestReportCase(name="", status="skipped") for _ in range(skipped)]
    report.tests += [
        TestReportCase(name="", status="passed") for _ in range(max(ran - len(failed_ids) - skipped, 0))
    ]
    report.valid = not report.issues
    return report


_GO_RESULT = re.compile(r"^[ \t]*-{3} (PASS|FAIL|SKIP): (\S+) \(\d+(?:\.\d+)?s\)$")
_GO_PACKAGE = re.compile(r"^(ok|FAIL|\?)[ \t]+(\S+)[ \t]+(?:\d+(?:\.\d+)?s\b|\(cached\)|\[([a-z ]+)\])")


def _is_go(output: str) -> bool:
    if re.match(r"^TAP version \d+", output.lstrip()):
        return False
    return any(_GO_RESULT.match(ln) or _GO_PACKAGE.match(ln) for ln in re.split(r"\r?\n", output))


def _parse_go(output: str) -> TestReport:
    report = TestReport(format="go-test", valid=True)
    segment: list[TestReportCase] = []
    packages = 0
    for line in re.split(r"\r?\n", output):
        r = _GO_RESULT.match(line)
        if r:
            status: TestStatus = (
                "failed" if r.group(1) == "FAIL" else "skipped" if r.group(1) == "SKIP" else "passed"
            )
            if not any(t.name == r.group(2) and t.status == status for t in segment):
                segment.append(TestReportCase(name=r.group(2), identities=[r.group(2)], status=status))
            continue
        p = _GO_PACKAGE.match(line)
        if not p:
            continue
        packages += 1
        outcome, path, bracket = p.groups()
        if outcome == "FAIL" and bracket in ("build failed", "setup failed"):
            report.build_failed = True
            report.issues.append(f"go test package {path} {bracket}")
        elif outcome == "ok" and any(t.status == "failed" for t in segment):
            report.issues.append(f"go test package {path} is ok but its output reports a failed test")
        for t in segment:
            t.identities.append(f"{path}.{t.name}")
        report.tests += segment
        segment = []
    if packages == 0:
        report.issues.append("Missing go test package summary")
    if segment:
        report.issues.append("go test results without a following package summary")
    report.valid = not report.issues
    return report


def parse_test_report(output: str) -> TestReport:
    """Parse a test run's output; an unrecognised or malformed report is invalid, never an empty pass."""
    try:
        if _is_go(output):
            report = _parse_go(output)
        elif re.match(r"^(?:TAP version \d+|(?:not )?ok\b|1\.\.\d+|#)", output.lstrip()):
            report = _parse_tap(output)
        elif output.lstrip().startswith("<"):
            report = _parse_junit(output)
        elif _SWIFT_AGGREGATE.search(output):
            report = _parse_swift(output)
        elif _UNITTEST_RAN.search(output):
            report = _parse_unittest(output)
        else:
            return TestReport(format="unknown", valid=False, issues=["Unsupported report format"])
    except Exception:
        return TestReport(format="unknown", valid=False, issues=["Malformed report"])
    report.issues = list(dict.fromkeys(report.issues))
    return report
