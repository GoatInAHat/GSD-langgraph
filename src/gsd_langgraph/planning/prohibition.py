"""The prohibition probe and its enforcement gate.

Port of upstream ``probe-core`` (prohibition parts) and ``prohibition-enforcement``
(``references/prohibition-probe.md``).  A *prohibition* is a ``MUST NOT`` statement of a SPEC; it is
verified at the ``test`` tier (a wired check that fails first) or the ``judgment`` tier (routed to
review).  A test-tier prohibition is ``green`` only with a *non-vacuous* passing check whose
fail-first behaviour was proven on a violation fixture; anything else is ``unverified`` and flagged
(fail-closed: never a silent pass, ADR-550 D5d).  The pure parsers of the upstream runners (TAP
summaries, ESLint JSON) are ported; the runners themselves go through ``Workspace.run`` and are
replaceable.
"""

from __future__ import annotations

import json
import re
import shlex
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Literal

from pydantic import BaseModel, Field

from gsd_langgraph.planning.edge_probe import PROHIBITION_VALIDATORS, Resolution, validate_resolution

ProhibitionVerification = Literal["test", "judgment"]
CheckKind = Literal["node-test", "lint-rule"]
INSUFFICIENT_SPEC = "insufficient_spec"


def validate_prohibition_resolution(resolution: Resolution) -> bool:
    """Status rules of a prohibition resolution (verification tiers ``test`` and ``judgment``)."""
    return validate_resolution(resolution, PROHIBITION_VALIDATORS)


def project_prohibitions(items: object) -> list[dict[str, str]]:
    """The ``statement`` / ``status`` / ``verification`` / ``reason`` and check fields of each prohibition, as the planner and verifier see them."""
    if not isinstance(items, list):
        return []
    out: list[dict[str, str]] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        entry: dict[str, str] = {
            "statement": item["statement"] if isinstance(item.get("statement"), str) else "",
            "status": item["status"] if isinstance(item.get("status"), str) else "unresolved",
        }
        if item.get("verification") is not None:
            entry["verification"] = str(item["verification"])
        if item.get("reason") is not None and str(item["reason"]).strip():
            entry["reason"] = str(item["reason"])
        kind, target = item.get("check_kind"), item.get("check_target")
        if kind in ("node-test", "lint-rule") and isinstance(target, str) and target.strip():
            entry["check_kind"], entry["check_target"] = kind, target
            if kind == "lint-rule" and isinstance(item.get("check_rule"), str) and item["check_rule"].strip():
                entry["check_rule"] = item["check_rule"]
            for k in ("check_violation_fixture", "check_clean_fixture"):
                if isinstance(item.get(k), str) and item[k].strip():
                    entry[k] = item[k]
        out.append(entry)
    return out


class ProhibitionDisposition(BaseModel):
    """``green`` or ``unverified`` (flagged), with the tier and why."""

    status: Literal["green", "unverified"]
    flagged: bool
    tier: ProhibitionVerification | None = None
    reason: str


def disposition_for_prohibition(
    prohibition: object, *, enforcement_evidence: list[Any] | None = None
) -> ProhibitionDisposition:
    """Fail-closed disposition: only a test-tier prohibition with enforcement evidence is green; a judgment-tier one routes to review."""
    p = prohibition if isinstance(prohibition, Mapping) else {}
    tier = p.get("verification") if p.get("verification") in ("test", "judgment") else None
    evidence = enforcement_evidence or []
    if not evidence:
        return ProhibitionDisposition(
            status="unverified",
            flagged=True,
            tier=tier,
            reason=(
                "test-tier prohibition has no passing wired enforcement check — flagged unverified (fail-closed; never a silent pass, ADR-550 D5d)"
                if tier == "test"
                else "prohibition has no enforcement evidence — flagged unverified (fail-closed; never a silent pass, ADR-550 D5d)"
            ),
        )
    if tier == "test":
        return ProhibitionDisposition(
            status="green",
            flagged=False,
            tier=tier,
            reason="test-tier prohibition has wired enforcement evidence",
        )
    return ProhibitionDisposition(
        status="unverified",
        flagged=True,
        tier=tier,
        reason="judgment-tier prohibition routes to judgment review — never a silent green (ADR-550 D4)",
    )


def truth_statement(truth: object) -> str:
    """The statement of a truth (a string or a ``{"statement": ...}`` mapping)."""
    if isinstance(truth, str):
        return truth
    if isinstance(truth, Mapping) and isinstance(truth.get("statement"), str):
        return str(truth["statement"])
    return ""


def truth_verification(truth: object) -> Literal["explicit", "backstop"] | None:
    """A truth's verification tier (quotes and blanks around the value are tolerated)."""
    if not isinstance(truth, Mapping):
        return None
    raw = truth.get("verification")
    v = raw.strip().strip("\"'").strip() if isinstance(raw, str) else raw
    return v if v in ("explicit", "backstop") else None  # type: ignore[return-value]


def project_truths(items: object) -> list[Any]:
    """Truths for the verifier: a ``backstop`` truth keeps its tier, every other becomes its bare statement."""
    if not isinstance(items, list):
        return []
    out: list[Any] = []
    for item in items:
        statement = truth_statement(item)
        if not statement:
            continue
        out.append(
            {"statement": statement, "verification": "backstop"}
            if truth_verification(item) == "backstop"
            else statement
        )
    return out


class TruthDisposition(BaseModel):
    """Disposition of an unverifiable (``backstop``) truth."""

    status: Literal["green", "unverified"]
    flagged: bool
    tier: str | None = None
    reason: str


def disposition_for_unverifiable_truth(
    truth: object, *, evidence: list[Any] | None = None
) -> TruthDisposition:
    """A ``backstop`` truth without explicit evidence abstains (``insufficient_spec``); an inferable truth is verified normally."""
    tier = truth_verification(truth)
    if tier != "backstop":
        return TruthDisposition(
            status="green",
            flagged=False,
            tier=tier,
            reason="inferable truth — verified normally (no abstention; ADR-550 D4 over-abstention guard)",
        )
    if not evidence:
        return TruthDisposition(status="unverified", flagged=True, tier=tier, reason=INSUFFICIENT_SPEC)
    return TruthDisposition(
        status="green",
        flagged=False,
        tier=tier,
        reason="backstop truth confirmed by explicit evidence (a passing wired held-out/property test or directly-observed behavior)",
    )


# -- check descriptors and parsers ------------------------------------------------------------


class CheckDescriptor(BaseModel):
    """A wired enforcement check: a test file or a lint rule."""

    kind: str
    target: str
    rule: str | None = None
    violation_fixture: str | None = None
    clean_fixture: str | None = None


def descriptor_from_projection(projected: Mapping[str, Any] | None) -> CheckDescriptor | None:
    """The check of a projected prohibition (``check_kind``, ``check_target`` ...), or ``None``."""
    if not projected or "check_kind" not in projected:
        return None

    def scalar(v: object) -> str:
        return v if isinstance(v, str) else (str(v) if isinstance(v, (int, float)) else "")

    kind, target = scalar(projected.get("check_kind")), scalar(projected.get("check_target"))
    d = CheckDescriptor(kind=kind, target=target)
    if kind == "lint-rule" and scalar(projected.get("check_rule")).strip():
        d.rule = scalar(projected.get("check_rule"))
    if scalar(projected.get("check_violation_fixture")).strip():
        d.violation_fixture = scalar(projected.get("check_violation_fixture"))
    if scalar(projected.get("check_clean_fixture")).strip():
        d.clean_fixture = scalar(projected.get("check_clean_fixture"))
    return d


def parse_node_test_summary(out: str) -> dict[str, int]:
    """``tests``, ``pass``, ``fail``, ``cancelled`` from TAP ``# tests N`` summary lines."""

    def num(pattern: str) -> int:
        m = re.search(pattern, out, re.M) if isinstance(out, str) else None
        return int(m.group(1)) if m else 0

    return {
        "tests": num(r"^# tests (\d+)"),
        "pass": num(r"^# pass (\d+)"),
        "fail": num(r"^# fail (\d+)"),
        "cancelled": num(r"^# cancelled (\d+)"),
    }


def is_node_test_red(out: str) -> bool:
    """At least one failing test."""
    return parse_node_test_summary(out)["fail"] >= 1


def _tap_names(out: str, prefix: str) -> list[str]:
    if not isinstance(out, str):
        return []
    names = []
    for m in re.finditer(rf"^{prefix}ok \d+ - (.+)$", out, re.M):
        rest = m.group(1)
        if re.search(r"\s#\s*(?:SKIP|TODO)\b", rest, re.I):
            continue
        names.append(re.sub(r"\s+#\s.*$", "", rest).strip())
    return names


def tap_test_names(out: str) -> list[str]:
    """Names of the tests that ran (TAP ``ok`` and ``not ok`` lines; skipped and todo excluded)."""
    return _tap_names(out, r"(?:not )?")


def tap_failed_test_names(out: str) -> list[str]:
    """Names of the failed tests."""
    return _tap_names(out, "not ")


def _base(p: str) -> str:
    return re.split(r"[\\/]", p)[-1] if isinstance(p, str) else ""


def is_non_vacuous_node_test_pass(out: str, target: str) -> bool:
    """A pass only when tests ran, none failed or were cancelled, and a test other than the target file itself reported."""
    s = parse_node_test_summary(out)
    if not (s["tests"] >= 1 and s["pass"] >= 1 and s["fail"] == 0 and s["cancelled"] == 0):
        return False
    base = _base(target)
    return any(_base(n) != base for n in tap_test_names(out))


def is_non_vacuous_node_test_red(out: str, target: str) -> bool:
    """Red only when a test other than the target file itself failed."""
    if not is_node_test_red(out):
        return False
    base = _base(target)
    return any(_base(n) != base for n in tap_failed_test_names(out))


def _eslint_json(text: str) -> list[Any] | None:
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, list) else None


def eslint_file_result_count(text: str) -> int:
    """How many files ESLint reported on."""
    parsed = _eslint_json(text)
    return len(parsed) if parsed is not None else 0


def eslint_has_fatal_error(text: str) -> bool:
    """True for unparseable output and for any fatal error (fail-closed)."""
    parsed = _eslint_json(text)
    if parsed is None:
        return True
    for f in parsed:
        if not isinstance(f, dict):
            continue
        if isinstance(f.get("fatalErrorCount"), int) and f["fatalErrorCount"] > 0:
            return True
        if any(isinstance(m, dict) and m.get("fatal") is True for m in f.get("messages", []) or []):
            return True
    return False


def eslint_json_has_rule(text: str, rule: str) -> bool:
    """True when ``rule`` fired (suppressed messages included); unparseable output reads true (fail-closed)."""
    parsed = _eslint_json(text)
    if parsed is None:
        return True
    for f in parsed:
        if not isinstance(f, dict):
            continue
        for key in ("messages", "suppressedMessages"):
            if any(isinstance(m, dict) and m.get("ruleId") == rule for m in f.get(key, []) or []):
                return True
    return False


# -- enforcement -------------------------------------------------------------------------------


class EnforcementEvidence(BaseModel):
    """Proof that a check ran green after it was shown to fail first."""

    kind: str
    target: str
    rule: str | None = None
    fail_first: bool = True
    passed: bool = True
    fail_first_proof: str | None = None


class EnforcementResult(ProhibitionDisposition):
    """The disposition plus whether a check was located and what ran."""

    located: bool = False
    kind: str | None = None
    evidence: list[EnforcementEvidence] = Field(default_factory=list)
    mode: str | None = None


class FailFirstProof(BaseModel):
    """Whether the check was shown to fail on a known violation."""

    proven_fail_first: bool = False
    method: str | None = None


RunCheck = Callable[[CheckDescriptor], Awaitable[bool]]
ProveFailFirst = Callable[[CheckDescriptor], Awaitable[FailFirstProof]]


def default_runners(workspace: Any, *, timeout: float | None = None) -> tuple[RunCheck, ProveFailFirst]:
    """Runners through ``Workspace.run``: ``node --test`` (TAP) and ``eslint --format json``.

    A runner that cannot run its tool fails closed (``False``): an absent ESLint is never a pass.
    """

    async def run_node(check: CheckDescriptor, subject: str | None = None) -> str:
        env = {"GSD_PROHIB_SUBJECT": subject} if subject else None
        r = await workspace.run(
            f"node --test --test-reporter=tap -- {shlex.quote(check.target)}",
            timeout=timeout or 30.0,
            env=env,
        )
        return str(r.stdout)

    async def run_lint(check: CheckDescriptor, target: str) -> str:
        r = await workspace.run(
            f"npx --no-install eslint --no-warn-ignored --format json -- {shlex.quote(target)}",
            timeout=timeout or 60.0,
        )
        return str(r.stdout)

    async def run_check(check: CheckDescriptor) -> bool:
        try:
            if check.kind == "node-test":
                return is_non_vacuous_node_test_pass(await run_node(check), check.target)
            if check.kind == "lint-rule":
                out = await run_lint(check, check.target)
                return (
                    eslint_file_result_count(out) >= 1
                    and not eslint_has_fatal_error(out)
                    and not eslint_json_has_rule(out, check.rule or "")
                )
        except Exception:
            return False
        return False

    async def prove(check: CheckDescriptor) -> FailFirstProof:
        try:
            if check.kind == "lint-rule":
                if not check.violation_fixture:
                    return FailFirstProof()
                out = await run_lint(check, check.violation_fixture)
                proven = (
                    eslint_file_result_count(out) >= 1
                    and not eslint_has_fatal_error(out)
                    and eslint_json_has_rule(out, check.rule or "")
                )
                return FailFirstProof(proven_fail_first=proven, method="violation-fixture")
            if check.kind == "node-test":
                if not check.violation_fixture or not await workspace.exists(check.violation_fixture):
                    return FailFirstProof()
                if not is_non_vacuous_node_test_red(
                    await run_node(check, check.violation_fixture), check.target
                ):
                    return FailFirstProof(method="violation-fixture")
                if not check.clean_fixture or not await workspace.exists(check.clean_fixture):
                    return FailFirstProof(method="violation-fixture")
                clean_ok = is_non_vacuous_node_test_pass(
                    await run_node(check, check.clean_fixture), check.target
                )
                return FailFirstProof(proven_fail_first=clean_ok, method="violation-fixture")
        except Exception:
            return FailFirstProof()
        return FailFirstProof()

    return run_check, prove


async def run_prohibition_enforcement(
    prohibition: object,
    check: CheckDescriptor | Mapping[str, Any] | None,
    *,
    run_check: RunCheck,
    prove_fail_first: ProveFailFirst,
    mode: str | None = None,
) -> EnforcementResult:
    """Run a prohibition's wired check and its fail-first proof; both must hold for ``green``.

    An absent or malformed check, a failing proof or a failing run (or an exception in either) is
    ``unverified`` and flagged.
    """
    c: CheckDescriptor | None
    if isinstance(check, Mapping):
        try:
            c = CheckDescriptor(
                **{
                    k: check[k]
                    for k in ("kind", "target", "rule", "violation_fixture", "clean_fixture")
                    if k in check
                }
            )
        except Exception:
            c = None
    else:
        c = check
    valid = (
        c is not None
        and c.kind in ("node-test", "lint-rule")
        and bool(c.target.strip())
        and (c.kind != "lint-rule" or bool((c.rule or "").strip()))
    )
    if not valid or c is None:
        d = disposition_for_prohibition(prohibition)
        return EnforcementResult(**d.model_dump(), located=False, mode=mode)
    try:
        proof = await prove_fail_first(c)
    except Exception:
        proof = FailFirstProof()
    try:
        ran = await run_check(c)
    except Exception:
        ran = False
    if not (proof.proven_fail_first and ran):
        d = disposition_for_prohibition(prohibition)
        return EnforcementResult(**d.model_dump(), located=True, kind=c.kind, mode=mode)
    evidence = [EnforcementEvidence(kind=c.kind, target=c.target, rule=c.rule, fail_first_proof=proof.method)]
    d = disposition_for_prohibition(prohibition, enforcement_evidence=[e.model_dump() for e in evidence])
    return EnforcementResult(**d.model_dump(), located=True, kind=c.kind, evidence=evidence, mode=mode)
