"""The UAT graph (``verify-work``): conversational testing with persistent state.

A person tests what was built, one test at a time; the graph records each answer in ``NN-UAT.md``,
which tracks progress, survives a restart and is **never reset** (a UAT file that holds recorded
results is merged and resumed, not recreated).  Issues are diagnosed and planned for without a
further question.  The nodes, in the order of ``verify-work.md``:

``active_sessions`` -> ``uat_init`` -> ``verify:pre`` -> a new session (``find_summaries`` ->
``extract_tests`` -> ``create_uat_file``) or a resumed one (``reconcile_gaps`` -> ``resume_from_file``)
-> the test loop (``present_test`` -> ``classify_response`` -> ``record_response``) -> ``complete_session``
-> ``deferred_followups`` -> either the gap-closure sub-flow (``diagnose_issues``, ``plan_gap_closure``,
``verify_gap_plans``, ``revise_gap_plans`` at most three times, ``present_ready``) or the end of a clean
session (``verify:post``, the security enforcement check, the canonicalisation of the report, the
completion predicate, ``scan_artifacts``).

* **One question per test.**  ``present_test`` asks the test's checkpoint (``core.uat.test``) and nothing
  else; the answer is classified by the rules of ``process-response.md`` (a typed model call; the exact
  tokens of the pass and skip rules are decided in code without a call) and recorded by
  ``record_response``, which writes the file on an issue, on every fifth pass and at completion
  (``update_rules``).  Severity is inferred from the person's words and never asked.
* **Extraction.**  ``extract_tests`` is one agent run whose system prompt is the carried workflow and its
  ``extract_tests`` step; the deterministic coverage classification (#1602) is :func:`classify_coverage`,
  and the cold-start smoke test (:func:`cold_start_wanted`) is guaranteed in code as well as asked for in
  the prompt.
* **Gap closure.**  Diagnosis is :func:`gsd_langgraph.core.debug.build_diagnose_graph` (replaceable through
  :class:`UATOverrides`).  Gap planning is the planner, checker and revision loop of ``verify-work.md``
  with its carried prompts (``verify-work/gap-planner.md`` and the others), at most three checker runs,
  ``REVISION_CONFLICT`` spending no iteration, and upstream's escalation question at the bound; a caller
  may substitute the whole sub-flow (for instance the plan graph in gaps mode) with
  ``UATOverrides.plan_gaps``.

The transition that upstream's ``verify-work`` runs inline after a clean session is the caller's: the
graph reports ``complete`` and the next phase's work belongs to the transition graph.
"""

from __future__ import annotations

import fnmatch
import json
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from functools import cache
from typing import Annotated, Any, Literal, TypedDict

import yaml
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.pregel import Pregel
from langgraph.runtime import Runtime
from langgraph.types import RetryPolicy
from pydantic import BaseModel, ConfigDict, Field

from gsd_langgraph.agents import (
    AgentResult,
    AgentSpec,
    add_agent_node,
    run_agent,
    transient_model_error,
)
from gsd_langgraph.context import GSDContext
from gsd_langgraph.core.nodes import (
    add_code_node,
    agent_node,
    ask_node,
    emit,
    phase_number,
)
from gsd_langgraph.core.state import Issue, PhaseRef, StageState, merge_dicts
from gsd_langgraph.core.verify import (
    _paths,
    add_point,
    commit_paths,
    frontmatter_yaml,
    tree_of,
)
from gsd_langgraph.hooks import BlockedInfo, HookRegistry, Step
from gsd_langgraph.interaction import Answer, Question, ask
from gsd_langgraph.planning.frontmatter import splice_frontmatter_field
from gsd_langgraph.planning.phase import find_phase
from gsd_langgraph.planning.roadmap import parse_roadmap
from gsd_langgraph.planning.tree import PlanningTree
from gsd_langgraph.planning.uat import (
    UATTest,
    infer_severity,
    parse_gaps,
    parse_tests,
    parse_uat,
    recompute_summary,
    summary_counts,
)
from gsd_langgraph.planning.verification import (
    VerificationStatusError,
    read_verification_status,
    resolve_uat_file,
)

STAGE = "uat"
WORKFLOW = "core/workflows/verify-work"
EXTRACT_KEY = f"{WORKFLOW}/extract-tests"
RESPONSE_KEY = f"{WORKFLOW}/process-response"
GAP_PLANNER_KEY = f"{WORKFLOW}/gap-planner"
GAP_CHECKER_KEY = f"{WORKFLOW}/gap-checker"
GAP_REVISION_KEY = f"{WORKFLOW}/gap-revision"
REVISION_CONTRACT_KEY = f"{WORKFLOW}/revision-contract"
MVP_FRAMING_KEY = f"{WORKFLOW}/steps/mvp-uat-framing"
MAX_REVISIONS = 3
"""Upstream's bound of the planner and checker loop (``revision_loop``: max 3)."""
PASS_WORDS = frozenset({"", "yes", "y", "ok", "pass", "next", "approved", "✓"})
SKIP_WORDS = frozenset({"skip", "can't test", "n/a"})
CHECKPOINT_EVERY = 5
"""``update_rules``: the file is also written on every fifth passed test."""
COLD_START_PATTERNS = (
    "server.ts", "server.js", "app.ts", "app.js", "index.ts", "index.js", "main.ts", "main.js",
    "database/*", "db/*", "seed/*", "seeds/*", "migrations/*", "startup*", "docker-compose*", "Dockerfile*",
)  # fmt: skip
COLD_START_NAME = "Cold Start Smoke Test"
COLD_START_EXPECTED = (
    "Kill any running server/service. Clear ephemeral state (temp DBs, caches, lock files). Start the "
    "application from scratch. Server boots without errors, any seed/migration completes, and a primary "
    "query (health check, homepage load, or basic API call) returns live data."
)


@cache
def _glue_data() -> Mapping[str, Any]:
    from gsd_langgraph.prompts import PromptRegistry

    data: Mapping[str, Any] = PromptRegistry.default().data("glue/verify")
    return data


def _glue_text(key: str) -> str:
    return str(_glue_data()[key]["text"])


def _glue(runtime: Runtime[GSDContext], key: str) -> str:
    """Glue text from the run's own registry (a caller's override applies); the models' field descriptions use the packaged text."""
    return str(runtime.context.prompts.data("glue/verify")[key]["text"])


def _described(key: str) -> ConfigDict:
    return ConfigDict(json_schema_extra={"description": _glue_text(key)})


# -- result models ----------------------------------------------------------------------------------------
class Checkpoint(BaseModel):
    """One test: a brief name and the specific, user-observable outcome expected."""

    name: str
    expected: str


class TestList(BaseModel):
    """The result of the extraction step."""

    __test__ = False  # not a pytest class
    model_config = _described("test_list_tests")

    tests: list[Checkpoint] = Field(default_factory=list)


class ResponseClass(BaseModel):
    """How the person's response to a test is classified (the rules of ``process-response.md``)."""

    kind: Literal["pass", "skipped", "blocked", "deferred", "issue"] = Field(
        description=_glue_text("response_kind")
    )
    blocked_by: str | None = Field(default=None, description=_glue_text("response_blocked_by"))
    severity: Literal["blocker", "major", "minor", "cosmetic"] | None = Field(
        default=None, description=_glue_text("response_severity")
    )
    reason: str = Field(default="", description=_glue_text("response_reason"))


class PlanningComplete(AgentResult):
    """The planner's return."""

    model_config = _described("planner_complete")
    marker: Literal["## PLANNING COMPLETE"] = "## PLANNING COMPLETE"


class PlanningInconclusive(AgentResult):
    """The planner's return."""

    model_config = _described("planner_inconclusive")
    marker: Literal["## PLANNING INCONCLUSIVE"] = "## PLANNING INCONCLUSIVE"


class RevisionConflict(AgentResult):
    """The planner's return."""

    model_config = _described("planner_conflict")
    marker: Literal["## REVISION_CONFLICT"] = "## REVISION_CONFLICT"
    required_property: str = ""
    alternatives: list[str] = Field(default_factory=list)


GapPlannerResult = PlanningComplete | PlanningInconclusive | RevisionConflict


class VerificationPassed(AgentResult):
    """The plan checker's return."""

    model_config = _described("checker_passed")
    marker: Literal["## VERIFICATION PASSED"] = "## VERIFICATION PASSED"
    issues: list[Issue] = Field(default_factory=list)


class IssuesFound(AgentResult):
    """The plan checker's return."""

    model_config = _described("checker_issues")
    marker: Literal["## ISSUES FOUND"] = "## ISSUES FOUND"
    issues: list[Issue] = Field(default_factory=list)


GapCheckerResult = VerificationPassed | IssuesFound


def blocking_issues(result: Any) -> list[Issue]:
    """The BLOCKER and WARNING entries of a checker return (a missing severity counts as a blocker).

    The sentinel never decides alone: a ``VERIFICATION PASSED`` that lists such an entry is handled as
    ``ISSUES FOUND`` (#5578); INFO entries are advisory and never enter the loop (#3724).
    """
    issues = getattr(result, "issues", None) or []
    return [i for i in issues if i.severity in ("blocker", "warning")]


# -- the UAT file: pure text operations ----------------------------------------------------------------
def _today() -> str:
    return date.today().isoformat()


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _section(text: str, heading: str) -> tuple[int, int, int] | None:
    """``(heading_start, body_start, body_end)`` of ``## heading``: the body runs to the next ``## `` heading."""
    match = re.search(rf"^## {re.escape(heading)}[ \t]*$", text, re.M)
    if not match:
        return None
    start = match.end() + 1 if text[match.end() : match.end() + 1] == "\n" else match.end()
    nxt = re.search(r"^## \S", text[start:], re.M)
    return match.start(), start, start + nxt.start() if nxt else len(text)


def set_section(text: str, heading: str, body: str) -> str:
    """Replace the body of ``## heading`` (appending the section when absent); other sections are untouched."""
    span = _section(text, heading)
    block = f"## {heading}\n{body.rstrip(chr(10))}\n\n"
    if span is None:
        return text.rstrip("\n") + "\n\n" + block
    return text[: span[0]] + block + text[span[2] :]


def set_field(text: str, key: str, value: Any) -> str:
    """Set one frontmatter field, leaving the rest as written (a file without frontmatter is returned as is)."""
    try:
        return splice_frontmatter_field(text, key, value)
    except ValueError:
        return text


def current_test_body(test: UATTest | None, outstanding: int = 0) -> str:
    """The ``## Current Test`` section: the test awaited, or a completion marker."""
    if test is None:
        if outstanding:
            return f"[testing paused — {outstanding} items outstanding]"
        return "[testing complete]"
    expected = "\n".join(f"  {line}" for line in (test.expected or "").splitlines()) or "  "
    return (
        "<!-- OVERWRITE each test - shows where we are -->\n\n"
        f"number: {test.number}\nname: {test.name}\nexpected: |\n{expected}\nawaiting: user response"
    )


def render_test_block(test: UATTest) -> str:
    """A ``### N. name`` block with its fields."""
    lines = [f"### {test.number}. {test.name}", f"expected: {test.expected}"]
    lines.append(f"result: {'[pending]' if test.result == 'pending' else test.result}")
    lines.extend(_result_fields(test))
    for key, value in test.extra.items():
        lines.append(f"{key}: {value}")
    return "\n".join(lines)


def _result_fields(test: UATTest) -> list[str]:
    out: list[str] = []
    if test.reported is not None:
        out.append(f"reported: {json.dumps(test.reported, ensure_ascii=False)}")
    if test.severity:
        out.append(f"severity: {test.severity}")
    if test.blocked_by:
        out.append(f"blocked_by: {test.blocked_by}")
    if test.reason:
        reason = test.reason.strip()
        quoted = len(reason) > 1 and reason.startswith('"') and reason.endswith('"')
        if not quoted and (test.result == "blocked" or ":" in reason):
            reason = json.dumps(reason, ensure_ascii=False)
        out.append(f"reason: {reason}")
    return out


def create_uat_text(*, phase_label: str, sources: Sequence[str], tests: Sequence[UATTest], now: str) -> str:
    """A new UAT file with all its tests (the file of ``create_uat_file``)."""
    first = next((t for t in tests if t.result == "pending"), None)
    blocks = "\n\n".join(render_test_block(t) for t in tests)
    text = (
        f"---\nstatus: testing\nphase: {phase_label}\nsource: [{', '.join(sources)}]\nstarted: {now}\nupdated: {now}\n---\n\n"
        f"## Current Test\n{current_test_body(first)}\n\n"
        f"## Tests\n\n{blocks}\n\n"
        "## Summary\n\n\n"
        "## Gaps\n\n[none yet]\n"
    )
    return recompute_summary(text)


def _test_spans(text: str) -> dict[int, tuple[int, int]]:
    span = _section(text, "Tests")
    if span is None:
        return {}
    heads = [
        (m.start(), int(m.group(1))) for m in re.finditer(r"^### (\d+)\.", text[span[1] : span[2]], re.M)
    ]
    out: dict[int, tuple[int, int]] = {}
    for i, (start, number) in enumerate(heads):
        end = heads[i + 1][0] if i + 1 < len(heads) else span[2] - span[1]
        out[number] = (span[1] + start, span[1] + end)
    return out


_RESULT_KEYS = ("result", "reported", "severity", "reason", "blocked_by")


def apply_results(text: str, tests: Sequence[UATTest]) -> str:
    """Write the result fields of ``tests`` into their blocks, leaving every other line as it was."""
    spans = _test_spans(text)
    for test in sorted(tests, key=lambda t: spans.get(t.number, (0, 0))[0], reverse=True):
        if test.number not in spans:
            continue
        start, end = spans[test.number]
        block = text[start:end]
        trailing = len(block) - len(block.rstrip("\n"))
        lines = block.rstrip("\n").split("\n")
        kept = [ln for ln in lines if not re.match(rf"^({'|'.join(_RESULT_KEYS)}):", ln)]
        result = "[pending]" if test.result == "pending" else test.result
        new = [*kept, f"result: {result}", *_result_fields(test)]
        text = text[:start] + "\n".join(new) + "\n" * max(trailing, 1) + text[end:]
    return text


def _gap_dump(gaps: Sequence[Mapping[str, Any]]) -> str:
    normal = []
    for gap in gaps:
        item = dict(gap)
        if isinstance(item.get("test"), str) and item["test"].isdigit():
            item["test"] = int(item["test"])
        normal.append(item)
    return yaml.safe_dump(
        normal, sort_keys=False, allow_unicode=True, default_flow_style=False, width=10_000
    ).rstrip("\n")


def set_gaps(text: str, gaps: Sequence[Mapping[str, Any]]) -> str:
    """Rewrite the ``## Gaps`` section from ``gaps`` (the first HTML comment of the section is kept)."""
    span = _section(text, "Gaps")
    comment = ""
    if span is not None:
        found = re.search(r"<!--[\s\S]*?-->", text[span[1] : span[2]])
        comment = (found.group(0) + "\n") if found else ""
    body = (comment + "\n" if comment else "") + (_gap_dump(gaps) if gaps else "[none yet]")
    return set_section(text, "Gaps", body)


def append_gap(text: str, gap: Mapping[str, Any]) -> str:
    """Append a gap (APPEND only: an existing gap with the same ``gap_id`` is left as it is)."""
    gaps = parse_gaps(text)
    if any(str(g.get("gap_id", "")) == str(gap.get("gap_id", "?")) for g in gaps):
        return text
    return set_gaps(text, [*gaps, dict(gap)])


def parse_deferred(text: str) -> list[dict[str, Any]]:
    """The items of ``## Deferred Follow-Ups`` (``test``, ``idea``, ``deferred_at``)."""
    span = _section(text, "Deferred Follow-Ups")
    if span is None:
        return []
    body = re.sub(r"<!--[\s\S]*?-->", "", text[span[1] : span[2]]).strip()
    if not body:
        return []
    try:
        parsed = yaml.load(body, Loader=yaml.BaseLoader)
    except yaml.YAMLError:
        return []
    return [d for d in parsed if isinstance(d, dict)] if isinstance(parsed, list) else []


def append_deferred(text: str, item: Mapping[str, Any]) -> str:
    """Append a deferred follow-up (the section is created when absent); never a gap."""
    items = parse_deferred(text)
    if any(str(d.get("test")) == str(item["test"]) and d.get("idea") == item["idea"] for d in items):
        return text
    items.append(dict(item))
    dump = yaml.safe_dump(
        [{**d, "test": int(d["test"]) if str(d.get("test", "")).isdigit() else d.get("test")} for d in items],
        sort_keys=False,
        allow_unicode=True,
        width=10_000,
    ).rstrip("\n")
    return set_section(text, "Deferred Follow-Ups", dump)


def reconcile_gaps_text(
    text: str, plans: Mapping[str, Mapping[str, Any]], summaries: set[str], today: str
) -> tuple[str, int, int]:
    """Mark a ``failed`` gap ``resolved`` when a ``*-PLAN.md`` naming its ``gap_id`` has its SUMMARY (§1, #1921).

    ``plans`` maps a plan file name to its frontmatter.  Returns ``(text, resolved, still_open)``.
    """
    gaps = parse_gaps(text)
    resolved = still_open = 0
    changed = False
    for gap in gaps:
        if str(gap.get("status", "")).strip().lower() != "failed":
            continue
        gap_id = str(gap.get("gap_id", ""))
        match = next(
            (
                name
                for name, fm in sorted(plans.items())
                if gap_id
                and gap_id in [str(g) for g in (fm.get("gap_ids") or [])]
                and name.replace("-PLAN.md", "-SUMMARY.md") in summaries
            ),
            None,
        )
        if match is None:
            still_open += 1
            continue
        gap["status"] = "resolved"
        gap["resolved_by"] = match
        gap["resolved_at"] = today
        resolved += 1
        changed = True
    return (set_gaps(text, gaps) if changed else text), resolved, still_open


def _verified_resolution(gap: Mapping[str, Any], files: set[str]) -> bool:
    by = str(gap.get("resolved_by") or "").strip()
    return bool(
        str(gap.get("status", "")).strip().lower() == "resolved"
        and by
        and "/" not in by
        and "\\" not in by
        and by.endswith("-PLAN.md")
        and by in files
        and by.replace("-PLAN.md", "-SUMMARY.md") in files
    )


def unresolved_issues(
    tests: Sequence[UATTest], gaps: Sequence[Mapping[str, Any]], files: set[str]
) -> list[UATTest]:
    """The tests with ``result: issue`` that are not a verified gap resolution (§4, #4983).

    A test is resolved only when every ``## Gaps`` entry for its number is ``status: resolved`` with a
    ``resolved_by`` that names a ``*-PLAN.md`` of the phase directory whose SUMMARY exists.
    """
    out: list[UATTest] = []
    for test in tests:
        if test.result != "issue":
            continue
        entries = [g for g in gaps if str(g.get("test", "")).strip() == str(test.number)]
        if entries and all(_verified_resolution(g, files) for g in entries):
            continue
        out.append(test)
    return out


def cold_start_wanted(paths: Sequence[str]) -> bool:
    """Whether a path matches the cold-start patterns of ``extract_tests``."""
    for raw in paths:
        path = raw.strip().strip("`'\"")
        base = path.rsplit("/", 1)[-1]
        for pattern in COLD_START_PATTERNS:
            if pattern.endswith("/*"):
                if f"{pattern[:-2]}/" in f"/{path}":
                    return True
            elif fnmatch.fnmatch(base, pattern):
                return True
    return False


# -- coverage classification (uat.classify-coverage, #1602) ---------------------------------------------
_KINDS = ("unit", "integration", "e2e", "automated_ui", "manual_procedural", "other")
_STATUSES = ("pass", "fail", "unknown")


class CoverageResult(BaseModel):
    """The classification of one SUMMARY's ``coverage:`` block (upstream's typed result)."""

    mode: Literal["coverage", "legacy"]
    summary_file: str
    total: int = 0
    all_auto_covered: bool = False
    auto_passed: list[dict[str, Any]] = Field(default_factory=list)
    present: list[dict[str, Any]] = Field(default_factory=list)
    errors: list[dict[str, Any]] = Field(default_factory=list)


def classify_coverage(content: str, summary_file: str) -> CoverageResult:
    """Classify each deliverable of a SUMMARY's ``coverage:`` block as ``auto_passed`` or ``present``.

    Port of upstream's classifier (``coverage.cts``).  Lenient parse, strict auto-pass: an entry is
    auto-passed only when it has no validation error, ``human_judgment`` is the boolean ``false``, its
    ``verification`` list is non-empty and every item has ``status: pass``; every other entry is a
    human checkpoint, with the reason.  A SUMMARY without a ``coverage`` key, or with one that is not a
    list, is ``legacy`` (the prose extraction applies).
    """
    meta = frontmatter_yaml(content)
    if "coverage" not in meta:
        return CoverageResult(mode="legacy", summary_file=summary_file)
    entries = meta["coverage"]
    if entries is None:
        entries = []
    if not isinstance(entries, list):
        return CoverageResult(
            mode="legacy",
            summary_file=summary_file,
            errors=[
                {
                    "index": -1,
                    "id": None,
                    "code": "malformed_block",
                    "message": "coverage block is present but could not be parsed into entries; falling back to prose extraction",
                }
            ],
        )
    seen: set[str] = set()
    auto: list[dict[str, Any]] = []
    present: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        found = _validate_entry(entry, index, seen)
        errors.extend(found)
        view = _entry_view(entry)
        if (
            not found
            and isinstance(entry, dict)
            and entry.get("human_judgment") is False
            and _all_pass(entry)
        ):
            auto.append({**view, "source": "automated"})
        else:
            present.append({**view, "reason": _present_reason(entry, found)})
    return CoverageResult(
        mode="coverage",
        summary_file=summary_file,
        total=len(entries),
        all_auto_covered=not present,
        auto_passed=auto,
        present=present,
        errors=errors,
    )


def _all_pass(entry: Mapping[str, Any]) -> bool:
    verification = entry.get("verification")
    return (
        isinstance(verification, list)
        and bool(verification)
        and all(isinstance(v, dict) and v.get("status") == "pass" for v in verification)
    )


def _present_reason(entry: Any, errors: list[dict[str, Any]]) -> str:
    if errors:
        return "validation_failed"
    if isinstance(entry, dict) and entry.get("human_judgment") is True:
        return "human_judgment"
    verification = entry.get("verification") if isinstance(entry, dict) else None
    if not isinstance(verification, list) or not verification:
        return "no_verification"
    return "verification_not_passing"


def _validate_entry(entry: Any, index: int, seen: set[str]) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    if not isinstance(entry, dict):
        return [
            {
                "index": index,
                "id": None,
                "code": "malformed_entry",
                "message": "coverage entry is not a mapping",
            }
        ]
    ident = entry.get("id") if isinstance(entry.get("id"), str) else None

    def push(code: str, message: str, fld: str | None = None) -> None:
        errors.append({"index": index, "id": ident, "code": code, "field": fld, "message": message})

    if not isinstance(entry.get("id"), str) or not entry["id"].strip():
        push("missing_id", "entry is missing a non-empty id", "id")
    elif entry["id"] in seen:
        push("duplicate_id", f'duplicate coverage id "{entry["id"]}"', "id")
    else:
        seen.add(entry["id"])
    if not isinstance(entry.get("description"), str) or not entry["description"].strip():
        push("missing_description", "entry is missing a non-empty description", "description")
    if "human_judgment" not in entry:
        push("missing_human_judgment", "entry is missing the required human_judgment flag", "human_judgment")
    elif not isinstance(entry["human_judgment"], bool):
        push("invalid_human_judgment", "human_judgment must be a boolean (true|false)", "human_judgment")
    if entry.get("human_judgment") is True and (
        not isinstance(entry.get("rationale"), str) or not entry["rationale"].strip()
    ):
        push("missing_rationale", "rationale is required when human_judgment is true", "rationale")
    verification = entry.get("verification")
    if verification is not None and not isinstance(verification, list):
        push("verification_not_list", "verification must be a list", "verification")
    elif isinstance(verification, list):
        for vi, item in enumerate(verification):
            if not isinstance(item, dict):
                push("malformed_entry", "verification item is not a mapping", f"verification[{vi}]")
                continue
            if item.get("kind") not in _KINDS:
                push(
                    "invalid_kind",
                    f"verification kind must be one of {', '.join(_KINDS)}",
                    f"verification[{vi}].kind",
                )
            if item.get("status") not in _STATUSES:
                push(
                    "invalid_status",
                    f"verification status must be one of {', '.join(_STATUSES)}",
                    f"verification[{vi}].status",
                )
            if not isinstance(item.get("ref"), str) or not item["ref"].strip():
                push(
                    "missing_ref", "verification entry is missing a non-empty ref", f"verification[{vi}].ref"
                )
    return errors


def _entry_view(entry: Any) -> dict[str, Any]:
    if not isinstance(entry, dict):
        return {"id": None, "description": None, "verification": [], "human_judgment": None}
    view: dict[str, Any] = {
        "id": entry.get("id") if isinstance(entry.get("id"), str) else None,
        "description": entry.get("description") if isinstance(entry.get("description"), str) else None,
        "verification": [
            {"kind": v.get("kind"), "ref": v.get("ref"), "status": v.get("status")}
            if isinstance(v, dict)
            else {"kind": None, "ref": None, "status": None}
            for v in (entry["verification"] if isinstance(entry.get("verification"), list) else [])
        ],
        "human_judgment": entry.get("human_judgment")
        if isinstance(entry.get("human_judgment"), bool)
        else None,
    }
    if isinstance(entry.get("requirement"), str):
        view["requirement"] = entry["requirement"]
    if isinstance(entry.get("rationale"), str):
        view["rationale"] = entry["rationale"]
    return view


# -- the graph ------------------------------------------------------------------------------------------
class UATInput(TypedDict, total=False):
    """Input of :func:`build_uat_graph`: the phase (a number, a :class:`PhaseRef` or a mapping); none lists the active sessions."""

    phase: PhaseRef | Mapping[str, Any] | str | None


class UATOutput(TypedDict, total=False):
    """Output of :func:`build_uat_graph`.

    ``status`` is ``complete`` (a clean session), ``partial`` (tests are outstanding: the session stops
    with the blockers), ``gap_plans_ready`` (issues diagnosed and fix plans verified),
    ``planning_inconclusive``, ``abandoned``, ``no_session`` or ``blocked``.
    """

    status: str
    uat_path: str | None
    issues: list[dict[str, Any]]
    plans: list[str]
    next_action: str
    blocked: BlockedInfo | None


class UATState(StageState, total=False):
    """State of the UAT graph."""

    phase_dir: str
    phase_number: str
    phase_name: str
    uat_path: str | None
    state_path: str
    roadmap_path: str
    mvp_mode: bool
    sessions: list[dict[str, Any]]
    summaries: list[str]
    summary_paths: list[str]
    coverage: list[dict[str, Any]]
    verify_pre_produced: list[str]
    tests: list[UATTest]
    index: int
    response: str
    classified: dict[str, Any]
    unsaved_passes: int
    deferred_count: int
    status: str
    issues: list[dict[str, Any]]
    plans: list[str]
    next_action: str
    gap_iteration: int
    gap_conflicts: int
    last_conflict_property: str | None
    planner_result: Any
    checker_result: Any
    guidance: str
    resolution: str
    escalate: bool
    structured_issues: str
    verification_status: str
    results: Annotated[dict[str, Any], merge_dicts]


@dataclass(frozen=True)
class UATOverrides:
    """Replaceable sub-flows of the UAT graph, each a compiled graph.

    ``diagnose`` takes ``{"phase", "uat_path"}`` (default: the diagnose graph); ``plan_gaps`` replaces the
    planner, checker and revision loop and takes ``{"phase", "mode": "gaps"}`` (for instance the plan graph
    in gaps mode); ``verify`` regenerates a stale or missing verification report (default: the verify graph).
    """

    diagnose: Pregel[Any, Any, Any, Any] | None = None
    plan_gaps: Pregel[Any, Any, Any, Any] | None = None
    verify: Pregel[Any, Any, Any, Any] | None = None


def _phase_ref(number: str, name: str, directory: str) -> PhaseRef:
    return PhaseRef(number=number, name=name, dir=directory)


def _uat_sessions_table(sessions: Sequence[Mapping[str, Any]]) -> str:
    rows = [
        "| # | Phase | Status | Current Test | Progress |",
        "|---|-------|--------|--------------|----------|",
    ]
    for i, s in enumerate(sessions, 1):
        rows.append(f"| {i} | {s['phase']} | {s['status']} | {s['current']} | {s['progress']} |")
    return "\n".join(rows)


async def _session_listing(tree: PlanningTree) -> list[dict[str, Any]]:
    sessions: list[dict[str, Any]] = []
    for path in sorted(await tree.workspace.glob(f"{tree.phases}/*/*-UAT.md")):
        text = await tree.read(path)
        if text is None:
            continue
        doc = parse_uat(text)
        if doc.status == "complete":
            continue
        counts = summary_counts(doc.tests)
        current = next((t for t in doc.tests if t.result == "pending"), None)
        sessions.append(
            {
                "path": path,
                "phase": path.split("/")[-2],
                "status": doc.status,
                "current": f"{current.number}. {current.name}" if current else "-",
                "progress": f"{counts['passed'] + counts['issues'] + counts['skipped']}/{counts['total']}",
            }
        )
    return sessions


async def active_sessions(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """With no phase given: list the active UAT sessions and ask which to resume (or which phase to start)."""
    if phase_number(state) is not None:
        return {}
    tree = tree_of(runtime)
    sessions = await _session_listing(tree)
    if not sessions:
        message = (
            "No active UAT sessions.\n\nProvide a phase number to start testing (e.g., /gsd:verify-work 4)"
        )
        return {
            "status": "no_session",
            "next_action": message,
            "blocked": BlockedInfo(hook="active_sessions", message=message),
        }
    question = runtime.context.prompts.question("core.uat.sessions").to_question(
        {"table": _uat_sessions_table(sessions)}, data={"sessions": sessions}, stage=STAGE
    )
    answer = await ask(question, runtime, state)
    text = answer.value.strip()
    if text.isdigit() and 1 <= int(text) <= len(sessions):
        return {"phase": sessions[int(text) - 1]["phase"].split("-", 1)[0], "sessions": sessions}
    return {"phase": text or None, "sessions": sessions}


async def uat_init(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Resolve the phase, its UAT file, MVP mode and the planning paths (the ``initialize`` step)."""
    tree = tree_of(runtime)
    number = phase_number(state)
    info = await find_phase(tree, number) if number else None
    if info is None or not info.found or not info.directory:
        message = f"Phase directory not found for phase {number}" if number else "no phase was given"
        return {
            "status": "blocked",
            "next_action": message,
            "blocked": BlockedInfo(hook="uat_init", message=message),
        }
    entries = await tree.files(info.directory)
    existing = resolve_uat_file(
        entries, phase_dir_name=info.directory.rsplit("/", 1)[-1], phase_token=info.phase_number
    )
    token = info.phase_number or number or ""
    uat_path = f"{info.directory}/{existing or f'{token}-UAT.md'}"
    mode: str | None = None
    roadmap_text = await tree.read_planning("ROADMAP.md")
    if roadmap_text:
        parsed = parse_roadmap(roadmap_text)
        found = parsed.phase(token) or parsed.phase(number or "")
        mode = found.mode if found else None
    return {
        "phase": _phase_ref(token, info.phase_name or "", info.directory),
        "phase_dir": info.directory,
        "phase_number": token,
        "phase_name": info.phase_name or "",
        "uat_path": uat_path,
        "state_path": tree.path("STATE.md"),
        "roadmap_path": tree.path("ROADMAP.md"),
        "mvp_mode": mode == "mvp",
        "index": 0,
        "unsaved_passes": 0,
    }


def _after_active(state: Mapping[str, Any]) -> str:
    if state.get("blocked") is not None:
        return "halt"
    return "uat_init"


async def _produced_names(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> list[str]:
    """The artefact names the active ``verify:pre`` steps declare to produce (``VERIFY_PRE_PRODUCED``)."""
    ctx = runtime.context
    config = await ctx.gsd_config()
    names: list[str] = []
    for hook in ctx.hooks.active("verify:pre", config):
        if isinstance(hook, Step):
            names.extend(n for n in hook.produces if n not in names)
    return names


async def session_route(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """After ``verify:pre``: record the artefact names its steps produce, then resume or start the session."""
    return {"verify_pre_produced": await _produced_names(state, runtime)}


async def _route_session(state: Mapping[str, Any]) -> str:
    from langgraph.runtime import get_runtime

    ctx = get_runtime(GSDContext).context
    if state.get("blocked") is not None:
        return "halt"
    path = state.get("uat_path")
    if path and await ctx.workspace.exists(str(path)):
        text = await ctx.workspace.read_text(str(path))
        if parse_tests(text):
            return "reconcile_gaps"
    return "find_summaries"


def _summary_paths(text: str) -> list[str]:
    meta = frontmatter_yaml(text)
    key_files = meta.get("key-files") or meta.get("key_files") or {}
    found: list[str] = []
    if isinstance(key_files, dict):
        for value in key_files.values():
            if isinstance(value, list):
                found.extend(str(v) for v in value)
    found.extend(re.findall(r"`([\w./-]+\.[A-Za-z]+|[\w./-]+/\*?)`", text))
    return found


async def find_summaries(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """List the SUMMARY files, reconcile their commit claims (#3968, #4670) and classify their coverage (#1602)."""
    tree = tree_of(runtime)
    directory = str(state["phase_dir"])
    names = [f for f in await tree.files(directory) if f.endswith("-SUMMARY.md")]
    if not names:
        message = f"No *-SUMMARY.md files in {directory}: there is nothing to test."
        return {
            "status": "blocked",
            "next_action": message,
            "blocked": BlockedInfo(hook="find_summaries", message=message),
        }
    ws = runtime.context.workspace
    paths: list[str] = []
    coverage: list[dict[str, Any]] = []
    for name in names:
        rel = f"{directory}/{name}"
        text = await tree.read(rel) or ""
        paths.extend(_summary_paths(text))
        meta = frontmatter_yaml(text)
        base = str(meta.get("plan_head_before") or "")
        after = str(meta.get("plan_head_after") or "")
        claimed = meta.get("commits")
        sha = re.compile(r"[0-9a-f]{7,40}")
        if not sha.fullmatch(base) or claimed is None:
            emit(
                runtime,
                "commit_claim_warning",
                stage=STAGE,
                message=f"{rel}: commits or plan_head_before is absent (legacy SUMMARY)",
            )
        elif sha.fullmatch(after):
            ancestor = (await ws.run(f"git merge-base --is-ancestor {after} HEAD")).exit_code == 0
            count = (await ws.run(f"git rev-list --count {base}..{after}")).stdout.strip()
            if not ancestor or count != str(claimed):
                message = (
                    f"commit_claim_mismatch: {rel} claims {claimed} commit(s), the plan's own window "
                    f"{base[:7]}..{after[:7]} holds {count or 'unknown'}"
                )
                return {
                    "status": "blocked",
                    "next_action": message,
                    "blocked": BlockedInfo(hook="find_summaries", message=message),
                }
        else:
            count = (await ws.run(f"git rev-list --count {base}..HEAD")).stdout.strip()
            emit(
                runtime,
                "commit_claim_warning",
                stage=STAGE,
                message=f"{rel}: no plan_head_after; measured {base[:7]}..HEAD = {count} (legacy)",
            )
        coverage.append(classify_coverage(text, rel).model_dump())
    return {"summaries": names, "summary_paths": paths, "coverage": coverage}


def _extract_system(state: Mapping[str, Any], runtime: Runtime[GSDContext], language: str | None) -> str:
    registry = runtime.context.prompts
    framing = (
        registry.text(MVP_FRAMING_KEY) if state.get("mvp_mode") and registry.has(MVP_FRAMING_KEY) else ""
    )
    parts = [
        registry.expand_includes(registry.text(WORKFLOW)).strip(),
        registry.render(EXTRACT_KEY, {"mvp_uat_framing": framing}).strip(),
    ]
    if language:
        directive = "core/references/response-language-directive"
        if registry.has(directive):
            parts.append(registry.text(directive).strip())
        parts.append(f"response_language: {language}")
    return "\n\n".join(parts) + "\n"


def _labelled(runtime: Runtime[GSDContext], blocks: Mapping[str, str]) -> str:
    intro = _glue(runtime, "inputs_intro")
    return intro + "\n\n" + "\n\n".join(f"## {label}\n{value}" for label, value in blocks.items())


async def extract_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    """The extraction role's task: the variables the original workflow computed in shell, labelled."""
    summaries = "\n".join(f"{state['phase_dir']}/{n}" for n in state.get("summaries") or [])
    language = await runtime.context.response_language()
    blocks = {
        "PHASE_DIR": str(state.get("phase_dir", "")),
        "MVP_MODE": "true" if state.get("mvp_mode") else "false",
        "SUMMARY files": summaries,
        "COVERAGE (the result of uat.classify-coverage for each SUMMARY)": json.dumps(
            state.get("coverage") or [], indent=2, ensure_ascii=False
        ),
        "VERIFY_PRE_PRODUCED": ", ".join(state.get("verify_pre_produced") or []),
    }
    if language:
        blocks["response_language"] = language
    return _labelled(runtime, blocks)


async def extract_tests(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """One agent run: the tests derived from the SUMMARY files (the ``extract_tests`` step)."""
    language = await runtime.context.response_language()
    result = await run_agent(
        AgentSpec(
            role=EXTRACT_KEY, result=TestList, tools=("Read", "Bash", "Grep", "Glob"), phase_type="verify"
        ),
        await extract_task(state, runtime),
        runtime,
        system_prompt=_extract_system(state, runtime, language),
        state=state,
        stage=STAGE,
        phase=str(state.get("phase_number") or ""),
    )
    if isinstance(result, TestList):
        tests = [UATTest(number=0, name=t.name.strip(), expected=t.expected.strip()) for t in result.tests]
    else:
        tests = []
        emit(runtime, "extract_failed", stage=STAGE, message=type(result).__name__)
    return {"tests": tests}


async def create_uat_file(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Create the UAT file with all its tests: the extracted ones, the cold-start test and the pre-resolved automated ones."""
    tree = tree_of(runtime)
    existing = await tree.read(str(state["uat_path"]))
    if existing and re.search(r"^result:", existing, re.M) and not parse_tests(existing):
        message = (
            f"{state['uat_path']} holds recorded results that could not be parsed as tests; "
            "it is never reset: repair or move it aside, then run verify-work again."
        )
        return {
            "status": "blocked",
            "next_action": message,
            "blocked": BlockedInfo(hook="create_uat_file", message=message),
        }
    derived: list[UATTest] = list(state.get("tests") or [])
    if not any(t.name.strip().lower() == COLD_START_NAME.lower() for t in derived) and cold_start_wanted(
        state.get("summary_paths") or []
    ):
        derived.insert(0, UATTest(number=0, name=COLD_START_NAME, expected=COLD_START_EXPECTED))
    automated: list[UATTest] = []
    for cov in state.get("coverage") or []:
        for entry in cov.get("auto_passed") or []:
            description = str(entry.get("description") or "")
            automated.append(
                UATTest(
                    number=0,
                    name=description,
                    expected=description,
                    result="pass",
                    extra={"source": "automated", "coverage_id": str(entry.get("id") or "")},
                )
            )
    seen: set[str] = set()
    ordered: list[UATTest] = []
    for test in [*derived, *automated]:
        key = test.name.strip().lower()
        if key in seen:
            continue  # a produced or repeated entry never rewrites the earlier one (deduplicated by name)
        seen.add(key)
        ordered.append(test.model_copy(update={"number": len(ordered) + 1}))
    if not ordered:
        message = "No testable deliverables were extracted from the SUMMARY files."
        return {
            "status": "blocked",
            "next_action": message,
            "blocked": BlockedInfo(hook="create_uat_file", message=message),
        }
    path = str(state["uat_path"])
    now = _now()
    sources = list(state.get("summaries") or [])
    text = create_uat_text(
        phase_label=str(state["phase_dir"]).rsplit("/", 1)[-1], sources=sources, tests=ordered, now=now
    )
    await tree.write(path, text)
    emit(runtime, "uat_created", stage=STAGE, message=path, tests=len(ordered))
    return {"tests": ordered, "index": 0}


async def _phase_files(tree: PlanningTree, directory: str) -> set[str]:
    return set(await tree.files(directory))


async def reconcile_gaps(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Resume: reconcile ``## Gaps`` against executed gap-closure plans (#1921), then load the tests from the file."""
    tree = tree_of(runtime)
    path = str(state["uat_path"])
    text = await tree.read(path) or ""
    directory = str(state["phase_dir"])
    files = await _phase_files(tree, directory)
    plans: dict[str, Mapping[str, Any]] = {}
    for name in sorted(f for f in files if f.endswith("-PLAN.md")):
        plans[name] = frontmatter_yaml(await tree.read(f"{directory}/{name}"))
    new_text, resolved, still_open = reconcile_gaps_text(
        text, plans, {f for f in files if f.endswith("-SUMMARY.md")}, _today()
    )
    if new_text != text:
        await tree.write(path, new_text)
    emit(
        runtime,
        "gaps_reconciled",
        stage=STAGE,
        message=f"Reconciled gap-closure state: {resolved} gap(s) resolved by executed plans, {still_open} still open.",
    )
    return {"tests": parse_tests(new_text), "index": 0}


async def resume_from_file(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Announce the resume; the first test with ``result: [pending]`` is the next to present (in memory only)."""
    tests = list(state.get("tests") or [])
    counts = summary_counts(tests)
    pending = next((t for t in tests if t.result == "pending"), None)
    if pending is not None:
        emit(
            runtime,
            "uat_resume",
            stage=STAGE,
            message=(
                f"Resuming: Phase {state.get('phase_number')} UAT\n"
                f"Progress: {counts['passed'] + counts['issues'] + counts['skipped']}/{counts['total']}\n"
                f"Issues found so far: {counts['issues']}\n\nContinuing from Test {pending.number}..."
            ),
        )
    return {"index": tests.index(pending) if pending is not None else len(tests)}


def _next_pending(state: Mapping[str, Any]) -> int | None:
    for i, test in enumerate(state.get("tests") or []):
        if test.result == "pending":
            return i
    return None


def route_tests(state: Mapping[str, Any]) -> str:
    """Present the next pending test, or complete the session when none remains."""
    if state.get("blocked") is not None:
        return "halt"
    return "present_test" if _next_pending(state) is not None else "complete_session"


def _present_question(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Question:
    index = _next_pending(state)
    assert index is not None
    test: UATTest = state["tests"][index]
    counts = summary_counts(state["tests"])
    return runtime.context.prompts.question("core.uat.test").to_question(
        {"number": test.number, "name": test.name, "expected": test.expected},
        data={"test": test.model_dump(), "progress": counts, "phase": state.get("phase_number")},
        phase=str(state.get("phase_number") or ""),
        stage=STAGE,
    )


def _present_then(
    state: Mapping[str, Any], questions: list[Question], answers: list[Answer]
) -> dict[str, Any]:
    answer = answers[0]
    return {
        "response": answer.text if answer.text is not None else answer.value,
        "index": _next_pending(state) or 0,
    }


present_test = ask_node(_present_question, then=_present_then)
"""Ask the current test's checkpoint: one question per test."""


@cache
def _classifier_prompt_key() -> str:
    return RESPONSE_KEY


async def classify_response(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Classify the response by the rules of ``process-response.md`` (a typed call; exact tokens need none)."""
    response = str(state.get("response") or "")
    token = response.strip().lower()
    if token in PASS_WORDS:
        return {"classified": ResponseClass(kind="pass").model_dump()}
    if token in SKIP_WORDS:
        return {"classified": ResponseClass(kind="skipped", reason="").model_dump()}
    ctx = runtime.context
    registry = ctx.prompts
    test: UATTest = state["tests"][int(state.get("index", 0))]
    system = (
        registry.expand_includes(registry.text(WORKFLOW)).strip()
        + "\n\n"
        + registry.text(RESPONSE_KEY).strip()
    )
    task = (
        _labelled(
            runtime,
            {"Test": f"{test.number}. {test.name}", "Expected": test.expected, "Response": response},
        )
        + "\n\n"
        + _glue(runtime, "classify_task")
    )
    role = "verify-work:classify"
    model = ctx.models.for_role(role, max_output_tokens=ctx.limits.max_output_tokens)
    chain: Any = model.with_structured_output(ResponseClass)
    fallbacks = ctx.models.fallbacks_for(role, max_output_tokens=ctx.limits.max_output_tokens)
    if fallbacks:
        chain = chain.with_fallbacks([fb.with_structured_output(ResponseClass) for fb in fallbacks])
    result = await chain.ainvoke(
        [SystemMessage(content=system), HumanMessage(content=task)],
        {
            "run_name": f"gsd:{role}",
            "tags": ["gsd", role],
            "metadata": {
                "gsd_role": role,
                "gsd_stage": STAGE,
                "gsd_phase": str(state.get("phase_number") or ""),
            },
        },
    )
    if not isinstance(result, ResponseClass):
        result = ResponseClass.model_validate(result)
    return {"classified": result.model_dump()}


def _gap_id(state: Mapping[str, Any], test: UATTest) -> str:
    return f"G-{state.get('phase_number')}-{test.number}"


async def record_response(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Record the classified response; write the file on an issue, every fifth pass and at completion (``update_rules``)."""
    tests: list[UATTest] = list(state["tests"])
    index = int(state.get("index", 0))
    test = tests[index]
    cls = ResponseClass.model_validate(state.get("classified") or {"kind": "pass"})
    response = str(state.get("response") or "")
    gap: dict[str, Any] | None = None
    deferred: dict[str, Any] | None = None
    if cls.kind == "pass":
        test = test.model_copy(update={"result": "pass"})
    elif cls.kind == "skipped":
        test = test.model_copy(update={"result": "skipped", "reason": cls.reason or None})
    elif cls.kind == "blocked":
        test = test.model_copy(
            update={"result": "blocked", "blocked_by": cls.blocked_by or "other", "reason": response}
        )
    elif cls.kind == "deferred":
        test = test.model_copy(update={"result": "skipped", "reason": f"Deferred follow-up: {response}"})
        deferred = {"test": test.number, "idea": response, "deferred_at": _today()}
    else:
        severity = cls.severity or infer_severity(response)
        test = test.model_copy(update={"result": "issue", "reported": response, "severity": severity})
        gap = {
            "gap_id": _gap_id(state, test),
            "truth": test.expected,
            "status": "failed",
            "reason": f"User reported: {response}",
            "severity": severity,
            "test": test.number,
            "artifacts": [],
            "missing": [],
        }
    tests[index] = test
    passes = int(state.get("unsaved_passes", 0)) + (1 if cls.kind == "pass" else 0)
    flush = cls.kind in ("issue", "deferred") or passes >= CHECKPOINT_EVERY
    if flush:
        tree = tree_of(runtime)
        path = str(state["uat_path"])
        text = await tree.read(path) or ""
        text = apply_results(text, tests)
        if gap is not None:
            text = append_gap(text, gap)
        if deferred is not None:
            text = append_deferred(text, deferred)
        nxt = next((t for t in tests if t.result == "pending"), None)
        text = set_section(text, "Current Test", current_test_body(nxt))
        text = recompute_summary(text)
        text = set_field(text, "updated", _now())
        await tree.write(path, text)
        passes = 0
    nxt_index = next((i for i, t in enumerate(tests) if t.result == "pending"), len(tests))
    return {"tests": tests, "index": nxt_index, "unsaved_passes": passes, "response": ""}


def count_outstanding(tests: Sequence[UATTest]) -> int:
    """Tests still pending, blocked, or skipped without a reason (what makes a session ``partial``)."""
    return sum(
        1 for t in tests if t.result in ("pending", "blocked") or (t.result == "skipped" and not t.reason)
    )


async def complete_session(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Count the results, write the final state (the ``uat.complete-session`` verb) and commit when it changed anything."""
    tree = tree_of(runtime)
    path = str(state["uat_path"])
    tests: list[UATTest] = list(state.get("tests") or [])
    text = await tree.read(path) or ""
    new = apply_results(text, tests)
    outstanding = count_outstanding(tests)
    status = "partial" if outstanding else "complete"
    new = set_field(new, "status", status)
    new = set_section(new, "Current Test", current_test_body(None, outstanding))
    new = recompute_summary(new)
    directory = str(state["phase_dir"])
    files = await _phase_files(tree, directory)
    gaps = parse_gaps(new)
    unresolved = unresolved_issues(tests, gaps, files)
    update: dict[str, Any] = {
        "issues": [t.model_dump() for t in unresolved],
        "deferred_count": len(parse_deferred(new)),
        "status": status,
    }
    if new != text:
        new = set_field(new, "updated", _now())
        await tree.write(path, new)
        counts = summary_counts(tests)
        await commit_paths(
            runtime,
            f"test({state.get('phase_number')}): complete UAT - {counts['passed']} passed, {counts['issues']} issues",
            [path],
            stage=STAGE,
        )
        emit(runtime, "uat_complete", stage=STAGE, message=path, changed=True)
    else:
        emit(
            runtime,
            "uat_complete",
            stage=STAGE,
            message="the session was already complete; nothing was written",
            changed=False,
        )
    return update


def _deferred_question(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Any:
    if not state.get("deferred_count"):
        return []
    return runtime.context.prompts.question("core.uat.deferred").to_question(
        {"count": state["deferred_count"], "phase_num": state.get("phase_number", "")}, stage=STAGE
    )


async def _promote(
    state: Mapping[str, Any], questions: list[Question], answers: list[Answer]
) -> dict[str, Any]:
    return {
        "results": {
            "promote_deferred": bool(answers) and answers[0].chose("Promote to ROADMAP.md 999.x backlog")
        }
    }


async def deferred_followups(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Offer to promote the deferred follow-ups to the roadmap backlog (#4546); [K] keeps them in the UAT file."""
    node = ask_node(_deferred_question, then=_promote)
    out: dict[str, Any] = await node(state, runtime)
    if not (out.get("results") or {}).get("promote_deferred"):
        return out
    tree = tree_of(runtime)
    text = await tree.read(str(state["uat_path"])) or ""
    items = parse_deferred(text)
    roadmap_path = tree.path("ROADMAP.md")
    roadmap = await tree.read(roadmap_path) or "## Backlog\n"
    used = {int(n) for n in re.findall(r"^###+ Phase 999\.(\d+)", roadmap, re.M)}
    if "## Backlog" not in roadmap:
        roadmap = roadmap.rstrip("\n") + "\n\n## Backlog\n"
    entries = []
    number = 0
    phase_num = state.get("phase_number")
    for item in items:
        number = next(n for n in range(max(number, 0) + 1, 10_000) if n not in used)
        used.add(number)
        idea = re.sub(r"\s+", " ", str(item.get("idea", ""))).strip()
        entries.append(
            f"### Phase 999.{number}: Follow-up — Phase {phase_num} deferred UAT follow-up: Test {item.get('test')} (BACKLOG)\n\n"
            f"**Goal:** Resolve the UAT checkpoint deferred during Phase {phase_num} verification\n"
            f"**Source phase:** {phase_num}\n"
            f"**Deferred at:** {_today()} during /gsd:verify-work {phase_num} session completion\n"
            f"**Follow-ups:**\n- [ ] Test {item.get('test')}: {idea} (deferred {item.get('deferred_at')})\n"
        )
    await tree.write(roadmap_path, roadmap.rstrip("\n") + "\n\n" + "\n".join(entries))
    await commit_paths(
        runtime, f"docs: defer Phase {phase_num} UAT follow-ups to backlog", [roadmap_path], stage=STAGE
    )
    return out


def route_after_summary(state: Mapping[str, Any]) -> str:
    """Unresolved issues go to the gap-closure sub-flow; a clean session goes on to ``verify:post``."""
    return "diagnose_issues" if state.get("issues") else "verify_post_entry"


async def verify_post_entry(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Entry of the clean-session tail: hook steps whose artefact already exists are not run again (``--after-fingerprint``)."""
    return {}


def _hook_registry_without_done(hooks: HookRegistry, config: Any, files: set[str]) -> HookRegistry:
    """The registry with the ``verify:post`` steps removed whose declared artefacts exist in the phase directory (#5105)."""
    kept: list[tuple[str, Any]] = []
    for point, hook in hooks.entries():
        if (
            point == "verify:post"
            and isinstance(hook, Step)
            and hook.produces
            and all(any(f.endswith(name) for f in files) for name in hook.produces)
        ):
            continue
        kept.append((point, hook))
    return HookRegistry(kept)


async def security_enforcement(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """After ``verify:post``: when the security step is enabled, SECURITY.md must exist and carry no open threat."""
    ctx = runtime.context
    config = await ctx.gsd_config()
    enabled = any(
        isinstance(h, Step) and h.capability == "security" and h.when(config)
        for h in ctx.hooks.at("verify:post")
    )
    if not enabled:
        return {}
    tree = tree_of(runtime)
    directory = str(state["phase_dir"])
    name = next((f for f in await tree.files(directory) if f.endswith("-SECURITY.md")), None)
    phase = state.get("phase_number")
    if name is None:
        message = _glue(runtime, "security_missing").format(phase=phase)
        return {
            "status": "blocked",
            "next_action": message,
            "blocked": BlockedInfo(hook="security", message=message),
        }
    meta = frontmatter_yaml(await tree.read(f"{directory}/{name}"))
    try:
        open_threats = int(meta.get("threats_open") or 0)
    except (TypeError, ValueError):
        open_threats = 0
    if open_threats > 0:
        message = _glue(runtime, "security_threats_open").format(threats_open=open_threats, phase=phase)
        return {
            "status": "blocked",
            "next_action": message,
            "blocked": BlockedInfo(hook="security", message=message),
        }
    return {}


def uat_precheck(
    tests: Sequence[UATTest], gaps: Sequence[Mapping[str, Any]], files: set[str]
) -> tuple[bool, list[str]]:
    """``phase uat-passed --uat-only``: at least one check passed, none pending, blocked, failed, or skipped without a reason."""
    blockers: list[str] = []
    for test in tests:
        if test.result == "pending":
            blockers.append(f"test {test.number} ({test.name}) is pending")
        elif test.result == "blocked":
            blockers.append(f"test {test.number} ({test.name}) is blocked")
        elif test.result == "skipped" and not test.reason:
            blockers.append(f"test {test.number} ({test.name}) was skipped without a reason")
    blockers.extend(
        f"test {t.number} ({t.name}) is an unresolved issue" for t in unresolved_issues(tests, gaps, files)
    )
    if not any(t.result == "pass" for t in tests):
        blockers.append("no UAT check passed")
    return (not blockers), blockers


def build_canonicalise_node(
    verify_override: Any = None,
) -> Callable[[Mapping[str, Any], Runtime[GSDContext]], Awaitable[dict[str, Any]]]:
    """The completion node; ``verify_override`` replaces the verify graph that regenerates a stale report."""

    async def canonicalise_report(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
        return await _canonicalise(state, runtime, verify_override)

    return canonicalise_report


async def _canonicalise(
    state: Mapping[str, Any], runtime: Runtime[GSDContext], verify_override: Any
) -> dict[str, Any]:
    """A report waiting only on human UAT becomes ``passed`` when this session's UAT predicate passes (#4663).

    A stale report, or a missing one on a fully executed phase, is regenerated by the verify graph first
    (the owner's one verification action).  The shared completion predicate then decides whether the phase
    may advance; when it does not, the graph stops with the blockers and the owner's next command.
    """
    tree = tree_of(runtime)
    directory = str(state["phase_dir"])
    number = str(state.get("phase_number") or "")
    tests: list[UATTest] = list(state.get("tests") or [])
    text = await tree.read(str(state["uat_path"])) or ""
    gaps = parse_gaps(text)
    files = await _phase_files(tree, directory)
    try:
        read = await read_verification_status(tree, directory, phase_number=number)
    except VerificationStatusError as error:
        return _stop(str(error))
    if read.status == "human_needed" and read.file:
        passed, blockers = uat_precheck(tests, gaps, files)
        if passed:
            report = await tree.read(read.file) or ""
            await tree.write(read.file, set_field(report, "status", "passed"))
            read = await read_verification_status(tree, directory, phase_number=number)
        else:
            emit(
                runtime,
                "not_canonicalised",
                stage=STAGE,
                message=f"NOT canonicalizing: {len(blockers)} UAT row(s) blocked or not passing; verification stays human_needed.",
                blockers=blockers,
            )
    plans = [f for f in files if f.endswith("-PLAN.md")]
    summaries = {f for f in files if f.endswith("-SUMMARY.md")}
    implementation_complete = bool(plans) and all(
        p.replace("-PLAN.md", "-SUMMARY.md") in summaries for p in plans
    )
    if read.route == "execute-phase" and (
        read.status == "stale" or (read.status == "missing" and implementation_complete)
    ):
        out = await _regenerate(state, runtime, verify_override)
        if out.get("blocked") is not None:
            return _stop(str(out["blocked"].message))
        try:
            read = await read_verification_status(tree, directory, phase_number=number)
        except VerificationStatusError as error:
            return _stop(str(error))
    blockers = _completion_blockers(tests, gaps, files, read.status)
    if blockers:
        message = (
            "All UAT tests passed, but phase advancement is blocked until canonical verification passes.\n\n"
            "Blocking completion:\n"
            + "\n".join(f"- {b}" for b in blockers)
            + (
                f"\n\n- `{read.next_command}` — the verification owner's next command"
                if read.next_command
                else ""
            )
            + f"\n- `/gsd:verify-work {number}` — resume UAT if blockers remain"
        )
        return {
            **_stop(message, keep_status=state.get("status") == "partial"),
            "verification_status": read.status or "invalid",
        }
    return {"verification_status": read.status or ""}


def _completion_blockers(
    tests: Sequence[UATTest], gaps: Sequence[Mapping[str, Any]], files: set[str], verification: str | None
) -> list[str]:
    _, blockers = uat_precheck(tests, gaps, files)
    if verification != "passed":
        blockers.append(f"verification status is {verification or 'unreadable'}, not passed")
    return blockers


def _stop(message: str, *, keep_status: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {"next_action": message, "blocked": BlockedInfo(hook="completion", message=message)}
    if not keep_status:
        out["status"] = "blocked"
    return out


async def _regenerate(
    state: Mapping[str, Any], runtime: Runtime[GSDContext], override: Any
) -> Mapping[str, Any]:
    from gsd_langgraph.core.verify import build_verify_graph

    graph: Any = override or build_verify_graph()
    out = await graph.ainvoke({"phase": state.get("phase")}, context=runtime.context)
    return out if isinstance(out, Mapping) else {}


async def _open_items(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> list[str]:
    """The open artefacts of this phase: UAT files not complete, a report with gaps or human items, open questions."""
    tree = tree_of(runtime)
    directory = str(state["phase_dir"])
    items: list[str] = []
    for name in sorted(await tree.files(directory)):
        path = f"{directory}/{name}"
        if name.endswith("-UAT.md") and path != state.get("uat_path"):
            meta = frontmatter_yaml(await tree.read(path))
            if str(meta.get("status", "")) != "complete":
                items.append(f"UAT {meta.get('status', 'unknown')}: {path}")
        elif name.endswith("-VERIFICATION.md"):
            status = str(frontmatter_yaml(await tree.read(path)).get("status", ""))
            if status in ("gaps_found", "human_needed"):
                items.append(f"VERIFICATION {status}: {path}")
        elif name.endswith("-CONTEXT.md"):
            questions = frontmatter_yaml(await tree.read(path)).get("open_questions")
            if questions:
                shown = re.sub(r"[^\x20-\x7e]", "", str(questions))[:200]
                items.append(f"CONTEXT open questions: {path}: {shown}")
    return items


async def scan_artifacts(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """Surface the open items of the current phase before it is marked verified; a person confirms."""
    items = await _open_items(state, runtime)
    if not items:
        return {}
    question = runtime.context.prompts.question("core.uat.artifact_check").to_question(
        {"phase": state.get("phase_number", ""), "items": "\n".join(f"- {i}" for i in items)},
        data={"items": items},
        stage=STAGE,
    )
    answer = await ask(question, runtime, state)
    if answer.chose("Stop"):
        message = "The open items are unresolved; resolve them and re-run verify-work."
        return {
            "status": "blocked",
            "next_action": message,
            "blocked": BlockedInfo(hook="scan_artifacts", message=message),
        }
    report_name = next(
        (f for f in await tree_of(runtime).files(str(state["phase_dir"])) if f.endswith("-VERIFICATION.md")),
        None,
    )
    if report_name:
        path = f"{state['phase_dir']}/{report_name}"
        tree = tree_of(runtime)
        text = await tree.read(path) or ""
        if "## Acknowledged Gaps" not in text:
            text = (
                text.rstrip("\n") + "\n\n## Acknowledged Gaps\n\n" + "\n".join(f"- {i}" for i in items) + "\n"
            )
            await tree.write(path, text)
    return {}


# -- the gap-closure sub-flow -------------------------------------------------------------------------------
def build_diagnose_node(
    override: Any = None,
) -> Callable[[Mapping[str, Any], Runtime[GSDContext]], Awaitable[dict[str, Any]]]:
    """The node that diagnoses root causes with no question to the person: the diagnose graph (or ``override``) run as a subgraph."""

    async def diagnose_issues(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
        from gsd_langgraph.core.debug import build_diagnose_graph

        graph: Any = override or build_diagnose_graph()
        emit(
            runtime,
            "diagnosing",
            stage=STAGE,
            message=f"{len(state.get('issues') or [])} issues found. Diagnosing root causes...",
        )
        out = await graph.ainvoke(
            {"phase": state.get("phase"), "uat_path": state.get("uat_path")}, context=runtime.context
        )
        return {"results": {"diagnosis": dict(out) if isinstance(out, Mapping) else {}}}

    return diagnose_issues


diagnose_issues = build_diagnose_node()
"""The diagnosis node of the default graph."""


def build_plan_gaps_node(
    graph: Any,
) -> Callable[[Mapping[str, Any], Runtime[GSDContext]], Awaitable[dict[str, Any]]]:
    """The node of a substituted gap-planning sub-flow (``UATOverrides.plan_gaps``)."""

    async def plan_gaps_override(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
        out = await graph.ainvoke({"phase": state.get("phase"), "mode": "gaps"}, context=runtime.context)
        return {"results": {"plan_gaps": dict(out) if isinstance(out, Mapping) else {}}}

    return plan_gaps_override


async def _gap_plans(tree: PlanningTree, directory: str) -> list[str]:
    plans: list[str] = []
    for name in sorted(f for f in await tree.files(directory) if f.endswith("-PLAN.md")):
        if frontmatter_yaml(await tree.read(f"{directory}/{name}")).get("gap_closure") is True:
            plans.append(f"{directory}/{name}")
    return plans


def _planner_values(state: Mapping[str, Any]) -> dict[str, str]:
    return {
        "phase_number": str(state.get("phase_number", "")),
        "phase_dir": str(state.get("phase_dir", "")),
        "phase_num": str(state.get("phase_number", "")),
        "state_path": str(state.get("state_path", "")),
        "roadmap_path": str(state.get("roadmap_path", "")),
        "agent_skills_planner": "",
        "agent_skills_checker": "",
    }


async def _planner_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    return runtime.context.prompts.render(GAP_PLANNER_KEY, _planner_values(state))


def _structured_issues(issues: Sequence[Issue]) -> str:
    return yaml.safe_dump(
        [i.model_dump(exclude_none=True) for i in issues], sort_keys=False, allow_unicode=True, width=10_000
    ).rstrip("\n")


async def _revision_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    registry = runtime.context.prompts
    values = _planner_values(state)
    issues = str(state.get("structured_issues") or "")
    if state.get("guidance"):
        issues += f"\n\n**User guidance:** {state['guidance']}"
    if state.get("resolution"):
        issues += f"\n\n**Conflict resolution chosen by the user:** {state['resolution']}"
    values["structured_issues"] = issues
    values["revision_contract"] = registry.text(REVISION_CONTRACT_KEY).strip()
    return registry.render(GAP_REVISION_KEY, values)


async def _checker_task(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    return runtime.context.prompts.render(GAP_CHECKER_KEY, _planner_values(state))


PLANNER_SPEC = AgentSpec(
    role="core/agents/gsd-planner", result=GapPlannerResult, into="planner", phase_type="plan"
)
CHECKER_SPEC = AgentSpec(role="core/agents/gsd-plan-checker", result=GapCheckerResult, phase_type="plan")


def _store_planner(state: Mapping[str, Any], result: Any) -> dict[str, Any]:
    return {"planner_result": result}


def _store_checker(state: Mapping[str, Any], result: Any) -> dict[str, Any]:
    return {"checker_result": result}


plan_gap_closure_node = agent_node(PLANNER_SPEC, _planner_task, stage=STAGE, update=_store_planner)
verify_gap_plans_node = agent_node(CHECKER_SPEC, _checker_task, stage=STAGE, update=_store_checker)
revise_gap_plans_node = agent_node(PLANNER_SPEC, _revision_task, stage=STAGE, update=_store_planner)


async def plan_gap_closure(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Any:
    """Spawn gsd-planner in ``--gaps`` mode against the UAT with its diagnoses (initialises the loop)."""
    emit(runtime, "planning_fixes", stage=STAGE, message="GSD ► PLANNING FIXES")
    out = await plan_gap_closure_node(state, runtime)
    return {
        **out,
        "gap_iteration": 1,
        "gap_conflicts": 0,
        "last_conflict_property": None,
        "guidance": "",
        "resolution": "",
    }


async def verify_gap_plans(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Any:
    """Spawn gsd-plan-checker against the fix plans (``iteration_count`` starts at 1)."""
    emit(runtime, "verifying_fix_plans", stage=STAGE, message="GSD ► VERIFYING FIX PLANS")
    return await verify_gap_plans_node(state, runtime)


async def revise_gap_plans(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Any:
    """Spawn gsd-planner with the revision context: targeted updates, not a replan."""
    return await revise_gap_plans_node(state, runtime)


async def route_planner(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """After the first planner run: PLANNING COMPLETE goes to the checker; INCONCLUSIVE reports and stops."""
    result = state.get("planner_result")
    if isinstance(result, PlanningComplete):
        return {}
    if isinstance(result, PlanningInconclusive):
        message = (
            "PLANNING INCONCLUSIVE: "
            + (result.body or "the planner could not write the fix plans")
            + "\nManual intervention is needed."
        )
        return {"status": "planning_inconclusive", "next_action": message}
    # A limit, a missing marker or plain text: look at the files on disk, as upstream does for an empty return.
    plans = await _gap_plans(tree_of(runtime), str(state["phase_dir"]))
    if plans:
        return {}
    message = "The planner returned no result and wrote no gap-closure plan; manual intervention is needed."
    return {"status": "planning_inconclusive", "next_action": message}


def _after_planner(state: Mapping[str, Any]) -> str:
    return END if state.get("status") == "planning_inconclusive" else "verify_gap_plans"


async def route_checker(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """After the checker: pass, or INFO only, goes to ``present_ready``; BLOCKER and WARNING entries go to the loop."""
    result = state.get("checker_result")
    if not isinstance(result, VerificationPassed | IssuesFound):
        # No checker verdict (a limit, plain text): fail closed, as a missing severity does.
        issue = Issue(severity="blocker", description="the checker returned no verdict")
        return {"structured_issues": _structured_issues([issue])}
    entries = blocking_issues(result)
    for issue in result.issues:
        if issue.severity == "info":
            emit(
                runtime,
                "advisory",
                stage=STAGE,
                message=f"ℹ advisory — {issue.dimension}: {issue.description}",
            )
    if not entries:
        return {"structured_issues": ""}
    return {"structured_issues": _structured_issues(entries)}


def _after_checker(state: Mapping[str, Any]) -> str:
    return "revision_gate" if state.get("structured_issues") else "present_ready"


def _issues_count(state: Mapping[str, Any]) -> int:
    return sum(1 for ln in str(state.get("structured_issues") or "").splitlines() if ln.startswith("- "))


def _max_iterations_question(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Any:
    if state.get("gap_iteration", 1) < MAX_REVISIONS and not state.get("escalate"):
        return []
    return runtime.context.prompts.question("core.uat.max_iterations").to_question(
        {"count": _issues_count(state), "issues": state.get("structured_issues", "")},
        data={"issues": state.get("structured_issues", "")},
        stage=STAGE,
    )


def _max_iterations_then(
    state: Mapping[str, Any], questions: list[Question], answers: list[Answer]
) -> dict[str, Any]:
    if not answers:
        emit_note = "Sending back to planner for revision..."
        return {"results": {"note": emit_note}, "escalate": False}
    answer = answers[0]
    if answer.chose("Force proceed"):
        return {"results": {"forced": True}, "escalate": False}
    if answer.chose("Abandon"):
        return {
            "status": "abandoned",
            "next_action": "Abandoned: run /gsd:plan-phase manually.",
            "escalate": False,
        }
    guidance = answer.text or ""
    return {
        "guidance": guidance,
        "gap_iteration": 1,
        "gap_conflicts": 0,
        "last_conflict_property": None,
        "escalate": False,
    }


revision_gate_node = ask_node(_max_iterations_question, then=_max_iterations_then)


async def revision_gate(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Any:
    """``revision_loop``: below the bound, send back to the planner; at the bound, ask Force proceed / guidance / Abandon."""
    if state.get("gap_iteration", 1) < MAX_REVISIONS and not state.get("escalate"):
        emit(
            runtime,
            "revision",
            stage=STAGE,
            message=f"Sending back to planner for revision... (iteration {state.get('gap_iteration', 1)}/{MAX_REVISIONS})",
        )
        return {}
    emit(
        runtime,
        "max_iterations",
        stage=STAGE,
        message=f"Max iterations reached. {_issues_count(state)} issues remain.",
    )
    return await revision_gate_node(state, runtime)


def _after_gate(state: Mapping[str, Any]) -> str:
    if state.get("status") == "abandoned":
        return END
    if (state.get("results") or {}).get("forced"):
        return "present_ready"
    return "revise_gap_plans"


def _conflict_question(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Any:
    result = state.get("planner_result")
    if not isinstance(result, RevisionConflict) or state.get("escalate"):
        return []
    text = result.body or result.required_property
    if result.alternatives:
        text += "\n\nAlternatives:\n" + "\n".join(f"- {a}" for a in result.alternatives)
    return runtime.context.prompts.question("core.uat.revision_conflict").to_question(
        {"conflict": text},
        data={"required_property": result.required_property, "alternatives": result.alternatives},
        stage=STAGE,
    )


def _conflict_then(
    state: Mapping[str, Any], questions: list[Question], answers: list[Answer]
) -> dict[str, Any]:
    if not answers:
        return {}
    answer = answers[0]
    return {"resolution": f"{answer.value}" + (f": {answer.text}" if answer.text and answer.choice else "")}


conflict_node = ask_node(_conflict_question, then=_conflict_then)


async def after_revision(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> Any:
    """After a revision: a ``REVISION_CONFLICT`` spends no iteration and never reaches the checker.

    The conflict is put to the person (adopt an alternative, override the constraint, amend it) and the
    planner is re-spawned with the resolution, whose return is then evaluated from the top.  A conflict
    naming the same ``required_property`` twice in a row, or the third conflict whatever it names, is a
    stall and goes to the max-iteration escalation.  Any other return increments the iteration.
    """
    result = state.get("planner_result")
    if not isinstance(result, RevisionConflict):
        return {
            "gap_iteration": int(state.get("gap_iteration", 1)) + 1,
            "gap_conflicts": 0,
            "last_conflict_property": None,
            "resolution": "",
        }
    conflicts = int(state.get("gap_conflicts", 0)) + 1
    same = state.get("last_conflict_property") == result.required_property and bool(result.required_property)
    update: dict[str, Any] = {"gap_conflicts": conflicts, "last_conflict_property": result.required_property}
    if same or conflicts >= 3:
        update["escalate"] = True
        return update
    asked: dict[str, Any] = await conflict_node({**state, **update}, runtime)
    return {**update, **asked}


def _after_revision(state: Mapping[str, Any]) -> str:
    result = state.get("planner_result")
    if isinstance(result, RevisionConflict):
        return "revision_gate" if state.get("escalate") else "revise_gap_plans"
    return "verify_gap_plans"


async def present_ready(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The FIXES READY report: gap, root cause and fix plan (a progress event); ends the session as ``gap_plans_ready``."""
    tree = tree_of(runtime)
    directory = str(state["phase_dir"])
    gaps = parse_gaps(await tree.read(str(state["uat_path"])) or "")
    plans = await _gap_plans(tree, directory)
    ids: dict[str, str] = {}
    for plan in plans:
        for gid in frontmatter_yaml(await tree.read(plan)).get("gap_ids") or []:
            ids[str(gid)] = plan.rsplit("/", 1)[-1].replace("-PLAN.md", "")
    rows = [
        f"| {g.get('truth', '')} | {g.get('root_cause', '')} | {ids.get(str(g.get('gap_id', '')), '')} |"
        for g in gaps
        if str(g.get("status", "")).lower() != "resolved"
    ]
    table = "| Gap | Root Cause | Fix Plan |\n|-----|------------|----------|\n" + "\n".join(rows)
    emit(
        runtime,
        "fixes_ready",
        stage=STAGE,
        message=(
            f"GSD ► FIXES READY ✓\n\n**Phase {state.get('phase_number')}: {state.get('phase_name', '')}** — "
            f"{len(rows)} gap(s) diagnosed, {len(plans)} fix plan(s) created\n\n{table}\n\n"
            f"Plans verified and ready for execution: /gsd:execute-phase {state.get('phase_number')} --gaps-only"
        ),
    )
    return {
        "status": "gap_plans_ready",
        "plans": plans,
        "next_action": f"/gsd:execute-phase {state.get('phase_number')} --gaps-only",
    }


async def halt(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The exit of a stopped session (blocked by a gate, a hook or a missing input)."""
    blocked = state.get("blocked")
    update: dict[str, Any] = {}
    if not state.get("status"):
        update["status"] = "blocked"
    if not state.get("next_action") and isinstance(blocked, BlockedInfo):
        update["next_action"] = blocked.message
    emit(
        runtime,
        "uat_blocked",
        stage=STAGE,
        message=blocked.message if isinstance(blocked, BlockedInfo) else "",
    )
    return update


def _after_post(state: Mapping[str, Any]) -> str:
    return "halt" if state.get("blocked") is not None else "canonicalise_report"


def _after_canonical(state: Mapping[str, Any]) -> str:
    return "halt" if state.get("blocked") is not None else "scan_artifacts"


def _after_scan(state: Mapping[str, Any]) -> str:
    return "halt" if state.get("blocked") is not None else END


def build_uat_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    overrides: UATOverrides | None = None,
    name: str = "gsd_uat",
) -> CompiledStateGraph[UATState, GSDContext, UATInput, UATOutput]:
    """Build the UAT graph (``verify-work``); see the module docstring for its nodes.

    ``checkpointer`` follows LangGraph's semantics (``None`` inherits the parent's when mounted);
    ``store`` is passed to ``compile``; ``overrides`` replaces the diagnosis, the gap planning or the
    regeneration of a stale report with a compiled graph of the caller's.
    """
    ov = overrides or UATOverrides()
    builder: StateGraph[UATState, GSDContext, UATInput, UATOutput] = StateGraph(
        UATState, context_schema=GSDContext, input_schema=UATInput, output_schema=UATOutput
    )
    nodes: Any = builder  # LangGraph's add_node overloads do not accept nodes typed on a Mapping state
    model_retry = RetryPolicy(max_attempts=3, retry_on=transient_model_error)

    sessions_node: Any = active_sessions
    nodes.add_node("active_sessions", sessions_node)
    builder.add_conditional_edges("active_sessions", _after_active, ["uat_init", "halt"])
    add_code_node(builder, "uat_init", uat_init)
    add_point(builder, "verify:pre", stage=STAGE, source="uat_init", next_node="session_route", paths=_paths)
    add_code_node(builder, "session_route", session_route)
    builder.add_conditional_edges(
        "session_route", _route_session, ["reconcile_gaps", "find_summaries", "halt"]
    )
    add_code_node(builder, "find_summaries", find_summaries)
    builder.add_conditional_edges(
        "find_summaries", _after_init_blocked("extract_tests"), ["extract_tests", "halt"]
    )
    add_agent_node(builder, "extract_tests", extract_tests)
    add_code_node(builder, "create_uat_file", create_uat_file)
    builder.add_edge("extract_tests", "create_uat_file")
    builder.add_conditional_edges(
        "create_uat_file", route_tests, ["present_test", "complete_session", "halt"]
    )
    add_code_node(builder, "reconcile_gaps", reconcile_gaps)
    add_code_node(builder, "resume_from_file", resume_from_file)
    builder.add_edge("reconcile_gaps", "resume_from_file")
    builder.add_conditional_edges(
        "resume_from_file", route_tests, ["present_test", "complete_session", "halt"]
    )
    ask_test: Any = present_test
    nodes.add_node("present_test", ask_test)
    builder.add_edge("present_test", "classify_response")
    classify_node: Any = classify_response
    nodes.add_node("classify_response", classify_node, retry_policy=model_retry)
    builder.add_edge("classify_response", "record_response")
    add_code_node(builder, "record_response", record_response)
    builder.add_conditional_edges(
        "record_response", route_tests, ["present_test", "complete_session", "halt"]
    )
    add_code_node(builder, "complete_session", complete_session)
    builder.add_edge("complete_session", "deferred_followups")
    nodes.add_node("deferred_followups", deferred_followups)
    builder.add_conditional_edges(
        "deferred_followups", route_after_summary, ["diagnose_issues", "verify_post_entry"]
    )
    # a clean session
    add_code_node(builder, "verify_post_entry", verify_post_entry)
    _wire_post(builder)
    add_code_node(builder, "security_enforcement", security_enforcement)
    builder.add_conditional_edges("security_enforcement", _after_post, ["canonicalise_report", "halt"])
    add_code_node(builder, "canonicalise_report", build_canonicalise_node(ov.verify))
    builder.add_conditional_edges("canonicalise_report", _after_canonical, ["scan_artifacts", "halt"])
    nodes.add_node("scan_artifacts", scan_artifacts)
    builder.add_conditional_edges("scan_artifacts", _after_scan, [END, "halt"])
    # the gap-closure sub-flow
    add_code_node(builder, "diagnose_issues", build_diagnose_node(ov.diagnose))
    if ov.plan_gaps is not None:
        builder.add_edge("diagnose_issues", "plan_gaps_override")
        plan_gaps_node: Any = build_plan_gaps_node(ov.plan_gaps)
        nodes.add_node("plan_gaps_override", plan_gaps_node)
        builder.add_edge("plan_gaps_override", "present_ready")
    else:
        builder.add_edge("diagnose_issues", "plan_gap_closure")
        add_agent_node(builder, "plan_gap_closure", plan_gap_closure)
        builder.add_edge("plan_gap_closure", "route_planner")
        add_code_node(builder, "route_planner", route_planner)
        builder.add_conditional_edges("route_planner", _after_planner, ["verify_gap_plans", END])
        add_agent_node(builder, "verify_gap_plans", verify_gap_plans)
        builder.add_edge("verify_gap_plans", "route_checker")
        add_code_node(builder, "route_checker", route_checker)
        builder.add_conditional_edges("route_checker", _after_checker, ["revision_gate", "present_ready"])
        nodes.add_node("revision_gate", revision_gate)
        builder.add_conditional_edges(
            "revision_gate", _after_gate, ["revise_gap_plans", "present_ready", END]
        )
        add_agent_node(builder, "revise_gap_plans", revise_gap_plans)
        nodes.add_node("after_revision", after_revision)
        builder.add_edge("revise_gap_plans", "after_revision")
        builder.add_conditional_edges(
            "after_revision", _after_revision, ["verify_gap_plans", "revise_gap_plans", "revision_gate"]
        )
    add_code_node(builder, "present_ready", present_ready)
    builder.add_edge("present_ready", END)
    nodes.add_node("halt", halt)
    builder.add_edge("halt", END)
    builder.add_edge(START, "active_sessions")
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


def _after_init_blocked(next_node: str) -> Callable[[Mapping[str, Any]], str]:
    def route(state: Mapping[str, Any]) -> str:
        return "halt" if state.get("blocked") is not None else next_node

    return route


def _wire_post(builder: Any) -> None:
    """``verify:post`` of a clean session: steps whose artefact exists are skipped, the point runs on the rest."""
    from gsd_langgraph.core.nodes import hook_point

    async def post_hooks(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> dict[str, Any]:
        ctx = runtime.context
        config = await ctx.gsd_config()
        files = await _phase_files(tree_of(runtime), str(state["phase_dir"]))
        import dataclasses

        reduced = _hook_registry_without_done(ctx.hooks, config, files)
        node = hook_point("verify:post", stage=STAGE, paths=_paths)
        out: dict[str, Any] = await node(
            state, dataclasses.replace(runtime, context=ctx.evolve(hooks=reduced))
        )
        return out

    builder.add_node("hooks_verify_post", post_hooks)
    builder.add_edge("verify_post_entry", "hooks_verify_post")
    builder.add_edge("hooks_verify_post", "security_enforcement")


__all__ = [
    "Checkpoint",
    "CoverageResult",
    "GapCheckerResult",
    "GapPlannerResult",
    "IssuesFound",
    "PlanningComplete",
    "PlanningInconclusive",
    "ResponseClass",
    "RevisionConflict",
    "TestList",
    "UATInput",
    "UATOutput",
    "UATOverrides",
    "UATState",
    "VerificationPassed",
    "append_deferred",
    "append_gap",
    "apply_results",
    "blocking_issues",
    "build_uat_graph",
    "classify_coverage",
    "cold_start_wanted",
    "create_uat_text",
    "parse_deferred",
    "reconcile_gaps_text",
    "set_gaps",
    "unresolved_issues",
]
