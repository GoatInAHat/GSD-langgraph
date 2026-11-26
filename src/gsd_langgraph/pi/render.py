"""Render the ``.gsd/`` markdown projection of the rows (port of ``markdown-renderer.ts`` and the renderers it projects through).

Upstream renders ``.gsd/`` from its database after every tool write; the files are a projection
that people and agents read, never the authority.  Each renderer here follows its upstream function
line for line and writes only upstream's string literals (``prompts/pi-render.toml``, rendered by
:func:`gsd_langgraph.pi.literals.projection_lit`):

* the roadmap, slice plan and task plan: ``renderRoadmapMarkdown``, ``renderSlicePlanMarkdown`` and
  ``renderTaskPlanMarkdown`` (``markdown-renderer.ts:341-578``);
* the task SUMMARY and ``STATE.md``: ``renderSummaryContent`` and ``renderStateContent``
  (``workflow-projections.ts:185-332``);
* the slice SUMMARY and UAT: ``renderSliceSummaryMarkdown`` and ``renderUatMarkdown``
  (``tools/complete-slice.ts:74-230``);
* the milestone SUMMARY: ``renderMilestoneSummaryMarkdown`` (``milestone-summary-projection.ts:87``);
* the VALIDATION: ``renderValidationMarkdown`` (``tools/validate-milestone.ts:151``);
* ``DECISIONS.md`` and ``REQUIREMENTS.md``: ``generateDecisionsMd`` and ``generateRequirementsMd``
  (``db-writer.ts:121-243``);
* ``CAPTURES.md`` and ``OVERRIDES.md``: ``renderCapturesProjection`` and ``renderOverridesProjection``
  (``captures.ts:339``, ``overrides.ts:154``).

Saved artifacts (PROJECT, CONTEXT, RESEARCH, LEARNINGS ...) are written as saved.  :func:`render_files`
is a pure function of the rows; :func:`write_projection` writes the files whose text changed through
the workspace.
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from gsd_langgraph.pi import paths
from gsd_langgraph.pi.literals import projection_lit
from gsd_langgraph.pi.state import Capture, Gate, Milestone, Override, PiRows, Position, Slice, Task
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.workspace.protocol import Workspace

_CLOSED = frozenset({"complete", "done", "skipped", "closed", "cancelled", "blocker-accepted"})
_RISK = frozenset({"low", "medium", "high"})
_REQUIREMENT_SECTIONS = ("active", "validated", "deferred", "out-of-scope")
_MILESTONE_OWNER = re.compile(r"^M\d", re.IGNORECASE)
_SLICE_OWNER = re.compile(r"^M\d+[^/]*/S\d", re.IGNORECASE)
_MILESTONE_TITLE_PREFIX = re.compile(r"^M\d+(?:-[a-z0-9]{6})?[^:]*:\s*")


@functools.cache
def _default_registry() -> PromptRegistry:
    return PromptRegistry.default()


class _Text:
    """The literals of ``pi/render.toml`` in one registry."""

    def __init__(self, prompts: PromptRegistry | None) -> None:
        self.prompts = prompts or _default_registry()

    def __call__(self, key: str, *values: object) -> str:
        return projection_lit(self.prompts, key, *values)


def _ends(lines: list[str]) -> str:
    return "\n".join(lines).rstrip() + "\n"


def _get(data: Mapping[str, Any] | None, key: str) -> Any:
    return (data or {}).get(key)


def _strs(value: Any) -> list[str]:
    return [str(v) for v in value] if isinstance(value, list) else []


def _records(value: Any) -> list[Mapping[str, Any]]:
    return [v for v in value if isinstance(v, Mapping)] if isinstance(value, list) else []


def _or(value: Any, fallback: str) -> str:
    return value if isinstance(value, str) and value else fallback


def _str(value: Any) -> str:
    return "" if value is None else str(value)


# --------------------------------------------------------------------------- markdown-renderer.ts helpers
def meaningful_section(value: str | None) -> str:
    """``meaningfulSection``: the trimmed value, or ``""`` for a placeholder ("not provided", "none", "n/a", ``{{x}}``)."""
    trimmed = (value or "").strip()
    if not trimmed:
        return ""
    if re.fullmatch(r"(not provided\.?|none\.?|n/a)", trimmed, re.IGNORECASE):
        return ""
    if re.fullmatch(r"\{\{[^}]+\}\}", trimmed):
        return ""
    return trimmed


def strip_id_prefix(title: str, item_id: str) -> str:
    """``stripIdPrefix`` (``strip-id-prefix.ts``): drop every leading ``<id>: `` of a title."""
    prefix = f"{item_id}: "
    result = title
    while result.startswith(prefix):
        result = result[len(prefix) :]
    return result.strip() or title


def _gate_findings(t: _Text, gate: Gate) -> str:
    findings = gate.findings.strip() or t("plan.gate_findings", gate.verdict, gate.rationale)
    if gate.verdict != "flag":
        return findings
    return t("plan.gate_flag", findings)


def _push_indented(lines: list[str], value: str, indent: str = "  ") -> None:
    for line in value.split("\n"):
        lines.append(f"{indent}{line}" if line.strip() else "")


def _task_summary_for_slice_plan(description: str) -> str:
    meaningful = meaningful_section(description)
    if not meaningful:
        return ""
    return re.sub(r"</?tasks>", "", meaningful).strip()


def _risk(value: str | None) -> str:
    normalized = (value or "").strip().lower()
    return normalized if normalized in _RISK else "medium"


def _sanitize_inline(value: str | None) -> str:
    text = re.sub(r"\r?\n+", " ", value or "")
    text = re.sub(r"[|`]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _complete_gate(gates: Sequence[Gate], gate_id: str) -> Gate | None:
    return next((g for g in gates if g.gate_id == gate_id and g.status == "complete"), None)


# --------------------------------------------------------------------------- plans and roadmap
def render_roadmap(milestone: Milestone, slices: list[Slice], prompts: PromptRegistry | None = None) -> str:
    """``renderRoadmapMarkdown`` (``markdown-renderer.ts:341``) over the slices the roadmap shows."""
    t = _Text(prompts)
    lines: list[str] = []
    display_title = strip_id_prefix(milestone.title or milestone.id, milestone.id)
    lines.append(t("roadmap.heading", milestone.id, display_title))
    lines.append("")
    lines.append(t("roadmap.vision", milestone.vision) if milestone.vision else t("roadmap.vision_empty"))
    lines.append("")
    if milestone.success_criteria:
        lines.append(t("roadmap.success_criteria"))
        lines.append("")
        lines += [t("roadmap.criterion", criterion) for criterion in milestone.success_criteria]
        lines.append("")
    lines.append(t("roadmap.slices"))
    lines.append("")
    for s in slices:
        done = t("roadmap.done") if s.status in _CLOSED else t("roadmap.open")
        clean = [re.sub(r"^\[|\]\Z", "", d) for d in s.depends]
        clean = [d for d in clean if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", d)]
        depends = t("roadmap.depends", ",".join(clean))
        safe_title = _sanitize_inline(s.title or s.id) or s.id
        badge = t("roadmap.sketch_badge") if s.is_sketch else ""
        lines.append(t("roadmap.slice", done, s.id, safe_title, badge, _risk(s.risk), depends))
        lines.append(t("roadmap.after_this", s.demo) if s.demo else t("roadmap.after_this_empty"))
        lines.append("")
    if milestone.boundary_map_markdown.strip():
        lines.append(t("roadmap.boundary_map"))
        lines.append("")
        lines.append(milestone.boundary_map_markdown.strip())
        lines.append("")
    return _ends(lines)


def roadmap_slices(rows: PiRows, mid: str) -> list[Slice]:
    """The slices a roadmap shows: every slice of the milestone but the skipped ones (``isHiddenFromRoadmap``)."""
    return [s for s in rows.milestone_slices(mid) if s.status != "skipped"]


def render_task_plan(task: Task, gates: list[Gate], prompts: PromptRegistry | None = None) -> str:
    """``renderTaskPlanMarkdown`` (``markdown-renderer.ts:387``) with the task's own gate rows."""
    t = _Text(prompts)
    description = meaningful_section(task.description)
    observability = meaningful_section(task.observability_impact)
    steps = max(1, len([ln for ln in re.split(r"\n+", description) if ln]) or 1)
    files = len(task.files) or len(task.expected_output) or len(task.inputs) or 1
    lines = [
        t("task_plan.fence"),
        t("task_plan.estimated_steps", steps),
        t("task_plan.estimated_files", files),
        t("task_plan.skills_used"),
        t(
            "task_plan.required_workflow_tools",
            json.dumps(task.required_workflow_tools, separators=(",", ":"), ensure_ascii=False),
        ),
        t("task_plan.fence"),
        "",
        t("task_plan.heading", task.id, task.title or task.id),
        "",
    ]
    if description:
        lines += [description, ""]
    lines += [t("task_plan.inputs"), ""]
    if task.inputs:
        lines += [t("task_plan.input", i) for i in task.inputs]
    else:
        lines.append(t("task_plan.inputs_empty"))
    lines.append("")
    lines += [t("task_plan.expected_output"), ""]
    if task.expected_output:
        lines += [t("task_plan.output", o) for o in task.expected_output]
    elif task.files:
        lines += [t("task_plan.file", f) for f in task.files]
    else:
        lines.append(t("task_plan.expected_output_empty"))
    lines.append("")
    lines += [t("task_plan.verification"), "", task.verify.strip() or t("task_plan.verification_empty"), ""]
    if observability:
        lines += [t("task_plan.observability_impact"), "", observability, ""]
    for gid in ("Q5", "Q6", "Q7"):
        gate = _complete_gate(gates, gid)
        if gate and gate.verdict != "omitted":
            lines += [
                t("task_plan.gate_heading", t(f"task_plan.gate_label.{gid}")),
                "",
                _gate_findings(t, gate),
                "",
            ]
    return _ends(lines)


def _bullets(t: _Text, value: str, key: str) -> list[str]:
    entries = [e.strip() for e in re.split(r"\n+", value) if e.strip()]
    return [e if e.startswith(t("slice_plan.bullet_mark")) else t(key, e) for e in entries]


def render_slice_plan(
    slice_: Slice, tasks: list[Task], gates: list[Gate], prompts: PromptRegistry | None = None
) -> str:
    """``renderSlicePlanMarkdown`` (``markdown-renderer.ts:468``) over the slice's tasks and slice-scoped gates."""
    t = _Text(prompts)
    lines = [
        t("slice_plan.heading", slice_.id, slice_.title or slice_.id),
        "",
        t("slice_plan.milestone", slice_.milestone_id),
        t("slice_plan.slice", slice_.id),
        "",
        t("slice_plan.goal", slice_.goal),
        t("slice_plan.demo", slice_.demo),
        "",
        t("slice_plan.must_haves"),
        "",
    ]
    criteria = meaningful_section(slice_.success_criteria)
    if criteria:
        lines += _bullets(t, criteria, "slice_plan.must_have")
    else:
        lines.append(t("slice_plan.must_haves_empty"))
    lines.append("")
    for gid, heading in (("Q3", "slice_plan.threat_surface"), ("Q4", "slice_plan.requirement_impact")):
        gate = _complete_gate(gates, gid)
        if gate and gate.verdict != "omitted":
            lines += [t(heading), "", _gate_findings(t, gate), ""]
    proof_level = meaningful_section(slice_.proof_level)
    if proof_level:
        lines += [t("slice_plan.proof_level"), "", t("slice_plan.proves", proof_level), ""]
    closure = meaningful_section(slice_.integration_closure)
    if closure:
        lines += [t("slice_plan.integration_closure"), "", closure, ""]
    lines += [t("slice_plan.verification"), ""]
    verification = meaningful_section(slice_.observability_impact)
    if verification:
        lines += _bullets(t, verification, "slice_plan.verification_line")
    else:
        lines.append(t("slice_plan.verification_empty"))
    lines.append("")
    lines.append(t("slice_plan.tasks_open"))
    for task in tasks:
        done = t("slice_plan.done") if task.status in _CLOSED else t("slice_plan.open")
        estimate = t("slice_plan.estimate", task.estimate.strip()) if task.estimate.strip() else ""
        lines.append(t("slice_plan.task", done, task.id, task.title or task.id, estimate))
        summary = _task_summary_for_slice_plan(task.description)
        if summary:
            _push_indented(lines, summary)
        if task.files:
            lines.append(t("slice_plan.files", ", ".join(t("slice_plan.file", f) for f in task.files)))
        if task.verify.strip():
            lines.append(t("slice_plan.verify", task.verify.strip()))
    lines.append(t("slice_plan.tasks_close"))
    lines.append("")
    touched = list(dict.fromkeys(f for task in tasks for f in task.files))
    if touched:
        lines += [t("slice_plan.files_likely_touched"), ""]
        lines += [t("slice_plan.file_touched", f) for f in touched]
        lines.append("")
    return _ends(lines)


def plan_tasks(rows: PiRows, mid: str, sid: str) -> list[Task]:
    """The tasks a slice plan lists: every task of the slice but the skipped ones (``getActivePlanTasks``)."""
    return [task for task in rows.slice_tasks(mid, sid) if task.status != "skipped"]


def slice_scope_gates(rows: PiRows, mid: str, sid: str) -> list[Gate]:
    """The slice-scoped gate rows of a slice (``getGateResults(mid, sid, "slice")``)."""
    return [g for g in rows.slice_gates(mid, sid) if g.scope == "slice"]


def task_scope_gates(rows: PiRows, mid: str, sid: str, tid: str) -> list[Gate]:
    """The task-scoped gate rows of a task."""
    return [g for g in rows.slice_gates(mid, sid) if g.scope == "task" and g.task_id == tid]


# --------------------------------------------------------------------------- summaries
def _evidence_passed(row: Mapping[str, Any]) -> bool:
    code = row.get("exitCode", row.get("exit_code", -1))
    verdict = str(row.get("verdict", ""))
    return code == 0 or "✅" in verdict or "pass" in verdict.lower()


def render_task_summary(task: Task, prompts: PromptRegistry | None = None) -> str:
    """``renderSummaryContent`` (``workflow-projections.ts:185``) over the task's ``gsd_task_complete`` fields.

    As upstream's staged completion renders it: ``duration`` and ``completed_at`` are empty (no writer
    sets a task's duration, and the completion time is recorded after the render).
    """
    t = _Text(prompts)
    s = task.summary or {}
    key_files = _strs(s.get("keyFiles"))
    key_decisions = _strs(s.get("keyDecisions"))
    key_files_yaml = (
        "\n".join(t("task_summary.list_item", f) for f in key_files)
        if key_files
        else t("task_summary.list_empty")
    )
    key_decisions_yaml = (
        "\n".join(t("task_summary.list_item", d) for d in key_decisions)
        if key_decisions
        else t("task_summary.list_empty")
    )
    evidence = _records(s.get("verificationEvidence"))
    all_passed = bool(evidence) and all(_evidence_passed(e) for e in evidence)
    result = (
        t("task_summary.passed")
        if all_passed
        else t("task_summary.untested")
        if not evidence
        else t("task_summary.mixed")
    )
    table = t("task_summary.evidence_head")
    if evidence:
        for i, e in enumerate(evidence, 1):
            code = e.get("exitCode", e.get("exit_code", 0))
            duration = e.get("durationMs", e.get("duration_ms", 0))
            table += t(
                "task_summary.evidence_row",
                i,
                _str(e.get("command")),
                _str(code),
                _str(e.get("verdict")),
                _str(duration),
            )
    else:
        table += t("task_summary.evidence_empty")
    one_liner = _or(s.get("oneLiner"), "")
    title = one_liner or task.title or task.id
    files = (
        "\n".join(t("task_summary.file", f) for f in key_files)
        if key_files
        else t("task_summary.files_empty")
    )
    return t(
        "task_summary.document",
        task.id,
        task.slice_id,
        task.milestone_id,
        key_files_yaml,
        key_decisions_yaml,
        "",
        result,
        "",
        t("task_summary.true") if task.blocker_discovered else t("task_summary.false"),
        task.id,
        title,
        one_liner,
        _or(s.get("narrative"), t("task_summary.no_narrative")),
        _or(s.get("verification"), t("task_summary.no_verification")),
        table,
        _or(s.get("deviations"), t("task_summary.deviations_empty")),
        _or(s.get("knownIssues"), t("task_summary.known_issues_empty")),
        files,
    )


def _yaml_items(t: _Text, values: list[str], key: str = "slice_summary.item") -> str:
    return "\n".join(t(key, v) for v in values)


def _yaml_inline(t: _Text, values: list[str], key: str) -> str:
    return t(key, _yaml_items(t, values)) if values else t("slice_summary.yaml_empty")


def render_slice_summary(slice_: Slice, prompts: PromptRegistry | None = None) -> str:
    """``renderSliceSummaryMarkdown`` (``tools/complete-slice.ts:74``) over the ``gsd_slice_complete`` fields."""
    t = _Text(prompts)
    s = slice_.summary or {}
    provides = _strs(s.get("provides"))
    requires = _records(s.get("requires"))
    affects = _strs(s.get("affects"))
    patterns = _strs(s.get("patternsEstablished"))
    surfaces = _strs(s.get("observabilitySurfaces"))
    drill = _strs(s.get("drillDownPaths"))

    def requirement_lines(key: str, detail: str) -> str:
        entries = _records(s.get(key))
        if not entries:
            return t("slice_summary.none")
        return "\n".join(
            t("slice_summary.requirement", _str(r.get("id")), _str(r.get(detail))) for r in entries
        )

    surfaced = _strs(s.get("requirementsSurfaced"))
    modified = _records(s.get("filesModified"))
    readiness = _get(s, "operationalReadiness")
    return t(
        "slice_summary.document",
        _str(s.get("sliceId") or slice_.id),
        _str(s.get("milestoneId") or slice_.milestone_id),
        _str(s.get("milestoneId") or slice_.milestone_id),
        _yaml_items(t, provides) if provides else t("slice_summary.list_none"),
        "\n".join(
            t("slice_summary.requires", _str(r.get("slice")), _str(r.get("provides"))) for r in requires
        )
        if requires
        else t("slice_summary.list_empty"),
        _yaml_items(t, affects) if affects else t("slice_summary.list_empty"),
        _yaml_inline(t, _strs(s.get("keyFiles")), "slice_summary.yaml_list"),
        _yaml_inline(t, _strs(s.get("keyDecisions")), "slice_summary.yaml_list"),
        _yaml_items(t, patterns) if patterns else t("slice_summary.list_none"),
        _yaml_items(t, surfaces) if surfaces else t("slice_summary.observability_none"),
        _yaml_items(t, drill) if drill else t("slice_summary.list_empty"),
        slice_.completed_at,
        _str(s.get("sliceId") or slice_.id),
        _str(s.get("sliceTitle")),
        _str(s.get("oneLiner")),
        _str(s.get("narrative")),
        _str(s.get("verification")),
        requirement_lines("requirementsAdvanced", "how"),
        requirement_lines("requirementsValidated", "proof"),
        "\n".join(t("slice_summary.surfaced", r) for r in surfaced) if surfaced else t("slice_summary.none"),
        requirement_lines("requirementsInvalidated", "what"),
        (readiness.strip() if isinstance(readiness, str) else "") or t("slice_summary.none"),
        _or(s.get("deviations"), t("slice_summary.none")),
        _or(s.get("knownLimitations"), t("slice_summary.none")),
        _or(s.get("followUps"), t("slice_summary.none")),
        "\n".join(
            t("slice_summary.file_modified", _str(f.get("path")), _str(f.get("description")))
            for f in modified
        )
        if modified
        else t("slice_summary.none"),
    )


def render_uat(slice_: Slice, prompts: PromptRegistry | None = None) -> str:
    """``renderUatMarkdown`` (``tools/complete-slice.ts:222``) over the ``gsd_slice_complete`` fields."""
    t = _Text(prompts)
    s = slice_.summary or {}
    return t(
        "uat.document",
        _str(s.get("sliceId") or slice_.id),
        _str(s.get("sliceTitle")),
        _str(s.get("milestoneId") or slice_.milestone_id),
        slice_.completed_at,
        _str(s.get("uatContent")),
    )


def _strip_milestone_prefix(t: _Text, title: str, mid: str) -> str:
    prefix = t("milestone_summary.prefix", mid)
    display = title
    while display.startswith(prefix):
        display = display[len(prefix) :]
    return display.strip() or title


def render_milestone_summary(milestone: Milestone, prompts: PromptRegistry | None = None) -> str:
    """``renderMilestoneSummaryMarkdown`` (``milestone-summary-projection.ts:87``) over the ``gsd_complete_milestone`` fields."""
    t = _Text(prompts)
    s = milestone.summary or {}
    display = _strip_milestone_prefix(t, _str(s.get("title")), milestone.id)

    def yaml_list(values: list[str]) -> str:
        if not values:
            return t("milestone_summary.yaml_empty")
        return t(
            "milestone_summary.yaml_list", "\n".join(t("milestone_summary.yaml_item", v) for v in values)
        )

    lessons = _strs(s.get("lessonsLearned"))
    return t(
        "milestone_summary.document",
        milestone.id,
        display,
        milestone.completed_at,
        yaml_list(_strs(s.get("keyDecisions"))),
        yaml_list(_strs(s.get("keyFiles"))),
        "\n".join(t("milestone_summary.lesson", v) for v in lessons)
        if lessons
        else t("milestone_summary.lessons_empty"),
        milestone.id,
        display,
        _str(s.get("oneLiner")),
        _str(s.get("narrative")),
        _or(s.get("successCriteriaResults"), t("milestone_summary.not_provided")),
        _or(s.get("definitionOfDoneResults"), t("milestone_summary.not_provided")),
        _or(s.get("requirementOutcomes"), t("milestone_summary.not_provided")),
        _or(s.get("deviations"), t("milestone_summary.none")),
        _or(s.get("followUps"), t("milestone_summary.none")),
    )


def render_validation(milestone: Milestone, prompts: PromptRegistry | None = None) -> str:
    """``renderValidationMarkdown`` (``tools/validate-milestone.ts:151``) over the ``gsd_validate_milestone`` fields."""
    t = _Text(prompts)
    v = milestone.validation or {}
    classes = v.get("verificationClasses")
    text = t(
        "validation.document",
        _str(v.get("verdict")),
        _str(v.get("remediationRound")),
        _str(v.get("milestoneId") or milestone.id),
        _str(v.get("successCriteriaChecklist")),
        _str(v.get("sliceDeliveryAudit")),
        _str(v.get("crossSliceIntegration")),
        _str(v.get("requirementCoverage")),
        t("validation.classes", classes) if classes else "",
        _str(v.get("verdictRationale")),
    )
    if v.get("verdict") == "needs-remediation" and v.get("remediationPlan"):
        text += t("validation.remediation", v["remediationPlan"])
    return text


# --------------------------------------------------------------------------- registers
def render_decisions(rows: PiRows, prompts: PromptRegistry | None = None) -> str:
    """``generateDecisionsMd`` (``db-writer.ts:121``) over every decision, with ``decisionsWithAmendsTargets``."""
    t = _Text(prompts)
    decisions = sorted(rows.decisions.values(), key=lambda d: d.id)
    amends = {d.superseded_by: d.id for d in decisions if d.superseded_by}
    lines = [
        t("decisions.heading"),
        "",
        t("decisions.comment.1"),
        t("decisions.comment.2"),
        t("decisions.comment.3"),
        "",
        t("decisions.columns"),
        t("decisions.rule"),
    ]
    for d in decisions:
        target = amends.get(d.id)
        decision = d.decision
        if target and not re.search(rf"\(amends\s+{re.escape(target)}\)", decision, re.IGNORECASE):
            decision = t("decisions.amends", d.decision, target)
        cells = [d.id, d.when_context, d.scope, decision, d.choice, d.rationale, d.revisable, d.made_by]
        escaped = [
            re.sub(r"\r\n|\r|\n", t("decisions.break"), c.replace("|", t("decisions.pipe"))) for c in cells
        ]
        lines.append(t("decisions.row", t("decisions.cell_sep").join(escaped)))
    return "\n".join(lines) + "\n"


def _indent_later_lines(t: _Text, value: str) -> str:
    return re.sub(r"\n(?=[^\n])", t("requirements.indent"), value)


def render_requirements(rows: PiRows, prompts: PromptRegistry | None = None) -> str:
    """``generateRequirementsMd`` (``db-writer.ts:176``) over the requirements in id order."""
    t = _Text(prompts)
    requirements = sorted(rows.requirements.values(), key=lambda r: r.id)
    lines = [t("requirements.heading"), "", t("requirements.intro"), ""]
    by_status: dict[str, list[Any]] = {}
    for r in requirements:
        by_status.setdefault((r.status or t("requirements.status_active")).lower(), []).append(r)
    for status in _REQUIREMENT_SECTIONS:
        lines += [t("requirements.section", t(f"requirements.section.{status}")), ""]
        for r in by_status.get(status, []):
            lines.append(t("requirements.requirement", r.id, r.description or t("requirements.untitled")))
            if r.cls:
                lines.append(t("requirements.class", r.cls))
            if r.status:
                lines.append(t("requirements.status", r.status))
            if r.description:
                lines.append(t("requirements.description", _indent_later_lines(t, r.description)))
            if r.why:
                lines.append(t("requirements.why", _indent_later_lines(t, r.why)))
            if r.source:
                lines.append(t("requirements.source", r.source))
            if r.primary_owner:
                lines.append(t("requirements.primary_owner", r.primary_owner))
            if r.supporting_slices:
                lines.append(t("requirements.supporting_slices", r.supporting_slices))
            if r.validation:
                lines.append(t("requirements.validation", _indent_later_lines(t, r.validation)))
            if r.notes:
                lines.append(t("requirements.notes", _indent_later_lines(t, r.notes)))
            lines.append("")
    lines += [
        t("requirements.traceability"),
        "",
        t("requirements.trace_columns"),
        t("requirements.trace_rule"),
    ]
    none = t("requirements.trace_none")
    for r in requirements:
        lines.append(
            t(
                "requirements.trace_row",
                r.id,
                r.cls,
                r.status,
                r.primary_owner or none,
                r.supporting_slices or none,
                r.validation or t("requirements.unmapped"),
            )
        )
    lines.append("")
    active = [r for r in requirements if r.status.lower() == "active"]
    unmapped = [r for r in active if not _owner_is_milestone(r.primary_owner)]
    mapped = [r for r in active if _owner_is_slice(r.primary_owner)]
    validated = by_status.get("validated", [])
    validated_ids = ", ".join(r.id for r in validated)
    lines += [
        t("requirements.coverage"),
        "",
        t("requirements.active", len(active)),
        t("requirements.mapped", len(mapped)),
        t(
            "requirements.validated",
            len(validated),
            t("requirements.validated_ids", validated_ids) if validated_ids else "",
        ),
        t("requirements.unmapped_active", len(unmapped)),
    ]
    return "\n".join(lines) + "\n"


def _owner_is_milestone(owner: str) -> bool:
    value = owner.strip()
    return bool(value) and value.lower() != "none" and bool(_MILESTONE_OWNER.match(value))


def _owner_is_slice(owner: str) -> bool:
    value = owner.strip()
    return bool(value) and bool(_SLICE_OWNER.match(value))


def render_captures(rows: PiRows, prompts: PromptRegistry | None = None) -> str:
    """``renderCapturesProjection`` (``captures.ts:339``) as it renders when no ``CAPTURES.md`` exists."""
    t = _Text(prompts)
    lines = [t("captures.heading"), "", t("captures.note"), "", ""]
    for capture in rows.captures.values():
        if lines[-1] == "":
            lines.pop()
        if lines and lines[-1] != "":
            lines.append("")
        lines += [t("captures.capture", capture.id), *_capture_fields(t, capture), ""]
    return "\n".join(lines)


def _capture_fields(t: _Text, capture: Capture) -> list[str]:
    def field(name: str, value: str) -> str:
        return t("captures.field", t(f"captures.{name}"), re.sub(r"\s*\n\s*", " ", value))

    out = [
        field("Text", capture.text),
        field("Captured", capture.captured_at),
        field("Status", capture.status),
    ]
    for name, value in (
        ("Classification", capture.classification),
        ("Resolution", capture.resolution),
        ("Rationale", capture.rationale),
        ("Resolved", capture.resolved_at),
        ("Milestone", capture.resolved_in_milestone),
    ):
        if value:
            out.append(field(name, value))
    return out


def _override_block(t: _Text, override: Override) -> list[str]:
    scope = "resolved" if override.resolved else "active"
    return [
        t("overrides.override", override.issued_at),
        "",
        t("overrides.change", override.content),
        t("overrides.scope", scope),
        t("overrides.applied_at", override.applied_at),
        "",
        t("overrides.rule"),
        "",
    ]


def render_overrides(rows: PiRows, prompts: PromptRegistry | None = None) -> str:
    """``renderOverridesProjection`` (``overrides.ts:154``) over the override rows."""
    t = _Text(prompts)
    lines = [
        t("overrides.heading"),
        "",
        t("overrides.intro"),
        t("overrides.note"),
        "",
        t("overrides.rule"),
        "",
    ]
    for override in rows.overrides.values():
        lines += _override_block(t, override)
    return "\n".join(lines)


# --------------------------------------------------------------------------- STATE.md
def _registry_title(milestone: Milestone) -> str:
    return _MILESTONE_TITLE_PREFIX.sub("", milestone.title, count=1) or milestone.title or milestone.id


def _requirement_counts(rows: PiRows) -> dict[str, int]:
    counts = {"active": 0, "validated": 0, "deferred": 0, "out-of-scope": 0}
    for r in rows.requirements.values():
        status = r.status.lower()
        key = "out-of-scope" if status in ("out-of-scope", "out_of_scope") else status
        if key in counts:
            counts[key] += 1
    return counts


def render_state(rows: PiRows, position: Position | None, prompts: PromptRegistry | None = None) -> str:
    """``renderStateContent`` (``workflow-projections.ts:281``) over the derived position and the rows.

    The registry, its statuses and the recent decisions (the last five, as ``loadRecentDecisionsFromDb``
    formats them, ``state/derive/from-db.ts:136``) are derived from the rows as ``deriveState`` derives them.
    """
    from gsd_langgraph.pi.derive import milestone_order

    t = _Text(prompts)
    pos = position or Position(phase="pre-planning")
    registry: list[tuple[str, str, str]] = []
    for m in milestone_order(rows):
        title = _registry_title(m)
        if m.parked:
            status = "parked"
        elif m.closed or m.status == "complete":
            status = "complete"
        else:
            status = "active" if m.id == pos.milestone else "pending"
        registry.append((m.id, title, status))
    lines = [t("state.heading"), ""]
    active_slice = (
        t("state.active_slice", pos.slice, strip_id_prefix(pos.slice_title, pos.slice))
        if pos.slice
        else t("state.none")
    )
    if pos.phase == "complete" and registry:
        last_id, last_title, _ = registry[-1]
        lines.append(t("state.last_completed", last_id, last_title))
    else:
        active = (
            t("state.active_ref", pos.milestone, strip_id_prefix(pos.milestone_title, pos.milestone))
            if pos.milestone
            else t("state.none")
        )
        lines.append(t("state.active_milestone", active))
    lines.append(t("state.active_slice_line", active_slice))
    lines.append(t("state.phase", pos.phase))
    counts = _requirement_counts(rows)
    lines.append(
        t(
            "state.requirements",
            counts["active"],
            counts["validated"],
            counts["deferred"],
            counts["out-of-scope"],
        )
    )
    lines.append("")
    lines.append(t("state.registry"))
    for mid, title, status in registry:
        glyph = t(f"state.glyph.{status}")
        lines.append(t("state.registry_entry", glyph, mid, strip_id_prefix(title, mid)))
    lines.append("")
    lines.append(t("state.recent_decisions"))
    decisions = sorted(rows.decisions.values(), key=lambda d: d.id)[-5:]
    if decisions:
        for d in decisions:
            lines.append(
                t("state.decision", t("state.recent_decision", d.id, d.when_context, d.decision, d.choice))
            )
    else:
        lines.append(t("state.decisions_empty"))
    lines.append("")
    lines.append(t("state.blockers"))
    if pos.blockers:
        lines += [t("state.blocker", b) for b in pos.blockers]
    else:
        lines.append(t("state.blockers_empty"))
    lines.append("")
    lines.append(t("state.next_action"))
    lines.append(pos.next_action or t("state.next_action_empty"))
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- the projection
def render_files(
    rows: PiRows, position: Position | None = None, prompts: PromptRegistry | None = None
) -> dict[str, str]:
    """Every projected file of the rows: path (workspace-relative) -> text."""
    out: dict[str, str] = {}
    for artifact in rows.artifacts.values():
        out[artifact.path] = artifact.content.rstrip() + "\n"
    if rows.decisions:
        out[paths.root_file("DECISIONS")] = render_decisions(rows, prompts)
    if rows.requirements:
        out[paths.root_file("REQUIREMENTS")] = render_requirements(rows, prompts)
    if rows.captures:
        out[paths.root_file("CAPTURES")] = render_captures(rows, prompts)
    if rows.overrides:
        out[paths.root_file("OVERRIDES")] = render_overrides(rows, prompts)
    for mid, milestone in rows.milestones.items():
        shown = roadmap_slices(rows, mid)
        if shown or milestone.vision.strip():
            out[paths.milestone_file(mid, "ROADMAP")] = render_roadmap(milestone, shown, prompts)
        if milestone.validation:
            out[paths.milestone_file(mid, "VALIDATION")] = render_validation(milestone, prompts)
        if milestone.summary:
            out[paths.milestone_file(mid, "SUMMARY")] = render_milestone_summary(milestone, prompts)
        for s in rows.milestone_slices(mid):
            tasks = plan_tasks(rows, mid, s.id)
            if tasks:
                out[paths.slice_file(mid, s.id, "PLAN")] = render_slice_plan(
                    s, tasks, slice_scope_gates(rows, mid, s.id), prompts
                )
            if s.full_summary_md:
                out[paths.slice_file(mid, s.id, "SUMMARY")] = s.full_summary_md
            if s.full_uat_md:
                out[paths.slice_file(mid, s.id, "UAT")] = s.full_uat_md
            for task in rows.slice_tasks(mid, s.id):
                out[paths.task_file(mid, s.id, task.id, "PLAN")] = render_task_plan(
                    task, task_scope_gates(rows, mid, s.id, task.id), prompts
                )
                if task.full_summary_md:
                    out[paths.task_file(mid, s.id, task.id, "SUMMARY")] = task.full_summary_md
    if position is not None:
        out[paths.root_file("STATE")] = render_state(rows, position, prompts)
    return out


async def write_projection(
    workspace: Workspace,
    before: PiRows | None,
    after: PiRows,
    position: Position | None = None,
    prompts: PromptRegistry | None = None,
) -> list[str]:
    """Write the files of ``after`` whose text differs from ``before``'s projection; returns their paths.

    Writing is idempotent (the same rows give the same text), so a tool call repeated after a crash
    rewrites the same files.
    """
    old = render_files(before, position, prompts) if before is not None else {}
    new = render_files(after, position, prompts)
    written: list[str] = []
    for path, text in new.items():
        if old.get(path) == text and await workspace.exists(path):
            continue
        await workspace.write_text(path, text)
        written.append(path)
    return written


async def render_plan_projection(
    workspace: Workspace, rows: PiRows, mid: str, sid: str, prompts: PromptRegistry | None = None
) -> str:
    """Re-render a slice PLAN from the rows (``renderPlanFromDb``, the projection heal); returns its path."""
    slice_ = rows.slices[f"{mid}/{sid}"]
    path = paths.slice_file(mid, sid, "PLAN")
    await workspace.write_text(
        path,
        render_slice_plan(slice_, plan_tasks(rows, mid, sid), slice_scope_gates(rows, mid, sid), prompts),
    )
    return path


__all__ = [
    "meaningful_section",
    "plan_tasks",
    "render_captures",
    "render_decisions",
    "render_files",
    "render_milestone_summary",
    "render_overrides",
    "render_plan_projection",
    "render_requirements",
    "render_roadmap",
    "render_slice_plan",
    "render_slice_summary",
    "render_state",
    "render_task_plan",
    "render_task_summary",
    "render_uat",
    "render_validation",
    "roadmap_slices",
    "slice_scope_gates",
    "strip_id_prefix",
    "task_scope_gates",
    "write_projection",
]
