"""Render the ``.gsd/`` markdown projection of the rows (port of ``markdown-renderer.ts``).

Upstream renders ``.gsd/`` from its database after every tool write; the files are a projection
that people and agents read, never the authority.  The roadmap, slice plan and task plan renderers
follow ``renderRoadmapMarkdown``, ``renderSlicePlanMarkdown`` and ``renderTaskPlanMarkdown``
(``markdown-renderer.ts:341-578``) line for line; the registers follow the shape of the carried
templates (``templates/decisions.md``, ``requirements.md``, ``state.md``); saved artifacts
(PROJECT, CONTEXT, RESEARCH, UAT, LEARNINGS ...) are written as saved.

:func:`render_files` is a pure function of the rows; :func:`write_projection` writes the files whose
text changed through the workspace.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping

from gsd_langgraph.pi import paths
from gsd_langgraph.pi.state import Gate, Milestone, PiRows, Position, Slice, Task
from gsd_langgraph.workspace.protocol import Workspace

_RISK = {"low", "medium", "high"}


def _meaningful(value: str | None) -> str:
    text = (value or "").strip()
    return "" if text.lower() in ("", "none", "n/a", "none.", "(none)") else text


def _risk(value: str | None) -> str:
    level = (value or "").strip().lower()
    return level if level in _RISK else "medium"


def _sanitize_inline(value: str | None) -> str:
    return re.sub(r"\s+", " ", (value or "").replace("**", "").replace("`", "'")).strip()


def _strip_id_prefix(title: str, mid: str) -> str:
    return re.sub(rf"^{re.escape(mid)}\s*[:—-]\s*", "", title).strip()


def _gate_findings(gate: Gate) -> str:
    return gate.findings.strip() or gate.rationale.strip() or f"Verdict: {gate.verdict}"


def render_roadmap(milestone: Milestone, slices: list[Slice]) -> str:
    """``renderRoadmapMarkdown`` (``markdown-renderer.ts:341``)."""
    lines: list[str] = []
    title = _strip_id_prefix(milestone.title or milestone.id, milestone.id)
    lines.append(f"# {milestone.id}: {title}")
    lines.append("")
    lines.append(f"**Vision:** {milestone.vision}" if milestone.vision else "**Vision:**")
    lines.append("")
    if milestone.success_criteria:
        lines += ["## Success Criteria", ""]
        lines += [f"- {c}" for c in milestone.success_criteria]
        lines.append("")
    lines += ["## Slices", ""]
    for s in slices:
        done = "x" if s.done else " "
        depends = [d.strip("[]") for d in s.depends]
        depends = [d for d in depends if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", d)]
        badge = "`[sketch]` " if s.is_sketch else ""
        safe_title = _sanitize_inline(s.title or s.id) or s.id
        lines.append(
            f"- [{done}] **{s.id}: {safe_title}** {badge}`risk:{_risk(s.risk)}` `depends:[{','.join(depends)}]`"
        )
        lines.append(f"  > After this: {s.demo}" if s.demo else "  > After this:")
        lines.append("")
    if milestone.boundary_map_markdown.strip():
        lines += ["## Boundary Map", "", milestone.boundary_map_markdown.strip(), ""]
    return "\n".join(lines).rstrip() + "\n"


def render_task_plan(task: Task, gates: list[Gate]) -> str:
    """``renderTaskPlanMarkdown`` (``markdown-renderer.ts:387``)."""
    description = _meaningful(task.description)
    obs = _meaningful(task.observability_impact)
    steps = max(1, len([ln for ln in re.split(r"\n+", description) if ln]) or 1)
    files = len(task.files) or len(task.expected_output) or len(task.inputs) or 1
    lines = [
        "---",
        f"estimated_steps: {steps}",
        f"estimated_files: {files}",
        "skills_used: []",
        f"required_workflow_tools: {json.dumps(task.required_workflow_tools)}",
        "---",
        "",
        f"# {task.id}: {task.title or task.id}",
        "",
    ]
    if description:
        lines += [description, ""]
    lines += ["## Inputs", ""]
    lines += [f"- `{i}`" for i in task.inputs] or ["- None specified."]
    lines += ["", "## Expected Output", ""]
    if task.expected_output:
        lines += [f"- `{o}`" for o in task.expected_output]
    elif task.files:
        lines += [f"- `{f}`" for f in task.files]
    else:
        lines.append("- Update the implementation and proof artifacts needed for this task.")
    lines += [
        "",
        "## Verification",
        "",
        task.verify.strip() or "- Verify the task outcome with the slice-level checks.",
        "",
    ]
    if obs:
        lines += ["## Observability Impact", "", obs, ""]
    for gid, label in (("Q5", "Failure Modes"), ("Q6", "Load Profile"), ("Q7", "Negative Tests")):
        gate = next((g for g in gates if g.gate_id == gid and g.status == "complete"), None)
        if gate and gate.verdict != "omitted":
            lines += [f"## {label}", "", _gate_findings(gate), ""]
    return "\n".join(lines).rstrip() + "\n"


def _task_summary_line(description: str) -> str:
    first = next((ln.strip() for ln in description.splitlines() if ln.strip()), "")
    return first[:300]


def render_slice_plan(slice_: Slice, tasks: list[Task], gates: list[Gate]) -> str:
    """``renderSlicePlanMarkdown`` (``markdown-renderer.ts:468``)."""
    lines = [
        f"# {slice_.id}: {slice_.title or slice_.id}",
        "",
        f"**Milestone:** {slice_.milestone_id}",
        f"**Slice:** {slice_.id}",
        "",
        f"**Goal:** {slice_.goal}",
        f"**Demo:** {slice_.demo}",
        "",
        "## Must-Haves",
        "",
    ]
    criteria = _meaningful(slice_.success_criteria)
    if criteria:
        for entry in [e.strip() for e in re.split(r"\n+", criteria) if e.strip()]:
            lines.append(entry if entry.startswith("-") else f"- {entry}")
    else:
        lines.append("- Complete the planned slice outcomes.")
    lines.append("")
    for gid, label in (("Q3", "Threat Surface"), ("Q4", "Requirement Impact")):
        gate = next((g for g in gates if g.gate_id == gid and not g.task_id and g.status == "complete"), None)
        if gate and gate.verdict != "omitted":
            lines += [f"## {label}", "", _gate_findings(gate), ""]
    if _meaningful(slice_.proof_level):
        lines += ["## Proof Level", "", f"- This slice proves: {_meaningful(slice_.proof_level)}", ""]
    if _meaningful(slice_.integration_closure):
        lines += ["## Integration Closure", "", _meaningful(slice_.integration_closure), ""]
    lines += ["## Verification", ""]
    verification = _meaningful(slice_.observability_impact)
    if verification:
        for entry in [e.strip() for e in re.split(r"\n+", verification) if e.strip()]:
            lines.append(entry if entry.startswith("-") else f"- {entry}")
    else:
        lines.append("- Run the task and slice verification checks for this slice.")
    lines += ["", "<tasks>"]
    for task in tasks:
        done = "x" if task.done else " "
        estimate = f" _({task.estimate.strip()})_" if task.estimate.strip() else ""
        lines.append(f"- [{done}] **{task.id}**: {task.title or task.id}{estimate}")
        summary = _task_summary_line(task.description)
        if summary:
            lines.append(f"  {summary}")
        if task.files:
            lines.append("  - Files: " + ", ".join(f"`{f}`" for f in task.files))
        if task.verify.strip():
            lines.append(f"  - Verify: {task.verify.strip()}")
    lines += ["</tasks>", ""]
    touched = list(dict.fromkeys(f for t in tasks for f in t.files))
    if touched:
        lines += ["## Files Likely Touched", ""] + [f"- {f}" for f in touched] + [""]
    return "\n".join(lines).rstrip() + "\n"


def _list_block(values: object) -> list[str]:
    if isinstance(values, list) and values:
        return [f"  - {v}" for v in values]
    return ["  - (none)"]


def render_task_summary(task: Task) -> str:
    """A task SUMMARY in the shape of ``templates/task-summary.md`` from the ``gsd_task_complete`` fields."""
    s = task.summary or {}
    lines = [
        "---",
        f"id: {task.id}",
        f"parent: {task.slice_id}",
        f"milestone: {task.milestone_id}",
        "key_files:",
        *_list_block(s.get("keyFiles")),
        "key_decisions:",
        *_list_block(s.get("keyDecisions")),
        f"verification_result: {'passed' if not task.blocker_discovered else 'blocked'}",
        f"blocker_discovered: {'true' if task.blocker_discovered else 'false'}",
        "---",
        "",
        f"# {task.id}: {task.title or task.id}",
        "",
        f"**{s.get('oneLiner', '')}**",
        "",
    ]
    for label, key in (
        ("What Happened", "narrative"),
        ("Verification", "verification"),
        ("Deviations", "deviations"),
        ("Known Issues", "knownIssues"),
        ("Failure Modes", "failureModes"),
        ("Load Profile", "loadProfile"),
        ("Negative Tests", "negativeTests"),
    ):
        value = s.get(key)
        if isinstance(value, str) and value.strip():
            lines += [f"## {label}", "", value.strip(), ""]
    evidence = s.get("verificationEvidence")
    if isinstance(evidence, list) and evidence:
        lines += [
            "## Verification Evidence",
            "",
            "| # | Command | Exit Code | Verdict | Duration |",
            "|---|---------|-----------|---------|----------|",
        ]
        for i, row in enumerate(evidence, 1):
            if isinstance(row, Mapping):
                lines.append(
                    f"| {i} | `{row.get('command', '')}` | {row.get('exitCode', '')} | {row.get('verdict', '')} | {row.get('durationMs', '')}ms |"
                )
            else:
                lines.append(f"| {i} | `{row}` |  |  |  |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_slice_summary(slice_: Slice) -> str:
    """A slice SUMMARY in the shape of ``templates/slice-summary.md`` from the ``gsd_slice_complete`` fields."""
    s = slice_.summary or {}
    lines = [
        "---",
        f"id: {slice_.id}",
        f"milestone: {slice_.milestone_id}",
        "key_files:",
        *_list_block(s.get("keyFiles")),
        "key_decisions:",
        *_list_block(s.get("keyDecisions")),
        "patterns_established:",
        *_list_block(s.get("patternsEstablished")),
        "observability_surfaces:",
        *_list_block(s.get("observabilitySurfaces")),
        "---",
        "",
        f"# {slice_.id}: {s.get('sliceTitle') or slice_.title}",
        "",
        f"**{s.get('oneLiner', '')}**",
        "",
    ]
    for label, key in (
        ("What Happened", "narrative"),
        ("Verification", "verification"),
        ("Operational Readiness", "operationalReadiness"),
        ("Deviations", "deviations"),
        ("Known Limitations", "knownLimitations"),
        ("Follow-ups", "followUps"),
    ):
        value = s.get(key)
        if isinstance(value, str) and value.strip():
            lines += [f"## {label}", "", value.strip(), ""]
    return "\n".join(lines).rstrip() + "\n"


def render_milestone_summary(milestone: Milestone) -> str:
    """A milestone SUMMARY in the shape of ``templates/milestone-summary.md`` from ``gsd_complete_milestone``."""
    s = milestone.summary or {}
    lines = [
        "---",
        f"id: {milestone.id}",
        f"title: {s.get('title') or milestone.title}",
        "---",
        "",
        f"# {milestone.id}: {s.get('title') or milestone.title}",
        "",
        f"**{s.get('oneLiner', '')}**",
        "",
    ]
    for label, key in (
        ("Narrative", "narrative"),
        ("Success Criteria Results", "successCriteriaResults"),
        ("Definition of Done Results", "definitionOfDoneResults"),
        ("Requirement Outcomes", "requirementOutcomes"),
        ("Deviations", "deviations"),
        ("Follow-ups", "followUps"),
    ):
        value = s.get(key)
        lines += [
            f"## {label}",
            "",
            (value or "Not provided.").strip() if isinstance(value, str) else "Not provided.",
            "",
        ]
    for label, key in (
        ("Key Decisions", "keyDecisions"),
        ("Key Files", "keyFiles"),
        ("Lessons Learned", "lessonsLearned"),
    ):
        values = s.get(key)
        lines += (
            [f"## {label}", ""]
            + ([f"- {v}" for v in values] if isinstance(values, list) and values else ["- (none)"])
            + [""]
        )
    return "\n".join(lines).rstrip() + "\n"


def render_validation(milestone: Milestone) -> str:
    """``<MID>-VALIDATION.md`` in the shape of ``templates/milestone-validation.md``."""
    v = milestone.validation or {}
    lines = [
        "---",
        f"verdict: {v.get('verdict', '')}",
        f"remediation_round: {v.get('remediationRound', 0)}",
        "---",
        "",
        f"# Milestone Validation: {milestone.id}",
        "",
    ]
    for label, key in (
        ("Success Criteria Checklist", "successCriteriaChecklist"),
        ("Slice Delivery Audit", "sliceDeliveryAudit"),
        ("Cross-Slice Integration", "crossSliceIntegration"),
        ("Requirement Coverage", "requirementCoverage"),
        ("Verification Classes", "verificationClasses"),
        ("Verdict Rationale", "verdictRationale"),
        ("Remediation Plan", "remediationPlan"),
    ):
        value = v.get(key)
        if isinstance(value, str) and value.strip():
            lines += [f"## {label}", "", value.strip(), ""]
    return "\n".join(lines).rstrip() + "\n"


def render_decisions(rows: PiRows) -> str:
    """``DECISIONS.md``: the register of ``templates/decisions.md``, one row per decision."""
    lines = [
        "# Decisions Register",
        "",
        "<!-- Rendered from the GSD database. Do not edit this file.",
        "     Save a decision with gsd_decision_save; to reverse a decision,",
        "     save a new one that supersedes it. -->",
        "",
        "| # | When | Scope | Decision | Choice | Rationale | Revisable? | Made By |",
        "|---|------|-------|----------|--------|-----------|------------|---------|",
    ]
    for d in sorted(rows.decisions.values(), key=lambda d: d.id):
        decision = d.decision + (f" (superseded by {d.superseded_by})" if d.superseded_by else "")
        cells = [d.id, d.when_context, d.scope, decision, d.choice, d.rationale, d.revisable, d.made_by]
        lines.append("| " + " | ".join(c.replace("|", "\\|").replace("\n", " ") for c in cells) + " |")
    return "\n".join(lines) + "\n"


_REQ_SECTIONS = (
    ("Active", "active"),
    ("Validated", "validated"),
    ("Deferred", "deferred"),
    ("Blocked", "blocked"),
    ("Out of Scope", "out-of-scope"),
)


def render_requirements(rows: PiRows) -> str:
    """``REQUIREMENTS.md`` grouped by status, entries in the shape of ``templates/requirements.md``."""
    saved = rows.artifact(None, None, None, "REQUIREMENTS")
    lines = ["# Requirements", ""]
    for heading, status in _REQ_SECTIONS:
        reqs = [
            r
            for r in sorted(rows.requirements.values(), key=lambda r: r.id)
            if r.status.lower().replace(" ", "-") == status
        ]
        if not reqs:
            continue
        lines += [f"## {heading}", ""]
        for r in reqs:
            lines += [
                f"### {r.id} — {r.description.splitlines()[0][:80] if r.description else r.id}",
                "",
                f"- Class: {r.cls}",
                f"- Status: {r.status}",
                f"- Description: {r.description}",
                f"- Why it matters: {r.why}",
                f"- Source: {r.source}",
                f"- Primary owning slice: {r.primary_owner or 'none yet'}",
                f"- Supporting slices: {r.supporting_slices or 'none'}",
                f"- Validation: {r.validation or 'unmapped'}",
                f"- Notes: {r.notes}",
                "",
            ]
    if len(lines) == 2 and saved is not None:
        return saved.content.rstrip() + "\n"
    return "\n".join(lines).rstrip() + "\n"


def render_state(rows: PiRows, position: Position | None) -> str:
    """``STATE.md`` in the shape of ``templates/state.md``."""
    pos = position or Position(phase="pre-planning")
    counts = {s: 0 for _, s in _REQ_SECTIONS}
    for r in rows.requirements.values():
        key = r.status.lower().replace(" ", "-")
        counts[key] = counts.get(key, 0) + 1
    decisions = sorted(rows.decisions.values(), key=lambda d: d.id)[-3:]
    lines = [
        "# GSD State",
        "",
        f"**Active Milestone:** {pos.milestone or '(none)'}{': ' + pos.milestone_title if pos.milestone_title else ''}",
        f"**Active Slice:** {pos.slice or '(none)'}{': ' + pos.slice_title if pos.slice_title else ''}",
        f"**Active Task:** {pos.task or '(none)'}{': ' + pos.task_title if pos.task_title else ''}",
        f"**Phase:** {pos.phase}",
        f"**Next Action:** {pos.next_action}",
        f"**Requirements Status:** {counts.get('active', 0)} active · {counts.get('validated', 0)} validated · "
        f"{counts.get('deferred', 0)} deferred · {counts.get('out-of-scope', 0)} out of scope",
        "",
        "## Recent Decisions",
        "",
        *([f"- {d.id}: {d.decision} — {d.choice}" for d in decisions] or ["- (none)"]),
        "",
        "## Blockers",
        "",
        *([f"- {b}" for b in pos.blockers] or ["- (none)"]),
    ]
    return "\n".join(lines) + "\n"


def render_captures(rows: PiRows) -> str:
    """``CAPTURES.md``: the captures and their classifications."""
    lines = ["# Captures", ""]
    for c in rows.captures.values():
        lines += [f"### {c.id}", "", c.text, "", f"- Status: {c.status}"]
        if c.classification:
            lines += [
                f"- Classification: {c.classification}",
                f"- Resolution: {c.resolution}",
                f"- Rationale: {c.rationale}",
            ]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_overrides(rows: PiRows) -> str:
    """``OVERRIDES.md``: the active and resolved overrides."""
    lines = ["# Overrides", ""]
    for o in rows.overrides.values():
        lines += [f"### {o.id} ({'resolved' if o.resolved else 'active'})", "", o.content, ""]
    return "\n".join(lines).rstrip() + "\n"


def render_files(rows: PiRows, position: Position | None = None) -> dict[str, str]:
    """Every projected file of the rows: path (workspace-relative) -> text."""
    out: dict[str, str] = {}
    for artifact in rows.artifacts.values():
        out[artifact.path] = artifact.content.rstrip() + "\n"
    if rows.decisions:
        out[paths.root_file("DECISIONS")] = render_decisions(rows)
    if rows.requirements:
        out[paths.root_file("REQUIREMENTS")] = render_requirements(rows)
    if rows.captures:
        out[paths.root_file("CAPTURES")] = render_captures(rows)
    if rows.overrides:
        out[paths.root_file("OVERRIDES")] = render_overrides(rows)
    for mid, milestone in rows.milestones.items():
        slices = rows.milestone_slices(mid)
        if slices or milestone.vision:
            out[paths.milestone_file(mid, "ROADMAP")] = render_roadmap(milestone, slices)
        if milestone.validation:
            out[paths.milestone_file(mid, "VALIDATION")] = render_validation(milestone)
        if milestone.summary:
            out[paths.milestone_file(mid, "SUMMARY")] = render_milestone_summary(milestone)
        for s in slices:
            tasks = rows.slice_tasks(mid, s.id)
            gates = rows.slice_gates(mid, s.id)
            if s.planned or tasks:
                out[paths.slice_file(mid, s.id, "PLAN")] = render_slice_plan(s, tasks, gates)
            if s.summary:
                out[paths.slice_file(mid, s.id, "SUMMARY")] = s.full_summary_md or render_slice_summary(s)
            if s.uat_content:
                out[paths.slice_file(mid, s.id, "UAT")] = s.uat_content.rstrip() + "\n"
            for t in tasks:
                out[paths.task_file(mid, s.id, t.id, "PLAN")] = render_task_plan(
                    t, [g for g in gates if g.task_id == t.id]
                )
                if t.summary:
                    out[paths.task_file(mid, s.id, t.id, "SUMMARY")] = (
                        t.full_summary_md or render_task_summary(t)
                    )
    if position is not None:
        out[paths.root_file("STATE")] = render_state(rows, position)
    return out


async def write_projection(
    workspace: Workspace, before: PiRows | None, after: PiRows, position: Position | None = None
) -> list[str]:
    """Write the files of ``after`` whose text differs from ``before``'s projection; returns their paths.

    Writing is idempotent (the same rows give the same text), so a tool call repeated after a crash
    rewrites the same files.
    """
    old = render_files(before, position) if before is not None else {}
    new = render_files(after, position)
    written: list[str] = []
    for path, text in new.items():
        if old.get(path) == text and await workspace.exists(path):
            continue
        await workspace.write_text(path, text)
        written.append(path)
    return written


async def render_plan_projection(workspace: Workspace, rows: PiRows, mid: str, sid: str) -> str:
    """Re-render a slice PLAN from the rows (``renderPlanFromDb``, the projection heal); returns its path."""
    slice_ = rows.slices[f"{mid}/{sid}"]
    path = paths.slice_file(mid, sid, "PLAN")
    await workspace.write_text(
        path, render_slice_plan(slice_, rows.slice_tasks(mid, sid), rows.slice_gates(mid, sid))
    )
    return path


__all__ = [
    "render_decisions",
    "render_files",
    "render_milestone_summary",
    "render_plan_projection",
    "render_requirements",
    "render_roadmap",
    "render_slice_plan",
    "render_slice_summary",
    "render_state",
    "render_task_plan",
    "render_task_summary",
    "render_validation",
    "write_projection",
]
