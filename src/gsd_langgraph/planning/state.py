"""STATE.md: body fields, the frontmatter mirror, transitions and the Deferred Verification and Needs Human sections.

Port of upstream ``state-md-schema``, ``state-document`` and the transitions of ``state-transition``
that the flow calls (begin phase, planned phase, complete phase), plus the two sections that the
autonomous driver writes.  A body field is read as ``**Name:** value``, ``Name: value`` or a
two-column table row; a write changes only that value.  The frontmatter mirrors the body
(``status``, ``current_phase``, ``progress`` ...) according to :data:`STATE_FIELD_SCHEMA`.
"""

from __future__ import annotations

import contextlib
import re
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from gsd_langgraph.planning.frontmatter import (
    FrontmatterWriteRefused,
    extract_frontmatter,
    frontmatter_block,
    is_unparseable,
    render_field,
    splice_frontmatter_field,
    strip_frontmatter,
)
from gsd_langgraph.planning.markdown import Table, find_tables, split_table_row
from gsd_langgraph.planning.phase_id import compare_phase_num, phase_key
from gsd_langgraph.planning.status import clamp_percent, render_progress_bar

STATUS_LIFECYCLE_ENUM = ("unknown", "paused", "executing", "planning", "discussing", "verifying", "completed")


class StateFieldSchema(BaseModel):
    """One frontmatter key of STATE.md (upstream ``STATE_FIELD_SCHEMA`` row)."""

    type: str
    cardinality: str
    source: str
    preservation: str
    emitted: str
    enum: tuple[str, ...] | None = None
    body_source: tuple[str, ...] = ()
    body_label: str | None = None


def _f(type_: str, card: str, source: str, pres: str, emitted: str, **kw: Any) -> StateFieldSchema:
    return StateFieldSchema(
        type=type_, cardinality=card, source=source, preservation=pres, emitted=emitted, **kw
    )


STATE_FIELD_SCHEMA: dict[str, StateFieldSchema] = {
    "gsd_state_version": _f("string", "one", "free", "derive", "always"),
    "milestone": _f("string", "optional", "external", "preserve-if-placeholder", "when-present"),
    "milestone_name": _f("string", "optional", "external", "preserve-if-placeholder", "when-present"),
    "current_phase": _f(
        "string",
        "optional",
        "body",
        "preserve-when-unchanged",
        "when-present",
        body_source=("Current Phase",),
        body_label="Current Phase",
    ),
    "current_phase_name": _f(
        "string",
        "optional",
        "curated",
        "preserve-when-unchanged",
        "when-present",
        body_source=("Current Phase Name",),
        body_label="Current Phase Name",
    ),
    "current_plan": _f(
        "string",
        "optional",
        "body",
        "preserve-when-unchanged",
        "when-present",
        body_source=("Current Plan",),
        body_label="Current Plan",
    ),
    "status": _f(
        "string",
        "one",
        "body",
        "preserve-when-unchanged",
        "always",
        enum=STATUS_LIFECYCLE_ENUM,
        body_source=("Status",),
        body_label="Status",
    ),
    "stopped_at": _f(
        "string",
        "optional",
        "body",
        "preserve-when-unchanged",
        "when-present",
        body_source=("Stopped At", "Stopped at"),
        body_label="Stopped At",
    ),
    "paused_at": _f(
        "string",
        "optional",
        "body",
        "preserve-when-unchanged",
        "when-present",
        body_source=("Paused At",),
        body_label="Paused At",
    ),
    "last_updated": _f("string", "one", "free", "derive", "always"),
    "last_activity": _f(
        "string", "optional", "body", "derive", "when-present", body_source=("Last Activity", "Last activity")
    ),
    "last_activity_desc": _f(
        "string",
        "optional",
        "body",
        "preserve-when-unchanged",
        "when-present",
        body_source=("Last Activity Description",),
        body_label="Last Activity Description",
    ),
    "state_head": _f("string", "optional", "free", "derive", "when-present"),
    "progress": _f("object", "optional", "curated", "preserve-always", "when-present"),
}
for _k in ("total_phases", "completed_phases", "total_plans", "completed_plans", "percent"):
    STATE_FIELD_SCHEMA[f"progress.{_k}"] = _f("number", "optional", "disk", "derive", "when-present")

STATUS_EXACT_TOKENS = {
    "paused": "paused",
    "stopped": "paused",
    "executing": "executing",
    "in progress": "executing",
    "ready to execute": "executing",
    "planning": "planning",
    "ready to plan": "planning",
    "planning complete": "planning",
    "discussing": "discussing",
    "verifying": "verifying",
    "completed": "completed",
    "done": "completed",
    "complete": "completed",
    "phase complete": "completed",
    "phase complete — ready for verification": "verifying",
    "all phases complete": "completed",
}
_STATUS_ANCHORED = (
    (re.compile(r"^executing phase\s+\S+$"), "executing"),
    (re.compile(r"^planning phase\s+\S+$"), "planning"),
    (re.compile(r"^verifying phase\s+\S+$"), "verifying"),
    (re.compile(r"^phase\s+\S+\s+complete$"), "completed"),
    (re.compile(r"^\S+\s+milestone complete$"), "completed"),
    (re.compile(r"^complete\s*[✓✔✅☑]?$"), "completed"),
)


def normalize_state_status(status: str | None, paused_at: object = None) -> str:
    """The lifecycle token of a body ``Status`` value (anchored recognition: prose is passed through verbatim)."""
    if paused_at:
        return "paused"
    if not status:
        return "unknown"
    key = re.sub(r"\s+", " ", status.strip().lower())
    if key in STATUS_EXACT_TOKENS:
        return STATUS_EXACT_TOKENS[key]
    for pattern, token in _STATUS_ANCHORED:
        if pattern.match(key):
            return token
    return status


# -- body fields -------------------------------------------------------------------------------


def is_unfilled_field_value(value: str | None) -> bool:
    """True for a missing value, an empty one and a template placeholder (``[...]``)."""
    return value is None or value.strip() == "" or value.strip().startswith("[")


def _row_field(content: str, name: str) -> tuple[int, int, str] | None:
    pos = 0
    for line in re.split(r"(?<=\n)", content):
        stripped = line.rstrip("\r\n")
        if stripped.startswith("|") and stripped.count("|") == 3 and stripped.rstrip().endswith("|"):
            cells = split_table_row(stripped)
            if len(cells) == 2 and not re.match(r"^:?-+:?$", cells[0]):
                first = stripped.index("|", 1)
                raw_cell = stripped[1:first]
                if re.sub(r"[*_`\s:]", "", raw_cell).lower() == re.sub(r"[*_`\s:]", "", name).lower():
                    close = stripped.index("|", first + 1)
                    vs = first + 1
                    while stripped[vs] in " \t":
                        vs += 1
                    ve = close
                    while ve - 1 >= vs and stripped[ve - 1] in " \t":
                        ve -= 1
                    return pos + vs, pos + ve, stripped[vs:ve]
        pos += len(line)
    return None


def state_extract_field(content: str, name: str) -> str | None:
    """The value of a body field (``**Name:** v``, ``Name: v`` or a table row), or ``None``."""
    esc = re.escape(name)
    m = re.search(rf"^[ \t]*\*\*{esc}:\*\*[ \t]*(.+)", content, re.I | re.M)
    if m:
        return m.group(1).strip()
    m = re.search(rf"^{esc}:[ \t]*(.+)", content, re.I | re.M)
    if m:
        return m.group(1).strip()
    hit = _row_field(content, name)
    return hit[2].strip() if hit else None


def state_replace_field(content: str, name: str, value: str) -> str | None:
    """Replace a body field's value, leaving the rest byte for byte; ``None`` when the field is absent or the value has a line break."""
    if re.search(r"[\r\n  ]", value):
        return None
    esc = re.escape(name)
    bold = re.search(rf"^([ \t]*\*\*{esc}:\*\*)([ \t]*)(.*)$", content, re.I | re.M)
    if bold:
        sep = bold.group(2) if bold.group(2) else (" " if value else "")
        return content[: bold.start()] + bold.group(1) + sep + value + content[bold.end() :]
    plain = re.search(rf"^({esc}:[ \t]*)(.*)$", content, re.I | re.M)
    if plain:
        prefix = plain.group(1)
        return (
            content[: plain.start()]
            + (prefix if prefix.endswith((" ", "\t")) or not value else prefix + " ")
            + value
            + content[plain.end() :]
        )
    hit = _row_field(content, name)
    if hit:
        return content[: hit[0]] + value + content[hit[1] :]
    return None


def state_replace_field_with_fallback(content: str, primary: str, fallback: str | None, value: str) -> str:
    """Replace ``primary``, else ``fallback``, else return ``content`` unchanged."""
    out = state_replace_field(content, primary, value)
    if out is not None:
        return out
    if fallback:
        out = state_replace_field(content, fallback, value)
        if out is not None:
            return out
    return content


def milestone_switch(content: str, version: str, name: str, *, today: str, now: str) -> str:
    """STATE.md reset for a new milestone (upstream ``milestoneSwitchCore``).

    The frontmatter is rebuilt (``gsd_state_version`` kept; ``milestone``, ``milestone_name``,
    ``status: planning``, ``last_updated``, ``last_activity`` and zeroed ``progress``) and the body of
    ``## Current Position`` becomes the defining-requirements start; the rest of the body is kept.
    """
    existing = extract_frontmatter(content) if frontmatter_block(content) else {}
    body = strip_frontmatter(content) if frontmatter_block(content) else content
    resolved = name.strip() or "milestone"
    reset = (
        "\nPhase: Not started (defining requirements)\nPlan: —\nStatus: Defining requirements\n"
        f"Last activity: {today} — Milestone {version} started\n\n"
    )
    span = current_position_slice(body)
    if span is not None:
        new_body = body[: span[0]] + reset + body[span[1] :]
    else:
        preface = body if body.strip() else "# Project State\n"
        new_body = f"{preface.rstrip()}\n\n## Current Position\n{reset}"
    version_field = existing.get("gsd_state_version") or "1.0"
    fields: dict[str, Any] = {
        "gsd_state_version": version_field,
        "milestone": version,
        "milestone_name": resolved,
        "status": "planning",
        "last_updated": now,
        "last_activity": today,
        "progress": {
            "total_phases": 0,
            "completed_phases": 0,
            "total_plans": 0,
            "completed_plans": 0,
            "percent": 0,
        },
    }
    yaml_text = "\n".join(render_field(k, v) for k, v in fields.items())
    return f"---\n{yaml_text}\n---\n\n{new_body.lstrip(chr(10))}"


def current_position_slice(body: str) -> tuple[int, int] | None:
    """Offsets of the body of the ``## Current Position`` section."""
    m = re.search(r"^#{2,3}[ \t]+Current Position[ \t]*$", body, re.I | re.M)
    if not m:
        return None
    start = m.end() + 1
    nxt = re.search(r"^##[ \t]+\S", body[start:], re.M)
    end = start + nxt.start() - 1 if nxt else len(body)
    return start, max(start, end)


# -- frontmatter mirror ---------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def sync_state_frontmatter(
    content: str, *, progress: dict[str, int] | None = None, now: str | None = None
) -> str:
    """Rewrite STATE.md's frontmatter mirror from its body.

    ``status`` is the normalised body ``Status``; ``current_phase``, ``current_phase_name``,
    ``current_plan``, ``stopped_at``, ``last_activity`` follow their body fields when present;
    ``last_updated`` is set; ``progress`` takes the given numbers.  A document without frontmatter
    gets a block.  An unparseable block is left as it is.
    """
    block = frontmatter_block(content)
    body = strip_frontmatter(content) if block else content
    if block is None:
        content = "---\ngsd_state_version: '1.0'\n---\n" + content
        block = frontmatter_block(content)
    fm = extract_frontmatter(content)
    if is_unparseable(fm):
        return content
    values: dict[str, Any] = {}
    for key, schema in STATE_FIELD_SCHEMA.items():
        if "." in key or not schema.body_source or key == "last_activity":
            continue
        for label in schema.body_source:
            v = state_extract_field(body, label)
            if v is not None and not is_unfilled_field_value(v):
                values[key] = v
                break
    if "Status" in {s for sch in STATE_FIELD_SCHEMA.values() for s in sch.body_source}:
        values["status"] = normalize_state_status(
            state_extract_field(body, "Status"), state_extract_field(body, "Paused At")
        )
    phase_field = state_extract_field(body, "Current Phase") or state_extract_field(body, "Phase")
    if phase_field and "current_phase" not in values:
        m = re.match(r"^\s*(?:Phase\s+)?(\d+[A-Z]?(?:\.\d+)*)", phase_field, re.I)
        if m:
            values["current_phase"] = m.group(1)
    activity = state_extract_field(body, "Last Activity") or state_extract_field(body, "Last activity")
    if activity and not is_unfilled_field_value(activity):
        values["last_activity"] = activity
    values["last_updated"] = now or _now_iso()
    for key, value in values.items():
        if fm.get(key) != value:
            try:
                content = splice_frontmatter_field(content, key, value)
            except FrontmatterWriteRefused:
                continue
    if progress:
        with contextlib.suppress(FrontmatterWriteRefused):
            content = splice_frontmatter_field(content, "progress", {k: str(v) for k, v in progress.items()})
    return content


# -- transitions -------------------------------------------------------------------------------


def _next_phase_wording(status: str | None, plan_count: int, summary_count: int) -> dict[str, str]:
    if status == "PLANNED":
        return {"status": "Ready to execute", "current_plan": "Not started", "stopped_at": "ready to execute"}
    if status == "IN_PROGRESS":
        return {
            "status": "Ready to execute",
            "current_plan": str(summary_count + 1),
            "stopped_at": "ready to execute",
        }
    if status in ("EXECUTED", "NEEDS_REVIEW"):
        return {
            "status": "Phase complete — ready for verification",
            "current_plan": str(plan_count),
            "stopped_at": "ready to verify",
        }
    return {"status": "Ready to plan", "current_plan": "Not started", "stopped_at": "ready to plan"}


def is_state_past_phase(content: str, phase: str) -> bool:
    """True when STATE.md's current phase is later than ``phase``."""
    fm = extract_frontmatter(content)
    raw = fm.get("current_phase") if isinstance(fm.get("current_phase"), str) else None
    if raw is None or not raw.strip():
        body = strip_frontmatter(content)
        raw = state_extract_field(body, "Current Phase") or state_extract_field(body, "Phase")
    if raw is None:
        return False
    m = re.match(r"^\s*(?:phase\s+)?(\d+(?:\.\d+)*)", raw, re.I)
    return m is not None and compare_phase_num(m.group(1), phase) > 0


class StateTransition(BaseModel):
    """The new STATE.md content and the fields that changed."""

    content: str
    updated: list[str] = Field(default_factory=list)


def begin_phase(
    content: str, *, phase: str, name: str | None, plan_count: int | None, today: str, start_plan: int = 1
) -> StateTransition:
    """STATE.md when a phase starts executing (``Status: Executing Phase N``, current plan, last activity)."""
    updated: list[str] = []
    body = strip_frontmatter(content) if frontmatter_block(content) else content

    def try_field(label: str, value: str) -> None:
        nonlocal body
        out = state_replace_field(body, label, value)
        if out is not None:
            body = out
            updated.append(label)

    resumed = bool(
        re.search(rf"Executing Phase\s+{re.escape(phase)}\b", state_extract_field(body, "Status") or "", re.I)
    )
    try_field("Status", f"Executing Phase {phase}")
    if resumed:
        span = current_position_slice(body)
        if span is not None:
            section = body[span[0] : span[1]]
            resume = f"Last activity: {today} — Phase {phase} execution resumed (wave continue)"
            new_section = re.sub(r"^Last activity:.*$", resume, section, count=1, flags=re.M | re.I)
            if new_section != section:
                body = body[: span[0]] + new_section + body[span[1] :]
                updated.append("Last activity (resume)")
        return StateTransition(content=_reassemble(content, body), updated=updated)
    try_field("Last Activity", today)
    if not resumed:
        try_field("Last Activity Description", f"Phase {phase} execution started")
        try_field("Current Phase", phase)
        if name:
            try_field("Current Phase Name", name)
        try_field("Current Plan", str(start_plan))
        if plan_count is not None:
            try_field("Total Plans in Phase", str(plan_count))
        span = current_position_slice(body)
        if span is not None:
            section = body[span[0] : span[1]]
            label = f"{phase}{f' ({name})' if name else ''} — EXECUTING"
            section = re.sub(r"^Phase:.*$", f"Phase: {label}", section, count=1, flags=re.M)
            section = re.sub(
                r"^Plan:.*$",
                f"Plan: {start_plan} of {plan_count if plan_count is not None else '?'}",
                section,
                count=1,
                flags=re.M,
            )
            section = re.sub(r"^Status:.*$", f"Status: Executing Phase {phase}", section, count=1, flags=re.M)
            section = re.sub(
                r"^Last activity:.*$",
                f"Last activity: {today} — Phase {phase} execution started",
                section,
                count=1,
                flags=re.M | re.I,
            )
            body = body[: span[0]] + section + body[span[1] :]
            updated.append("Current Position")
    return StateTransition(content=_reassemble(content, body), updated=updated)


def planned_phase(
    content: str, *, phase: str, name: str | None, plan_count: int | None, today: str
) -> StateTransition:
    """STATE.md when a phase has been planned (``Status: Ready to execute``)."""
    updated: list[str] = []
    body = strip_frontmatter(content) if frontmatter_block(content) else content
    for label, value in (
        ("Status", "Ready to execute"),
        ("Last Activity", today),
        ("Last Activity Description", f"Phase {phase} planning complete"),
        ("Current Phase", phase),
        ("Current Plan", "Not started"),
        ("Stopped At", "Phase planned, ready to execute"),
    ):
        out = state_replace_field(body, label, value)
        if out is not None:
            body = out
            updated.append(label)
    if name:
        out = state_replace_field(body, "Current Phase Name", name)
        if out is not None:
            body = out
    span = current_position_slice(body)
    if span is not None:
        section = body[span[0] : span[1]]
        section = re.sub(r"^Status:.*$", "Status: Ready to execute", section, count=1, flags=re.M)
        section = re.sub(
            r"^Last activity:.*$",
            f"Last activity: {today} — Phase {phase} planning complete",
            section,
            count=1,
            flags=re.M | re.I,
        )
        if plan_count is not None:
            section = re.sub(r"^Plan:.*$", f"Plan: 0 of {plan_count}", section, count=1, flags=re.M)
        body = body[: span[0]] + section + body[span[1] :]
        updated.append("Current Position")
    return StateTransition(content=_reassemble(content, body), updated=updated)


def complete_phase(
    content: str,
    *,
    phase: str,
    next_phase: str | None,
    next_phase_name: str | None,
    is_last_phase: bool,
    next_phase_status: str | None = None,
    next_phase_plan_count: int = 0,
    next_phase_summary_count: int = 0,
    roadmap_progress: tuple[int | None, int | None] | None = None,
    today: str,
) -> StateTransition:
    """STATE.md after a phase completes (upstream ``completePhaseCore``).

    ``Current Phase`` moves to the next phase (keeping an existing ``of N`` and name), ``Status``
    reads ``All phases complete`` for the last phase and otherwise what the next phase's disk
    state says (``Ready to plan`` / ``Ready to execute`` / ``Phase complete — ready for
    verification``), ``Current Plan``, ``Last activity`` (with the date and description),
    ``Stopped At`` and the completed-phase counters follow.  ``roadmap_progress`` is
    ``(completed_phases, total_phases)`` derived from the ROADMAP.
    """
    updated: list[str] = []
    wording = _next_phase_wording(
        None if is_last_phase else next_phase_status, next_phase_plan_count, next_phase_summary_count
    )
    body = strip_frontmatter(content) if frontmatter_block(content) else content
    value = next_phase or phase
    existing = state_extract_field(body, "Current Phase") or state_extract_field(body, "Phase")
    new_phase = str(value)
    if existing:
        total = re.search(r"of\s+(\d+)", existing)
        name_m = re.search(r"\(([^)]+)\)", existing)
        if total:
            name_part = (
                f" ({next_phase_name})" if next_phase_name else (f" ({name_m.group(1)})" if name_m else "")
            )
            new_phase = f"{value} of {total.group(1)}{name_part}"
        elif next_phase_name:
            new_phase = f"{value} — {next_phase_name}"
    after = state_replace_field_with_fallback(body, "Current Phase", "Phase", new_phase)
    if after != body:
        body = after
        updated.append("Current Phase")
    if next_phase_name:
        out = state_replace_field(body, "Current Phase Name", next_phase_name)
        if out:
            body = out
            updated.append("Current Phase Name")
    status_value = "All phases complete" if is_last_phase else wording["status"]
    after = state_replace_field_with_fallback(body, "Status", None, status_value)
    if after != body:
        body = after
        updated.append("Status")
    span = current_position_slice(body)
    if span is not None:
        section = body[span[0] : span[1]]
        new_section = state_replace_field_with_fallback(
            section, "Current Plan", "Plan", wording["current_plan"]
        )
        body = body[: span[0]] + new_section + body[span[1] :]
        if new_section != section:
            updated.append("Current Plan")
    else:
        after = state_replace_field_with_fallback(body, "Current Plan", "Plan", wording["current_plan"])
        if after != body:
            body = after
            updated.append("Current Plan")
    description = f"Phase {phase} complete{f', transitioned to Phase {next_phase}' if next_phase else ''}"
    if re.search(r"^Last activity:", body, re.M):
        out = state_replace_field(body, "Last activity", f"{today} — {description}")
    else:
        out = state_replace_field(body, "Last Activity", today)
    if out:
        body = out
        updated.append("Last Activity")
    out = state_replace_field(body, "Last Activity Description", description)
    if out:
        body = out
        updated.append("Last Activity Description")
    stopped = (
        f"Phase {phase} complete — all phases complete"
        if is_last_phase
        else f"Phase {phase} complete{f', {wording["stopped_at"]} Phase {next_phase}' if next_phase else ''}"
    )
    after = state_replace_field_with_fallback(body, "Stopped At", "Stopped at", stopped)
    if after != body:
        body = after
        updated.append("Stopped At")
    completed_raw = state_extract_field(body, "Completed Phases")
    progress: dict[str, int] | None = None
    if completed_raw is not None:
        try:
            recorded = int(completed_raw)
        except ValueError:
            recorded = 0
        new_completed, total_phases = recorded, None
        if roadmap_progress and roadmap_progress[0] is not None and roadmap_progress[0] >= recorded:
            new_completed = roadmap_progress[0]
        if roadmap_progress and roadmap_progress[1] is not None:
            total_phases = roadmap_progress[1]
        out = state_replace_field(body, "Completed Phases", str(new_completed))
        if out is not None and out != body:
            body = out
            updated.append("Completed Phases")
        total_raw = state_extract_field(body, "Total Phases")
        total_phases = total_phases or (int(total_raw) if total_raw and total_raw.isdigit() else None)
        if total_phases and total_phases > 0:
            percent = clamp_percent(new_completed, total_phases)
            out = state_replace_field(body, "Progress", f"{percent}%")
            if out is not None and out != body:
                body = out
                updated.append("Progress")
            body = re.sub(r"(percent:\s*)\d+", rf"\g<1>{percent}", body, count=1)
            progress = {"completed_phases": new_completed, "percent": percent}
    elif roadmap_progress and roadmap_progress[0] is not None and roadmap_progress[1]:
        progress = {
            "completed_phases": roadmap_progress[0],
            "percent": clamp_percent(roadmap_progress[0], roadmap_progress[1]),
        }
    result = _reassemble(content, body)
    result = sync_state_frontmatter(result, progress=progress)
    return StateTransition(content=result, updated=updated)


def _reassemble(original: str, body: str) -> str:
    block = frontmatter_block(original)
    if block is None:
        return body
    bom, text, rest = block
    # ``strip_frontmatter`` also removes the whitespace after the block; restore it.
    lead = rest[: len(rest) - len(rest.lstrip())]
    return bom + text + (lead if lead else "\n") + body


def replace_body_fields(content: str, fields: dict[str, tuple[str, str | None]]) -> str:
    """Replace body fields of a whole STATE.md (frontmatter excluded): ``{label: (value, fallback label)}``."""
    body = strip_frontmatter(content) if frontmatter_block(content) else content
    for label, (value, fallback) in fields.items():
        body = state_replace_field_with_fallback(body, label, fallback, value)
    return _reassemble(content, body)


def render_progress_line(completed: int, total: int, width: int = 10) -> str:
    """``[█████░░░░░] 50%`` for the ``Progress:`` line."""
    percent = clamp_percent(completed, total)
    return f"[{render_progress_bar(percent, width)}] {percent}%"


# -- Deferred Verification and Needs Human -------------------------------------------------------

DEFERRED_STATES = {
    "verification_deferred_human": "/gsd:verify-work {phase}",
    "verification_deferred_gaps": "/gsd:plan-phase {phase} --gaps",
}
NEEDS_HUMAN_STATE = "needs_human"


class SectionRow(BaseModel):
    """A row of the Deferred Verification or Needs Human table."""

    phase: str
    state: str
    resume: str


def _section_span(content: str, heading: str) -> tuple[int, int] | None:
    m = re.search(rf"^##[ \t]+{re.escape(heading)}[ \t]*$", content, re.I | re.M)
    if not m:
        return None
    nxt = re.search(r"^##[ \t]+\S", content[m.end() :], re.M)
    end = m.end() + nxt.start() if nxt else len(content)
    return m.start(), end


def parse_phase_state_table(content: str, heading: str) -> list[SectionRow]:
    """The rows of the table under ``## <heading>`` (``Phase | State | Resume``)."""
    span = _section_span(content, heading)
    if span is None:
        return []
    section = content[span[0] : span[1]]
    rows: list[SectionRow] = []
    for table in find_tables(section, required=("Phase", "State")):
        for r in table.rows:
            if r.get("Phase", "").strip():
                rows.append(
                    SectionRow(
                        phase=r["Phase"].strip(),
                        state=r.get("State", "").strip(),
                        resume=r.get("Resume", "").strip(),
                    )
                )
    return rows


def parse_deferred_verification(content: str) -> dict[str, str]:
    """``{phase number: resume command}`` of the ``## Deferred Verification`` table (autonomous re-entry drops these phases)."""
    out: dict[str, str] = {}
    for r in parse_phase_state_table(content, "Deferred Verification"):
        template = DEFERRED_STATES.get(r.state)
        if template is not None:
            out[r.phase] = template.format(phase=r.phase)
    return out


def _upsert_row(content: str, heading: str, row: SectionRow, intro: str | None = None) -> str:
    rows = [
        r for r in parse_phase_state_table(content, heading) if phase_key(r.phase) != phase_key(row.phase)
    ]
    rows.append(row)
    rows.sort(key=lambda r: phase_key(r.phase))
    table = "| Phase | State | Resume |\n|-------|-------|--------|\n" + "\n".join(
        f"| {r.phase} | {r.state} | {r.resume} |" for r in rows
    )
    section = f"## {heading}\n\n" + (intro + "\n\n" if intro else "") + table + "\n"
    span = _section_span(content, heading)
    if span is None:
        return content.rstrip("\n") + "\n\n" + section
    return (
        content[: span[0]]
        + section
        + ("\n" if content[span[1] :].strip() else "")
        + content[span[1] :].lstrip("\n")
    )


def record_deferred_verification(content: str, phase: str, state: str) -> str:
    """Append or update the phase's row in ``## Deferred Verification`` (``verification_deferred_human`` or ``_gaps``)."""
    if state not in DEFERRED_STATES:
        raise ValueError(f"unknown deferred state: {state}")
    return _upsert_row(
        content,
        "Deferred Verification",
        SectionRow(phase=phase, state=state, resume=DEFERRED_STATES[state].format(phase=phase)),
    )


def record_needs_human(content: str, phase: str) -> str:
    """Append or update the phase's row in ``## Needs Human`` (a blocker that survived three fix attempts)."""
    row = SectionRow(
        phase=phase, state=NEEDS_HUMAN_STATE, resume=f"resolve blocker, then /gsd:autonomous --from {phase}"
    )
    return _upsert_row(content, "Needs Human", row)


def parse_needs_human(content: str) -> list[SectionRow]:
    """The rows of ``## Needs Human``."""
    return parse_phase_state_table(content, "Needs Human")


_ = Table
