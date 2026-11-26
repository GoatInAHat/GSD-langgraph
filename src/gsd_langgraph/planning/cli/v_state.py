"""``state``: STATE.md reads and updates (``load``, ``get``, ``update``, ``advance-plan``, ``record-metric`` ...)."""

from __future__ import annotations

import json
import re
from typing import Any

from gsd_langgraph.planning.cli import core
from gsd_langgraph.planning.cli.cfg import flat_config
from gsd_langgraph.planning.cli.core import Ctx, json_compact
from gsd_langgraph.planning.cli.dispatch import family, parse, parse_spec, verb
from gsd_langgraph.planning.cli.util import read_state
from gsd_langgraph.planning.frontmatter import extract_frontmatter, strip_frontmatter
from gsd_langgraph.planning.markdown import collect_section, collect_sections, parse_markdown_table
from gsd_langgraph.planning.roadmap import analyze_roadmap
from gsd_langgraph.planning.state import (
    begin_phase,
    complete_phase,
    is_unfilled_field_value,
    planned_phase,
    render_progress_line,
    state_extract_field,
    state_replace_field,
    sync_state_frontmatter,
)

_LINE_BREAK = re.compile("[\r\n  ]")
_FIELD_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9 _\-/()]{0,79}$")
_STATUS_DEFAULTS = ("Ready to plan", "Not started", "Ready to execute")
_UNKNOWN: Any = object()


def _valid_field(ctx: Ctx, command: str, field: str) -> None:
    if not _FIELD_NAME.match(field):
        ctx.error(f"state {command}: invalid field name {json.dumps(field)}")


async def _require_state(ctx: Ctx, *, as_error: bool = False, raw_text: str | None = None) -> str | None:
    content = await read_state(ctx)
    if content is None:
        if as_error:
            ctx.error("STATE.md not found", core.USAGE)
        ctx.output({"error": "STATE.md not found"}, raw_text)
        return None
    return content


async def _write_state(ctx: Ctx, content: str, *, resync: bool = True) -> None:
    if resync:
        content = sync_state_frontmatter(content, now=ctx.now().strftime("%Y-%m-%dT%H:%M:%S.000Z"))
    await ctx.write(ctx.planning_path("STATE.md"), content)


@verb("state-snapshot")
async def state_snapshot_verb(ctx: Ctx, args: list[str]) -> None:
    """``state-snapshot``: a structured parse of STATE.md."""
    parse(ctx, args, "state-snapshot")
    await _snapshot(ctx)


async def _snapshot(ctx: Ctx) -> None:
    content = await read_state(ctx)
    if content is None:
        ctx.output({"error": "STATE.md not found"})
        return
    fm = extract_frontmatter(content)
    body = strip_frontmatter(content)

    def field(fm_key: str | None, *labels: str) -> str | None:
        for label in labels:
            value = state_extract_field(body, label)
            if value is not None:
                return value
        if fm_key and isinstance(fm.get(fm_key), str) and fm[fm_key]:
            return str(fm[fm_key])
        return None

    def prefer_fm(fm_key: str, *labels: str) -> str | None:
        if isinstance(fm.get(fm_key), str) and fm[fm_key]:
            return str(fm[fm_key])
        return field(None, *labels)

    phase_line = field(None, "Current Phase") or field(None, "Phase")
    current_phase = fm.get("current_phase") if isinstance(fm.get("current_phase"), str) else None
    if current_phase is None and phase_line:
        m = re.match(r"^\s*(?:Phase\s+)?(\d+[A-Z]?(?:\.\d+)*)", phase_line, re.I)
        current_phase = m.group(1) if m else None
    name = fm.get("current_phase_name") if isinstance(fm.get("current_phase_name"), str) else None
    if name is None and phase_line:
        m = re.match(
            r"^\s*(?:Phase\s+)?\d+[A-Z]?(?:\.\d+)*\s*(?:of\s+\d+)?\s*[(—–-]+\s*(.*?)\)?\s*$", phase_line, re.I
        )
        name = m.group(1) if m and m.group(1) else None
    total_phases = prefer_fm("total_phases", "Total Phases")
    current_plan = prefer_fm("current_plan", "Current Plan")
    total_plans = prefer_fm("total_plans_in_phase", "Total Plans in Phase")
    status = prefer_fm("status", "Status")
    progress = prefer_fm("progress", "Progress")
    last_activity = prefer_fm("last_activity", "Last Activity", "Last activity")
    last_desc = prefer_fm("last_activity_desc", "Last Activity Description")
    paused_at = prefer_fm("paused_at", "Paused At")

    def to_int(value: str | None) -> int | None:
        m = re.match(r"^\s*(\d+)", value.replace("%", "") if value else "")
        return int(m.group(1)) if m else None

    decisions: list[dict[str, str]] = []
    section = collect_section(body, lambda h: h.text.strip().lower() == "decisions made")
    table = parse_markdown_table(section.body) if section else None
    if table is not None:
        for row in table.rows:
            cells = [str(row.get(c, "")).strip() for c in table.columns]
            cells = [c for c in cells if c]
            if len(cells) >= 3:
                decisions.append({"phase": cells[0], "summary": cells[1], "rationale": cells[2]})
    blockers: list[str] = []
    bsec = collect_section(body, lambda h: h.level == 2 and h.text.strip().lower() == "blockers")
    if bsec:
        blockers = [m.strip() for m in re.findall(r"^-\s+(.+)$", bsec.body, re.M)]
    session: dict[str, Any] = {"last_date": None, "stopped_at": None, "resume_file": None}
    ssec = collect_section(
        body, lambda h: re.match(r"^session( continuity)?$", h.text.strip(), re.I) is not None
    )
    if ssec:
        text = ssec.body
        for key, patterns in (
            (
                "last_date",
                (
                    r"\*\*Last Date:\*\*\s*(.+)",
                    r"^Last Date:\s*(.+)",
                    r"\*\*Last session:\*\*\s*(.+)",
                    r"^Last session:\s*(.+)",
                ),
            ),
            ("stopped_at", (r"\*\*Stopped At:\*\*\s*(.+)", r"^Stopped At:\s*(.+)")),
            ("resume_file", (r"\*\*Resume File:\*\*\s*(.+)", r"^Resume File:\s*(.+)")),
        ):
            for pattern in patterns:
                m = re.search(pattern, text, re.I | re.M)
                if m:
                    session[key] = m.group(1).strip()
                    break
    ctx.output(
        {
            "current_phase": current_phase,
            "current_phase_name": name,
            "total_phases": to_int(total_phases),
            "current_plan": current_plan,
            "total_plans_in_phase": to_int(total_plans),
            "status": status,
            "progress_percent": to_int(progress),
            "last_activity": last_activity,
            "last_activity_desc": last_desc,
            "decisions": decisions,
            "blockers": blockers,
            "paused_at": paused_at,
            "session": session,
        }
    )


async def _load(ctx: Ctx, args: list[str]) -> None:
    config_data = await ctx.config_json() or {}
    config = flat_config(config_data)
    state_raw = await read_state(ctx) or ""
    config_exists = await ctx.exists(ctx.planning_path("config.json"))
    roadmap_exists = await ctx.exists(ctx.planning_path("ROADMAP.md"))
    state_exists = len(state_raw) > 0
    result = {
        "config": config,
        "state_raw": state_raw,
        "state_exists": state_exists,
        "roadmap_exists": roadmap_exists,
        "config_exists": config_exists,
        "planning_dir": ctx.planning,
        "state_path": ctx.planning_path("STATE.md"),
        "roadmap_path": ctx.planning_path("ROADMAP.md"),
        "config_path": ctx.planning_path("config.json"),
        "phases_dir": ctx.tree.phases,
        "debug_dir": ctx.planning_path("debug"),
    }
    if ctx.raw:
        c = config
        lines = [
            f"model_profile={c['model_profile']}",
            f"commit_docs={_lower(c['commit_docs'])}",
            f"branching_strategy={c['branching_strategy']}",
            f"phase_branch_template={c['phase_branch_template']}",
            f"milestone_branch_template={c['milestone_branch_template']}",
            f"parallelization={_lower(c['parallelization'])}",
            f"research={_lower(c['research'])}",
            f"plan_checker={_lower(c['plan_checker'])}",
            f"verifier={_lower(c['verifier'])}",
            f"config_exists={_lower(config_exists)}",
            f"roadmap_exists={_lower(roadmap_exists)}",
            f"state_exists={_lower(state_exists)}",
        ]
        ctx.write_stdout("\n".join(lines))
        return
    ctx.output(result)


def _lower(value: Any) -> str:
    return "true" if value is True else "false" if value is False else str(value)


async def _json(ctx: Ctx, args: list[str]) -> None:
    content = await read_state(ctx)
    if content is None:
        ctx.output({"error": "STATE.md not found"}, "STATE.md not found")
        return
    synced = sync_state_frontmatter(content, now=ctx.now().strftime("%Y-%m-%dT%H:%M:%S.000Z"))
    built = dict(extract_frontmatter(synced))
    ctx.output(built, json.dumps(built, indent=2, ensure_ascii=False))


async def _get(ctx: Ctx, args: list[str]) -> None:
    section = args[2] if len(args) > 2 else None
    content = await read_state(ctx)
    if content is None:
        ctx.error("STATE.md not found")
    if not section:
        ctx.output({"content": content}, content)
        return
    esc = re.escape(section)
    for pattern in (rf"^[ \t]*\*\*{esc}:\*\*[ \t]*(.*)", rf"^{esc}:\s*(.*)"):
        m = re.search(pattern, content, re.I | re.M)
        if m:
            ctx.output({section: m.group(1).strip()}, m.group(1).strip())
            return
    m = re.search(rf"##\s*{esc}\s*\n([\s\S]*?)(?=\n##|$)", content, re.I)
    if m:
        ctx.output({section: m.group(1).strip()}, m.group(1).strip())
        return
    ctx.output({"error": f'Section or field "{section}" not found'}, "")


async def _update(ctx: Ctx, args: list[str]) -> None:
    field = args[2] if len(args) > 2 else None
    value = args[3] if len(args) > 3 else None
    if not field or value is None:
        ctx.error("field and value required for state update")
    _valid_field(ctx, "update", field)
    if _LINE_BREAK.search(value):
        ctx.error(
            f'state update: the value for "{field}" must be a single line (no CR, LF, U+2028 or U+2029)'
        )
    content = await read_state(ctx)
    if content is None:
        ctx.output({"updated": False, "reason": "STATE.md not found"})
        return
    body = strip_frontmatter(content)
    replaced = state_replace_field(body, field, value)
    if replaced is None:
        ctx.output({"updated": False, "reason": f'Field "{field}" not found in STATE.md', "preserved": []})
        return
    await _write_state(ctx, content.replace(body, replaced, 1) if body != content else replaced)
    ctx.output({"updated": True, "preserved": []})


async def _patch(ctx: Ctx, args: list[str]) -> None:
    patches: dict[str, str] = {}
    if len(args) == 3 and args[2].strip().startswith("{"):
        try:
            parsed = json.loads(args[2])
        except ValueError as exc:
            ctx.error(f"state patch: invalid JSON object: {exc}")
        if not isinstance(parsed, dict):
            ctx.error("state patch: JSON input must be an object of field/value pairs.")
        patches = {k: _js_str(v) for k, v in parsed.items() if k and v is not None}
    else:
        for i in range(2, len(args), 2):
            key = re.sub(r"^--", "", args[i])
            if key and i + 1 < len(args):
                patches[key] = args[i + 1]
    for field, value in patches.items():
        _valid_field(ctx, "patch", field)
        if _LINE_BREAK.search(value):
            ctx.error(
                f'state patch: the value for "{field}" must be a single line (no CR, LF, U+2028 or U+2029)'
            )
    content = await read_state(ctx)
    if content is None:
        ctx.error("STATE.md not found")
    body = strip_frontmatter(content)
    updated: list[str] = []
    for field, value in patches.items():
        replaced = state_replace_field(body, field, value)
        if replaced is not None:
            body = replaced
            updated.append(field)
    if updated:
        head = content[: len(content) - len(strip_frontmatter(content))]
        await _write_state(ctx, head + body)
    failed = [f for f in patches if f not in updated]
    ctx.output({"updated": updated, "failed": failed}, "true" if updated else "false")


def _js_str(value: Any) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, dict | list):
        return json_compact(value)
    return str(value)


def _plan_position(content: str) -> tuple[int, int] | None:
    legacy = state_extract_field(content, "Current Plan")
    total = state_extract_field(content, "Total Plans in Phase")
    plan = state_extract_field(content, "Plan")
    n = re.compile(r"^\s*(\d+)\b")
    n_of_m = re.compile(r"^\s*(\d+)\s+of\s+(\d+)", re.I)
    if legacy and total and (n.match(legacy) or n_of_m.match(legacy)) and n.match(total):
        return int((n_of_m.match(legacy) or n.match(legacy)).group(1)), int(n.match(total).group(1))  # type: ignore[union-attr]
    if legacy and n_of_m.match(legacy):
        m = n_of_m.match(legacy)
        return int(m.group(1)), int(m.group(2))  # type: ignore[union-attr]
    if plan and n_of_m.match(plan):
        m = n_of_m.match(plan)
        return int(m.group(1)), int(m.group(2))  # type: ignore[union-attr]
    return None


def _bump(raw: str, new: int) -> str | None:
    m = re.match(r"^\d+", raw)
    return re.sub(r"^\d+", str(new).rjust(len(m.group(0)), "0"), raw, count=1) if m else None


def _replace_if_template(body: str, name: str, defaults: tuple[str, ...], value: str) -> str:
    current = state_extract_field(body, name)
    if current is None:
        return body
    if (
        is_unfilled_field_value(current)
        or current in defaults
        or current.lower().startswith(("ready to", "phase complete"))
    ):
        return state_replace_field(body, name, value) or body
    return state_replace_field(body, name, value) or body


async def _advance_plan(ctx: Ctx, args: list[str]) -> None:
    content = await _require_state(ctx)
    if content is None:
        return
    position = _plan_position(content)
    if position is None:
        ctx.output(
            {
                "error": "Cannot read the plan position from STATE.md. Expected one of: `Current Plan: N` with "
                "`Total Plans in Phase: M`, `Current Plan: N of M`, `Plan: N of M`.",
                "reason": "plan_position_unreadable",
            }
        )
        return
    current, total = position
    today = ctx.local_today()
    body = strip_frontmatter(content)
    head = content[: len(content) - len(body)]
    if current >= total:
        body = _replace_if_template(
            body, "Status", _STATUS_DEFAULTS, "Phase complete — ready for verification"
        )
        for label in ("Last Activity", "Last activity"):
            body = _replace_if_template(body, label, (), today)
        await _write_state(ctx, head + body)
        ctx.output(
            {
                "advanced": False,
                "reason": "last_plan",
                "current_plan": current,
                "total_plans": total,
                "status": "ready_for_verification",
                "updated": ["Status", "Last Activity", "Current Position"],
                "milestone_conflict": None,
            },
            "false",
        )
        return
    new = current + 1
    legacy = state_extract_field(body, "Current Plan")
    plan_field = state_extract_field(body, "Plan")
    if legacy is not None:
        shown = _bump(legacy, new) if legacy else None
        if shown:
            body = state_replace_field(body, "Current Plan", shown) or body
    if plan_field is not None:
        shown = (
            f"{new} of {total}"
            if re.match(r"^\s*\d+\s+of\s+\d+", plan_field, re.I)
            else _bump(plan_field, new)
        )
        if shown:
            body = state_replace_field(body, "Plan", shown) or body
    body = _replace_if_template(body, "Status", _STATUS_DEFAULTS, "Ready to execute")
    for label in ("Last Activity", "Last activity"):
        body = _replace_if_template(body, label, (), today)
    await _write_state(ctx, head + body)
    updated = (["Current Plan"] if legacy is not None else []) + [
        "Status",
        "Last Activity",
        "Current Position",
    ]
    ctx.output(
        {
            "advanced": True,
            "previous_plan": current,
            "current_plan": new,
            "total_plans": total,
            "updated": updated,
            "milestone_conflict": None,
        },
        "true",
    )


async def _record_metric(ctx: Ctx, args: list[str]) -> None:
    a = parse_spec(ctx, args, _spec(("phase", "plan", "duration", "tasks", "files"), 2))
    content = await _require_state(ctx)
    if content is None:
        return
    phase, plan, duration = a["phase"], a["plan"], a["duration"]
    if not phase or not plan or not duration:
        ctx.output({"error": "phase, plan, and duration required"})
        return
    row = f"| Phase {phase} P{plan} | {duration} | {a['tasks'] or '-'} tasks | {a['files'] or '-'} files |"
    created = False
    section = collect_section(
        content, lambda h: re.match(r"^performance metrics$", h.text.strip(), re.I) is not None
    )
    if section is None:
        content = (
            content.rstrip()
            + "\n\n## Performance Metrics\n\n| Plan | Duration | Tasks | Files |\n|------|----------|-------|-------|\n"
            + row
            + "\n"
        )
        created = True
    else:
        lines = section.body.split("\n")
        last_table = max((i for i, ln in enumerate(lines) if ln.strip().startswith("|")), default=-1)
        if last_table == -1:
            table = (
                "\n| Plan | Duration | Tasks | Files |\n|------|----------|-------|-------|\n" + row + "\n"
            )
            content = (
                content[: section.start] + section.body.rstrip("\n") + "\n" + table + content[section.end :]
            )
            created = True
        else:
            lines.insert(last_table + 1, row)
            content = content[: section.start] + "\n".join(lines) + content[section.end :]
    await _write_state(ctx, content, resync=False)
    ctx.output(
        {
            "recorded": True,
            "phase": phase,
            "plan": plan,
            "duration": duration,
            **({"created": True} if created else {}),
        },
        "true",
    )


def _spec(value_flags: tuple[str, ...], positionals: int, boolean: tuple[str, ...] = ()) -> Any:
    from gsd_langgraph.planning.cli.args import ArgSpec as Spec

    return Spec(positionals=positionals, value_flags=value_flags, boolean_flags=boolean)


async def _update_progress(ctx: Ctx, args: list[str]) -> None:
    content = await _require_state(ctx)
    if content is None:
        return
    from gsd_langgraph.planning.plans import scan_phase_plans

    total = completed = 0
    tree = ctx.tree
    for name in await tree.phase_dirs():
        scan = await scan_phase_plans(tree, f"{tree.phases}/{name}")
        total += scan.plan_count
        completed += scan.summary_count
    percent = min(100, round(completed / total * 100)) if total else 0
    bar = render_progress_line(completed, total)
    body = strip_frontmatter(content)
    head = content[: len(content) - len(body)]
    replaced = state_replace_field(body, "Progress", bar)
    if replaced is None:
        ctx.decline_no_op(
            "updated",
            "progress_field_missing",
            'STATE.md has no "Progress" field — update-progress skipped.',
            {"percent": percent, "completed": completed, "total": total},
        )
        return
    await _write_state(ctx, head + replaced)
    ctx.output({"updated": True, "percent": percent, "completed": completed, "total": total, "bar": bar}, bar)


async def _text_arg(ctx: Ctx, value: str | None, file: str | None, flag: str) -> str | None:
    if not file:
        return value
    content = await ctx.read(file)
    if content is None:
        ctx.error(f"--{flag}-file could not be read: {json.dumps(file)} (ENOENT)", core.USAGE)
    return content.rstrip()


def _section_body(content: str, pattern: str) -> Any:
    return collect_sections(
        content,
        lambda h: h.level in (2, 3) and re.match(pattern, h.text.strip(), re.I) is not None,
        level_bounded=False,
    )


async def _add_decision(ctx: Ctx, args: list[str]) -> None:
    a = parse_spec(ctx, args, _spec(("phase", "summary", "summary-file", "rationale", "rationale-file"), 2))
    content = await read_state(ctx)
    if content is None:
        ctx.error("STATE.md not found", core.USAGE)
    summary = await _text_arg(ctx, a["summary"], a["summary-file"], "summary")
    rationale = (await _text_arg(ctx, a["rationale"] or "", a["rationale-file"], "rationale")) or ""
    rationale = rationale if rationale.strip() else ""
    if not summary or not summary.strip():
        ctx.error("summary required — pass a non-blank --summary or --summary-file", core.USAGE)
    phase = a["phase"]
    if not phase:
        phase = state_extract_field(content, "Current Phase") or state_extract_field(content, "Phase") or ""
        m = re.match(r"^\s*(?:Phase\s+)?(\d+[A-Z]?(?:\.\d+)*)", phase, re.I)
        phase = m.group(1) if m else None
    entry = f"- [Phase {phase or '?'}]: {summary}{f' — {rationale}' if rationale else ''}"
    created = False
    found = _section_body(content, r"^(?:Decisions|Decisions Made|Accumulated.*Decisions)$")
    if found:
        sec = found[0]
        # a section ends at the next H2 or H3 heading
        end = len(content)
        for h in __import__(
            "gsd_langgraph.planning.markdown", fromlist=["tokenize_headings"]
        ).tokenize_headings(content):
            if h.offset > sec.heading.offset and h.level in (2, 3):
                end = h.offset
                break
        start = sec.start
        body = content[start:end]
        body = re.sub(r"None yet\.?\s*\n?", "", body, flags=re.I)
        body = re.sub(r"No decisions yet\.?\s*\n?", "", body, flags=re.I)
        content = (
            content[:start]
            + body.rstrip()
            + "\n"
            + entry
            + "\n"
            + ("\n" if content[end : end + 1] else "")
            + content[end:]
        )
    else:
        content = content.rstrip() + "\n\n## Decisions\n\n" + entry + "\n"
        created = True
    await _write_state(ctx, content, resync=False)
    ctx.output({"added": True, "decision": entry, **({"created": True} if created else {})}, "true")


async def _add_blocker(ctx: Ctx, args: list[str]) -> None:
    a = parse_spec(ctx, args, _spec(("text", "text-file"), 2))
    content = await read_state(ctx)
    if content is None:
        ctx.error("STATE.md not found", core.USAGE)
    text = await _text_arg(ctx, a["text"], a["text-file"], "text")
    if not text or not text.strip():
        ctx.error("text required — pass a non-blank --text or --text-file", core.USAGE)
    entry = f"- {text}"
    created = False
    found = _section_body(content, r"^(?:Blockers|Blockers/Concerns|Concerns)$")
    if found:
        from gsd_langgraph.planning.markdown import tokenize_headings

        sec = found[0]
        end = len(content)
        for h in tokenize_headings(content):
            if h.offset > sec.heading.offset and h.level in (2, 3):
                end = h.offset
                break
        body = content[sec.start : end]
        body = re.sub(r"None\.?\s*\n?", "", body, flags=re.I)
        body = re.sub(r"None yet\.?\s*\n?", "", body, flags=re.I)
        content = (
            content[: sec.start]
            + body.rstrip()
            + "\n"
            + entry
            + "\n"
            + ("\n" if content[end : end + 1] else "")
            + content[end:]
        )
    else:
        content = content.rstrip() + "\n\n### Blockers\n\n" + entry + "\n"
        created = True
    await _write_state(ctx, content, resync=False)
    ctx.output({"added": True, "blocker": text, **({"created": True} if created else {})}, "true")


async def _resolve_blocker(ctx: Ctx, args: list[str]) -> None:
    a = parse_spec(ctx, args, _spec(("text",), 2))
    content = await _require_state(ctx)
    if content is None:
        return
    text = a["text"]
    if not text:
        ctx.output({"error": "text required"})
        return
    found = _section_body(content, r"^(?:Blockers|Blockers/Concerns|Concerns)$")
    if not found:
        ctx.decline_no_op(
            "resolved",
            "no Blockers/Concerns section found in STATE.md",
            "state resolve-blocker skipped — no Blockers/Concerns section found in STATE.md.",
        )
        return
    from gsd_langgraph.planning.markdown import tokenize_headings

    sec = found[0]
    end = len(content)
    for h in tokenize_headings(content):
        if h.offset > sec.heading.offset and h.level in (2, 3):
            end = h.offset
            break
    lines = content[sec.start : end].split("\n")
    kept = [ln for ln in lines if not (ln.strip().startswith("-") and text.lower() in ln.lower())]
    if len(kept) == len(lines):
        from gsd_langgraph.planning.cli.args import diagnostic_token

        ctx.decline_no_op(
            "resolved",
            f"no blocker matching {text} found in the Blockers section",
            f"state resolve-blocker skipped — no blocker matching {diagnostic_token(text)} found in the Blockers section.",
        )
        return
    await _write_state(ctx, content[: sec.start] + "\n".join(kept) + content[end:], resync=False)
    ctx.output({"resolved": True, "blocker": text}, "true")


async def _add_roadmap_evolution(ctx: Ctx, args: list[str]) -> None:
    a = parse_spec(ctx, args, _spec(("phase", "action", "after", "note", "note-file"), 2, ("urgent",)))
    content = await read_state(ctx)
    if content is None:
        ctx.error("STATE.md not found", core.USAGE)
    note = await _text_arg(ctx, a["note"], a["note-file"], "note")
    if not note or not note.strip():
        ctx.error("note required — pass a non-blank --note or --note-file", core.USAGE)
    phase = a["phase"]
    action = a["action"] or "inserted"
    after = f" after Phase {a['after']}" if a["after"] else ""
    flat = " ".join(note.split())
    urgent = " (URGENT)" if a["urgent"] else ""
    entry = f"- Phase {phase or '?'} {action}{after}: {flat}{urgent}"
    if entry in content:
        ctx.output({"added": False, "reason": "duplicate", "entry": entry}, "false")
        return
    found = _section_body(content, r"^Roadmap Evolution$")
    if found:
        sec = found[0]
        body = re.sub(r"None yet\.?\s*\n?", "", sec.body, flags=re.I)
        content = content[: sec.start] + body.rstrip() + "\n" + entry + "\n" + content[sec.end :]
    else:
        content = content.rstrip() + "\n\n## Roadmap Evolution\n\n" + entry + "\n"
    await _write_state(ctx, content, resync=False)
    ctx.output({"added": True, "entry": entry}, "true")


async def _record_session(ctx: Ctx, args: list[str]) -> None:
    a = parse_spec(ctx, args, _spec(("stopped-at", "resume-file"), 2))
    if not a["stopped-at"] and not a["resume-file"]:
        ctx.error("stopped-at or resume-file required for state record-session")
    for flag in ("stopped-at", "resume-file"):
        if a[flag] and _LINE_BREAK.search(a[flag]):
            ctx.error(f"state record-session: {flag} must be a single line")
    content = await _require_state(ctx)
    if content is None:
        return
    body = strip_frontmatter(content)
    head = content[: len(content) - len(body)]
    updated: list[str] = []
    now = ctx.now().strftime("%Y-%m-%dT%H:%M:%S.000Z")
    for label, value in (
        ("Last session", now),
        ("Stopped At", a["stopped-at"]),
        ("Resume File", a["resume-file"]),
    ):
        if value is None:
            continue
        out = state_replace_field(body, label, value) or state_replace_field(body, label.capitalize(), value)
        if out is not None:
            body = out
            updated.append(label)
    if not a["resume-file"]:
        current = state_extract_field(body, "Resume File")
        if current is not None:
            out = state_replace_field(body, "Resume File", "None")
            if out is not None:
                body = out
                updated.append("Resume File")
    await _write_state(ctx, head + body)
    ctx.output({"recorded": updated != [], "updated": updated}, "true" if updated else "false")


async def _phase_transition(ctx: Ctx, args: list[str], kind: str) -> None:
    a = parse_spec(ctx, args, _spec(("phase", "name", "plans"), 2))
    phase, name, plans = a["phase"], a["name"], a["plans"]
    if phase is None or not str(phase).strip():
        ctx.error("phase required (--phase <N>)")
    plan_count = None
    if plans is not None:
        try:
            plan_count = int(plans)
        except ValueError:
            ctx.error("Invalid --plans value. Expected an integer.")
    content = await _require_state(ctx)
    if content is None:
        return
    today = ctx.local_today()
    if kind == "begin":
        result = begin_phase(content, phase=phase, name=name, plan_count=plan_count, today=today)
    else:
        result = planned_phase(content, phase=phase, name=name, plan_count=plan_count, today=today)
    await _write_state(ctx, result.content)
    updated = list(result.updated)
    if kind == "begin":
        ctx.output(
            {
                "updated": updated,
                "phase": phase,
                "phase_name": name or None,
                "plan_count": plan_count or None,
                "milestone_conflict": None,
            },
            "true" if updated else "false",
        )
    else:
        payload: dict[str, Any] = {"updated": updated, "phase": phase, "plan_count": plan_count}
        if not updated:
            payload["warning"] = (
                "STATE.md Current Position has no recognized labels — transition was a no-op. Verify STATE.md "
                "uses the canonical labeled format."
            )
        ctx.output(payload, "true" if updated else "false")


async def _complete_phase(ctx: Ctx, args: list[str]) -> None:
    bare = len(args) > 2 and not args[2].startswith("--")
    a = parse_spec(ctx, args, _spec(("phase",), 3 if bare else 2))
    content = await _require_state(ctx)
    if content is None:
        return
    fm = extract_frontmatter(content)
    phase = a["phase"] or (args[2] if bare else None)
    if not phase:
        phase = fm.get("current_phase") if isinstance(fm.get("current_phase"), str) else None
    if not phase:
        ctx.output(
            {
                "error": "Unable to resolve current phase. Pass an explicit phase: state complete-phase --phase <N>"
            }
        )
        return
    analysis = await analyze_roadmap(ctx.tree)
    numbers = [p.number for p in analysis.phases]
    from gsd_langgraph.planning.phase_id import compare_phase_num

    later = [p for p in analysis.phases if compare_phase_num(p.number, phase) > 0]
    nxt = later[0] if later else None
    result = complete_phase(
        content,
        phase=phase,
        next_phase=nxt.number if nxt else None,
        next_phase_name=nxt.name if nxt else None,
        is_last_phase=nxt is None,
        next_phase_plan_count=nxt.plan_count if nxt else 0,
        next_phase_summary_count=nxt.summary_count if nxt else 0,
        roadmap_progress=(analysis.completed_phases, len(numbers)),
        today=ctx.local_today(),
    )
    await _write_state(ctx, result.content)
    ctx.output({"updated": list(result.updated), "phase": phase}, "true" if result.updated else "false")


async def _signal_waiting(ctx: Ctx, args: list[str]) -> None:
    a = parse_spec(ctx, args, _spec(("type", "question", "options", "phase"), 2))
    base = ".gsd" if await ctx.is_dir(".gsd") else ctx.planning
    path = f"{base}/WAITING.json"
    signal = {
        "status": "waiting",
        "type": a["type"] or "decision_point",
        "question": a["question"] or None,
        "options": [o.strip() for o in a["options"].split("|")] if a["options"] else [],
        "since": ctx.now().strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        "phase": a["phase"] or None,
    }
    await ctx.write(path, json.dumps(signal, indent=2))
    ctx.output({"signaled": True, "path": path}, "true")


async def _signal_resume(ctx: Ctx, args: list[str]) -> None:
    removed = False
    for path in (".gsd/WAITING.json", ctx.planning_path("WAITING.json")):
        if await ctx.exists(path):
            await ctx.workspace.remove(ctx.rel(path))
            removed = True
    ctx.output({"resumed": True, "removed": removed}, "true" if removed else "false")


async def _validate(ctx: Ctx, args: list[str]) -> None:
    a = parse_spec(ctx, args, _spec((), 2, ("strict",)))
    content = await read_state(ctx)
    if content is None:
        ctx.output({"error": "STATE.md not found"})
        if a["strict"]:
            raise core.CliExit(1)
        return
    warnings: list[dict[str, str]] = []
    if "\0" in content:
        warnings.append({"code": "S001", "severity": "error", "message": "STATE.md contains a NUL byte"})
    if state_extract_field(strip_frontmatter(content), "Status") is None:
        warnings.append({"code": "S002", "severity": "warning", "message": "STATE.md has no Status field"})
    valid = not any(w["severity"] == "error" for w in warnings)
    ctx.output({"valid": valid, "warnings": warnings})
    if a["strict"] and not valid:
        raise core.CliExit(1)


async def _sync(ctx: Ctx, args: list[str]) -> None:
    a = parse_spec(ctx, args, _spec((), 2, ("verify",)))
    content = await _require_state(ctx)
    if content is None:
        return
    synced = sync_state_frontmatter(content, now=ctx.now().strftime("%Y-%m-%dT%H:%M:%S.000Z"))
    changed = synced != content
    if a["verify"]:
        ctx.output({"in_sync": not changed})
        return
    if changed:
        await ctx.write(ctx.planning_path("STATE.md"), synced)
    ctx.output({"synced": changed})


async def _milestone_switch(ctx: Ctx, args: list[str]) -> None:
    a = parse_spec(ctx, args, _spec(("milestone", "name"), 2))
    content = await _require_state(ctx)
    if content is None:
        return
    version = a["milestone"]
    if not version:
        ctx.error("milestone required (--milestone <vX.Y>)")
    body = strip_frontmatter(content)
    head = content[: len(content) - len(body)]
    updated: list[str] = []
    for label, value in (
        ("Milestone", f"{version} {a['name'] or ''}".strip()),
        ("Status", "Ready to plan"),
        ("Last Activity", ctx.local_today()),
    ):
        out = state_replace_field(body, label, value)
        if out is not None:
            body = out
            updated.append(label)
    await _write_state(ctx, head + body)
    ctx.output({"updated": updated, "milestone": version}, "true" if updated else "false")


family(
    "state",
    {
        "load": _load,
        "json": _json,
        "get": _get,
        "update": _update,
        "patch": _patch,
        "advance-plan": _advance_plan,
        "record-metric": _record_metric,
        "update-progress": _update_progress,
        "add-decision": _add_decision,
        "add-blocker": _add_blocker,
        "add-roadmap-evolution": _add_roadmap_evolution,
        "resolve-blocker": _resolve_blocker,
        "record-session": _record_session,
        "begin-phase": lambda ctx, args: _phase_transition(ctx, args, "begin"),
        "planned-phase": lambda ctx, args: _phase_transition(ctx, args, "planned"),
        "signal-waiting": _signal_waiting,
        "signal-resume": _signal_resume,
        "validate": _validate,
        "sync": _sync,
        "complete-phase": _complete_phase,
        "milestone-switch": _milestone_switch,
        "snapshot": lambda ctx, args: _snapshot(ctx),
    },
    default="load",
    unknown=lambda sub, available: f'Unknown state subcommand: "{sub}". Available: {", ".join(available)}',
)
