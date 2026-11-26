"""``roadmap``, ``requirements``, ``progress``, ``stats``, ``todo`` and ``scaffold``."""

from __future__ import annotations

import json
import re
from typing import Any

from gsd_langgraph.planning.cli import core
from gsd_langgraph.planning.cli.cfg import flat_config
from gsd_langgraph.planning.cli.core import Ctx
from gsd_langgraph.planning.cli.dispatch import family, parse, verb
from gsd_langgraph.planning.cli.util import find_phase, read_roadmap
from gsd_langgraph.planning.frontmatter import extract_frontmatter, locate_fence, parse_must_haves_block
from gsd_langgraph.planning.phase_id import is_sentinel_phase_id, normalize_phase_name, phase_key
from gsd_langgraph.planning.plans import count_matched_summaries, find_unsummarized_plans, scan_phase_plans
from gsd_langgraph.planning.requirements import (
    mark_requirements_complete,
    parse_req_ids,
    ready_requirement_ids,
    revert_phase_requirements,
)
from gsd_langgraph.planning.roadmap import (
    analyze_roadmap,
    current_milestone_scope,
    parse_phase_sections,
    parse_roadmap,
    update_plan_progress,
)
from gsd_langgraph.planning.status import (
    clamp_percent,
    render_progress_bar,
    to_display_label,
    to_roadmap_status_cell,
)
from gsd_langgraph.planning.verification import is_phase_complete, phase_status


async def _get_phase(ctx: Ctx, args: list[str]) -> None:
    number = args[2] if len(args) > 2 else None
    if not number:
        ctx.error("phase number required for roadmap get-phase")
    if is_sentinel_phase_id(number):
        ctx.output({"found": False, "phase_number": number}, "")
        return
    content = await read_roadmap(ctx)
    if content is None:
        ctx.output({"found": False, "error": "ROADMAP.md not found"}, "")
        return
    for phase in parse_phase_sections(content):
        if phase_key(phase.number) == phase_key(number):
            section = phase.section.strip()
            ctx.output(
                {
                    "found": True,
                    "phase_number": number,
                    "phase_name": phase.name,
                    "goal": phase.goal,
                    "mode": phase.mode,
                    "success_criteria": phase.success_criteria,
                    "section": section,
                },
                section,
            )
            return
    roadmap = parse_roadmap(content)
    for entry in roadmap.checklist:
        if phase_key(entry.number) == phase_key(number):
            ctx.output(
                {
                    "found": False,
                    "phase_number": number,
                    "phase_name": entry.text.strip(),
                    "error": "malformed_roadmap",
                    "message": f'Phase {number} exists in summary list but missing "### Phase {number}:" detail section. ROADMAP.md needs both formats.',
                },
                "",
            )
            return
    for row in roadmap.progress:
        if phase_key(row.phase) == phase_key(number):
            ctx.output(
                {
                    "found": True,
                    "phase_number": number,
                    "phase_name": f"Phase {row.phase}",
                    "goal": None,
                    "section": row.raw.strip() if hasattr(row, "raw") else "",
                },
                "",
            )
            return
    ctx.output({"found": False, "phase_number": number}, "")


async def _analyze(ctx: Ctx, args: list[str]) -> None:
    content = await read_roadmap(ctx)
    if content is None:
        ctx.output({"error": "ROADMAP.md not found", "milestones": [], "phases": [], "current_phase": None})
        return
    state = await ctx.read(ctx.planning_path("STATE.md"))
    state_milestone = extract_frontmatter(state or "").get("milestone")
    analysis = await analyze_roadmap(
        ctx.tree, state_milestone=state_milestone if isinstance(state_milestone, str) else None
    )
    ctx.output(analysis.model_dump(mode="json"))


async def _milestone_scope(ctx: Ctx, args: list[str]) -> None:
    content = await read_roadmap(ctx)
    if content is None:
        ctx.output({"error": "ROADMAP.md not found", "scope": "unreadable", "phases": [], "phase_count": 0})
        return
    window = current_milestone_scope(content)
    phases = [p.number for p in parse_phase_sections(window)]
    ctx.output({"scope": "complete", "phases": phases, "phase_count": len(phases)})


async def _update_plan_progress(ctx: Ctx, args: list[str]) -> None:
    number = args[2] if len(args) > 2 else None
    if not number:
        ctx.error("phase number required for roadmap update-plan-progress")
    info = await find_phase(ctx, number)
    if not info["found"]:
        ctx.error(f"Phase {number} not found")
    scan = await scan_phase_plans(ctx.tree, info["directory"])
    plan_count, summary_count = scan.plan_count, scan.summary_count
    if plan_count == 0:
        ctx.decline_no_op(
            "updated",
            "No plans found",
            "roadmap update-plan-progress skipped — no plans found for this phase. ROADMAP.md was left unchanged.",
            {"plan_count": 0, "summary_count": 0},
        )
        return
    completion = await is_phase_complete(ctx.tree, info["directory"], phase_number=info["phase_number"])
    unsummarized = find_unsummarized_plans(scan.plan_files, scan.summary_files)
    complete = completion.complete and not unsummarized
    from gsd_langgraph.planning.status import phase_status_from_facts

    status = to_roadmap_status_cell(
        phase_status_from_facts(
            plan_count=plan_count,
            summary_count=summary_count,
            complete=complete,
            verification_status=completion.verification.status,
        )
    )
    content = await read_roadmap(ctx)
    computed = {
        "phase": number,
        "plan_count": plan_count,
        "summary_count": summary_count,
        "status": status,
        "complete": complete,
        "verification_stale_check_indeterminate": completion.verification.stale_check_indeterminate,
    }
    if content is None:
        ctx.decline_no_op(
            "updated",
            "ROADMAP.md not found",
            "roadmap update-plan-progress skipped — ROADMAP.md not found.",
            {"plan_count": plan_count, "summary_count": summary_count},
        )
        return
    new = update_plan_progress(content, info["phase_number"] or number, summary_count, plan_count)
    if new != content:
        await ctx.write(ctx.planning_path("ROADMAP.md"), new)
        ctx.output({"updated": True, **computed}, f"{summary_count}/{plan_count} {status}")
        return
    ctx.decline_no_op(
        "updated",
        "no changes were needed — ROADMAP.md already reflects this phase's plan/summary counts and status",
        "roadmap update-plan-progress skipped — no changes were needed; ROADMAP.md already reflects this phase's plan/summary counts and status.",
        computed,
    )


async def _annotate_dependencies(ctx: Ctx, args: list[str]) -> None:
    number = args[2] if len(args) > 2 else None
    if not number:
        ctx.error("phase number required for roadmap annotate-dependencies")
    content = await read_roadmap(ctx)
    if content is None:
        ctx.decline_no_op(
            "updated", "ROADMAP.md not found", "roadmap annotate-dependencies skipped — ROADMAP.md not found."
        )
        return
    info = await find_phase(ctx, number)
    if not info["found"]:
        ctx.decline_no_op(
            "updated",
            f"phase {number} not found",
            f"roadmap annotate-dependencies skipped — phase {json.dumps(number)} not found.",
            {"phase": number},
        )
        return
    if not info["plans"]:
        ctx.decline_no_op(
            "updated",
            f"phase {number} has no plans",
            f"roadmap annotate-dependencies skipped — phase {json.dumps(number)} has no plans.",
            {"phase": number},
        )
        return
    plan_data: list[dict[str, Any]] = []
    for plan_file in info["plans"]:
        text = await ctx.read(f"{info['directory']}/{plan_file}")
        if text is None:
            continue
        fm = extract_frontmatter(text)
        try:
            wave = int(str(fm.get("wave", "")).strip()) or 1
        except ValueError:
            wave = 1
        plan_id = re.sub(r"(-)?PLAN\.md$", "", plan_file, flags=re.I)
        plan_data.append(
            {"id": plan_id, "wave": wave, "truths": parse_must_haves_block(text, "truths") or []}
        )
    if not plan_data:
        ctx.decline_no_op(
            "updated",
            "could not read plan frontmatter",
            "roadmap annotate-dependencies skipped — could not read plan frontmatter for any plan in this phase.",
        )
        return
    waves = sorted({p["wave"] for p in plan_data})
    counts: dict[str, list[Any]] = {}
    for plan in plan_data:
        seen: set[str] = set()
        for truth in plan["truths"]:
            text = (truth if isinstance(truth, str) else json.dumps(truth) if truth else "").strip()
            key = text.lower()
            if not key or key in seen:
                continue
            seen.add(key)
            counts.setdefault(key, [0, text])[0] += 1
    cross = [v[1] for v in counts.values() if v[0] >= 2]
    updated, skipped = _annotate(content, number, plan_data, waves, cross)
    new_content, did = updated
    if did:
        await ctx.write(ctx.planning_path("ROADMAP.md"), new_content)
    ctx.output(
        {
            "updated": did,
            "phase": number,
            "waves": len(waves),
            "cross_cutting_constraints": len(cross),
            **({"skipped": skipped} if skipped else {}),
        },
        f"annotated {len(waves)} wave(s), {len(cross)} constraint(s)"
        if did
        else "skipped (already up to date or no plan list)",
    )


def _annotate(
    content: str, number: str, plans: list[dict[str, Any]], waves: list[int], cross: list[str]
) -> tuple[tuple[str, bool], str | None]:
    from gsd_langgraph.planning.roadmap import phase_section_bounds

    bounds = phase_section_bounds(content, number)
    if bounds is None:
        return (content, False), None
    section = content[bounds[0] : bounds[1]]
    match = re.search(
        r"(?:^|\n)(\*{0,2}Plans\*{0,2}:[^\n]*\n)((?:[ \t]*-[ \t]*\[[ xX]\][^\n]*\n?)+)", section
    )
    if not match:
        return (content, False), None
    lines = [ln for ln in match.group(2).split("\n") if re.match(r"^\s*-\s*\[[ xX]\]", ln)]
    by_wave: dict[int, list[str]] = {}
    wave_of = {p["id"]: p["wave"] for p in plans}
    for line in lines:
        m = re.search(r"\[\s*[xX ]\s*\]\s*([\w.-]+?)(?:-PLAN\.md|\.md|:|\s—)", line)
        wave = wave_of.get(m.group(1), 1) if m else 1
        by_wave.setdefault(wave, []).append(line)
    out: list[str] = []
    ordered = sorted(by_wave)
    for i, wave in enumerate(ordered):
        if len(ordered) > 1:
            out.append(
                f"**Wave {wave}**" + (f" *(blocked on Wave {ordered[i - 1]} completion)*" if i > 0 else "")
            )
        out.extend(by_wave[wave])
        if i < len(ordered) - 1:
            out.append("")
    if cross:
        out.extend(["", "**Cross-cutting constraints:**"])
        out.extend(f"- {t}" for t in cross)
        out.append("")
    lead = "\n" if match.group(0).startswith("\n") else ""
    new_section = section.replace(match.group(0), lead + match.group(1) + "\n".join(out) + "\n", 1)
    new_content = content[: bounds[0]] + new_section + content[bounds[1] :]
    return (new_content, new_content != content), None


async def _validate(ctx: Ctx, args: list[str]) -> None:
    content = await read_roadmap(ctx)
    warnings: list[dict[str, str]] = []
    if content is None:
        warnings.append({"code": "V001", "message": "ROADMAP.md not found or unreadable"})
        ctx.write_stdout(
            json.dumps({"warnings": warnings}) if ctx.raw else json.dumps({"warnings": warnings}, indent=2)
        )
        raise core.CliExit(1)
    if content.strip() == "":
        warnings.append({"code": "V002", "message": "ROADMAP.md is empty"})
    fence = locate_fence(content)
    if fence is not None and not fence.closed:
        warnings.append(
            {"code": "V003", "message": "ROADMAP.md frontmatter is malformed (unterminated --- fence)"}
        )
    if (
        not parse_phase_sections(content)
        and not parse_roadmap(content).checklist
        and not any(w["code"] == "V002" for w in warnings)
    ):
        warnings.append(
            {
                "code": "V004",
                "message": "ROADMAP.md contains no recognizable phase entries (no phase headings, bullet entries, or table rows)",
            }
        )
    ctx.write_stdout(
        json.dumps({"warnings": warnings}) if ctx.raw else json.dumps({"warnings": warnings}, indent=2)
    )
    if warnings:
        raise core.CliExit(1)


async def _upgrade(ctx: Ctx, args: list[str]) -> None:
    ctx.error(
        "roadmap upgrade is not implemented: phase-id convention migration is a manual operation in this port",
        core.USAGE,
    )


family(
    "roadmap",
    {
        "get-phase": _get_phase,
        "analyze": _analyze,
        "milestone-scope": _milestone_scope,
        "update-plan-progress": _update_plan_progress,
        "annotate-dependencies": _annotate_dependencies,
        "validate": _validate,
        "upgrade": _upgrade,
    },
    unknown=lambda sub, available: f"Unknown roadmap subcommand. Available: {', '.join(available)}",
)


# -- requirements -------------------------------------------------------------------------------


async def _req_mark_complete(ctx: Ctx, args: list[str]) -> None:
    raw_ids = args[2:]
    if not raw_ids:
        ctx.error(
            "requirement IDs required. Usage: requirements mark-complete REQ-01,REQ-02 or REQ-01 REQ-02"
        )
    ids = parse_req_ids(raw_ids)
    if not ids:
        ctx.error("no valid requirement IDs found")
    path = ctx.planning_path("REQUIREMENTS.md")
    content = await ctx.read(path)
    if content is None:
        ctx.output(
            {"updated": False, "reason": "REQUIREMENTS.md not found", "ids": ids}, "no requirements file"
        )
        return
    result = mark_requirements_complete(content, ids)
    if result.updated:
        await ctx.write(path, result.content)
    ctx.output(
        {
            "updated": result.updated,
            "marked_complete": result.marked_complete,
            "already_complete": result.already_complete,
            "not_found": result.not_found,
            "table_unmatched": result.table_unmatched,
            "total": len(ids),
            "write_set_complete": not result.not_found and not result.table_unmatched,
        },
        f"{len(result.marked_complete)}/{len(ids)} requirements marked complete",
    )


async def _req_ready_ids(ctx: Ctx, args: list[str]) -> None:
    plan = args[2] if len(args) > 2 else None
    if not plan:
        ctx.error("plan path required. Usage: requirements ready-ids <plan-path> REQ-01,REQ-02")
    ids = [r for r in re.split(r"[,\s]+", " ".join(args[3:]).replace("[", "").replace("]", "")) if r.strip()]
    if not ids:
        ctx.output({"ready": [], "blocked": [], "total": 0}, "no requirement IDs provided")
        return
    rel = ctx.rel(plan)
    directory = rel.rsplit("/", 1)[0] if "/" in rel else "."
    if directory.endswith("/plans"):
        directory = directory[: -len("/plans")]
    scan = await scan_phase_plans(ctx.tree, directory)
    current = rel.rsplit("/", 1)[-1]
    siblings: dict[str, str] = {}
    for name in scan.plan_files:
        if name == current:
            continue
        text = await ctx.read(f"{directory}/{name}")
        if text is not None:
            siblings[name] = text
    summarized = {n for n in scan.plan_files if count_matched_summaries([n], scan.summary_files) > 0}
    verdict = ready_requirement_ids(current, ids, siblings, summarized)
    ctx.output(
        {"ready": verdict["ready"], "blocked": verdict["blocked"], "total": len(ids)},
        f"{len(verdict['ready'])}/{len(ids)} requirement(s) ready to mark complete",
    )


async def _req_revert_phase(ctx: Ctx, args: list[str]) -> None:
    ids = parse_req_ids(args[2:])
    if not ids:
        ctx.output({"reverted": [], "unchanged": [], "total": 0}, "no requirement IDs provided")
        return
    path = ctx.planning_path("REQUIREMENTS.md")
    content = await ctx.read(path)
    if content is None:
        ctx.output(
            {"reverted": [], "unchanged": ids, "total": len(ids), "reason": "REQUIREMENTS.md not found"},
            "no requirements file",
        )
        return
    result = revert_phase_requirements(content, ids)
    if result.reverted:
        await ctx.write(path, result.content)
    ctx.output(
        {"reverted": result.reverted, "unchanged": result.unchanged, "total": len(ids)},
        f"{len(result.reverted)}/{len(ids)} requirement(s) reverted from Complete",
    )


family(
    "requirements",
    {"mark-complete": _req_mark_complete, "ready-ids": _req_ready_ids, "revert-phase": _req_revert_phase},
    unknown=lambda sub, available: (
        "Unknown requirements subcommand. Available: mark-complete, ready-ids, revert-phase"
    ),
)


# -- progress, stats, todos --------------------------------------------------------------------


async def _progress_data(ctx: Ctx) -> dict[str, Any]:
    tree = ctx.tree
    phases: list[dict[str, Any]] = []
    total_plans = total_summaries = 0
    for name in await tree.phase_dirs():
        m = re.match(r"^(?:[A-Z][A-Z0-9_]*-)?(\d+(?:\.\d+)*)-?(.*)", name, re.I)
        number = m.group(1) if m else name
        title = m.group(2).replace("-", " ") if m and m.group(2) else ""
        status = await phase_status(tree, f"{tree.phases}/{name}")
        total_plans += status.plan_count
        total_summaries += status.summary_count
        phases.append(
            {
                "number": number,
                "name": title,
                "plans": status.plan_count,
                "summaries": status.summary_count,
                "status": to_display_label(status.status, "Pending"),
            }
        )
    roadmap = await read_roadmap(ctx)
    version = name_ = None
    if roadmap:
        info = parse_roadmap(roadmap).milestones
        if info:
            version, name_ = info[-1].get("version"), info[-1].get("name")
    return {
        "milestone_version": version,
        "milestone_name": name_,
        "phases": phases,
        "total_plans": total_plans,
        "total_summaries": total_summaries,
        "percent": clamp_percent(total_summaries, total_plans),
        "phase_scope": "complete",
    }


@verb("progress")
async def progress(ctx: Ctx, args: list[str]) -> None:
    """``progress [json|table|bar]``: progress across the phases of the milestone."""
    fmt = args[1] if len(args) > 1 else None
    if fmt == "bar" or (len(args) > 2 and args[1] == "bar"):
        pass
    data = await _progress_data(ctx)
    percent, done, total = data["percent"], data["total_summaries"], data["total_plans"]
    if fmt == "table":
        bar = render_progress_bar(percent, 10)
        suffix = "" if percent is None else f" ({percent}%)"
        out = f"# {data['milestone_version'] or ''} {data['milestone_name'] or ''}\n\n"
        out += f"**Progress:** [{bar}] {done}/{total} plans{suffix}\n\n| Phase | Name | Plans | Status |\n|-------|------|-------|--------|\n"
        for p in data["phases"]:
            out += f"| {p['number']} | {p['name']} | {p['summaries']}/{p['plans']} | {p['status']} |\n"
        ctx.output({"rendered": out}, out)
    elif fmt == "bar":
        bar = render_progress_bar(percent, 20)
        suffix = "" if percent is None else f" ({percent}%)"
        text = f"[{bar}] {done}/{total} plans{suffix}"
        ctx.output({"bar": text, "percent": percent, "completed": done, "total": total}, text)
    else:
        ctx.output(data)


@verb("stats")
async def stats(ctx: Ctx, args: list[str]) -> None:
    """``stats json``: phase, plan, requirement and git statistics."""
    data = await _progress_data(ctx)
    analysis = await analyze_roadmap(ctx.tree)
    requirements = await ctx.read(ctx.planning_path("REQUIREMENTS.md")) or ""
    boxes = re.findall(r"^\s*-\s*\[([ xX])\]\s*\*\*[A-Z0-9-]+\*\*", requirements, re.M)
    log = await ctx.git("rev-list", "--count", "HEAD")
    ctx.output(
        {
            "milestone_version": data["milestone_version"],
            "milestone_name": data["milestone_name"],
            "phases": data["phases"],
            "phases_completed": analysis.completed_phases,
            "phases_total": analysis.phase_count,
            "total_plans": data["total_plans"],
            "total_summaries": data["total_summaries"],
            "percent": data["percent"],
            "requirements_total": len(boxes),
            "requirements_complete": sum(1 for b in boxes if b.lower() == "x"),
            "git_commits": int(log.stdout.strip())
            if log.exit_code == 0 and log.stdout.strip().isdigit()
            else None,
        }
    )


async def _todo_match_phase(ctx: Ctx, args: list[str]) -> None:
    number = args[2] if len(args) > 2 else None
    if not number:
        ctx.error("phase required for todo match-phase")
    roadmap = await read_roadmap(ctx)
    section = next(
        (p for p in parse_phase_sections(roadmap or "") if phase_key(p.number) == phase_key(number)), None
    )
    terms = (
        {w for w in re.findall(r"[a-z0-9]{4,}", f"{section.name} {section.goal or ''}".lower())}
        if section
        else set()
    )
    pending = ctx.planning_path("todos", "pending")
    matches: list[dict[str, Any]] = []
    for name in await ctx.tree.files(pending):
        if not name.endswith(".md"):
            continue
        text = await ctx.read(f"{pending}/{name}") or ""
        fm = extract_frontmatter(text)
        title = str(fm.get("title") or "Untitled")
        words = set(re.findall(r"[a-z0-9]{4,}", f"{title} {text}".lower()))
        score = len(terms & words)
        if score:
            matches.append(
                {
                    "file": name,
                    "title": title,
                    "area": str(fm.get("area") or "general"),
                    "score": score,
                    "path": f"{pending}/{name}",
                }
            )
    matches.sort(key=lambda m: -m["score"])
    ctx.output({"phase": number, "matches": matches, "todo_count": len(matches)})


async def _todo_complete(ctx: Ctx, args: list[str]) -> None:
    from gsd_langgraph.planning.cli.args import positional_words
    from gsd_langgraph.planning.cli.dispatch import parse_spec
    from gsd_langgraph.planning.cli.surface import spec_for

    spec = spec_for("todo.complete")
    parsed = parse_spec(ctx, args, spec)
    words = positional_words(args, spec, 2)
    name = words[0] if words else None
    if not name:
        ctx.error("filename required for todo complete")
    src = ctx.planning_path("todos", "pending", name)
    content = await ctx.read(src)
    if content is None:
        ctx.error(f"Todo not found: {name}")
    dest = ctx.planning_path("todos", "completed", name)
    today = ctx.local_today()
    if parsed["dry-run"]:
        ctx.output({"dry_run": True, "would_complete": name, "from": src, "to": dest})
        return
    stamped = re.sub(r"(?m)^completed:.*\n", "", content)
    if stamped.startswith("---\n"):
        stamped = stamped.replace("---\n", f"---\ncompleted: {today}\n", 1)
    await ctx.write(dest, stamped)
    await ctx.workspace.remove(ctx.rel(src))
    ctx.output({"completed": True, "file": name, "date": today}, "true")


family(
    "todo",
    {"match-phase": _todo_match_phase, "complete": _todo_complete},
    unknown=lambda sub, available: "Unknown todo subcommand. Available: complete, match-phase",
)

_ = (normalize_phase_name, flat_config, parse, verb, to_roadmap_status_cell)
