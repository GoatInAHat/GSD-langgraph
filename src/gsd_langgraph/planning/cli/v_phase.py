"""Phase verbs: ``find-phase``, ``phase *``, ``phases *``, ``phase-plan-index`` and the plan task structure."""

from __future__ import annotations

import re
from typing import Any

from gsd_langgraph.planning.cli import core
from gsd_langgraph.planning.cli.cfg import flat_config
from gsd_langgraph.planning.cli.core import Ctx
from gsd_langgraph.planning.cli.dispatch import family, parse, verb
from gsd_langgraph.planning.cli.util import find_phase, phase_search_roots, read_roadmap, read_state
from gsd_langgraph.planning.frontmatter import extract_frontmatter
from gsd_langgraph.planning.phase import (
    PhaseCompleteRefused,
    add_phase_to_roadmap,
    complete_phase,
    insert_phase_after,
    next_decimal_phase,
)
from gsd_langgraph.planning.phase_id import compare_phase_num
from gsd_langgraph.planning.plans import (
    index_phase,
    is_canonical_plan_file,
    parse_plan_document,
    scan_phase_plans,
)
from gsd_langgraph.planning.roadmap import analyze_roadmap, phase_mode
from gsd_langgraph.planning.verification import read_verification_status


@verb("find-phase")
async def find_phase_verb(ctx: Ctx, args: list[str]) -> None:
    """``find-phase <phase>``: where a phase lives and which plans and summaries it has."""
    phase = args[1] if len(args) > 1 else None
    if not phase:
        ctx.error("phase identifier required")
    result = await find_phase(ctx, phase)
    ctx.output(result, result["directory"] or "")


@verb("phase-plan-index")
async def phase_plan_index(ctx: Ctx, args: list[str]) -> None:
    """``phase-plan-index <phase>``: the plans of a phase with waves, readiness and file overlap."""
    parse(ctx, args, "phase-plan-index")
    phase = args[1] if len(args) > 1 else None
    if not phase:
        ctx.error("phase required for phase-plan-index")
    info = await find_phase(ctx, phase)
    if not info["found"]:
        ctx.output(
            {
                "phase": phase,
                "error": "Phase not found",
                "plans": [],
                "waves": {},
                "incomplete": [],
                "has_checkpoints": False,
            }
        )
        return
    index = await index_phase(ctx.tree, info["directory"], info["phase_number"] or phase)
    ctx.output(index.model_dump(mode="json", exclude_none=True))


@verb("phases")
async def phases_verb(ctx: Ctx, args: list[str]) -> None:
    """``phases list [--type plans|summaries] [--phase N] [--include-archived]`` and ``phases clear``."""
    sub = args[1] if len(args) > 1 else None
    if sub == "list":
        await _phases_list(ctx, args)
    elif sub == "clear":
        from gsd_langgraph.planning.cli.v_milestone import phases_clear

        await phases_clear(ctx, args)
    else:
        ctx.error("Unknown phases subcommand. Available: list, clear", core.SDK_UNKNOWN_COMMAND)


async def _phases_list(ctx: Ctx, args: list[str]) -> None:
    type_ = (
        args[args.index("--type") + 1] if "--type" in args and args.index("--type") + 1 < len(args) else None
    )
    phase = (
        args[args.index("--phase") + 1]
        if "--phase" in args and args.index("--phase") + 1 < len(args)
        else None
    )
    include_archived = "--include-archived" in args
    tree = ctx.tree
    dirs = await tree.phase_dirs()
    if not dirs and not include_archived:
        ctx.output({"files": [], "count": 0} if type_ else {"directories": [], "count": 0}, "")
        return
    archived: list[str] = []
    if include_archived:
        for root in (await phase_search_roots(ctx))[1:]:
            label = root.rsplit("/", 1)[1]
            for d in await tree.subdirs(root):
                archived.append(f"{d} [{label[: -len('-phases')]}]")
    if phase:
        info = await find_phase(ctx, phase)
        if not info["found"]:
            ctx.output({"files": [], "count": 0, "phase_dir": None, "error": "Phase not found"}, "")
            return
        selected = [info["directory"].rsplit("/", 1)[1]]
    else:
        selected = sorted([*dirs, *archived], key=lambda d: _sort_key(d))
    if type_:
        files: list[str] = []
        warnings: list[str] = []
        for name in selected:
            base = f"{tree.phases}/{name}"
            entries = await tree.files(base)
            if type_ == "plans":
                scan = await scan_phase_plans(tree, base)
                found = sorted(f for f in scan.all_plan_files if is_canonical_plan_file(f))
            elif type_ == "summaries":
                scan = await scan_phase_plans(tree, base)
                found = sorted(scan.summary_files)
            else:
                found = sorted(entries)
            files.extend(found)
        result: dict[str, Any] = {
            "files": files,
            "count": len(files),
            "phase_dir": re.sub(r"^\d+(?:\.\d+)*-?", "", selected[0]) if phase else None,
            "phase_scope": None,
        }
        if warnings:
            result["warning"] = " | ".join(warnings)
        ctx.output(result, "\n".join(files))
        return
    ctx.output({"directories": selected, "count": len(selected), "phase_scope": None}, "\n".join(selected))


def _sort_key(name: str) -> Any:
    import functools

    return functools.cmp_to_key(compare_phase_num)(name)


@verb("planning")
async def planning_verb(ctx: Ctx, args: list[str]) -> None:
    """``planning inspect``: a read-only schema-v1 snapshot of the planning tree."""
    if len(args) < 2 or args[1] != "inspect":
        ctx.error("Unknown planning subcommand. Available: inspect", core.SDK_UNKNOWN_COMMAND)
    analysis = await analyze_roadmap(ctx.tree)
    state = await read_state(ctx)
    fm = extract_frontmatter(state or "")
    phases = []
    for p in analysis.phases:
        phases.append(
            {
                "number": p.number,
                "name": p.name,
                "directory": p.directory,
                "plan_count": p.plan_count,
                "summary_count": p.summary_count,
                "disk_status": p.disk_status,
                "roadmap_complete": p.roadmap_complete,
            }
        )
    accepted = sum(1 for p in analysis.phases if p.roadmap_complete)
    ctx.output(
        {
            "schema": 1,
            "milestone": fm.get("milestone") if isinstance(fm.get("milestone"), str) else None,
            "active_phase": analysis.current_phase,
            "phases": phases,
            "accepted_phases": {"completed": accepted, "total": len(phases)},
            "completed_plans": {"completed": analysis.total_summaries, "total": analysis.total_plans},
        }
    )


# -- phase <sub> -------------------------------------------------------------------------------


async def _next_decimal(ctx: Ctx, args: list[str]) -> None:
    base = args[2] if len(args) > 2 else None
    if not base:
        ctx.error("Failed to calculate next decimal phase: base phase required")
    result = await next_decimal_phase(ctx.tree, base)
    ctx.output(
        {
            "found": result["found"],
            "base_phase": result["base_phase"],
            "next": result["next"],
            "existing": result["existing"],
        },
        str(result["next"]),
    )


async def _match_dirs(dirs: list[str], normalized: str) -> list[str]:
    from gsd_langgraph.planning.phase_id import match_phase_dirs

    return match_phase_dirs(dirs, normalized).matches


async def _add(ctx: Ctx, args: list[str]) -> None:
    custom_id: str | None = None
    words: list[str] = []
    i = 2
    while i < len(args):
        token = args[i]
        if token == "--raw":
            pass
        elif token == "--id":
            nxt = args[i + 1] if i + 1 < len(args) else None
            if not nxt or nxt.startswith("--"):
                ctx.error("--id requires a value")
            custom_id = nxt
            i += 1
        elif token.startswith("--"):
            ctx.error(f"phase add does not support {token}")
        else:
            words.append(token)
        i += 1
    description = " ".join(words)
    if not description:
        ctx.error("description required for phase add")
    config = flat_config(await ctx.config_json() or {})
    if config.get("phase_naming") == "custom" and not custom_id:
        ctx.error('--id required when phase_naming is "custom"')
    try:
        added = await add_phase_to_roadmap(ctx.tree, description)
    except FileNotFoundError:
        ctx.error("ROADMAP.md not found")
    number: Any = int(added.phase_number) if added.phase_number.isdigit() else added.phase_number
    padded = f"{number:02d}" if isinstance(number, int) else str(number)
    result: dict[str, Any] = {
        "phase_number": number,
        "padded": padded,
        "name": description,
        "slug": added.slug,
        "directory": added.directory,
        "naming_mode": config.get("phase_naming") or "sequential",
        "roadmap_entry": f"- [ ] **Phase {number}: {description}**",
    }
    if added.warning:
        result["warning"] = added.warning
    ctx.output(result, padded)


async def _add_batch(ctx: Ctx, args: list[str]) -> None:
    import json

    if "--descriptions" in args:
        raw = args[args.index("--descriptions") + 1] if args.index("--descriptions") + 1 < len(args) else ""
        try:
            descriptions = json.loads(raw)
        except ValueError:
            ctx.error("--descriptions must be a JSON array")
        if not isinstance(descriptions, list):
            ctx.error("--descriptions must be a JSON array")
    else:
        descriptions = [a for a in args[2:] if a != "--raw"]
    added = []
    for description in descriptions:
        sub = Ctx(workspace=ctx.workspace, env=ctx.env, workstream=ctx.workstream)
        await _add(sub, ["phase", "add", str(description)])
        added.append(json.loads("".join(sub.stdout)))
    ctx.output({"added": len(added), "phases": added}, ",".join(str(a["padded"]) for a in added))


async def _insert(ctx: Ctx, args: list[str]) -> None:
    if "--dry-run" in args:
        ctx.error("phase insert does not support --dry-run")
    insert_args = [a for a in args[2:] if a != "--sibling"]
    after = insert_args[0] if insert_args else None
    description = " ".join(insert_args[1:])
    if not after or not description:
        ctx.error("after-phase and description required for phase insert")
    try:
        added = await insert_phase_after(ctx.tree, after, description)
    except FileNotFoundError:
        ctx.error("ROADMAP.md not found")
    except ValueError:
        ctx.error(f"Phase {after} not found in ROADMAP.md")
    result: dict[str, Any] = {
        "phase_number": added.phase_number,
        "after_phase": after,
        "name": description,
        "slug": added.slug,
        "directory": added.directory,
        "roadmap_entry": f"- [ ] **Phase {added.phase_number}: {description}** (INSERTED)",
    }
    if added.warning:
        result["warning"] = added.warning
    ctx.output(result, added.phase_number)


async def _remove(ctx: Ctx, args: list[str]) -> None:
    force = False
    positional: list[str] = []
    for token in args[2:]:
        if token == "--raw":
            continue
        if token == "--force":
            force = True
        elif token.startswith("--"):
            ctx.error(f"phase remove does not support {token}")
        else:
            positional.append(token)
    if len(positional) != 1:
        ctx.error("phase remove accepts exactly one phase number")
    target = positional[0]
    roadmap = await read_roadmap(ctx)
    if roadmap is None:
        ctx.error("ROADMAP.md not found")
    info = await find_phase(ctx, target)
    removed_dir = None
    if info["found"]:
        summaries = info["summaries"]
        if summaries and not force:
            ctx.error(
                f"Phase {target} has {len(summaries)} executed plan(s); remove it with --force if that work should be discarded."
            )
        removed_dir = info["directory"]
        for name in await ctx.tree.files(removed_dir, recursive=True):
            await ctx.workspace.remove(f"{removed_dir}/{name}")
    updated = _remove_from_roadmap(roadmap, target)
    roadmap_updated = updated != roadmap
    if roadmap_updated:
        await ctx.write(ctx.planning_path("ROADMAP.md"), updated)
    ctx.output(
        {
            "removed": target,
            "directory_deleted": removed_dir,
            "renamed_directories": [],
            "renamed_files": [],
            "renamed_file_collisions": [],
            "roadmap_updated": roadmap_updated,
            "state_updated": False,
        }
    )


def _remove_from_roadmap(content: str, target: str) -> str:
    from gsd_langgraph.planning.roadmap import phase_section_bounds

    bounds = phase_section_bounds(content, target)
    if bounds is not None:
        content = content[: bounds[0]] + content[bounds[1] :]
    from gsd_langgraph.planning.phase_id import phase_markdown_regex_source

    src = phase_markdown_regex_source(target)
    content = re.sub(rf"(?m)^[ \t]*- \[[ xX]\][ \t]*\**Phase[ \t]+{src}\b[^\n]*\n", "", content)
    return re.sub(rf"(?m)^\|[ \t]*{src}\.?[ \t]*\|[^\n]*\n", "", content)


async def _complete(ctx: Ctx, args: list[str]) -> None:
    phase: str | None = None
    i = 2
    while i < len(args):
        token = args[i]
        if token == "--phase":
            phase = args[i + 1] if i + 1 < len(args) else None
            if not phase or phase.startswith("--"):
                ctx.error("--phase requires a value")
            i += 1
        elif token.startswith("--phase="):
            phase = token[8:]
        elif token == "--raw":
            pass
        elif token.startswith("--"):
            ctx.error(f"phase complete does not support {token}")
        else:
            phase = token
        i += 1
    if not phase:
        ctx.error("phase number required (positional or --phase N)")
    try:
        done = await complete_phase(ctx.tree, phase, today=ctx.local_today())
    except PhaseCompleteRefused as refusal:
        reasons = {
            "plan_coverage_incomplete": core.PHASE_PLAN_COVERAGE_INCOMPLETE,
            "verification_incomplete": core.PHASE_VERIFICATION_INCOMPLETE,
            "phase_not_found": core.PHASE_NOT_FOUND,
        }
        ctx.error(str(refusal), reasons.get(refusal.reason, core.UNKNOWN))
    info = await find_phase(ctx, phase)
    ctx.output(
        {
            "completed_phase": done.completed_phase,
            "phase_name": info.get("phase_name") or done.phase_name,
            "plans_executed": done.plans_executed,
            "next_phase": done.next_phase,
            "next_phase_name": done.next_phase_name,
            "is_last_phase": done.is_last_phase,
            "date": done.date,
            "roadmap_updated": done.roadmap_updated,
            "state_updated": done.state_updated,
            "requirements_updated": done.requirements_updated,
            "auto_pruned": False,
            "warnings": done.warnings,
            "has_warnings": bool(done.warnings),
            "verification_stale_check_indeterminate": any(
                "staleness check could not complete" in w for w in done.warnings
            ),
            "milestone_conflict": None,
            "preservation_warnings": [],
        }
    )


async def _uat_passed(ctx: Ctx, args: list[str]) -> None:
    require_verification = uat_only = False
    positional: list[str] = []
    for token in args[2:]:
        if token == "--require-verification":
            require_verification = True
        elif token == "--uat-only":
            uat_only = True
        elif token == "--raw":
            continue
        elif token.startswith("--"):
            ctx.error(f"phase uat-passed does not support {token}")
        else:
            positional.append(token)
    if require_verification and uat_only:
        ctx.error("--uat-only and --require-verification are mutually exclusive")
    phase = positional[0] if positional else None
    if not phase:
        ctx.error("phase number required for phase uat-passed")
    info = await find_phase(ctx, phase)
    if not info["found"]:
        ctx.error(f"Phase {phase} not found")
    directory = info["directory"]
    from gsd_langgraph.planning.uat import parse_uat

    uat_files: list[str] = []
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    for name in await ctx.tree.files(directory):
        if name.endswith("-UAT.md") or name == "UAT.md":
            uat_files.append(name)
            doc = parse_uat((await ctx.read(f"{directory}/{name}")) or "")
            for t in doc.tests:
                passing = t.result in ("passed", "pass")
                deferred = bool(t.reason and re.match(r"^[\"']?deferred follow-up\b", t.reason, re.I))
                checks.append(
                    {
                        "file": name,
                        "test": t.number,
                        "name": t.name,
                        "result": t.result,
                        "passing": passing,
                        "deferred": deferred,
                        "resolved": passing,
                    }
                )
                if not passing and not deferred and t.result in ("pending", "blocked", "failed", "missing"):
                    blockers.append(f"{name}: test {t.number} ({t.name}) is {t.result}")
    verification = await read_verification_status(ctx.tree, directory, phase_number=info["phase_number"])
    verification_files = [verification.file] if verification.file else []
    if require_verification and verification.status != "passed":
        blockers.append(f"verification status is {verification.status or 'missing'}")
    no_artifacts = not uat_files
    if no_artifacts and not uat_only and not require_verification:
        passed = verification.status == "passed"
    else:
        passed = not blockers and not (no_artifacts and uat_only)
    report = {
        "phase": phase,
        "passed": passed,
        "uat_files": uat_files,
        "verification_files": verification_files,
        "checks": checks,
        "blockers": blockers,
        "no_uat_artifacts": no_artifacts,
        "policy": {"require_verification": require_verification, "uat_only": uat_only},
        "verification_stale_check_indeterminate": verification.stale_check_indeterminate,
    }
    ctx.output(report)
    if not passed:
        raise core.CliExit(1)


async def _list_plans(ctx: Ctx, args: list[str]) -> None:
    phase = _phase_arg(ctx, args, "list-plans")
    info = await find_phase(ctx, phase)
    if not info["found"]:
        ctx.output({"phase": phase, "plan_count": 0, "has_plans": False, "plans": [], "phase_dir": None})
        return
    directory = info["directory"]
    scan = await scan_phase_plans(ctx.tree, directory)
    ctx.output(
        {
            "phase": phase,
            "phase_dir": directory,
            "plan_count": scan.plan_count,
            "has_plans": scan.plan_count > 0,
            "plans": [f"{directory}/{f}" for f in scan.plan_files],
        }
    )


def _phase_arg(ctx: Ctx, args: list[str], name: str) -> str:
    phase: str | None = None
    i = 2
    while i < len(args):
        token = args[i]
        if token == "--phase":
            phase = args[i + 1] if i + 1 < len(args) else None
            if not phase or phase.startswith("--"):
                ctx.error("--phase requires a value")
            i += 1
        elif token.startswith("--phase="):
            phase = token[8:]
        elif token == "--raw":
            pass
        elif token == "--type" and name == "list-artifacts":
            i += 1
        elif token.startswith("--") and name != "list-artifacts":
            ctx.error(f"phase {name} does not support {token}")
        elif not token.startswith("--"):
            phase = token
        i += 1
    if not phase:
        ctx.error("phase number required (positional or --phase N)")
    return phase


_ARTIFACT_TYPES = {
    "research": ("RESEARCH.md", "BRIEF.md"),
    "context": ("CONTEXT.md",),
    "summary": ("SUMMARY.md",),
    "plan": ("PLAN.md",),
    "verification": ("VERIFICATION.md",),
    "uat": ("UAT.md",),
    "review": ("REVIEW.md", "REVIEWS.md"),
    "spec": ("SPEC.md",),
    "validation": ("VALIDATION.md",),
    "patterns": ("PATTERNS.md",),
}


async def _list_artifacts(ctx: Ctx, args: list[str]) -> None:
    phase = _phase_arg(ctx, args, "list-artifacts")
    kind = (
        args[args.index("--type") + 1] if "--type" in args and args.index("--type") + 1 < len(args) else None
    )
    if kind is not None and kind not in _ARTIFACT_TYPES:
        ctx.error(f"Unknown artifact type {kind!r}. Available: {', '.join(_ARTIFACT_TYPES)}", core.USAGE)
    info = await find_phase(ctx, phase)
    if not info["found"]:
        ctx.output({"phase": phase, "type": kind, "phase_dir": None, "artifacts": [], "count": 0})
        return
    directory = info["directory"]
    suffixes = _ARTIFACT_TYPES[kind] if kind else tuple(s for v in _ARTIFACT_TYPES.values() for s in v)
    found = [
        f"{directory}/{n}"
        for n in await ctx.tree.files(directory)
        if any(n == s or n.endswith("-" + s) for s in suffixes)
    ]
    ctx.output(
        {"phase": phase, "type": kind, "phase_dir": directory, "artifacts": found, "count": len(found)}
    )


async def _mvp_mode(ctx: Ctx, args: list[str]) -> None:
    phase = args[2] if len(args) > 2 else None
    if not phase:
        ctx.error("Usage: phase.mvp-mode <phase-number> [--cli-flag]", core.USAGE)
    flag = "--cli-flag" in args
    roadmap = await read_roadmap(ctx)
    roadmap_mode = phase_mode(roadmap, phase) if roadmap else None
    config = flat_config(await ctx.config_json() or {})
    config_mvp = bool(config.get("mvp_mode"))
    active, source = (
        (True, "cli_flag")
        if flag
        else (True, "roadmap")
        if roadmap_mode == "mvp"
        else (True, "config")
        if config_mvp
        else (False, "none")
    )
    ctx.output(
        {
            "active": active,
            "source": source,
            "roadmap_mode": roadmap_mode,
            "config_mvp_mode": config_mvp,
            "cli_flag_present": flag,
        }
    )


async def _tdd_applicable(ctx: Ctx, args: list[str]) -> None:
    plan = args[2] if len(args) > 2 else None
    if not plan:
        ctx.error("Usage: phase.tdd-applicable <plan-file> [--cli-flag]", core.USAGE)
    content = await ctx.read(plan)
    if content is None:
        ctx.error(f"Plan file not found: {plan}", core.PHASE_NOT_FOUND)
    flag = "--cli-flag" in args
    doc = parse_plan_document(content)
    task_attr = any(t.tdd == "true" for t in doc.tasks)
    config = flat_config(await ctx.config_json() or {})
    config_tdd = bool(config.get("tdd_mode"))
    if flag:
        applicable, source = True, "cli_flag"
    elif doc.type == "tdd":
        applicable, source = True, "plan_frontmatter"
    elif task_attr:
        applicable, source = True, "task_attribute"
    elif config_tdd:
        applicable, source = True, "config"
    else:
        applicable, source = False, "none"
    ctx.output(
        {
            "applicable": applicable,
            "source": source,
            "plan_type": doc.type,
            "config_tdd_mode": config_tdd,
            "cli_flag_present": flag,
        }
    )


_PHASE_SUBCOMMANDS = {
    "next-decimal": _next_decimal,
    "add": _add,
    "add-batch": _add_batch,
    "insert": _insert,
    "remove": _remove,
    "complete": _complete,
    "uat-passed": _uat_passed,
    "list-plans": _list_plans,
    "list-artifacts": _list_artifacts,
    "mvp-mode": _mvp_mode,
    "tdd-applicable": _tdd_applicable,
}

family(
    "phase",
    _PHASE_SUBCOMMANDS,
    unknown=lambda sub, available: f"Unknown phase subcommand. Available: {', '.join(available)}",
)


async def _task_structure(ctx: Ctx, args: list[str]) -> None:
    plan = args[2] if len(args) > 2 else None
    if not plan:
        ctx.error("Usage: plan.task-structure <plan-file>", core.USAGE)
    content = await ctx.read(plan)
    if content is None:
        ctx.error(f"Plan file not found: {plan}", core.PHASE_NOT_FOUND)
    doc = parse_plan_document(content)
    ctx.output(
        {
            "plan": plan,
            "type": doc.type,
            "task_count": doc.task_count,
            "tasks": [t.model_dump(mode="json") for t in doc.tasks],
        }
    )


family("plan", {"task-structure": _task_structure})
