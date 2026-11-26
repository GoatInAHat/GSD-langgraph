"""``init``: the compound context bundles the agents' texts read (``init execute-phase``, ``plan-phase``, ``phase-op``, ``map-codebase``).

The other ``init`` workflows of upstream assemble the context of a workflow for a session model; the
graphs of this package assemble it in code, so those subcommands answer that they are performed by
the graph (see ``VERBS.toml``).
"""

from __future__ import annotations

from typing import Any

from gsd_langgraph.planning.cli import core
from gsd_langgraph.planning.cli.cfg import flat_config
from gsd_langgraph.planning.cli.core import Ctx
from gsd_langgraph.planning.cli.dispatch import family
from gsd_langgraph.planning.cli.util import find_phase, read_roadmap
from gsd_langgraph.planning.coverage import find_duplicate_threat_ids
from gsd_langgraph.planning.phase_id import generate_slug, normalize_phase_name
from gsd_langgraph.planning.plans import index_phase
from gsd_langgraph.planning.roadmap import parse_phase_sections, parse_roadmap
from gsd_langgraph.planning.status import to_display_label
from gsd_langgraph.planning.verification import phase_status

_GRAPH_DOES_IT = (
    "init {sub} is performed by the graph: the stage assembles this context in code, so gsd-tools does not "
    "answer it (see planning/cli/VERBS.toml)"
)


def _root(ctx: Ctx) -> str:
    resolve = getattr(ctx.workspace, "resolve", None)
    return str(resolve(".")) if resolve is not None else "."


async def _milestone(ctx: Ctx) -> dict[str, Any]:
    roadmap = await read_roadmap(ctx)
    if roadmap:
        found = parse_roadmap(roadmap).milestones
        if found:
            return dict(found[-1])
    return {}


async def _roadmap_phase(ctx: Ctx, phase: str) -> Any:
    roadmap = await read_roadmap(ctx)
    from gsd_langgraph.planning.phase_id import phase_key

    for p in parse_phase_sections(roadmap or ""):
        if phase_key(p.number) == phase_key(phase):
            return p
    return None


async def _facts(ctx: Ctx, phase: str) -> tuple[dict[str, Any], Any, list[str]]:
    info = await find_phase(ctx, phase)
    section = await _roadmap_phase(ctx, phase)
    req_ids = list(section.requirements) if section is not None and section.requirements else []
    return info, section, req_ids


async def _spec_facts(ctx: Ctx, directory: str | None) -> dict[str, Any]:
    if not directory:
        return {"spec_path": None, "has_spec": False}
    names = [n for n in await ctx.tree.files(directory) if n.endswith("-SPEC.md") or n == "SPEC.md"]
    return {"has_spec": bool(names), "spec_path": f"{directory}/{names[0]}" if names else None}


async def _exists_path(ctx: Ctx, name: str) -> str | None:
    path = ctx.planning_path(name)
    return path if await ctx.exists(path) else None


async def _execute_phase(ctx: Ctx, args: list[str]) -> None:
    phase = args[2] if len(args) > 2 else None
    if not phase:
        ctx.error("phase required for init execute-phase")
    config = flat_config(await ctx.config_json() or {})
    info, section, req_ids = await _facts(ctx, phase)
    milestone = await _milestone(ctx)
    plans = info["plans"] if info["found"] else []
    summaries = info["summaries"] if info["found"] else []
    incomplete = [
        p
        for p in plans
        if p.replace("-PLAN.md", "").replace("PLAN.md", "")
        not in {s.replace("-SUMMARY.md", "").replace("SUMMARY.md", "") for s in summaries}
    ]
    index = (
        await index_phase(ctx.tree, info["directory"], info["phase_number"] or phase)
        if info["found"]
        else None
    )
    duplicates = await find_duplicate_threat_ids(ctx.tree, info["directory"]) if info["found"] else []
    number = info["phase_number"] if info["found"] else (section.number if section else None)
    name = (section.name if section else None) or (info["phase_name"] if info["found"] else None)
    branch = None
    if config.get("branching_strategy") == "phase" and info["found"]:
        branch = (
            str(config["phase_branch_template"])
            .replace("{project}", str(config.get("project_code") or ""))
            .replace("{phase}", str(number))
            .replace("{slug}", str(info["phase_name"] or ""))
        )
    elif config.get("branching_strategy") == "milestone":
        branch = (
            str(config["milestone_branch_template"])
            .replace("{milestone}", str(milestone.get("version") or ""))
            .replace("{slug}", generate_slug(milestone.get("name")) or "milestone")
        )
    files = await ctx.tree.files(info["directory"]) if info["found"] else []
    result: dict[str, Any] = {
        "executor_model": "inherit",
        "verifier_model": "inherit",
        "commit_docs": config["commit_docs"],
        "sub_repos": config["sub_repos"],
        "parallelization": config["parallelization"],
        "context_window": config["context_window"],
        "branching_strategy": config["branching_strategy"],
        "phase_branch_template": config["phase_branch_template"],
        "milestone_branch_template": config["milestone_branch_template"],
        "verifier_enabled": config["verifier"],
        "tdd_mode": "--tdd" in args or bool(config.get("tdd_mode")),
        "phase_found": info["found"],
        "phase_dir": info["directory"],
        "phase_number": number,
        "padded_phase": normalize_phase_name(number) if number else None,
        "phase_name": name,
        "phase_slug": info["phase_name"] if info["found"] else None,
        "phase_req_ids": req_ids,
        "plans": plans,
        "summaries": summaries,
        "incomplete_plans": incomplete,
        "plan_count": len(plans),
        "incomplete_count": len(incomplete),
        "threat_id_duplicates": [
            d.model_dump(mode="json") if hasattr(d, "model_dump") else d for d in duplicates
        ],
        "threat_id_duplicate_count": len(duplicates),
        "halted_plans": [p.file for p in index.plans if p.halted] if index else [],
        "blocked_by": {p.id: p.blocked_by for p in index.plans if p.blocked_by} if index else {},
        "runnable_plans": index.runnable if index else [],
        "runnable_count": len(index.runnable) if index else 0,
        "branch_name": branch,
        "milestone_version": milestone.get("version"),
        "milestone_name": milestone.get("name"),
        "milestone_slug": generate_slug(milestone.get("name")),
        "has_research": any(f.endswith("RESEARCH.md") for f in files),
        "has_context": any(f.endswith("CONTEXT.md") for f in files),
        "has_verification": any(f.endswith("VERIFICATION.md") for f in files),
        "has_reviews": any(f.endswith("REVIEWS.md") for f in files),
        "state_exists": await ctx.exists(ctx.planning_path("STATE.md")),
        "roadmap_exists": await ctx.exists(ctx.planning_path("ROADMAP.md")),
        "config_exists": await ctx.exists(ctx.planning_path("config.json")),
        "state_path": await _exists_path(ctx, "STATE.md"),
        "roadmap_path": await _exists_path(ctx, "ROADMAP.md"),
        "config_path": ctx.planning_path("config.json"),
        "requirements_path": await _exists_path(ctx, "REQUIREMENTS.md"),
        "project_root": _root(ctx),
    }
    ctx.output(result)


async def _plan_phase(ctx: Ctx, args: list[str]) -> None:
    phase = args[2] if len(args) > 2 else None
    if not phase:
        ctx.error("phase required for init plan-phase")
    config = flat_config(await ctx.config_json() or {})
    info, section, req_ids = await _facts(ctx, phase)
    number = info["phase_number"] if info["found"] else (section.number if section else None)
    name = (section.name if section else None) or (info["phase_name"] if info["found"] else None)
    files = await ctx.tree.files(info["directory"]) if info["found"] else []
    status_label = "Pending"
    if info["found"]:
        status_label = to_display_label((await phase_status(ctx.tree, info["directory"])).status, "Pending")
    duplicates = await find_duplicate_threat_ids(ctx.tree, info["directory"]) if info["found"] else []
    granularity = "standard"
    data = await ctx.config_json() or {}
    if isinstance(data.get("granularities"), dict) and data["granularities"].get("planning"):
        granularity = data["granularities"]["planning"]
    elif data.get("granularity"):
        granularity = data["granularity"]
    result: dict[str, Any] = {
        "researcher_model": "inherit",
        "planner_model": "inherit",
        "checker_model": "inherit",
        "tdd_mode": "--tdd" in args or bool(config.get("tdd_mode")),
        "granularity": granularity,
        "research_enabled": config["research"],
        "plan_checker_enabled": config["plan_checker"],
        "nyquist_validation_enabled": config["nyquist_validation"],
        "commit_docs": config["commit_docs"],
        "text_mode": config["text_mode"],
        "auto_advance": bool(config["auto_advance"]),
        "auto_chain_active": bool(config["_auto_chain_active"]),
        "mode": config.get("mode") or "interactive",
        "phase_found": info["found"],
        "phase_dir": info["directory"],
        "expected_phase_dir": None
        if info["found"]
        else (
            f"{ctx.tree.phases}/{normalize_phase_name(number)}-{generate_slug(name)}"
            if number and name
            else None
        ),
        "phase_number": number,
        "phase_name": name,
        "phase_slug": info["phase_name"] if info["found"] else None,
        "padded_phase": normalize_phase_name(number) if number else None,
        "phase_req_ids": req_ids,
        "phase_status": status_label,
        "has_research": any(f.endswith("RESEARCH.md") for f in files),
        "has_context": any(f.endswith("CONTEXT.md") for f in files),
        "has_reviews": any(f.endswith("REVIEWS.md") for f in files),
        "has_plans": bool(info["plans"]) if info["found"] else False,
        "plan_count": len(info["plans"]) if info["found"] else 0,
        "threat_id_duplicates": [
            d.model_dump(mode="json") if hasattr(d, "model_dump") else d for d in duplicates
        ],
        "threat_id_duplicate_count": len(duplicates),
        "planning_exists": await ctx.is_dir(ctx.planning),
        "roadmap_exists": await ctx.exists(ctx.planning_path("ROADMAP.md")),
        "state_path": await _exists_path(ctx, "STATE.md"),
        "roadmap_path": await _exists_path(ctx, "ROADMAP.md"),
        "requirements_path": await _exists_path(ctx, "REQUIREMENTS.md"),
        **await _spec_facts(ctx, info["directory"] if info["found"] else None),
        "patterns_path": None,
        "project_root": _root(ctx),
    }
    ctx.output(result)


async def _phase_op(ctx: Ctx, args: list[str]) -> None:
    phase = args[2] if len(args) > 2 else None
    config = flat_config(await ctx.config_json() or {})
    if not phase:
        info: dict[str, Any] = {
            "found": False,
            "directory": None,
            "phase_number": None,
            "phase_name": None,
            "plans": [],
        }
        section = None
    else:
        info, section, _ = await _facts(ctx, phase)
        if info.get("ambiguous_matches"):
            ctx.output(
                {
                    "phase_found": False,
                    "phase_dir": None,
                    "phase_number": None,
                    "phase_name": None,
                    "ambiguous_matches": info["ambiguous_matches"],
                    "warning": info.get("warning"),
                    "project_root": _root(ctx),
                }
            )
            return
    number = info["phase_number"] if info["found"] else (section.number if section else phase)
    name = (info["phase_name"] if info["found"] else None) or (section.name if section else None)
    directory = info["directory"] if info["found"] else None
    files = await ctx.tree.files(directory) if directory else []
    result: dict[str, Any] = {
        "commit_docs": config["commit_docs"],
        "brave_search": config["brave_search"],
        "firecrawl": config["firecrawl"],
        "exa_search": config["exa_search"],
        "phase_found": info["found"],
        "phase_dir": directory,
        "expected_phase_dir": None,
        "phase_number": number,
        "phase_name": name,
        "phase_slug": info["phase_name"] if info["found"] else None,
        "padded_phase": normalize_phase_name(number) if number else None,
        "has_research": any(f.endswith("RESEARCH.md") for f in files),
        "has_context": any(f.endswith("CONTEXT.md") for f in files),
        "has_plans": bool(info["plans"]),
        "has_verification": any(f.endswith("VERIFICATION.md") for f in files),
        "has_reviews": any(f.endswith("REVIEWS.md") for f in files),
        "plan_count": len(info["plans"]),
        "roadmap_exists": await ctx.exists(ctx.planning_path("ROADMAP.md")),
        "planning_exists": await ctx.is_dir(ctx.planning),
        "state_path": await _exists_path(ctx, "STATE.md"),
        "roadmap_path": await _exists_path(ctx, "ROADMAP.md"),
        "requirements_path": await _exists_path(ctx, "REQUIREMENTS.md"),
        **await _spec_facts(ctx, directory),
        "project_root": _root(ctx),
    }
    ctx.output(result)


async def _map_codebase(ctx: Ctx, args: list[str]) -> None:
    config = flat_config(await ctx.config_json() or {})
    codebase = ctx.planning_path("codebase")
    existing = sorted(n for n in await ctx.tree.files(codebase) if n.endswith(".md"))
    now = ctx.now()
    ctx.output(
        {
            "mapper_model": "inherit",
            "commit_docs": config["commit_docs"],
            "search_gitignored": config["search_gitignored"],
            "parallelization": config["parallelization"],
            "subagent_timeout": config["subagent_timeout"],
            "date": ctx.local_today(),
            "timestamp": now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z",
            "codebase_dir": codebase,
            "existing_maps": existing,
            "has_maps": bool(existing),
            "planning_exists": await ctx.is_dir(ctx.planning),
            "codebase_dir_exists": bool(existing),
            "project_root": _root(ctx),
        }
    )


def _graph(sub: str) -> Any:
    async def run(ctx: Ctx, args: list[str]) -> None:
        ctx.error(_GRAPH_DOES_IT.format(sub=sub), core.SDK_UNKNOWN_COMMAND)

    return run


_GRAPH_SUBS = (
    "new-project",
    "new-milestone",
    "quick",
    "quick-batch",
    "resume",
    "verify-work",
    "todos",
    "milestone-op",
    "progress",
    "manager",
    "complete-milestone",
    "autonomous",
    "code-review",
    "review",
    "discuss-phase-assumptions",
    "docs-update",
    "ingest-docs",
    "onboard",
    "update",
    "transition",
    "debug",
    "new-workspace",
    "list-workspaces",
    "remove-workspace",
)

family(
    "init",
    {
        "execute-phase": _execute_phase,
        "plan-phase": _plan_phase,
        "phase-op": _phase_op,
        "map-codebase": _map_codebase,
        **{sub: _graph(sub) for sub in _GRAPH_SUBS},
    },
    unknown=lambda sub, available: f"Unknown init workflow: {sub}",
)
