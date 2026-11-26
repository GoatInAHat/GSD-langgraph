"""Small verbs: slugs, timestamps, path probes, todos, seeds, history digest, summary extraction."""

from __future__ import annotations

import re
from typing import Any

from gsd_langgraph.planning.cli import core
from gsd_langgraph.planning.cli.core import Ctx
from gsd_langgraph.planning.cli.dispatch import parse, verb
from gsd_langgraph.planning.cli.util import fm_list, fm_str
from gsd_langgraph.planning.frontmatter import extract_frontmatter, is_unparseable
from gsd_langgraph.planning.phase_id import generate_slug
from gsd_langgraph.planning.summary import extract_one_liner_from_body


@verb("generate-slug")
async def generate_slug_verb(ctx: Ctx, args: list[str]) -> None:
    """``generate-slug <text>``: ``{slug}``."""
    if len(args) < 2 or not args[1]:
        ctx.error("text required for slug generation")
    slug = generate_slug(args[1]) or ""
    ctx.output({"slug": slug}, slug)


@verb("current-timestamp")
async def current_timestamp(ctx: Ctx, args: list[str]) -> None:
    """``current-timestamp [full|date|filename]``: ``{timestamp}``."""
    parse(ctx, args, "current-timestamp")
    now = ctx.now()
    iso = now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z"
    fmt = args[1] if len(args) > 1 else "full"
    if fmt == "date":
        result = iso.split("T")[0]
    elif fmt == "filename":
        result = re.sub(r"\..+", "", iso.replace(":", "-"))
    else:
        result = iso
    ctx.output({"timestamp": result}, result)


@verb("verify-path-exists")
async def verify_path_exists(ctx: Ctx, args: list[str]) -> None:
    """``verify-path-exists <path>``: ``{exists, type}``."""
    parse(ctx, args, "verify-path-exists")
    target = args[1] if len(args) > 1 else ""
    if not target:
        ctx.error("path required for verification")
    if "\0" in target:
        ctx.error("path contains null bytes")
    try:
        rel = ctx.rel(target)
        is_file = await ctx.exists(rel) and not await ctx.is_dir(rel)
        is_dir = await ctx.is_dir(rel)
    except Exception:
        is_file = is_dir = False
    if is_file or is_dir:
        ctx.output({"exists": True, "type": "directory" if is_dir else "file"}, "true")
    else:
        ctx.output({"exists": False, "type": None}, "false")


@verb("list-todos")
async def list_todos(ctx: Ctx, args: list[str]) -> None:
    """``list-todos [area]``: ``{count, todos[]}`` of the pending todos."""
    parse(ctx, args, "list-todos")
    area = args[1] if len(args) > 1 else None
    pending = ctx.planning_path("todos", "pending")
    todos: list[dict[str, Any]] = []
    for name in await ctx.tree.files(pending):
        if not name.endswith(".md"):
            continue
        content = await ctx.read(f"{pending}/{name}")
        if content is None:
            continue
        created = re.search(r"^created:\s*(.+)$", content, re.M)
        title = re.search(r"^title:\s*(.+)$", content, re.M)
        area_m = re.search(r"^area:\s*(.+)$", content, re.M)
        severity = re.search(r"^severity:\s*(.+)$", content, re.M)
        todo_area = area_m.group(1).strip() if area_m else "general"
        if area and todo_area != area:
            continue
        todos.append(
            {
                "file": name,
                "created": created.group(1).strip() if created else "unknown",
                "title": title.group(1).strip() if title else "Untitled",
                "area": todo_area,
                "path": f"{pending}/{name}",
                **({"severity": severity.group(1).strip()} if severity else {}),
            }
        )
    ctx.output({"count": len(todos), "todos": todos}, str(len(todos)))


_SEED_ID = re.compile(r"^SEED-(?:\d{6}-[a-z0-9]{3}|\d+)$", re.I)
_SEED_PREFIX = re.compile(r"^(SEED-(?:\d{6}-[a-z0-9]{3}|\d+))", re.I)
_SEED_SLUG = re.compile(r"^SEED-(?:\d{6}-[a-z0-9]{3}|\d+)-(.+)$", re.I)


def _display(text: str) -> str:
    """Upstream's ``sanitizeForDisplay``: control and invisible characters removed."""
    return re.sub("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​-‏ -‮⁦-⁩﻿]", "", text)


@verb("list-seeds")
async def list_seeds(ctx: Ctx, args: list[str]) -> None:
    """``list-seeds [status]``: ``{count, seeds[], summary}`` of the captured seeds."""
    parse(ctx, args, "list-seeds")
    want = args[1].strip().lower() if len(args) > 1 and args[1] else None
    seeds_dir = ctx.planning_path("seeds")
    seeds: list[dict[str, Any]] = []
    summary: dict[str, int] = {}
    names = [n for n in await ctx.tree.files(seeds_dir) if n.startswith("SEED-") and n.endswith(".md")]
    if not names:
        ctx.output({"count": 0, "seeds": [], "summary": {}}, "0")
        return
    for name in names:
        content = await ctx.read(f"{seeds_dir}/{name}")
        if content is None:
            continue
        fm = extract_frontmatter(content)
        status = (fm_str(fm, "status") or "dormant").lower().strip() or "dormant"
        if want and status != want:
            continue
        stem = name[:-3]
        fm_id = fm_str(fm, "id").strip()
        if _SEED_ID.match(fm_id):
            seed_id = fm_id
        else:
            m = _SEED_PREFIX.match(stem)
            seed_id = m.group(1) if m else stem
        sm = _SEED_SLUG.match(stem)
        slug = sm.group(1) if sm else re.sub(r"^SEED-", "", stem, flags=re.I)
        title = _display(fm_str(fm, "title")[:100])
        if not title:
            h = re.search(r"^#\s*(.+)$", content, re.M)
            if h:
                title = _display(h.group(1).strip()[:100])
        safe_status = _display(status)
        summary[safe_status] = summary.get(safe_status, 0) + 1
        seeds.append(
            {
                "seed_id": _display(seed_id),
                "slug": _display(slug),
                "status": safe_status,
                "scope": _display(fm_str(fm, "scope") or "unknown"),
                "trigger_when": _display(fm_str(fm, "trigger_when")),
                "planted": _display(fm_str(fm, "planted")),
                "title": title,
                "path": f"{seeds_dir}/{name}",
            }
        )
    seeds.sort(key=lambda s: s["seed_id"].lower())
    ctx.output({"count": len(seeds), "seeds": seeds, "summary": summary}, str(len(seeds)))


@verb("history-digest")
async def history_digest(ctx: Ctx, args: list[str]) -> None:
    """``history-digest``: provides, affects, patterns, decisions and tech stack across every SUMMARY."""
    tree = ctx.tree
    phases: dict[str, dict[str, Any]] = {}
    decisions: list[dict[str, str]] = []
    tech: list[str] = []
    dirs: list[tuple[str, str]] = []
    for archived in await tree.subdirs(ctx.planning_path("milestones")):
        if not archived.endswith("-phases"):
            continue
        base = ctx.planning_path("milestones", archived)
        dirs.extend((d, f"{base}/{d}") for d in await tree.subdirs(base))
    dirs.extend((d, f"{tree.phases}/{d}") for d in await tree.subdirs(tree.phases))
    if not dirs:
        ctx.output({"phases": {}, "decisions": [], "tech_stack": []})
        return
    for dir_name, base in dirs:
        for name in await tree.files(base):
            if not name.endswith("-SUMMARY.md") and name != "SUMMARY.md":
                continue
            content = await ctx.read(f"{base}/{name}")
            if content is None:
                continue
            fm = extract_frontmatter(content)
            number = fm_str(fm, "phase") or dir_name.split("-")[0]
            entry = phases.setdefault(
                number,
                {
                    "name": fm_str(fm, "name") or " ".join(dir_name.split("-")[1:]) or "Unknown",
                    "provides": [],
                    "affects": [],
                    "patterns": [],
                },
            )
            graph = fm.get("dependency-graph")
            if isinstance(graph, dict) and graph.get("provides"):
                _extend(entry["provides"], graph["provides"])
            elif fm.get("provides"):
                _extend(entry["provides"], fm["provides"])
            if isinstance(graph, dict) and graph.get("affects"):
                _extend(entry["affects"], graph["affects"])
            if fm.get("patterns-established"):
                _extend(entry["patterns"], fm["patterns-established"])
            for decision in fm_list(fm, "key-decisions"):
                decisions.append({"phase": number, "decision": decision})
            stack = fm.get("tech-stack")
            if isinstance(stack, dict) and isinstance(stack.get("added"), list):
                for item in stack["added"]:
                    text = item.get("name", "") if isinstance(item, dict) else str(item)
                    if text not in tech:
                        tech.append(text)
    ctx.output({"phases": phases, "decisions": decisions, "tech_stack": tech})


def _extend(target: list[str], values: Any) -> None:
    for value in values if isinstance(values, list) else [values]:
        if value not in target:
            target.append(value)


@verb("summary-extract")
async def summary_extract(ctx: Ctx, args: list[str]) -> None:
    """``summary-extract <path> [--fields a,b]``: the structured data of a SUMMARY.md."""
    parsed = parse(ctx, args, "summary-extract")
    path = args[1] if len(args) > 1 else ""
    if not path:
        ctx.error("summary-path required for summary-extract")
    content = await ctx.read(path)
    if content is None:
        ctx.output({"error": "File not found", "path": path})
        return
    fm = extract_frontmatter(content)
    if is_unparseable(fm):
        ctx.error(
            f'summary-extract: the frontmatter of "{path}" is not parseable YAML — fix the syntax error in the '
            'file (e.g. an unquoted ": " inside a block-sequence item) before re-running; '
            "the extraction refuses to demote it to empty fields",
            core.SUMMARY_EXTRACT_UNPARSEABLE,
            path=path,
        )
    decisions: list[dict[str, Any]] = []
    for item in fm_list(fm, "key-decisions"):
        idx = item.find(":")
        decisions.append(
            {"summary": item[:idx].strip(), "rationale": item[idx + 1 :].strip()}
            if idx > 0
            else {"summary": item, "rationale": None}
        )
    stack = fm.get("tech-stack")
    added = stack.get("added") if isinstance(stack, dict) else None
    full: dict[str, Any] = {
        "path": path,
        "one_liner": fm.get("one-liner") or extract_one_liner_from_body(content) or None,
        "key_files": fm.get("key-files") or [],
        "tech_added": added or [],
        "patterns": fm.get("patterns-established") or [],
        "decisions": decisions,
        "requirements_completed": fm.get("requirements-completed")
        if fm.get("requirements-completed") is not None
        else (fm.get("requirements_completed") if fm.get("requirements_completed") is not None else []),
    }
    fields = parsed.get("fields")
    if fields:
        wanted = [f.strip() for f in str(fields).split(",") if f.strip()]
        ctx.output({"path": path, **{f: full[f] for f in wanted if f in full}})
        return
    ctx.output(full)


@verb("project-instruction-file")
async def project_instruction_file(ctx: Ctx, args: list[str]) -> None:
    """``project-instruction-file [--runtime r]``: the project's instruction file name (``instruction_file``)."""
    parse(ctx, args, "project-instruction-file")
    config = await ctx.config()
    ctx.write_stdout(str(config.get("instruction_file") or "AGENTS.md") + "\n")


@verb("runtime-identity")
async def runtime_identity(ctx: Ctx, args: list[str]) -> None:
    """``runtime-identity``: the package coordinates of this ``gsd-tools``."""
    parse(ctx, args, "runtime-identity")
    from gsd_langgraph import __version__

    ctx.output({"package": "gsd-langgraph", "version": __version__}, f"gsd-langgraph@{__version__}")
