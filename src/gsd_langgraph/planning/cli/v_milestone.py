"""Milestone, UAT, learnings, audit, quick-task and drift verbs."""

from __future__ import annotations

import json
import re
from datetime import UTC
from pathlib import Path
from typing import Any

from gsd_langgraph.planning.cli import core
from gsd_langgraph.planning.cli.core import Ctx
from gsd_langgraph.planning.cli.dispatch import family, parse, parse_spec, verb
from gsd_langgraph.planning.cli.util import read_state
from gsd_langgraph.planning.frontmatter import extract_frontmatter
from gsd_langgraph.planning.learnings import (
    copy_learnings,
    is_valid_learning_id,
    parse_learnings,
    resolve_learnings_source,
)
from gsd_langgraph.planning.milestone import MilestoneError, complete_milestone
from gsd_langgraph.planning.uat import overall_status, parse_uat, recompute_summary

# -- milestone ---------------------------------------------------------------------------------------


async def _milestone_complete(ctx: Ctx, args: list[str]) -> None:
    parsed = parse(ctx, args, "milestone.complete")
    version = args[2] if len(args) > 2 else None
    name = parsed.get("name")
    release_map = parsed.get("release-map")
    if release_map is not None and release_map == "":
        ctx.error("--release-map requires a file path", core.USAGE)
    try:
        result = await complete_milestone(
            ctx.tree,
            version or "",
            name=name,
            confirm=bool(parsed["confirm"]),
            dry_run=bool(parsed["dry-run"]),
            force=bool(parsed["force"]),
            archive_phases=not parsed["no-archive-phases"],
            today=ctx.local_today(),
        )
    except MilestoneError as exc:
        ctx.error(str(exc), core.USAGE)
    payload = result.model_dump(mode="json")
    payload.update({"phases": result.stats.phases, "plans": result.stats.plans, "tasks": result.stats.tasks})
    if release_map:
        text = await ctx.read(release_map)
        try:
            entries = json.loads(text) if text is not None else None
        except ValueError:
            entries = None
        if not isinstance(entries, list):
            ctx.error(f"--release-map must name a JSON array file: {release_map}", core.USAGE)
        if not parsed["dry-run"]:
            await ctx.write(
                ctx.planning_path("milestones", f"{version}-RELEASE-MAP.json"), json.dumps(entries, indent=2)
            )
        payload["release_map"] = {"entries": len(entries), "file": f"{version}-RELEASE-MAP.json"}
    if parsed["archive-quick"] and not parsed["dry-run"]:
        payload["quick_archived"] = await _archive_quick(ctx, version or "", dry_run=False)
    ctx.output(payload, f"{version} {'would be archived (dry run)' if parsed['dry-run'] else 'archived'}")


async def _archive_quick(ctx: Ctx, version: str, *, dry_run: bool) -> list[str]:
    moved: list[str] = []
    for d in await ctx.tree.subdirs(ctx.planning_path("quick")):
        src = ctx.planning_path("quick", d)
        moved.append(d)
        if dry_run:
            continue
        for rel in await ctx.tree.files(src, recursive=True):
            text = await ctx.read(f"{src}/{rel}")
            if text is not None:
                await ctx.write(ctx.planning_path("milestones", f"{version}-quick", d, rel), text)
            await ctx.workspace.remove(f"{src}/{rel}")
    return moved


async def _milestone_archive_quick(ctx: Ctx, args: list[str]) -> None:
    parsed = parse(ctx, args, "milestone.archive-quick")
    version = args[2] if len(args) > 2 else None
    if not version or not re.fullmatch(r"[A-Za-z0-9._-]+", version) or ".." in version:
        ctx.error("milestone archive-quick requires a version label (e.g. v1.0)", core.USAGE)
    moved = await _archive_quick(ctx, version, dry_run=bool(parsed["dry-run"]))
    ctx.output(
        {
            "archived": not parsed["dry-run"],
            "dry_run": bool(parsed["dry-run"]),
            "version": version,
            "moved": moved,
            "count": len(moved),
        }
    )


async def _milestone_release_tags(ctx: Ctx, args: list[str]) -> None:
    from gsd_langgraph.planning.cli.args import ArgSpec

    spec = ArgSpec(positionals=2, value_flags=("map",), boolean_flags=("dry-run",), required_flags=("map",))
    parsed = parse_spec(ctx, args, spec)
    text = await ctx.read(parsed["map"])
    try:
        entries = json.loads(text) if text is not None else None
    except ValueError:
        entries = None
    if not isinstance(entries, list):
        ctx.error(f"milestone release-tags: --map must name a JSON array file: {parsed['map']}", core.USAGE)
    results: list[dict[str, Any]] = []
    problems = 0
    for entry in entries:
        repo, tag = entry.get("repo"), entry.get("tag")
        if entry.get("skip"):
            results.append({"repo": repo, "tag": tag, "status": "skipped"})
            continue
        if not repo or not tag or not re.fullmatch(r"[A-Za-z0-9._/-]+", str(tag)) or str(tag).startswith("-"):
            results.append({"repo": repo, "tag": tag, "status": "invalid"})
            problems += 1
            continue
        exists = await ctx.git(
            "rev-parse", "-q", "--verify", f"refs/tags/{tag}", cwd=None if repo == "." else repo
        )
        if exists.exit_code == 0:
            results.append({"repo": repo, "tag": tag, "status": "exists"})
            problems += 1
            continue
        if parsed["dry-run"]:
            results.append({"repo": repo, "tag": tag, "status": "would_create"})
            continue
        made = await ctx.git(
            "tag",
            "-a",
            str(tag),
            "-m",
            str(entry.get("message") or tag),
            *([str(entry["ref"])] if entry.get("ref") else []),
            cwd=None if repo == "." else repo,
        )
        results.append(
            {
                "repo": repo,
                "tag": tag,
                "status": "created" if made.exit_code == 0 else "failed",
                **({"error": made.stderr.strip()} if made.exit_code else {}),
            }
        )
        problems += made.exit_code != 0
    ctx.output({"dry_run": bool(parsed["dry-run"]), "ok": problems == 0, "results": results})
    if problems:
        raise core.CliExit(1)


family(
    "milestone",
    {
        "complete": _milestone_complete,
        "archive-quick": _milestone_archive_quick,
        "release-tags": _milestone_release_tags,
    },
    unknown=lambda sub, available: f"Unknown milestone subcommand. Available: {', '.join(available)}",
)


async def phases_clear(ctx: Ctx, args: list[str]) -> None:
    """``phases clear --confirm``: remove the phase directories of a closed milestone."""
    confirm = "--confirm" in args
    dirs = await ctx.tree.phase_dirs()
    if not confirm:
        ctx.error(
            f"phases clear removes {len(dirs)} phase director{'y' if len(dirs) == 1 else 'ies'} from .planning/phases/ and cannot be undone. "
            "Nothing has been changed. Re-run with --confirm to proceed.",
            core.USAGE,
        )
    for d in dirs:
        base = f"{ctx.tree.phases}/{d}"
        for rel in await ctx.tree.files(base, recursive=True):
            await ctx.workspace.remove(f"{base}/{rel}")
    ctx.output({"cleared": len(dirs), "directories": dirs}, str(len(dirs)))


# -- uat ---------------------------------------------------------------------------------------------


async def _uat_classify_coverage(ctx: Ctx, args: list[str]) -> None:
    parsed = parse(ctx, args, "uat.classify-coverage")
    path = parsed.get("summary") or parsed.get("file")
    if not path:
        ctx.error("uat classify-coverage requires --summary <path>", core.USAGE)
    text = await ctx.read(path)
    if text is None:
        ctx.output({"error": "File not found", "path": path})
        return
    auto: list[str] = []
    human: list[str] = []
    section = re.search(r"^##\s+(?:Test\s+)?Coverage[^\n]*\n([\s\S]*?)(?=^## |\Z)", text, re.M | re.I)
    for line in (section.group(1) if section else "").splitlines():
        m = re.match(r"^\s*[-*|]\s*(.+)$", line)
        if not m or re.match(r"^\s*\|?\s*-{3,}", line):
            continue
        item = m.group(1).strip()
        (auto if re.search(r"\b(auto|automated|unit|integration|ci)\b", item, re.I) else human).append(item)
    ctx.output(
        {
            "path": path,
            "auto_passed": auto,
            "human_uat": human,
            "counts": {"auto_passed": len(auto), "human_uat": len(human)},
        }
    )


async def _uat_render_checkpoint(ctx: Ctx, args: list[str]) -> None:
    parsed = parse(ctx, args, "uat.render-checkpoint")
    path = parsed.get("file")
    if not path:
        ctx.error("uat render-checkpoint requires --file <path>", core.USAGE)
    text = await ctx.read(path)
    if text is None:
        ctx.error(f"UAT file not found: {path}")
    doc = parse_uat(text)
    current = next((t for t in doc.tests if t.result == "pending"), None)
    if current is None:
        ctx.output({"complete": True, "rendered": "All tests have results."}, "All tests have results.")
        return
    rendered = (
        "╔══════════════════════════════════════════════════════════════╗\n"
        f"║  CHECKPOINT: Verification Required                           ║\n"
        "╚══════════════════════════════════════════════════════════════╝\n\n"
        f"**Test {current.number}: {current.name}**\n\n{current.expected}\n\n"
        "──────────────────────────────────────────────────────────────\n"
        "Type `pass` or describe what's wrong.\n"
    )
    ctx.output(
        {"complete": False, "test": current.number, "name": current.name, "rendered": rendered}, rendered
    )


async def _uat_complete_session(ctx: Ctx, args: list[str]) -> None:
    parsed = parse(ctx, args, "uat.complete-session")
    path = args[2] if len(args) > 2 else None
    if not path:
        ctx.error("uat complete-session requires the UAT file path", core.USAGE)
    text = await ctx.read(path)
    if text is None:
        ctx.error(f"UAT file not found: {path}")
    doc = parse_uat(text)
    status = overall_status(doc.tests, doc.gaps)
    new = recompute_summary(text)
    new = re.sub(r"(?m)^status:.*$", f"status: {status}", new, count=1)
    new = re.sub(
        r"(?m)^updated:.*$", f"updated: {ctx.now().strftime('%Y-%m-%dT%H:%M:%S.000Z')}", new, count=1
    )
    await ctx.write(path, new)
    commit: Any = None
    if parsed.get("message"):
        from gsd_langgraph.planning.cli.v_git import commit as commit_verb

        sub = Ctx(workspace=ctx.workspace, env=ctx.env, workstream=ctx.workstream, raw=False)
        try:
            await commit_verb(sub, ["commit", parsed["message"], "--files", path])
            commit = json.loads("".join(sub.stdout)) if sub.stdout else None
        except core.CliExit:
            commit = None
    ctx.output({"completed": True, "status": status, "file": path, "commit": commit})


family(
    "uat",
    {
        "classify-coverage": _uat_classify_coverage,
        "render-checkpoint": _uat_render_checkpoint,
        "complete-session": _uat_complete_session,
    },
    unknown=lambda sub, available: f"Unknown uat subcommand. Available: {', '.join(available)}",
)


# -- learnings ---------------------------------------------------------------------------------------


def _store_dir(ctx: Ctx) -> str:
    return ".planning/learnings-store"


async def _store_records(ctx: Ctx) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    root = _store_dir(ctx)
    if ctx.home is not None:
        base = Path(ctx.home) / ".gsd" / "learnings"
        if base.is_dir():
            for f in sorted(base.glob("*.json")):
                try:
                    records.append(json.loads(f.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    continue
        return records
    for name in await ctx.tree.files(root):
        text = await ctx.read(f"{root}/{name}")
        try:
            records.append(json.loads(text or ""))
        except ValueError:
            continue
    return records


async def _store_write(ctx: Ctx, record: dict[str, Any]) -> None:
    if ctx.home is not None:
        base = Path(ctx.home) / ".gsd" / "learnings"
        base.mkdir(parents=True, exist_ok=True)
        (base / f"{record['id']}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        return
    await ctx.write(f"{_store_dir(ctx)}/{record['id']}.json", json.dumps(record, indent=2))


async def _store_delete(ctx: Ctx, learning_id: str) -> bool:
    if ctx.home is not None:
        target = Path(ctx.home) / ".gsd" / "learnings" / f"{learning_id}.json"
        if target.exists():
            target.unlink()
            return True
        return False
    path = f"{_store_dir(ctx)}/{learning_id}.json"
    if await ctx.exists(path):
        await ctx.workspace.remove(path)
        return True
    return False


async def _learnings_list(ctx: Ctx, args: list[str]) -> None:
    records = await _store_records(ctx)
    ctx.output({"learnings": records, "count": len(records)}, str(len(records)))


async def _learnings_query(ctx: Ctx, args: list[str]) -> None:
    parsed = parse(ctx, args, "learnings.query")
    tag = parsed["tag"]
    limit = None
    if (
        "--limit" in args
        and args.index("--limit") + 1 < len(args)
        and args[args.index("--limit") + 1].isdigit()
    ):
        limit = int(args[args.index("--limit") + 1])
    matches = [r for r in await _store_records(ctx) if tag in (r.get("tags") or [])]
    if limit:
        matches = matches[:limit]
    ctx.output({"learnings": matches, "count": len(matches), "tag": tag}, str(len(matches)))


async def _learnings_copy(ctx: Ctx, args: list[str]) -> None:
    parse(ctx, args, "learnings.copy")
    source = await resolve_learnings_source(ctx.tree)
    if source is None:
        ctx.output({"copied": False, "reason": "no_learnings_file", "created": 0, "skipped": 0}, "false")
        return
    text = await ctx.read(source) or ""
    project = (await ctx.config()).get("project_code") or ctx.workspace.id.rsplit("/", 1)[-1]
    records = parse_learnings(text, str(project), now=ctx.now())
    known = [str(r["content_hash"]) for r in await _store_records(ctx) if r.get("content_hash")]
    created, skipped = copy_learnings(records, known)
    for record in created:
        await _store_write(ctx, record.model_dump(mode="json"))
    ctx.output(
        {
            "copied": True,
            "source": source,
            "created": len(created),
            "skipped": skipped,
            "total": len(records),
        },
        f"{len(created)} created, {skipped} skipped",
    )


async def _learnings_prune(ctx: Ctx, args: list[str]) -> None:
    from datetime import datetime, timedelta

    parsed = parse(ctx, args, "learnings.prune")
    m = re.fullmatch(r"(\d+)([dwmy])", parsed["older-than"])
    if not m:
        ctx.error("--older-than must look like 90d, 12w, 6m or 1y", core.USAGE)
    days = int(m.group(1)) * {"d": 1, "w": 7, "m": 30, "y": 365}[m.group(2)]
    cutoff = ctx.now() - timedelta(days=days)
    removed = 0
    for record in await _store_records(ctx):
        try:
            when = datetime.fromisoformat(str(record["date"]).replace("Z", "+00:00"))
        except (KeyError, ValueError):
            continue
        if when.replace(tzinfo=when.tzinfo or UTC) < cutoff and await _store_delete(ctx, record["id"]):
            removed += 1
    ctx.output({"pruned": removed, "older_than": parsed["older-than"]}, str(removed))


async def _learnings_delete(ctx: Ctx, args: list[str]) -> None:
    parse(ctx, args, "learnings.delete")
    learning_id = args[2] if len(args) > 2 else ""
    if not is_valid_learning_id(learning_id):
        ctx.error(f"Invalid learning id: {json.dumps(learning_id)}", core.USAGE)
    removed = await _store_delete(ctx, learning_id)
    ctx.output({"deleted": removed, "id": learning_id}, "true" if removed else "false")


family(
    "learnings",
    {
        "list": _learnings_list,
        "query": _learnings_query,
        "copy": _learnings_copy,
        "prune": _learnings_prune,
        "delete": _learnings_delete,
    },
    unknown=lambda sub, available: f"Unknown learnings subcommand. Available: {', '.join(available)}",
)


# -- audits ------------------------------------------------------------------------------------------


async def _scan_open(ctx: Ctx) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for d in await ctx.tree.phase_dirs():
        base = f"{ctx.tree.phases}/{d}"
        for name in await ctx.tree.files(base):
            text = await ctx.read(f"{base}/{name}") or ""
            if name.endswith("UAT.md"):
                doc = parse_uat(text)
                for t in doc.tests:
                    if t.result in ("pending", "blocked", "failed"):
                        found.append(
                            {
                                "type": "uat",
                                "file": f"{base}/{name}",
                                "test": t.number,
                                "name": t.name,
                                "result": t.result,
                            }
                        )
            elif name.endswith("VERIFICATION.md"):
                status = str(extract_frontmatter(text).get("status") or "")
                if status in ("gaps_found", "human_needed"):
                    found.append({"type": "verification", "file": f"{base}/{name}", "status": status})
    for kind in ("debug", "todos/pending", "seeds"):
        for name in await ctx.tree.files(ctx.planning_path(kind)):
            if name.endswith(".md"):
                found.append({"type": kind.split("/")[0], "file": ctx.planning_path(kind, name)})
    return found


@verb("audit-open")
async def audit_open(ctx: Ctx, args: list[str]) -> None:
    """``audit-open [--json]``: unresolved items across the planning artifacts."""
    items = await _scan_open(ctx)
    ctx.output({"count": len(items), "items": items, "has_open": bool(items)}, str(len(items)))


@verb("audit-uat")
async def audit_uat(ctx: Ctx, args: list[str]) -> None:
    """``audit-uat``: phases with unresolved UAT or verification items."""
    items = [i for i in await _scan_open(ctx) if i["type"] in ("uat", "verification")]
    ctx.output({"count": len(items), "items": items}, str(len(items)))


# -- quick tasks, codebase stamp ----------------------------------------------------------------------


_QUICK_HEADING = re.compile(r"^#{2,3}\s+Quick Tasks Completed\s*$", re.I | re.M)


async def _quick_append(ctx: Ctx, args: list[str]) -> None:
    from gsd_langgraph.planning.cli.args import positional_words
    from gsd_langgraph.planning.cli.surface import spec_for

    spec = spec_for("quick-tasks-append")
    parsed = parse_spec(ctx, args, spec)
    task = parsed.get("task") or (positional_words(args, spec)[0] if positional_words(args, spec) else None)
    if not task:
        ctx.error(
            "quick-tasks-append requires --task <description> (or a positional description)", core.USAGE
        )
    state = await read_state(ctx)
    if state is None:
        ctx.error(f"quick-tasks-append: STATE.md not found at {ctx.planning_path('STATE.md')}", core.USAGE)
    heading = _QUICK_HEADING.search(state)
    if heading is None:
        ctx.fail("⚠ quick-tasks-append: no Quick Tasks Completed section")
    start = heading.end()
    nxt = re.search(r"^#{1,3}\s", state[start:], re.M)
    end = start + nxt.start() if nxt else len(state)
    lines = state[start:end].split("\n")
    table = [i for i, ln in enumerate(lines) if ln.strip().startswith("|")]
    if not table:
        ctx.fail("⚠ quick-tasks-append: no table in the Quick Tasks Completed section")

    def cells(ln: str) -> list[str]:
        return [c.strip() for c in ln.strip().strip("|").split("|")]

    columns = [c.lower() for c in cells(lines[table[0]])]
    quick_id, slug = parsed.get("quick-id"), parsed.get("slug")
    directory = parsed.get("directory") or (
        f"[{quick_id}-{slug}](./quick/{quick_id}-{slug}/)" if quick_id and slug else "—"
    )
    head_short = await ctx.git_short_head() or "—"
    count = len(table) - 2
    safe = task.replace("|", "\\|").replace("\n", " ")
    values = {
        "#": quick_id or str(count + 1),
        "description": safe,
        "date": ctx.local_today(),
        "commit": head_short,
        "status": parsed.get("status") or "—",
        "directory": directory,
    }
    row = "| " + " | ".join(values.get(c, "—") for c in columns) + " |"
    lines.insert(table[-1] + 1, row)
    await ctx.write(ctx.planning_path("STATE.md"), state[:start] + "\n".join(lines) + state[end:])
    ctx.output({"ok": True, "row": row, "variant": "canonical"}, row)


verb("quick-tasks-append")(_quick_append)


@verb("quick-tasks-migrate")
async def quick_tasks_migrate(ctx: Ctx, args: list[str]) -> None:
    """``quick-tasks-migrate``: a no-op unless STATE.md holds a legacy Quick Tasks table (this port writes the canonical one)."""
    parse(ctx, args, "quick-tasks-migrate")
    if await read_state(ctx) is None:
        ctx.output(
            {
                "ok": True,
                "migrated": False,
                "reason": f"STATE.md not found at {ctx.planning_path('STATE.md')}",
            }
        )
        return
    ctx.output({"ok": True, "migrated": False})


@verb("stamp-codebase-map")
async def stamp_codebase_map(ctx: Ctx, args: list[str]) -> None:
    """``stamp-codebase-map [--files a,b]``: write ``last_mapped_commit`` into the codebase map documents."""
    from gsd_langgraph.planning.drift import write_mapped_commit

    parsed = parse(ctx, args, "stamp-codebase-map")
    names = ("STACK", "INTEGRATIONS", "ARCHITECTURE", "STRUCTURE", "CONVENTIONS", "TESTING", "CONCERNS")
    only = None
    if parsed.get("files") is not None:
        only = [f.strip() for f in str(parsed["files"]).split(",") if f.strip()]
        if not only:
            ctx.error("stamp-codebase-map: --files is empty; name at least one document", core.USAGE)
    head = await ctx.git("rev-parse", "HEAD")
    if head.exit_code != 0:
        ctx.output(
            {"stamped": [], "commit": None, "stamped_at": None, "skipped": True, "reason": "no git HEAD"}
        )
        return
    sha = head.stdout.strip()
    now = ctx.now().strftime("%Y-%m-%dT%H:%M:%S.000Z")
    stamped: list[str] = []
    for name in names:
        file = f"{name}.md"
        if only is not None and file not in only and name not in only:
            continue
        path = ctx.planning_path("codebase", file)
        text = await ctx.read(path)
        if text is None:
            continue
        await ctx.write(path, write_mapped_commit(text, sha, now))
        stamped.append(file)
    ctx.output({"stamped": stamped, "commit": sha, "stamped_at": now, "skipped": not stamped})
