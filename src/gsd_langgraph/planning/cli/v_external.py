"""Verbs about the agents' own setup and about tools the package does not run.

``agent-skills``, ``loop render-hooks``, ``resolve-*``, ``research-*``, ``windows`` and ``workstream``
are implemented.  ``graphify`` and ``intel`` answer as upstream answers when their capability is off
(no graph, ``disabled``): the package runs neither tool.  ``websearch`` and ``package-legitimacy``
need a network service and answer that none is available.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from gsd_langgraph.planning.cli import core
from gsd_langgraph.planning.cli.cfg import flat_config
from gsd_langgraph.planning.cli.core import Ctx
from gsd_langgraph.planning.cli.dispatch import family, parse, parse_spec, verb
from gsd_langgraph.planning.cli.util import mapping
from gsd_langgraph.planning.frontmatter import extract_frontmatter

# -- agent-skills ----------------------------------------------------------------------------------


@verb("agent-skills")
async def agent_skills(ctx: Ctx, args: list[str]) -> None:
    """``agent-skills <agent-type> [--json] [--skills-only]``: the ``<agent_skills>`` block of an agent."""
    from gsd_langgraph.planning.cli.args import positional_words
    from gsd_langgraph.planning.cli.surface import spec_for

    spec = spec_for("agent-skills")
    parsed = parse_spec(ctx, args, spec)
    words = positional_words(args, spec)
    agent = words[0] if words else None
    json_mode = bool(parsed["json"])
    if not agent:
        ctx.output("", "")
        return
    data = await ctx.config_json() or {}
    skills_map = mapping(data.get("agent_skills"))
    configured = agent in skills_map
    warnings: list[str] = []

    def warn(message: str) -> None:
        ctx.warn(message)
        warnings.append(message.rstrip("\n"))

    paths: Any = skills_map.get(agent) if configured else []
    if isinstance(paths, str):
        paths = [paths]
    if not isinstance(paths, list):
        warn(
            f'[agent-skills] WARNING: Agent "{agent}" has a malformed agent_skills value (expected string or array, got {type(paths).__name__}) — ignoring\n'
        )
        paths = []
    entries: list[str] = []
    for item in paths:
        if not isinstance(item, str):
            warn(
                f"[agent-skills] WARNING: Ignoring non-string skill entry ({type(item).__name__}) — skipping\n"
            )
            continue
        if item.startswith("global:"):
            name = item[7:]
            if not name:
                warn('[agent-skills] WARNING: "global:" prefix with empty skill name — skipping\n')
            elif not re.fullmatch(r"[A-Za-z0-9_-]+(:[A-Za-z0-9_-]+)*", name):
                warn(f'[agent-skills] WARNING: Invalid global skill name "{name}" — skipping\n')
            else:
                warn(
                    f'[agent-skills] WARNING: Global skill "{name}" is supplied by the caller (GSDContext.skills), not a directory — skipping\n'
                )
            continue
        norm = item.replace("\\", "/")
        if norm.startswith("/") or ".." in norm.split("/"):
            warn(
                f'[agent-skills] WARNING: Skipping unsafe path "{item}": not confined to the project directory\n'
            )
            continue
        if not await ctx.exists(f"{norm.rstrip('/')}/SKILL.md"):
            warn(f'[agent-skills] WARNING: Skill not found at "{item}/SKILL.md" — skipping\n')
            continue
        entries.append(f"- @{norm.rstrip('/')}/SKILL.md")
    block = ""
    if entries:
        block = (
            "<agent_skills>\nRead these user-configured skills:\n" + "\n".join(entries) + "\n</agent_skills>"
        )
    elif paths:
        warn(
            f'[agent-skills] WARNING: Agent "{agent}" has {len(paths)} configured skill path(s) but none resolved '
            "to a valid skill — all were skipped (see warnings above)\n"
        )
    if json_mode:
        reason = (
            "not_configured"
            if not configured
            else "configured_empty"
            if not [p for p in paths if isinstance(p, str) and p.strip()]
            else ("resolved" if block else "configured_unresolved")
        )
        ctx.output(
            {
                "agent_type": agent,
                "block": block,
                "skills_count": len(paths),
                "warnings": warnings,
                "configured": configured,
                "reason": reason,
                "source": "root",
                "degraded": False,
                "agent_payload_variant": None,
            }
        )
        return
    ctx.write_stdout(block)


# -- loop render-hooks -----------------------------------------------------------------------------


async def _render_hooks(ctx: Ctx, args: list[str]) -> None:
    from gsd_langgraph.hooks import LOOP_POINTS, HookRegistry

    parse(ctx, args, "loop.render-hooks")
    point = args[2] if len(args) > 2 else None
    if not point or point not in LOOP_POINTS:
        ctx.error(
            f"Unknown loop point: {point or '(none)'}. Valid points: {', '.join(LOOP_POINTS)}", core.USAGE
        )
    config = await ctx.config()
    registry = HookRegistry.default()
    active = [
        {"name": h.name, "kind": type(h).__name__.lower(), "capability": getattr(h, "capability", None)}
        for h in registry.active(point, config)
    ]
    # The graph runs the hooks of a point as nodes: nothing is left for a model to render.
    ctx.output({"point": point, "activeHooks": active, "rendered": ""})


family(
    "loop",
    {"render-hooks": _render_hooks},
    unknown=lambda sub, available: f"Unknown loop subcommand: {sub}. Available: render-hooks",
)


# -- agent classify-failure --------------------------------------------------------------------------

_QUOTA_SENTINELS = (
    "429",
    "usage_limit_reached",
    "usage limit",
    "rate limit",
    "rate-limited",
    "rate_limit",
    "resource_exhausted",
    "quota",
    "too many requests",
    "exceeded your",
)


async def _classify_failure(ctx: Ctx, args: list[str]) -> None:
    body = " ".join(a for a in args[2:] if a != "--")
    normalized = body.lower()
    if not normalized.strip():
        ctx.output({"class": "unknown-failure"})
        return
    for sentinel in _QUOTA_SENTINELS:
        if sentinel in normalized:
            m = re.search(r"\bretry[-_ ]after[:\s]+(\d+)\b", body, re.I)
            result: dict[str, Any] = {"class": "quota-exceeded", "sentinel": sentinel}
            if m:
                result["retryAfterSeconds"] = int(m.group(1))
            ctx.output(result)
            return
    if "classifyhandoffifneeded is not defined" in normalized:
        ctx.output({"class": "classify-handoff-bug", "sentinel": "classifyhandoffifneeded is not defined"})
        return
    ctx.output({"class": "unknown-failure"})


family(
    "agent",
    {"classify-failure": _classify_failure},
    unknown=lambda sub, available: "Unknown agent subcommand. Available: classify-failure",
)


# -- research ----------------------------------------------------------------------------------------

_DAY_MS = 86_400_000
_AUTHORITY = {
    "context7": "official",
    "ref": "official",
    "jina": "scrape",
    "firecrawl": "scrape",
    "exa": "web",
    "tavily": "web",
    "perplexity": "web",
    "brave": "web",
    "websearch": "web",
}
_WATERFALL = {
    "docs": ["context7", "ref", "jina", "websearch"],
    "web": ["exa", "tavily", "perplexity", "brave", "websearch"],
    "scrape": ["firecrawl", "jina"],
}


def classify_confidence_level(provider: str, verified: bool, legitimacy: str | None) -> str:
    """Upstream's ``classifyConfidence``: how far a research claim from ``provider`` can be trusted."""
    authority = _AUTHORITY.get(provider, "none")
    verdict = (
        legitimacy.upper()
        if isinstance(legitimacy, str) and legitimacy.upper() in ("OK", "SUS", "SLOP")
        else None
    )
    ground = verdict == "OK"
    if verdict == "SLOP":
        return "LOW"
    if ground and authority != "none":
        return "HIGH"
    if authority in ("official", "scrape"):
        return "MEDIUM"
    if ground:
        return "MEDIUM"
    if authority == "web" and verified:
        return "MEDIUM"
    return "LOW"


@verb("classify-confidence")
async def classify_confidence(ctx: Ctx, args: list[str]) -> None:
    """``classify-confidence --provider <id> [--package p --ecosystem e] [--verified]``."""
    parsed = parse(ctx, args, "classify-confidence")
    provider, verified = parsed["provider"], bool(parsed["verified"])
    package, ecosystem = parsed.get("package"), parsed.get("ecosystem")
    verdict = None
    if package and ecosystem not in ("npm", "pypi", "crates"):
        ctx.error(
            "Usage: gsd-tools query classify-confidence --provider <id> [--package <name> --ecosystem <npm|pypi|crates>] [--verified]",
            core.USAGE,
        )
    confidence = classify_confidence_level(provider, verified, verdict)
    ctx.output(
        {
            "provider": provider,
            "package": package or None,
            "ecosystem": ecosystem or None,
            "legitimacyVerdict": verdict,
            "verified": verified,
            "confidence": confidence,
        }
    )


def research_key(
    ecosystem: Any = "", library: Any = "", version: Any = "", query: Any = "", kind: Any = ""
) -> str:
    """Upstream's ``researchKey``: the SHA-256 of the normalised question."""

    def norm(x: Any) -> str:
        if x is None:
            return ""
        if isinstance(x, dict | list):
            return json.dumps(x, separators=(",", ":")).strip().lower()
        return str(x).strip().lower()

    parts = {
        "ecosystem": norm(ecosystem),
        "library": norm(library),
        "version": norm(version),
        "query": norm(query),
        "kind": norm(kind),
    }
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


def _store_dirs(ctx: Ctx) -> tuple[str, str]:
    project = ctx.planning_path("research", ".cache")
    return project, project


async def _read_entries(ctx: Ctx, key: str) -> list[tuple[dict[str, Any], bool, float]]:
    from datetime import datetime

    found: list[tuple[dict[str, Any], bool, float]] = []
    for directory in dict.fromkeys(_store_dirs(ctx)):
        text = await ctx.read(f"{directory}/{key}.json")
        if text is None:
            continue
        try:
            entry = json.loads(text)
            fetched = datetime.fromisoformat(entry["fetched_at"].replace("Z", "+00:00")).timestamp() * 1000
            ttl = float(entry["ttl"])
        except (ValueError, KeyError, TypeError):
            continue
        if ttl <= 0:
            continue
        age = ctx.now().timestamp() * 1000 - fetched
        found.append((entry, age > ttl, age))
    return sorted(found, key=lambda c: (c[1], c[2]))


async def _research_store(ctx: Ctx, args: list[str]) -> None:
    sub = args[1]
    parsed = parse(ctx, args, f"research-store.{sub}")
    key = args[2] if len(args) > 2 else ""
    usage = (
        "Usage: gsd-tools research-store get <key> [--kind <k>]"
        if sub == "get"
        else "Usage: gsd-tools research-store put <key> --content <str> --source <s> --provider <p> --confidence <c> --kind <k>"
    )
    if not key or key.startswith("--"):
        ctx.error(usage, core.USAGE)
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        ctx.error(
            "research-store: <key> must be a 64-char sha256 hex (use research-plan to obtain keys)",
            core.USAGE,
        )
    if sub == "get":
        entries = await _read_entries(ctx, key)
        if not entries:
            ctx.output({"hit": False, "stale": False, "entry": None})
        else:
            ctx.output({"hit": True, "stale": entries[0][1], "entry": entries[0][0]})
        return
    source, confidence = parsed["source"], parsed["confidence"]
    ttl = (
        30 * _DAY_MS
        if source == "curated" and confidence == "HIGH"
        else 7 * _DAY_MS
        if source == "curated" and confidence == "MEDIUM"
        else _DAY_MS
    )
    entry = {
        "content": parsed["content"],
        "source": source,
        "provider": parsed["provider"],
        "confidence": confidence,
        "fetched_at": ctx.now().strftime("%Y-%m-%dT%H:%M:%S.") + f"{ctx.now().microsecond // 1000:03d}Z",
        "ttl": min(ttl, _DAY_MS),
        "kind": parsed["kind"],
    }
    directory = _store_dirs(ctx)[0]
    await ctx.write(f"{directory}/{key}.json", json.dumps(entry, separators=(",", ":")))
    ctx.output(entry)


family(
    "research-store",
    {"get": _research_store, "put": _research_store},
    unknown=lambda sub, available: "Unknown research-store subcommand. Available: get, put",
)


@verb("research-plan")
async def research_plan(ctx: Ctx, args: list[str]) -> None:
    """``research-plan --input <file>``: per question, the cache state and the provider to ask."""
    parsed = parse(ctx, args, "research-plan")
    path = parsed["input"]
    text = await ctx.read(path)
    try:
        plan_input = json.loads(text) if text is not None else None
    except ValueError:
        plan_input = None
    if text is None or plan_input is None:
        ctx.error(f"research-plan: cannot read/parse --input file: {path}", core.USAGE)
    if not isinstance(plan_input, dict) or not isinstance(plan_input.get("questions"), list):
        ctx.error("research-plan: --input must be an object with a questions array", core.USAGE)
    config = plan_input.get("config") or {}
    availability = {
        "context7": True,
        "jina": bool(config["jina"]) if "jina" in config else True,
        "websearch": True,
        "exa": bool(config.get("exa_search")),
        "tavily": bool(config.get("tavily_search")),
        "brave": bool(config.get("brave_search")),
        "firecrawl": bool(config.get("firecrawl")),
        "ref": bool(config.get("ref_search")),
        "perplexity": bool(config.get("perplexity")),
    }
    items: list[dict[str, Any]] = []
    for q in plan_input["questions"]:
        text_q = q.get("text") if isinstance(q, dict) else None
        if not isinstance(text_q, str) or not text_q:
            continue
        kind = q.get("kind")
        key = research_key(plan_input.get("ecosystem", ""), q.get("library"), q.get("version"), text_q, kind)
        entries = await _read_entries(ctx, key)
        if entries and not entries[0][1]:
            items.append({"question": text_q, "key": key, "cache": {"hit": True, "stale": False}})
            continue
        waterfall = _WATERFALL.get(kind, _WATERFALL["web"])
        provider = next((p for p in waterfall if availability.get(p)), "websearch")
        item: dict[str, Any] = {
            "question": text_q,
            "key": key,
            "fetch": {"provider": provider, "query": text_q},
        }
        if entries:
            item["cache"] = {"hit": True, "stale": True}
        items.append(item)
    ctx.output({"items": items})


@verb("websearch")
async def websearch(ctx: Ctx, args: list[str]) -> None:
    """``websearch <query>``: web search is a tool the caller supplies; here there is none."""
    parse(ctx, args, "websearch")
    if len(args) < 2 or not args[1]:
        ctx.error("Query required for websearch")
    ctx.output(
        {
            "available": False,
            "reason": "no web search provider is configured for gsd-tools; use the caller's web tools",
        },
        "",
    )


async def _package_legitimacy(ctx: Ctx, args: list[str]) -> None:
    from gsd_langgraph.planning.cli.args import positional_words
    from gsd_langgraph.planning.cli.surface import spec_for

    spec = spec_for("package-legitimacy.check")
    parsed = parse_spec(ctx, args, spec)
    ecosystem = parsed["ecosystem"]
    if ecosystem not in ("npm", "pypi", "crates"):
        ctx.error(
            "Usage: gsd-tools package-legitimacy check --ecosystem <npm|pypi|crates> <pkg1> ...", core.USAGE
        )
    packages = positional_words(args, spec, 2)
    if not packages:
        ctx.error("Usage: gsd-tools package-legitimacy check --ecosystem <eco> <pkg1> <pkg2> ...", core.USAGE)
    ctx.output(
        [
            {
                "package": p,
                "ecosystem": ecosystem,
                "verdict": "SUS",
                "reason": "package registries are not queried by gsd-tools; verify the package with the caller's tools",
            }
            for p in packages
        ]
    )


family(
    "package-legitimacy",
    {"check": _package_legitimacy},
    unknown=lambda sub, available: "Unknown package-legitimacy subcommand. Available: check",
)


# -- absent tools: graphify and intel ----------------------------------------------------------------

_GRAPHIFY_OFF = {
    "disabled": True,
    "message": "graphify is not enabled. Enable with: gsd-tools config-set graphify.enabled true",
}
_INTEL_OFF = {
    "disabled": True,
    "message": "Intel system disabled. Set intel.enabled=true in config.json to activate.",
}


async def _graphify(ctx: Ctx, args: list[str]) -> None:
    sub = args[1] if len(args) > 1 else "status"
    if sub == "status":
        ctx.output(
            {
                "exists": False,
                "graph_path": ".planning/graphs/graph.json",
                "message": "No graph built yet. Run graphify build to create one.",
            }
        )
    elif sub == "query":
        if len(args) < 3 or not args[2]:
            ctx.error("Usage: gsd-tools graphify query <term>", core.GRAPHIFY_INVALID_QUERY)
        ctx.output({"error": "No graph built yet. Run graphify build first."})
    elif sub in ("build", "diff"):
        ctx.output(_GRAPHIFY_OFF)
    else:
        ctx.error(
            f"Unknown graphify subcommand: {sub}. Available: build, query, status, diff",
            core.SDK_UNKNOWN_COMMAND,
        )


verb("graphify")(_graphify)


async def _intel_patch_meta(ctx: Ctx, args: list[str]) -> None:
    path = args[2] if len(args) > 2 else None
    if not path:
        ctx.error("Usage: gsd-tools intel patch-meta <file-path>", core.USAGE)
    text = await ctx.read(path)
    if text is None:
        ctx.output({"patched": False, "error": f"File not found: {path}"})
        return
    try:
        data = json.loads(text)
    except ValueError as exc:
        ctx.output({"patched": False, "error": f"Invalid JSON: {exc}"})
        return
    if not isinstance(data, dict):
        ctx.output({"patched": False, "error": "File is not a JSON object"})
        return
    now = ctx.now().strftime("%Y-%m-%dT%H:%M:%S.000Z")
    meta = mapping(data.get("_meta"))
    meta["updated_at"] = now
    data["_meta"] = meta
    await ctx.write(path, json.dumps(data, indent=2))
    ctx.output({"patched": True, "file": path, "timestamp": now})


async def _intel_extract_exports(ctx: Ctx, args: list[str]) -> None:
    path = args[2] if len(args) > 2 else None
    if not path:
        ctx.error("Usage: gsd-tools intel extract-exports <file-path>", core.USAGE)
    text = await ctx.read(path)
    if text is None:
        ctx.output({"file": path, "exports": [], "method": "none", "error": "file not found"})
        return
    names = re.findall(
        r"^export\s+(?:default\s+)?(?:async\s+)?(?:function\*?|class|const|let|var|interface|type|enum)\s+([A-Za-z_$][\w$]*)",
        text,
        re.M,
    )
    names += [
        n.strip().split(" as ")[-1]
        for grp in re.findall(r"^export\s*\{([^}]*)\}", text, re.M)
        for n in grp.split(",")
        if n.strip()
    ]
    names += re.findall(r"^(?:module\.)?exports\.([A-Za-z_$][\w$]*)\s*=", text, re.M)
    if path.endswith(".py"):
        names = re.findall(r"^(?:def|class)\s+([A-Za-z]\w*)", text, re.M)
    ctx.output({"file": path, "exports": sorted(dict.fromkeys(names)), "method": "regex"})


async def _intel_off(ctx: Ctx, args: list[str]) -> None:
    ctx.output(_INTEL_OFF)


family(
    "intel",
    {
        "query": _intel_off,
        "status": _intel_off,
        "diff": _intel_off,
        "snapshot": _intel_off,
        "validate": _intel_off,
        "update": _intel_off,
        "api-surface": _intel_off,
        "patch-meta": _intel_patch_meta,
        "extract-exports": _intel_extract_exports,
    },
    unknown=lambda sub, available: f"Unknown intel subcommand. Available: {', '.join(available)}",
)


# -- windows (the broken-windows ledger) -------------------------------------------------------------

_KINDS = ("stub", "todo", "fixme", "skipped-test", "lint-warning", "unmet-truth", "unrun-verify", "deviation")
_LEDGER = ".planning/WINDOWS.md"


class _WindowsError(Exception):
    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def _recount(ledger: dict[str, Any]) -> dict[str, Any]:
    entries = ledger["entries"]
    ledger["open_count"] = sum(1 for e in entries if e["status"] == "open")
    ledger["waived_count"] = sum(1 for e in entries if e["status"] == "waived")
    ledger["fixed_count"] = sum(1 for e in entries if e["status"] == "fixed")
    ledger["total_count"] = len(entries)
    return ledger


def _render_ledger(ledger: dict[str, Any]) -> str:
    fm = "\n".join(
        [
            "---",
            *[
                f"{k}: {ledger[k]}"
                for k in (
                    "schema_version",
                    "open_count",
                    "waived_count",
                    "fixed_count",
                    "total_count",
                    "last_updated",
                )
            ],
            "---",
            "",
        ]
    )
    header = (
        "# Broken Windows Ledger\n\n> Cross-phase defect register. With `workflow.windows_enforce` enabled, "
        '`/gsd-ship` blocks while `open_count > 0`.\n> Waive with `gsd-tools windows waive <id> "<reason>"` '
        "(reason required).\n> Mark fixed with `gsd-tools windows fixed <id>`.\n"
    )
    rows = [
        "| ID | Kind | Phase | File | Description | Status |",
        "|----|------|-------|------|-------------|--------|",
    ]
    for e in ledger["entries"]:
        where = f"{e['file']}:{e['line']}" if e["file"] and e["line"] else e["file"]
        rows.append(
            f"| {e['id']} | {e['kind']} | {e['phase']} | {where} | {e['description']} | {e['status']} |"
        )
    return "\n".join(
        [fm, header, "\n".join(rows), "", "````json", json.dumps(ledger["entries"], indent=2), "````", ""]
    )


async def _read_ledger(ctx: Ctx) -> dict[str, Any]:
    now = ctx.now().strftime("%Y-%m-%dT%H:%M:%S.000Z")
    empty = {
        "schema_version": 1,
        "open_count": 0,
        "waived_count": 0,
        "fixed_count": 0,
        "total_count": 0,
        "last_updated": now,
        "entries": [],
    }
    text = await ctx.read(ctx.planning_path("WINDOWS.md"))
    if text is None:
        return empty
    m = re.search(r"````json\n([\s\S]*?)\n````", text)
    if not m:
        raise _WindowsError("windows_ledger_malformed", "WINDOWS.md has no JSON block")
    try:
        entries = json.loads(m.group(1))
    except ValueError as exc:
        raise _WindowsError(
            "windows_ledger_malformed", f"WINDOWS.md JSON block is not valid JSON: {exc}"
        ) from exc
    empty["entries"] = entries
    return _recount(empty)


async def _windows(ctx: Ctx, args: list[str]) -> None:
    sub = args[1] if len(args) > 1 else None
    rest = args[2:]
    now = ctx.now().strftime("%Y-%m-%dT%H:%M:%S.000Z")
    try:
        if sub == "status":
            ctx.write_stdout(json.dumps({"ok": True, "ledger": await _read_ledger(ctx)}, indent=2))
            return
        ledger = await _read_ledger(ctx)
        if sub == "append":
            values: dict[str, str] = {}
            i = 0
            while i < len(rest):
                a = rest[i]
                name, eq, val = a.partition("=")
                if name not in ("--kind", "--phase", "--file", "--line", "--description"):
                    raise _WindowsError("windows_usage", f"Unknown flag: {name}")
                if eq:
                    values[name] = val
                elif i + 1 < len(rest) and not rest[i + 1].startswith("--"):
                    values[name] = rest[i + 1]
                    i += 1
                i += 1
            for req in ("--kind", "--phase", "--description"):
                if not values.get(req):
                    raise _WindowsError("windows_usage", f"Missing required flag: {req}")
            if values["--kind"] not in _KINDS:
                raise _WindowsError(
                    "windows_invalid_kind",
                    f"Invalid kind {values['--kind']!r}. Valid kinds: {', '.join(_KINDS)}",
                )
            description = values["--description"].strip()
            if not description or "````" in description:
                raise _WindowsError(
                    "windows_invalid_text",
                    "Description must be non-empty text without a run of four backticks.",
                )
            line = values.get("--line")
            entry = {
                "id": max((e["id"] for e in ledger["entries"]), default=0) + 1,
                "kind": values["--kind"],
                "phase": values["--phase"],
                "file": values.get("--file", ""),
                "line": int(line) if line and line.isdigit() else None,
                "description": description,
                "status": "open",
                "reason": "",
                "recorded_at": now,
                "resolved_at": None,
                "milestone": None,
            }
            ledger["entries"].append(entry)
            ledger["last_updated"] = now
            ledger = _recount(ledger)
            await ctx.write(ctx.planning_path("WINDOWS.md"), _render_ledger(ledger))
            ctx.write_stdout(json.dumps({"ok": True, "ledger": ledger, "entry": entry}, indent=2))
            return
        if sub in ("waive", "fixed"):
            if not rest or not rest[0]:
                raise _WindowsError("windows_invalid_id", "Window id is required.")
            if not rest[0].isdigit() or int(rest[0]) < 1:
                raise _WindowsError(
                    "windows_invalid_id",
                    f"Window id must be a positive integer (got: {json.dumps(rest[0])}).",
                )
            wid = int(rest[0])
            if sub == "waive" and (len(rest) < 2 or not rest[1].strip()):
                raise _WindowsError(
                    "windows_waive_reason_empty", "Waive requires a non-empty recorded reason."
                )
            window = next((e for e in ledger["entries"] if e["id"] == wid), None)
            if window is None:
                raise _WindowsError("windows_id_not_found", f"No window with id {wid}.")
            if window["status"] != "open":
                raise _WindowsError(
                    "windows_already_resolved",
                    f"Window {wid} is already {window['status']} (resolved_at={window['resolved_at']}).",
                )
            window["status"] = "waived" if sub == "waive" else "fixed"
            if sub == "waive":
                window["reason"] = rest[1]
            window["resolved_at"] = now
            ledger["last_updated"] = now
            ledger = _recount(ledger)
            await ctx.write(ctx.planning_path("WINDOWS.md"), _render_ledger(ledger))
            ctx.write_stdout(json.dumps({"ok": True, "ledger": ledger}, indent=2))
            return
        ctx.error(
            f"Unknown windows subcommand: {sub or '(none)'}. Available: status, append, waive, fixed",
            core.SDK_UNKNOWN_COMMAND,
        )
    except _WindowsError as exc:
        ctx.error(str(exc), exc.reason)


verb("windows")(_windows)


# -- workstreams -------------------------------------------------------------------------------------


async def _ws_names(ctx: Ctx) -> list[str]:
    return await ctx.tree.subdirs(".planning/workstreams")


async def _ws_create(ctx: Ctx, args: list[str]) -> None:
    from gsd_langgraph.planning.cli.surface import spec_for

    parse_spec(ctx, args, spec_for("workstream.create"))
    name = args[2] if len(args) > 2 else None
    if not name or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        ctx.error("workstream name required: letters, digits, '.', '_' and '-' only", core.USAGE)
    base = f".planning/workstreams/{name}"
    if await ctx.is_dir(base):
        ctx.output({"created": False, "reason": "already_exists", "name": name}, "exists")
        return
    await ctx.write(
        f"{base}/STATE.md",
        "# Project State\n\n## Current Position\n\nPhase: Not started\nStatus: Ready to plan\n",
    )
    await ctx.write(f"{base}/phases/.gitkeep", "")
    ctx.output({"created": True, "name": name, "path": base}, name)


async def _ws_list(ctx: Ctx, args: list[str]) -> None:
    names = await _ws_names(ctx)
    active = (await ctx.read(".planning/active-workstream") or "").strip() or None
    ctx.output({"workstreams": names, "active": active, "count": len(names)}, "\n".join(names))


async def _ws_set(ctx: Ctx, args: list[str]) -> None:
    name = args[2] if len(args) > 2 else None
    if not name:
        ctx.error("workstream name required", core.USAGE)
    if name not in await _ws_names(ctx):
        ctx.error(f"Workstream not found: {name}")
    await ctx.write(".planning/active-workstream", name + "\n")
    ctx.output({"active": name}, name)


async def _ws_get(ctx: Ctx, args: list[str]) -> None:
    active = (await ctx.read(".planning/active-workstream") or "").strip() or None
    ctx.output({"active": active}, active or "")


async def _ws_status(ctx: Ctx, args: list[str]) -> None:
    name = args[2] if len(args) > 2 else None
    if not name or name not in await _ws_names(ctx):
        ctx.error(f"Workstream not found: {name}")
    sub = Ctx(workspace=ctx.workspace, env=ctx.env, workstream=name)
    from gsd_langgraph.planning.cli.v_roadmap import _progress_data

    data = await _progress_data(sub)
    ctx.output(
        {
            "name": name,
            "phases": len(data["phases"]),
            "percent": data["percent"],
            "total_plans": data["total_plans"],
            "total_summaries": data["total_summaries"],
        }
    )


async def _ws_progress(ctx: Ctx, args: list[str]) -> None:
    from gsd_langgraph.planning.cli.v_roadmap import _progress_data

    rows = []
    for name in await _ws_names(ctx):
        data = await _progress_data(Ctx(workspace=ctx.workspace, env=ctx.env, workstream=name))
        rows.append({"name": name, "percent": data["percent"], "phases": len(data["phases"])})
    ctx.output({"workstreams": rows})


async def _ws_complete(ctx: Ctx, args: list[str]) -> None:
    name = args[2] if len(args) > 2 else None
    if not name or name not in await _ws_names(ctx):
        ctx.error(f"Workstream not found: {name}")
    src = f".planning/workstreams/{name}"
    dest = f".planning/milestones/workstreams/{name}"
    for rel in await ctx.tree.files(src, recursive=True):
        text = await ctx.read(f"{src}/{rel}")
        if text is not None:
            await ctx.write(f"{dest}/{rel}", text)
        await ctx.workspace.remove(f"{src}/{rel}")
    if (await ctx.read(".planning/active-workstream") or "").strip() == name:
        await ctx.workspace.remove(".planning/active-workstream")
    ctx.output({"completed": True, "name": name, "archived_to": dest}, "true")


family(
    "workstream",
    {
        "create": _ws_create,
        "list": _ws_list,
        "set": _ws_set,
        "get": _ws_get,
        "status": _ws_status,
        "progress": _ws_progress,
        "complete": _ws_complete,
    },
    unknown=lambda sub, available: f"Unknown workstream subcommand. Available: {', '.join(available)}",
)

_ = (flat_config, extract_frontmatter)


@verb("refactor")
async def refactor(ctx: Ctx, args: list[str]) -> None:
    """``refactor <subcommand>``: the refactor-trigger capability needs an external analyser; it answers disabled."""
    ctx.output(
        {
            "disabled": True,
            "message": "refactor-trigger needs an external analyser the package does not run; it is disabled",
        }
    )


# -- review lanes: external reviewer CLIs --------------------------------------------------------------

_NO_LANES = (
    "no reviewer CLI is installed for gsd-tools; reviewers run through the replaceable review subgraph"
)


async def _lane_invoke(ctx: Ctx, args: list[str]) -> None:
    parsed = parse(ctx, args, "review-lane.invoke")
    ctx.output({"slug": parsed["slug"], "status": "unavailable", "reason": _NO_LANES})


def _lane_listing(key: str) -> Any:
    async def run(ctx: Ctx, args: list[str]) -> None:
        parse(ctx, args, f"review-lane.{args[1]}")
        ctx.output({key: [], "reason": _NO_LANES})

    return run


family(
    "review-lane",
    {
        "invoke": _lane_invoke,
        "availability": _lane_listing("lanes"),
        "plan": _lane_listing("lanes"),
        "flags": _lane_listing("flags"),
        "sections": _lane_listing("sections"),
        "dispatch-step": _lane_listing("steps"),
        "explicit-from-argv": _lane_listing("lanes"),
    },
    unknown=lambda sub, available: f"Unknown review-lane subcommand. Available: {', '.join(available)}",
)
