"""Verbs that other parts of the package own: ``generate-claude-md``, ``assumption-delta``, test-command helpers, and the verbs the graphs perform.

The verbs listed as ``orchestration-only`` in ``VERBS.toml`` are the work of graph nodes (worktree
isolation, dispatch bookkeeping, workflow init bundles).  Asked for from the command line they say so
and exit 1: they are never answered with a pretended success, and never with 69.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

from gsd_langgraph.planning import commands as planning_commands
from gsd_langgraph.planning.cli import core
from gsd_langgraph.planning.cli.cfg import cli_text
from gsd_langgraph.planning.cli.core import Ctx
from gsd_langgraph.planning.cli.dispatch import _VERBS, parse, parse_spec, verb
from gsd_langgraph.planning.cli.util import mapping, read_roadmap
from gsd_langgraph.planning.frontmatter import locate_fence


def fill_slash(text: str) -> str:
    """Replace upstream's ``${String(formatGsdSlash('x', runtime))}`` by the entry-point name ``/gsd:x``."""
    return re.sub(
        r"\$\{String\(formatGsdSlash\('([^']+)', runtime\)\)\}", lambda m: f"/gsd:{m.group(1)}", text
    )


_SKILL_DIRS = (".claude/skills", ".agents/skills", ".cursor/skills", ".github/skills", ".codex/skills")


def _section(content: str | None, name: str) -> str | None:
    if not content:
        return None
    lines, out, capturing = content.split("\n"), [], False
    heading = re.compile(rf"^## {re.escape(name)}\s*$")
    for line in lines:
        if heading.match(line):
            capturing = True
            out.append(line)
            continue
        if capturing and re.match(r"^## ", line):
            break
        if capturing:
            out.append(line)
    return "\n".join(out).strip() if out else None


async def _managed_sections(ctx: Ctx) -> dict[str, tuple[str, str, str | None, bool]]:
    """Section name -> ``(content, source, link path, is fallback)`` as upstream's generators produce them."""
    out: dict[str, tuple[str, str, str | None, bool]] = {}

    def fb(key: str) -> str:
        return fill_slash(cli_text(f"claude_md.fallback.{key}"))

    project = await ctx.read(ctx.planning_path("PROJECT.md"))
    parts: list[str] = []
    if project:
        h1 = re.search(r"^# (.+)$", project, re.M)
        if h1:
            parts.append(f"**{h1.group(1)}**")
        for label, fmt in (
            ("What This Is", "{}"),
            ("Core Value", "**Core Value:** {}"),
            ("Constraints", "### Constraints\n\n{}"),
        ):
            sec = _section(project, label)
            body = re.sub(rf"^## {label}\s*", "", sec, flags=re.I).strip() if sec else ""
            if body:
                parts.append(fmt.format(body))
    out["project"] = (
        ("\n\n".join(parts), "PROJECT.md", ".planning/PROJECT.md", False)
        if parts
        else (fb("project"), "PROJECT.md", None, True)
    )

    async def summary(
        name: str, folders: tuple[str, ...], keep_tables: bool, keep_fence: bool
    ) -> tuple[str, str, str | None, bool]:
        for folder in folders:
            text = await ctx.read(ctx.planning_path(folder, f"{name}.md"))
            if text:
                lines: list[str] = []
                for line in text.split("\n"):
                    if line.startswith("#"):
                        if name == "STACK":
                            if not line.startswith("# ") or lines:
                                lines.append(line)
                        elif not line.startswith("# "):
                            lines.append(line)
                        continue
                    if (
                        (line.startswith("|") and (keep_tables or name == "STACK"))
                        or line.startswith(("- ", "* "))
                        or (keep_fence and line.startswith("```"))
                    ):
                        lines.append(line)
                return (
                    "\n".join(lines) if lines else text.strip(),
                    f"{folder}/{name}.md",
                    f".planning/{folder}/{name}.md",
                    False,
                )
        return (fb(name.lower()), f"{name}.md", None, True)

    out["stack"] = await summary("STACK", ("codebase", "research"), True, False)
    out["conventions"] = await summary("CONVENTIONS", ("codebase",), True, False)
    out["architecture"] = await summary("ARCHITECTURE", ("codebase",), True, True)
    skills: list[tuple[str, str, str]] = []
    for folder in _SKILL_DIRS:
        for d in await ctx.tree.subdirs(folder):
            if d.startswith("gsd-"):
                continue
            md = await ctx.read(f"{folder}/{d}/SKILL.md")
            if not md:
                continue
            fence = locate_fence(md)
            name, desc, key = d, "", ""
            if fence is not None and fence.closed:
                for line in md[fence.open_end : fence.body_end].split("\n"):
                    kv = re.match(r"^(\w[\w-]*):\s*(.*)", line)
                    if kv:
                        key = kv.group(1)
                        if key == "name":
                            name = kv.group(2).strip() or d
                        if key == "description":
                            desc = kv.group(2).strip()
                    elif key == "description" and re.match(r"^\s+", line):
                        desc += " " + line.strip()
                    else:
                        key = ""
            if not any(s[0] == name for s in skills):
                skills.append((name, desc, f"{folder}/{d}"))
    if skills:
        rows = ["| Skill | Description | Path |", "|-------|-------------|------|"]
        for name, desc, path in skills:
            safe_desc = desc.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").strip()
            rows.append(
                f"| {name.replace(chr(92), chr(92) * 2).replace('|', chr(92) + '|')} | {safe_desc} | `{path}/SKILL.md` |"
            )
        out["skills"] = ("\n".join(rows), "skills/", None, False)
    else:
        out["skills"] = (fb("skills"), "skills/", None, True)
    out["workflow"] = (fill_slash(cli_text("claude_md.workflow_enforcement")), "GSD defaults", None, False)
    return out


@verb("generate-claude-md")
async def generate_claude_md(ctx: Ctx, args: list[str]) -> None:
    """``generate-claude-md [--output <file>] [--force] [--auto]``: write the project's instruction file.

    The file is ``config.instruction_file`` (default ``CLAUDE.md``) unless ``--output`` names another.
    Each managed section sits between ``<!-- GSD:<name>-start -->`` and ``<!-- GSD:<name>-end -->``
    markers; a section a person edited is left alone under ``--auto``.
    """
    flags: dict[str, Any] = {"output": None, "force": False, "auto": False}
    i = 1
    while i < len(args):
        a = args[i]
        if a == "--output":
            flags["output"] = args[i + 1] if i + 1 < len(args) else None
            i += 1
        elif a.startswith("--output="):
            flags["output"] = a.split("=", 1)[1]
        elif a in ("--force", "--auto"):
            flags[a[2:]] = True
        i += 1
    managed = ["project", "stack", "conventions", "architecture", "skills", "workflow"]
    headings = {n: cli_text(f"claude_md.heading.{n}") for n in managed}
    generated = await _managed_sections(ctx)
    config = await ctx.config()
    assembly = mapping(config.get("claude_md_assembly"))
    mode = str(assembly.get("mode") or "embed")
    blocks = mapping(assembly.get("blocks"))
    output_path = flags["output"] or str(config.get("instruction_file") or "CLAUDE.md")
    fallback = [n for n in managed if generated[n][3]]
    made = [n for n in managed if not generated[n][3]]
    skipped: list[str] = []

    def body_of(name: str) -> str:
        content, _source, link, is_fallback = generated[name]
        if (blocks.get(name) or mode) == "link" and link and not is_fallback:
            return f"{headings[name]}\n\n@{link}"
        return f"{headings[name]}\n\n{content}"

    def build(name: str) -> str:
        return (
            f"<!-- GSD:{name}-start source:{generated[name][1]} -->\n{body_of(name)}\n<!-- GSD:{name}-end -->"
        )

    placeholder = fill_slash(cli_text("claude_md.profile_placeholder"))
    existing = await ctx.read(output_path)
    if existing is None:
        content = "\n\n".join([*(build(n) for n in managed), "", placeholder]) + "\n"
        action = "created"
        await ctx.write(output_path, content)
    elif not re.search(r"<!-- GSD:[a-z]+-start", existing) and not flags["force"]:
        ctx.output(
            {
                "claude_md_path": output_path,
                "action": "skipped",
                "reason": "existing instruction file has no GSD markers (hand-crafted); not overwriting. Pass --force to overwrite.",
                "sections_generated": [],
                "sections_fallback": [],
                "sections_skipped": managed,
                "sections_total": len(managed),
                "profile_status": "skipped",
                "message": f"Left existing {output_path.rsplit('/', 1)[-1]} untouched (no GSD markers found). Broad project context lives in PROJECT.md / REQUIREMENTS.md; pass --force to overwrite this file with GSD-managed sections.",
            }
        )
        return
    else:
        action = "updated"
        text = existing
        for name in managed:
            start, end = f"<!-- GSD:{name}-start", f"<!-- GSD:{name}-end -->"
            si, ei = text.find(start), text.find(end)
            if si != -1 and ei != -1 and flags["auto"]:
                tag_end = text.find("-->", si)
                current = text[tag_end + 3 : ei]

                def norm(s: str) -> str:
                    return re.sub(r"\n{3,}", "\n\n", s.strip())

                if norm(current) != norm(body_of(name)):
                    skipped.append(name)
                    for lst in (made, fallback):
                        if name in lst:
                            lst.remove(name)
                    continue
            if si != -1 and ei != -1:
                text = text[:si] + build(name) + text[ei + len(end) :]
            else:
                text = text.rstrip() + "\n\n" + build(name) + "\n"
        if not flags["auto"] and "<!-- GSD:profile-start" not in text:
            text = text.rstrip() + "\n\n" + placeholder + "\n"
        await ctx.write(output_path, text)
    final = await ctx.read(output_path) or ""
    if "<!-- GSD:profile-start" in final:
        profile = (
            "placeholder_added"
            if action == "created" or "<!-- GSD:profile-start" not in (existing or "")
            else "exists"
        )
    else:
        profile = "already_present"
    message = f"Generated {len(made)}/{len(managed)} sections."
    if fallback:
        message += f" Fallback: {', '.join(fallback)}."
    if skipped:
        message += f" Skipped (manually edited): {', '.join(skipped)}."
    if profile == "placeholder_added":
        message += " Run /gsd:profile-user to unlock Developer Profile."
    ctx.output(
        {
            "claude_md_path": output_path,
            "action": action,
            "sections_generated": made,
            "sections_fallback": fallback,
            "sections_skipped": skipped,
            "sections_total": len(managed),
            "profile_status": profile,
            "message": message,
        }
    )


# -- assumption-delta ------------------------------------------------------------------------------

_DELTA_TERMS = {
    "pluralization": [
        "second",
        "alternative",
        "alternate",
        "fallback",
        "also",
        "additional",
        "another",
        "supplementary",
        "alongside",
        "multiple",
        "plural",
        "2nd",
    ],
    "optional": ["optional", "optionally"],
    "chosen": [
        "chosen",
        "choose",
        "selectable",
        "configurable",
        "parameterized",
        "parameterised",
        "parameterize",
        "parameterise",
        "custom",
    ],
}


def _snippet(line: str, term: str) -> str:
    cleaned = re.sub(r"\s+", " ", line).strip()
    if len(cleaned) <= 120:
        return cleaned
    idx = cleaned.lower().find(term)
    if idx < 0:
        return cleaned[:120]
    start, end = max(0, idx - 50), min(len(cleaned), idx + len(term) + 50)
    return ("…" if start > 0 else "") + cleaned[start:end] + ("…" if end < len(cleaned) else "")


def detect_assumption_delta(text: str, terms: dict[str, list[str]] | None = None) -> dict[str, Any]:
    """Upstream's ``detectAssumptionDelta``: cue words in a roadmap section that suggest an assumption the plan must pin down."""
    from gsd_langgraph.planning.markdown import strip_fenced_code

    effective = {
        k: (
            list(
                dict.fromkeys(
                    t.strip().lower()[:32]
                    for t in terms[k]
                    if t.strip() and re.search(r"[a-z0-9]", t.lower())
                )
            )[:200]
            if terms and k in terms
            else list(v)
        )
        for k, v in _DELTA_TERMS.items()
    }
    stripped = strip_fenced_code(text.replace("\r\n", "\n"))[0]
    if not stripped.strip():
        return {"detected": False, "signals": [], "terms": effective}
    signals: list[dict[str, str]] = []
    for kind in ("pluralization", "optional", "chosen"):
        cues = effective[kind]
        if not cues:
            continue
        pattern = re.compile(
            "(^|[^a-zA-Z0-9])(" + "|".join(re.escape(c) for c in cues) + ")([^a-zA-Z0-9]|$)", re.I
        )
        seen: set[str] = set()
        for line in stripped.split("\n"):
            for m in pattern.finditer(line):
                matched = m.group(2).lower()
                if f"{kind}:{matched}" in seen:
                    continue
                seen.add(f"{kind}:{matched}")
                signals.append({"kind": kind, "term": matched, "snippet": _snippet(line, matched)})
    return {"detected": bool(signals), "signals": signals, "terms": effective}


async def _assumption_delta(ctx: Ctx, args: list[str]) -> None:
    sub = args[1] if len(args) > 1 else None
    if sub != "scan":
        ctx.error(f"Unknown assumption-delta subcommand: {sub}. Available: scan", core.SDK_UNKNOWN_COMMAND)
    parsed = parse_spec(
        ctx,
        args,
        __import__("gsd_langgraph.planning.cli.surface", fromlist=["spec_for"]).spec_for(
            "assumption-delta.scan"
        ),
    )
    phase = args[2] if len(args) > 2 else None
    if not phase or phase.startswith("-"):
        ctx.error("Usage: assumption-delta scan <phase> [--terms <csv>]", core.SDK_UNKNOWN_COMMAND)
    terms = None
    raw_terms = parsed.get("terms")
    if isinstance(raw_terms, str) and not raw_terms.startswith("-"):
        listed = [t.strip().lower() for t in raw_terms.split(",") if t.strip()]
        terms = {"pluralization": listed} if listed else None
    from gsd_langgraph.planning.roadmap import get_roadmap_phase_section

    roadmap = await read_roadmap(ctx)
    section = get_roadmap_phase_section(roadmap, phase) if roadmap else None
    if not section or not section.strip():
        ctx.output({"skipped": True, "reason": "phase_unresolved"})
        return
    ctx.output(detect_assumption_delta(section, terms))


from gsd_langgraph.planning.cli.dispatch import family  # noqa: E402

family(
    "assumption-delta",
    {"scan": _assumption_delta},
    unknown=lambda sub, available: f"Unknown assumption-delta subcommand: {sub}. Available: scan",
)


# -- test command helpers ----------------------------------------------------------------------------


@verb("normalize-test-command")
async def normalize_test_command(ctx: Ctx, args: list[str]) -> None:
    """``normalize-test-command <command>``: a one-shot form of a test command."""
    parse(ctx, args, "normalize-test-command")
    command = args[1] if len(args) > 1 else ""
    out = await planning_commands.normalize_test_command(command, ctx.workspace)
    ctx.output({"command": out, "changed": out != command}, out)


@verb("resolve-package-manager")
async def resolve_package_manager(ctx: Ctx, args: list[str]) -> None:
    """``resolve-package-manager <script>``: the project's own package-manager form of a script."""
    parse(ctx, args, "resolve-package-manager")
    script = args[1] if len(args) > 1 else ""
    out = await planning_commands.resolve_package_manager_command(script, ctx.workspace)
    ctx.output({"command": out}, out)


# -- verbs the graphs perform ---------------------------------------------------------------------------


def _load_orchestration() -> dict[str, str]:
    data = tomllib.loads((Path(__file__).with_name("VERBS.toml")).read_text(encoding="utf-8"))
    return {
        verb_name: str(entry["reason"])
        for verb_name, entry in data.get("verb", {}).items()
        if entry.get("status") == "orchestration-only"
    }


def _register_orchestration() -> None:
    for key, reason in _load_orchestration().items():
        top = re.split(r"[.\s]", key, maxsplit=1)[0]
        if top in _VERBS:
            continue

        async def run(ctx: Ctx, args: list[str], _top: str = top, _reason: str = reason) -> None:
            ctx.error(
                f"{_top} is performed by the graph, not by gsd-tools: {_reason}", core.SDK_UNKNOWN_COMMAND
            )

        _VERBS[top] = run


_register_orchestration()
