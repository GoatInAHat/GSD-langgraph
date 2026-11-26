"""The deterministic gates of the flow, and ``QUERIES``.

Each ``check_*`` function is a gate of upstream's ``gsd-tools check`` family over the planning tree,
returning a :class:`~gsd_langgraph.hooks.GateVerdict`.  Upstream's verdict outcomes map as
``pass``->pass, ``block``->block, ``advisory``->advisory, ``skip`` and ``empty``->skip, and
``unreadable``->``unavailable``: a gate that cannot read its evidence is never a pass (#5170).
``verdict.data`` carries upstream's payload.

:data:`QUERIES` is the registry the capability manifests name in ``check.query``: each entry is an async
callable ``(HookInput, Runtime[GSDContext]) -> GateVerdict`` (see :mod:`gsd_langgraph.capabilities`).
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from gsd_langgraph.hooks import GateVerdict, HookInput
from gsd_langgraph.planning import commands as cmd
from gsd_langgraph.planning.coverage import (
    find_duplicate_threat_ids,
    gap_analysis,
    requirements_coverage,
    threat_id_report,
)
from gsd_langgraph.planning.decisions import (
    UncoveredItem,
    build_plan_message,
    build_verify_message,
    decision_mentioned,
    extract_decisions,
    extract_plan_designated_sections,
)
from gsd_langgraph.planning.drift import (
    REQUIRED_CODEBASE_MAP_FILES,
    build_context_drift_message,
    check_schema_drift,
    compute_context_drift,
    detect_drift,
    display_safe_path,
    read_mapped_commit,
)
from gsd_langgraph.planning.frontmatter import extract_frontmatter
from gsd_langgraph.planning.phase import find_phase
from gsd_langgraph.planning.plans import parse_plan_document, scan_phase_plans
from gsd_langgraph.planning.probes import probe_phase_failing_directions, probe_phase_verify_commands
from gsd_langgraph.planning.roadmap import (
    cited_req_ids,
    extract_phase_field_multiline,
    get_roadmap_phase_section,
)
from gsd_langgraph.planning.tdd import build_red_evidence_record, classify_red_evidence
from gsd_langgraph.planning.tree import PlanningTree

Query = Callable[[HookInput, Any], Awaitable[GateVerdict]]


def _verdict(outcome: str, message: str = "", /, **data: Any) -> GateVerdict:
    return GateVerdict(outcome, message, data)  # type: ignore[arg-type]


def _unavailable(message: str, /, **data: Any) -> GateVerdict:
    return _verdict("unavailable", message, **data)


# -- the probes ---------------------------------------------------------------------------------


async def check_verify_command_paths(
    tree: PlanningTree, phase_dir: str | None, *, project_root: str | None = None
) -> GateVerdict:
    """``check verify-command-paths``: block on a ``missing_dir`` / ``no_manifest`` blocker; ``unavailable`` when the probe could not look."""
    if not phase_dir:
        return _unavailable(
            "could not resolve the phase directory for verify-command-paths", status="unresolvable"
        )
    probe = await probe_phase_verify_commands(tree, phase_dir, project_root=project_root)
    blocked = probe.counts.blocker > 0
    if not blocked and probe.status == "unresolvable":
        return _unavailable(probe.read_error or "the probe could not look", **probe.model_dump())
    return _verdict(
        "block" if blocked else "pass",
        f"{probe.counts.blocker} blocker(s), {probe.counts.warning} warning(s)",
        block=blocked,
        **probe.model_dump(),
    )


async def check_verify_failure_directions(tree: PlanningTree, phase_dir: str | None) -> GateVerdict:
    """``check verify-failure-directions``: block when a runnable ``<automated>`` command has no stated failing direction."""
    if not phase_dir:
        return _unavailable(
            "could not resolve the phase directory for verify-failure-directions", status="unresolvable"
        )
    probe = await probe_phase_failing_directions(tree, phase_dir)
    blocked = probe.counts.blocker > 0
    if not blocked and probe.status == "unresolvable":
        return _unavailable(probe.read_error or "the probe could not look", **probe.model_dump())
    return _verdict(
        "block" if blocked else "pass",
        f"{probe.counts.blocker} blocker(s), {probe.counts.warning} warning(s)",
        block=blocked,
        **probe.model_dump(),
    )


# -- decision coverage -------------------------------------------------------------------------


def decision_coverage_enabled(config: Any) -> bool:
    """``workflow.context_coverage_gate`` (default true; the strings ``true`` and ``false`` are read)."""
    value = config.get("workflow.context_coverage_gate", None)
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in ("true", "false"):
        return value.lower() != "false"
    return True


async def _context_decisions(tree: PlanningTree, context_path: str) -> tuple[Any, str | None]:
    text = await tree.read(context_path)
    if text is None:
        return None, None
    return extract_decisions(text), text


async def check_decision_coverage_plan(
    tree: PlanningTree, phase_dir: str, context_path: str, config: Any
) -> GateVerdict:
    """Plan-time decision coverage (blocking): every trackable CONTEXT.md decision must be cited in a plan's designated sections.

    ``skip`` when disabled, CONTEXT.md is missing or no decision is trackable; ``block`` when decisions
    cannot be parsed or are uncovered; ``unavailable`` when evidence cannot be read.
    """
    if not decision_coverage_enabled(config):
        return _verdict(
            "skip",
            "Decision coverage gate disabled by config.",
            passed=True,
            skipped=True,
            reason="workflow.context_coverage_gate is false",
            total=0,
            covered=0,
            uncovered=[],
        )
    if not context_path:
        return _verdict(
            "block",
            "Decision coverage gate called without a context path argument — the caller (e.g. the plan-phase workflow) must pass the CONTEXT.md path. An empty argument is a caller error, not evidence there is nothing to check (#2770).",
            passed=False,
            skipped=False,
            reason="missing context path argument",
            total=0,
            covered=0,
            uncovered=[],
        )
    extraction, _ = await _context_decisions(tree, context_path)
    if extraction is None:
        return _verdict(
            "skip",
            "No CONTEXT.md - nothing to check.",
            passed=True,
            skipped=True,
            reason="CONTEXT.md missing",
            total=0,
            covered=0,
            uncovered=[],
        )
    trackable = [d for d in extraction.decisions if d.trackable]
    if extraction.outcome == "could-not-parse":
        partial = bool(trackable)
        message = (
            "Decision coverage gate: decisions could not be fully parsed — one or more `- **D-NN ...**` bullets appear malformed (missing `:` or ` — ` separator, or a phase prefix that is not a digit run, e.g. `D4x-01`). Fix the bullet format so all decisions can be read before re-running the gate."
            if partial
            else "Decision coverage gate: could not parse decisions — possible format mismatch. The CONTEXT.md appears to be decision-shaped (has a <decisions> block, a decisions heading, or D- tokens) but no decision bullets could be extracted. Check the formatting of the decisions block and ensure bullets follow the `- **D-NN:** text`, `- **D4-NN:** text` (phase-prefixed), or `- **D-NN — title** body` form. An ID grammar the parser does not support (e.g. `DEC-01`) also lands here."
        )
        if extraction.unreadable_ids:
            message += " Unreadable ids: " + ", ".join(extraction.unreadable_ids) + "."
        return _verdict(
            "block",
            message,
            passed=False,
            skipped=False,
            reason="could-not-parse",
            total=None,
            covered=None,
            unreadable=extraction.unreadable_ids,
        )
    if not trackable:
        return _verdict(
            "skip",
            "No trackable decisions in CONTEXT.md.",
            passed=True,
            skipped=True,
            reason="no trackable decisions",
            total=0,
            covered=0,
            uncovered=[],
        )
    scan = await scan_phase_plans(tree, phase_dir) if phase_dir else None
    if phase_dir and (scan is None or not scan.readable):
        return _verdict(
            "block",
            f'Decision coverage gate: the phase directory "{phase_dir}" does not exist, so no plans were scanned. Pass the phase DIRECTORY (e.g. .planning/phases/01-slug), not the phase number.',
            passed=False,
            skipped=False,
            reason="phase directory not found",
            total=None,
            covered=None,
        )
    plans = [await tree.read(f"{phase_dir}/{f}") or "" for f in (scan.plan_files if scan else [])]
    if phase_dir and not plans:
        return _verdict(
            "block",
            f'Decision coverage gate: the phase directory "{phase_dir}" holds no PLAN files, so no plans were scanned. Pass the phase DIRECTORY that holds the plans (e.g. .planning/phases/01-slug), not the phase number.',
            passed=False,
            skipped=False,
            reason="phase directory holds no plans",
            total=None,
            covered=None,
        )
    sections = [extract_plan_designated_sections(p) for p in plans]
    uncovered = [
        UncoveredItem(id=d.id, text=d.text, category=d.category)
        for d in trackable
        if not any(decision_mentioned(s, d) for s in sections)
    ]
    covered = len(trackable) - len(uncovered)
    passed = not uncovered
    return _verdict(
        "pass" if passed else "block",
        build_plan_message(uncovered),
        passed=passed,
        skipped=False,
        total=len(trackable),
        covered=covered,
        uncovered=[u.model_dump() for u in uncovered],
    )


async def check_decision_coverage_verify(
    tree: PlanningTree, phase_dir: str, context_path: str, config: Any, *, commit_messages: str = ""
) -> GateVerdict:
    """Verify-time decision coverage (a soft warning, never blocking): decisions cited in plans, SUMMARYs, modified files or commit messages."""
    if not decision_coverage_enabled(config):
        return _verdict(
            "skip",
            "Decision coverage gate disabled by config.",
            skipped=True,
            blocking=False,
            reason="workflow.context_coverage_gate is false",
            total=0,
            honored=0,
            not_honored=[],
        )
    if not context_path:
        return _verdict(
            "skip",
            "No CONTEXT.md - nothing to check.",
            skipped=True,
            blocking=False,
            reason="CONTEXT.md missing",
            total=0,
            honored=0,
            not_honored=[],
        )
    extraction, _ = await _context_decisions(tree, context_path)
    if extraction is None:
        return _verdict(
            "skip",
            "No CONTEXT.md - nothing to check.",
            skipped=True,
            blocking=False,
            reason="CONTEXT.md missing",
            total=0,
            honored=0,
            not_honored=[],
        )
    trackable = [d for d in extraction.decisions if d.trackable]
    if extraction.outcome == "could-not-parse":
        return _verdict(
            "advisory",
            "Decision coverage verify (warning): could not parse decisions — possible format mismatch. Check the formatting of the CONTEXT.md decisions block (accepted forms: `- **D-NN:** text`, `- **D4-NN:** text` (phase-prefixed), `- **D-NN — title** body`).",
            skipped=False,
            blocking=False,
            reason="could-not-parse",
            total=len(trackable),
            honored=0,
            not_honored=[],
        )
    if not trackable:
        return _verdict(
            "skip",
            "No trackable decisions in CONTEXT.md.",
            skipped=True,
            blocking=False,
            reason="no trackable decisions",
            total=0,
            honored=0,
            not_honored=[],
        )
    scan = await scan_phase_plans(tree, phase_dir)
    plans = [await tree.read(f"{phase_dir}/{f}") or "" for f in scan.plan_files]
    summaries = [await tree.read(f"{phase_dir}/{f}") or "" for f in scan.summary_files]
    modified: list[str] = []
    for s in summaries:
        files = extract_frontmatter(s).get("files_modified")
        for f in files if isinstance(files, list) else []:
            if isinstance(f, str) and f.strip() and not f.startswith("/") and ".." not in f.split("/"):
                text = await tree.read(f.strip())
                if text is not None:
                    modified.append(text[: 256 * 1024])
            if len(modified) >= 50:
                break
    haystack = "\n\n".join(
        ["\n\n".join(plans), "\n\n".join(summaries), "\n\n".join(modified), commit_messages]
    )
    not_honored = [
        UncoveredItem(id=d.id, text=d.text, category=d.category)
        for d in trackable
        if not decision_mentioned(haystack, d)
    ]
    return _verdict(
        "pass" if not not_honored else "advisory",
        build_verify_message(not_honored),
        skipped=False,
        blocking=False,
        total=len(trackable),
        honored=len(trackable) - len(not_honored),
        not_honored=[n.model_dump() for n in not_honored],
    )


# -- requirements coverage, threat ids, gaps -------------------------------------------------


async def check_requirements_coverage(tree: PlanningTree, phase: str, phase_dir: str) -> GateVerdict:
    """Plan-phase's requirements coverage gate: every REQ-ID of the phase's ROADMAP ``**Requirements**`` line is in a plan; block with the uncovered ids."""
    roadmap = await tree.read_planning("ROADMAP.md")
    if roadmap is None:
        return _unavailable("ROADMAP.md could not be read")
    section = get_roadmap_phase_section(roadmap, phase)
    if section is None:
        return _unavailable(f"phase {phase} not found in ROADMAP.md")
    line = extract_phase_field_multiline(section, "Requirements")
    ids = cited_req_ids(line)
    if not ids:
        return _verdict(
            "skip",
            f"Phase {phase} cites no requirement ids — nothing to check.",
            phase_req_ids=[],
            covered=[],
            uncovered=[],
        )
    cov = await requirements_coverage(tree, phase_dir, ids)
    if cov.complete:
        return _verdict(
            "pass",
            f"All {len(ids)} requirement(s) of phase {phase} are covered by plans.",
            **cov.model_dump(),
        )
    return _verdict(
        "block",
        f"Requirements not covered by any plan of phase {phase}: {', '.join(cov.uncovered)}",
        **cov.model_dump(),
    )


async def check_threat_ids(tree: PlanningTree, phase: str, phase_dir: str | None) -> GateVerdict:
    """Threat-ID uniqueness (#4683): a hard stop before dispatch when a ``T-{phase}-NN`` id is claimed by more than one live plan."""
    if not phase_dir:
        return _unavailable("could not resolve the phase directory for the threat-ID gate")
    dups = await find_duplicate_threat_ids(tree, phase_dir)
    if not dups:
        return _verdict("pass", "No duplicate threat IDs.", threat_id_duplicates=[], count=0)
    return _verdict(
        "block",
        threat_id_report(dups, phase),
        threat_id_duplicates=[d.model_dump() for d in dups],
        count=len(dups),
    )


async def check_gap_analysis(
    tree: PlanningTree, phase_dir: str, config: Any, *, phase_req_ids: object = None
) -> GateVerdict:
    """Post-planning gap analysis (advisory); ``unavailable`` when its evidence could not be read."""
    result = await gap_analysis(
        tree,
        phase_dir,
        phase_req_ids=phase_req_ids,
        enabled=bool(config.get("workflow.post_planning_gaps", True)),
    )
    if result.unreadable:
        named = "; ".join(f"{u['span']} ({u['reason']})" for u in result.unreadable)
        return _unavailable(
            f"{result.table or result.summary}\nPost-planning gap analysis could not read its evidence: {named}.",
            **result.model_dump(),
        )
    return _verdict("advisory", result.table or result.summary, passed=True, **result.model_dump())


# -- UI gates ------------------------------------------------------------------------------------

UI_TOKENS = (
    "UI",
    "interface",
    "frontend",
    "component",
    "layout",
    "page",
    "screen",
    "view",
    "form",
    "dashboard",
    "widget",
)
_UI_PATTERN = re.compile(r"(^|[^a-zA-Z0-9])(" + "|".join(UI_TOKENS) + r")([^a-zA-Z0-9]|$)", re.I)
UI_COMPONENT_FILE = re.compile(r"\.(tsx|jsx|vue|svelte)$", re.I)
NATIVE_UI_SOURCE = re.compile(r"\.(swift|kt|dart)$", re.I)
NATIVE_UI_XAML = re.compile(r"\.xaml$", re.I)
NATIVE_UI_MARKERS = {
    ".swift": ("import SwiftUI", "import UIKit"),
    ".kt": ("import androidx.compose",),
    ".dart": ("import 'package:flutter", 'import "package:flutter'),
}
UI_FRAMEWORK_DEPS = frozenset(
    {
        "react",
        "react-dom",
        "vue",
        "svelte",
        "@sveltejs/kit",
        "angular",
        "@angular/core",
        "preact",
        "solid-js",
        "lit",
        "lit-element",
        "ember-source",
        "@remix-run/react",
        "react-native",
        "expo",
        "next",
        "nuxt",
        "gatsby",
        "astro",
        "@ionic/react",
        "@ionic/vue",
        "@ionic/angular",
    }
)
_SKIP_DIRS = (
    "node_modules/",
    ".git/",
    ".planning/",
    "dist/",
    "build/",
    "out/",
    ".next/",
    ".nuxt/",
    ".output/",
    "coverage/",
    "vendor/",
    ".cache/",
)
UI_FILE_EXTENSIONS = re.compile(r"\.(tsx|jsx|css|scss|sass|less|vue|svelte|html)$", re.I)
UI_PATH_PATTERNS = re.compile(r"/(components|pages|views|screens|layouts|ui|frontend)/", re.I)


def check_ui_presence(text: object) -> dict[str, Any]:
    """Whether a ROADMAP phase section reads as UI work: token cues, overridden by ``**UI hint**: yes|no``."""
    if not isinstance(text, str):
        return {"hasUI": False, "tokens": [], "matchedToken": None, "matchedLine": None}
    normalized = text.replace("\r\n", "\n")
    hint_m = re.search(r"^\s*\*\*UI hint\*\*\s*:\s*(yes|no)\b", normalized, re.I | re.M)
    hint = hint_m.group(1).lower() if hint_m else None
    found: dict[str, None] = {}
    matched_token = matched_line = None
    for line in normalized.split("\n"):
        if re.match(r"^\s*\*\*UI hint\*\*\s*:", line, re.I):
            continue
        for m in _UI_PATTERN.finditer(line):
            if matched_token is None:
                matched_token, matched_line = m.group(2).lower(), line
            found[m.group(2).lower()] = None
    if hint == "no":
        return {"hasUI": False, "tokens": [], "matchedToken": None, "matchedLine": None}
    return {
        "hasUI": True if hint == "yes" else bool(found),
        "tokens": list(found),
        "matchedToken": matched_token,
        "matchedLine": matched_line,
    }


async def static_frontend_evidence(workspace: Any) -> bool:
    """Static evidence of a frontend: a UI framework dependency in ``package.json``, a ``.tsx``/``.jsx``/``.vue``/``.svelte`` file, or a native UI source."""
    import json

    try:
        pkg = json.loads(await workspace.read_text("package.json"))
        if isinstance(pkg, dict):
            for field in ("dependencies", "devDependencies", "peerDependencies"):
                deps = pkg.get(field)
                if isinstance(deps, dict) and any(n in UI_FRAMEWORK_DEPS for n in deps):
                    return True
    except Exception:
        pass
    for path in await workspace.glob("**/*"):
        if any(path.startswith(s) or f"/{s}" in f"/{path}" for s in _SKIP_DIRS):
            continue
        name = path.rsplit("/", 1)[-1]
        if UI_COMPONENT_FILE.search(name) or NATIVE_UI_XAML.search(name):
            return True
        if NATIVE_UI_SOURCE.search(name):
            ext = "." + name.rsplit(".", 1)[-1].lower()
            try:
                head = (await workspace.read_text(path))[:65536]
            except Exception:
                continue
            if any(m in head for m in NATIVE_UI_MARKERS.get(ext, ())):
                return True
    return False


async def _ui_spec(tree: PlanningTree, phase_dir: str | None) -> bool:
    return bool(phase_dir) and any(f.endswith("-UI-SPEC.md") for f in await tree.files(phase_dir or ""))


async def check_ui_plan_gate(tree: PlanningTree, phase: str, phase_dir: str | None) -> GateVerdict:
    """A frontend phase without a UI-SPEC blocks planning (run ``ui-phase`` first): UI cues in the ROADMAP section, static frontend evidence, no ``*-UI-SPEC.md``."""
    roadmap = await tree.read_planning("ROADMAP.md")
    if roadmap is None:
        return _unavailable("ROADMAP.md could not be read", frontend=False, block=False)
    section = get_roadmap_phase_section(roadmap, phase) or ""
    presence = check_ui_presence(section)
    frontend = bool(presence["hasUI"])
    has_evidence = await static_frontend_evidence(tree.workspace) if frontend else False
    has_spec = await _ui_spec(tree, phase_dir)
    block = frontend and has_evidence and not has_spec
    data = {
        "frontend": frontend,
        "hasFrontendEvidence": has_evidence,
        "hasUiSpec": has_spec,
        "block": block,
        "matchedToken": presence["matchedToken"],
        "matchedLine": presence["matchedLine"],
    }
    return _verdict(
        "block" if block else "pass",
        f"Phase {phase} is a frontend phase with no UI-SPEC.md; run ui-phase {phase} first." if block else "",
        **data,
    )


async def check_ui_safety_gate(tree: PlanningTree, phase: str, phase_dir: str | None) -> GateVerdict:
    """UI files changed in the phase's commits with no UI-SPEC.md: block (``unavailable`` when the change set cannot be resolved)."""
    roadmap = await tree.read_planning("ROADMAP.md")
    if roadmap is None:
        return _unavailable("ROADMAP.md could not be read")
    presence = check_ui_presence(get_roadmap_phase_section(roadmap, phase) or "")
    frontend = bool(presence["hasUI"])
    scope = await phase_evaluation_scope(tree, phase_dir)
    if scope["status"] == "unresolvable":
        return _unavailable(
            f"the phase's changed files could not be resolved: {scope['reason']}",
            frontend=frontend,
            scopeStatus="unresolvable",
            scopeReason=scope["reason"],
        )
    has_ui_files = any(
        f.strip() and (UI_FILE_EXTENSIONS.search(f) or UI_PATH_PATTERNS.search(f))
        for f in scope["changed_files"]
    )
    has_evidence = await static_frontend_evidence(tree.workspace) if frontend and has_ui_files else False
    has_spec = await _ui_spec(tree, phase_dir)
    block = frontend and has_ui_files and has_evidence and not has_spec
    message = (
        f"UI files changed in this wave but no UI-SPEC.md exists for Phase {phase}. Run /gsd-ui-phase {phase} to generate the design contract before continuing."
        if block
        else ""
    )
    return _verdict(
        "block" if block else "pass",
        message,
        frontend=frontend,
        hasUiFiles=has_ui_files,
        hasFrontendEvidence=has_evidence,
        hasUiSpec=has_spec,
        block=block,
    )


_TASK_COMMITS_HEADING = re.compile(r"^## Task Commits[ \t\r]*$")
_TASK_ROW_PREFIX = re.compile(r"^[ \t]*(?:[0-9]+\.|[-*])?[ \t]*\*\*Task[ \t]+[0-9]+:")
_HEX_TOKEN = re.compile(r"`[0-9a-f]{7,40}`")
SCOPE_EXCLUSION_PATHSPECS = (
    ":!.planning/",
    ":!ROADMAP.md",
    ":!STATE.md",
    ":!*-SUMMARY.md",
    ":!*-VERIFICATION.md",
    ":!*-PLAN.md",
    ":!package-lock.json",
    ":!yarn.lock",
    ":!Gemfile.lock",
    ":!poetry.lock",
)
_EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


def extract_task_commit_refs(text: str) -> list[str]:
    """The commit ids a SUMMARY names in its ``## Task Commits`` rows, in document order (upstream ``extractTaskCommitRefs``).

    Only backticked lowercase hex after the closing ``**`` of a ``**Task N:`` label counts, so a sha quoted
    in prose or on the plan-metadata line is not a task commit.
    """
    refs: list[str] = []
    inside = False
    for line in text.split("\n"):
        if _TASK_COMMITS_HEADING.match(line):
            inside = True
            continue
        if line.startswith("## "):
            inside = False
            continue
        if not inside:
            continue
        row = _TASK_ROW_PREFIX.match(line)
        if not row:
            continue
        rest = line[row.end() :]
        close = rest.find("**")
        if close == -1:
            continue
        refs.extend(token[1:-1] for token in _HEX_TOKEN.findall(rest[close + 2 :]))
    return refs


async def _scope_git(ws: Any, *args: str) -> tuple[int, str]:
    import shlex

    result = await ws.run("git " + " ".join(shlex.quote(a) for a in args))
    return result.exit_code, result.stdout


def _nul_files(out: str) -> list[str]:
    return [f for f in out.split("\0") if f]


async def phase_evaluation_scope(
    tree: PlanningTree, phase_dir: str | None, *, since: str | None = None
) -> dict[str, Any]:
    """The files the phase changed: the union of each commit named in the SUMMARYs' ``## Task Commits`` rows (not a range).

    Only commits reachable from ``HEAD`` count, and with ``since`` (the commit of the phase's last review)
    only those that are not ancestors of it.  ``status`` is ``resolved``; ``degraded`` when the union is
    empty (the files changed in the range from ``since``, else from the phase's start, to ``HEAD``, with
    planning artifacts and lockfiles excluded, and the ``reason``); or ``unresolvable`` (no git, a git call
    that failed, or no phase-start anchor to widen to).
    """
    ws = tree.workspace

    def unresolvable(reason: str) -> dict[str, Any]:
        return {
            "status": "unresolvable",
            "reason": reason,
            "commits": [],
            "changed_files": [],
            "unreachable": [],
            "range_base": None,
        }

    if not phase_dir:
        return unresolvable("no phase directory")
    try:
        probe = await ws.run("git rev-parse --is-inside-work-tree")
    except Exception as e:
        return unresolvable(str(e))
    if probe.exit_code != 0:
        return unresolvable("not a git repository")
    scan = await scan_phase_plans(tree, phase_dir)
    refs: list[str] = []
    for f in sorted(scan.summary_files):
        refs.extend(extract_task_commit_refs(await tree.read(f"{phase_dir}/{f}") or ""))
    commits: list[str] = []
    unreachable: list[str] = []
    since_dropped = 0
    for ref in dict.fromkeys(refs):
        code, full = await _scope_git(ws, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
        sha = full.strip() if code == 0 else ""
        if not sha or (await _scope_git(ws, "merge-base", "--is-ancestor", sha, "HEAD"))[0] != 0:
            unreachable.append(ref)
            continue
        if since and (await _scope_git(ws, "merge-base", "--is-ancestor", sha, since))[0] == 0:
            since_dropped += 1
            continue
        commits.append(sha)
    union: list[str] = []
    for sha in commits:
        code, shown = await _scope_git(
            ws,
            "-c",
            "core.quotepath=off",
            "show",
            "--first-parent",
            "--pretty=format:",
            "--name-only",
            "-z",
            sha,
            "--",
            ".",
            *SCOPE_EXCLUSION_PATHSPECS,
        )
        if code != 0:
            return unresolvable(f"git show {sha} failed")
        for name in _nul_files(shown):
            if name not in union:
                union.append(name)
    unreachable.sort()
    if union:
        return {
            "status": "resolved",
            "reason": None,
            "commits": commits,
            "changed_files": sorted(union),
            "unreachable": unreachable,
            "range_base": since,
        }
    reason = (
        "no-summary"
        if not scan.summary_files
        else "no-task-commit-rows"
        if not refs
        else ("no-task-commits-since" if since_dropped else "no-reachable-task-commits")
        if not commits
        else "empty-after-exclusions"
    )
    base = since
    if not base:
        code, added = await _scope_git(ws, "log", "HEAD", "--format=%H", "--diff-filter=A", "--", phase_dir)
        first = added.split()[-1] if code == 0 and added.split() else None
        if first:
            code, parent = await _scope_git(ws, "rev-parse", "--verify", "--quiet", f"{first}^")
            base = parent.strip() if code == 0 and parent.strip() else _EMPTY_TREE
    if not base:
        return {**unresolvable(f"{reason}:no-phase-start-anchor"), "unreachable": unreachable}
    code, diff = await _scope_git(
        ws,
        "-c",
        "core.quotepath=off",
        "diff",
        "--name-only",
        "-z",
        f"{base}..HEAD",
        "--",
        ".",
        *SCOPE_EXCLUSION_PATHSPECS,
    )
    if code != 0:
        return unresolvable(f"git diff {base}..HEAD failed")
    return {
        "status": "degraded",
        "reason": reason,
        "commits": [],
        "changed_files": sorted(set(_nul_files(diff))),
        "unreachable": unreachable,
        "range_base": base,
    }


# -- drift ---------------------------------------------------------------------------------------


async def check_codebase_drift(tree: PlanningTree, config: Any) -> GateVerdict:
    """Structural drift since the codebase was mapped (non-blocking by contract at execute; ``block`` here means action is required)."""
    ws = tree.workspace
    structure = await tree.read_planning("codebase", "STRUCTURE.md")
    if structure is None:
        return _verdict(
            "skip",
            "",
            block=False,
            skipped=True,
            reason="no-structure-md",
            action_required=False,
            directive="none",
            elements=[],
        )
    try:
        head = await ws.run("git rev-parse HEAD")
    except Exception:
        return _unavailable("git is unavailable", skipped=True, reason="not-a-git-repo")
    if head.exit_code != 0:
        return _verdict(
            "skip",
            "",
            block=False,
            skipped=True,
            reason="not-a-git-repo",
            action_required=False,
            directive="none",
            elements=[],
        )
    last = read_mapped_commit(structure)
    if not last:
        return _verdict(
            "skip",
            "",
            block=False,
            skipped=True,
            reason="no-mapped-commit",
            last_mapped_commit=None,
            action_required=False,
            directive="none",
            elements=[],
        )
    if not re.fullmatch(r"[0-9a-fA-F]{7,64}", last):
        return _unavailable(
            "unresolvable-mapped-commit", reason="unresolvable-mapped-commit", last_mapped_commit=last
        )
    kind = await ws.run(f"git cat-file -t {last}")
    if kind.exit_code != 0 or kind.stdout.strip() != "commit":
        return _unavailable(
            "unresolvable-mapped-commit", reason="unresolvable-mapped-commit", last_mapped_commit=last
        )
    diff = await ws.run(f"git diff --name-status {last} HEAD")
    if diff.exit_code != 0:
        return _unavailable("git-diff-failed", reason="git-diff-failed")
    prefix = await ws.run("git rev-parse --show-prefix")
    repo_prefix = prefix.stdout.strip() if prefix.exit_code == 0 else ""
    planning_prefix = f"{repo_prefix}{tree.planning}/"
    added: list[str] = []
    modified: list[str] = []
    deleted: list[str] = []
    for line in diff.stdout.splitlines():
        m = re.match(r"^([A-Z])\d*\t(.+?)(?:\t(.+))?$", line)
        if not m:
            continue
        status, old = m.group(1), m.group(2)
        new = m.group(3) or old

        def put(file: str, into: list[str]) -> None:
            if not file.replace("\\", "/").startswith(planning_prefix):
                into.append(file)

        if status == "R":
            put(old, deleted)
            put(new, added)
        elif status in ("C", "A"):
            put(new, added)
        elif status in ("M", "T"):
            put(new, modified)
        elif status == "D":
            put(new, deleted)
    documents = {"STRUCTURE.md": structure}
    unreadable_docs: list[str] = []
    for name in REQUIRED_CODEBASE_MAP_FILES:
        if name != "STRUCTURE.md":
            text = await tree.read_planning("codebase", name)
            if text is not None:
                documents[name] = text
    threshold = config.get("workflow.drift_threshold", 3)
    action = "auto-remap" if config.get("workflow.drift_action") == "auto-remap" else "warn"
    result = detect_drift(
        added_files=added,
        modified_files=modified,
        deleted_files=deleted,
        documents=documents,
        threshold=threshold if isinstance(threshold, int) else 3,
        action=action,
    )
    withheld = result.withheld_paths
    payload = {
        "block": result.action_required,
        "skipped": result.skipped,
        "reason": result.reason,
        "action_required": result.action_required,
        "directive": result.directive,
        "spawn_mapper": result.spawn_mapper,
        "affected_paths": result.affected_paths,
        "withheld_paths": [display_safe_path(p) for p in withheld[:50]],
        "withheld_count": len(withheld),
        "documents_read": list(documents),
        "documents_unreadable": unreadable_docs,
        "elements": [{"category": e.category, "path": display_safe_path(e.path)} for e in result.elements],
        "threshold": result.threshold,
        "action": result.action,
        "last_mapped_commit": last,
        "message": result.message,
    }
    if result.action_required:
        return _verdict("block", result.message, **payload)
    return _verdict("skip" if result.skipped else "pass", result.message, **payload)


async def _effective_time(ws: Any, path: str) -> float | None:
    """A file's last-changed time: its commit time when committed and clean, else its mtime (``None`` when neither can be read)."""
    try:
        status = await ws.run(f"git status --porcelain -- {path}")
        if status.exit_code == 0 and not status.stdout.strip():
            log = await ws.run(f"git log -1 --format=%ct -- {path}")
            if log.exit_code == 0 and log.stdout.strip().isdigit():
                return float(log.stdout.strip())
        stat = await ws.run(f"stat -c %Y {path} 2>/dev/null || stat -f %m {path}")
        if stat.exit_code == 0 and stat.stdout.strip().replace(".", "", 1).isdigit():
            return float(stat.stdout.strip())
    except Exception:
        return None
    return None


async def check_context_drift(tree: PlanningTree, phase: str, config: Any) -> GateVerdict:
    """Artifacts derived before CONTEXT.md's newest decision (RESEARCH, PATTERNS, VALIDATION, SPEC): warn, or block with ``workflow.context_drift_action: block``."""
    info = await find_phase(tree, phase)
    if not info.found or not info.directory:
        return _unavailable(
            f"Phase directory not found: {phase}",
            block=False,
            skipped=True,
            reason="phase-not-found",
            stale_artifacts=[],
        )
    files = sorted(await tree.files(info.directory))
    context = next((f for f in files if f.endswith("-CONTEXT.md")), None)
    if context is None:
        return _verdict("skip", "", block=False, skipped=True, reason="no-context-md", stale_artifacts=[])
    upstream = [
        f
        for f in (
            next((f for f in files if f.endswith(s)), None)
            for s in ("-RESEARCH.md", "-PATTERNS.md", "-VALIDATION.md", "-SPEC.md")
        )
        if f
    ]
    if not upstream:
        return _verdict(
            "skip", "", block=False, skipped=True, reason="no-upstream-artifacts", stale_artifacts=[]
        )
    ctx_time = await _effective_time(tree.workspace, f"{info.directory}/{context}")
    times = [(f, await _effective_time(tree.workspace, f"{info.directory}/{f}")) for f in upstream]
    if ctx_time is None or any(t is None for _, t in times):
        return _unavailable(
            "the last-changed time of an artifact could not be read",
            block=False,
            skipped=True,
            reason="exception: no clock",
            stale_artifacts=[],
        )
    stale = compute_context_drift(ctx_time, [(f, t) for f, t in times if t is not None])
    action = "block" if config.get("workflow.context_drift_action") == "block" else "warn"
    block = bool(stale) and action == "block"
    message = build_context_drift_message(stale, phase) if stale else ""
    return _verdict(
        "block" if block else ("advisory" if stale else "pass"),
        message,
        block=block,
        skipped=False,
        stale_artifacts=stale,
        action=action,
    )


async def check_schema_drift_gate(tree: PlanningTree, phase: str, *, skip: bool = False) -> GateVerdict:
    """Schema files changed in the phase with no database push in the execution log (``GSD_SKIP_SCHEMA_CHECK`` bypasses)."""
    info = await find_phase(tree, phase)
    if not info.found or not info.directory:
        return _unavailable(
            f"Phase directory not found: {phase}", block=False, drift_detected=False, blocking=False
        )
    scan = await scan_phase_plans(tree, info.directory)
    files: list[str] = []
    for pf in scan.plan_files:
        text = await tree.read(f"{info.directory}/{pf}")
        if text is None:
            if not skip:
                return _unavailable(f"schema-drift could not read {pf}; drift was not evaluated", block=False)
            continue
        files += [f.strip() for f in parse_plan_document(text).files_modified if f.strip()]
    log = ""
    for sf in scan.summary_files:
        log += (await tree.read(f"{info.directory}/{sf}") or "") + "\n"
    scope = await phase_evaluation_scope(tree, info.directory)
    if scope["commits"]:
        log += "\n" + "\n".join(scope["commits"])
    result = check_schema_drift(files, log, skip_check=skip)
    block = False if result.skipped else result.drift_detected
    return _verdict(
        "skip" if result.skipped else ("block" if block else "pass"),
        result.message,
        block=block,
        **result.model_dump(),
    )


# -- TDD, prohibitions ----------------------------------------------------------------------


async def check_tdd_red_evidence(record: Mapping[str, Any] | None) -> GateVerdict:
    """RED evidence: GREEN is authorized only by an intentional failure of the target test; ``record`` carries ``command``, ``exitCode``, ``output``, ``targetTest``."""
    if not isinstance(record, Mapping):
        return _verdict(
            "block",
            "INVALID_RED (unreadable_record): GREEN blocked.",
            passed=False,
            block=True,
            verdict="INVALID_RED",
            reason="unreadable_record",
        )
    result = classify_red_evidence(
        command=record.get("command"),
        exit_code=record.get("exitCode"),
        output=record.get("output"),
        target_test=record.get("targetTest"),
        target_file=record.get("targetFile"),
    )
    ok = result.verdict == "RED_EVIDENCE_OK"
    message = (
        f'RED evidence verified: target test "{result.evidence.target_test}" failed as expected (exit {result.evidence.exit_code}). GREEN authorized.'
        if ok
        else f'INVALID_RED ({result.reason}): GREEN blocked. Fix the RED phase — only an intentional failure of target test "{result.evidence.target_test}" authorizes production edits.'
    )
    return _verdict(
        "pass" if ok else "block",
        message,
        passed=ok,
        block=not ok,
        verdict=result.verdict,
        reason=result.reason,
        evidence=result.evidence.model_dump(by_alias=True),
        record=build_red_evidence_record(
            result, expected=record.get("expected"), actual=record.get("actual")
        ),
    )


async def check_tdd_review_checkpoint(
    tree: PlanningTree, hook_input: HookInput, phase_dir: str | None
) -> GateVerdict:
    """The TDD review checkpoint: ``skip`` with no ``type: tdd`` plan, ``pass``, ``advisory`` (``block`` true) on a RED/GREEN violation, ``unavailable`` when unreadable."""
    from gsd_langgraph.planning.tdd_review import tdd_review_checkpoint

    config = hook_input.config
    review = await tdd_review_checkpoint(
        tree,
        hook_input.phase or "",
        phase_dir,
        project_code=config.project_code,
        sub_repos=config.planning.sub_repos,
    )
    outcome = "unavailable" if review.outcome == "unreadable" else review.outcome
    return _verdict(outcome, review.message, **review.payload())


# -- execute-phase gates --------------------------------------------------------------------


async def check_post_merge(workspace: Any, config: Any) -> GateVerdict:
    """The post-merge build and test gates: block on a failure (a timeout is reported, not blocking)."""
    result = await cmd.post_merge_gate(workspace, config)
    messages = "\n".join(r.message for r in result.runs if r.message)
    if result.failed:
        return _verdict("block", messages, **result.model_dump())
    timed = any(r.timed_out for r in result.runs)
    return _verdict("advisory" if timed else "pass", messages, **result.model_dump())


async def check_regression(tree: PlanningTree, phase_dir: str, config: Any) -> GateVerdict:
    """Prior phases' tests before verification: ``skip`` with no prior VERIFICATION; ``block`` on a failure or an aborted (watch-mode) run."""
    result = await cmd.regression_gate(tree, phase_dir, config)
    if result.skipped:
        return _verdict("skip", result.skip_reason, **result.model_dump())
    message = result.run.message if result.run else ""
    if result.aborted or not result.passed:
        return _verdict("block", message, **result.model_dump())
    return _verdict(
        "pass",
        f"✓ Regression gate: {len(result.files)} prior-phase test files passed — no regressions detected",
        **result.model_dump(),
    )


# -- QUERIES -----------------------------------------------------------------------------------


async def _tree_and_dir(hook_input: HookInput, runtime: Any) -> tuple[PlanningTree, str | None]:
    tree = PlanningTree(runtime.context.workspace)
    phase_dir = hook_input.paths.get("phase_dir") if isinstance(hook_input.paths, Mapping) else None
    if not phase_dir and hook_input.phase:
        info = await find_phase(tree, hook_input.phase)
        phase_dir = info.directory
    return tree, phase_dir


def _query(fn: Callable[[HookInput, Any, PlanningTree, str | None], Awaitable[GateVerdict]]) -> Query:
    async def run(hook_input: HookInput, runtime: Any) -> GateVerdict:
        try:
            tree, phase_dir = await _tree_and_dir(hook_input, runtime)
            return await fn(hook_input, runtime, tree, phase_dir)
        except Exception as e:  # unreadable evidence: never a pass
            return _unavailable(f"gate could not read its evidence: {e}")

    return run


async def _api_coverage(tree: PlanningTree, phase: str, phase_dir: str | None) -> GateVerdict:
    from gsd_langgraph.planning.api_coverage import check_api_coverage

    return await check_api_coverage(tree, phase, phase_dir)


async def _q_decision_plan(hi: HookInput, rt: Any, tree: PlanningTree, phase_dir: str | None) -> GateVerdict:
    context = hi.paths.get("context") or (await _find(tree, phase_dir, "-CONTEXT.md"))
    return await check_decision_coverage_plan(tree, phase_dir or "", context or "", hi.config)


async def _q_decision_verify(
    hi: HookInput, rt: Any, tree: PlanningTree, phase_dir: str | None
) -> GateVerdict:
    context = hi.paths.get("context") or (await _find(tree, phase_dir, "-CONTEXT.md"))
    return await check_decision_coverage_verify(tree, phase_dir or "", context or "", hi.config)


async def _find(tree: PlanningTree, phase_dir: str | None, suffix: str) -> str | None:
    if not phase_dir:
        return None
    for f in sorted(await tree.files(phase_dir)):
        if f.endswith(suffix):
            return f"{phase_dir}/{f}"
    return None


QUERIES: dict[str, Query] = {
    "verify-command-paths": _query(lambda hi, rt, tree, d: check_verify_command_paths(tree, d)),
    "verify-failure-directions": _query(lambda hi, rt, tree, d: check_verify_failure_directions(tree, d)),
    "decision-coverage-plan": _query(_q_decision_plan),
    "decision-coverage-verify": _query(_q_decision_verify),
    "requirements-coverage": _query(
        lambda hi, rt, tree, d: check_requirements_coverage(tree, hi.phase or "", d or "")
    ),
    "threat-ids": _query(lambda hi, rt, tree, d: check_threat_ids(tree, hi.phase or "", d)),
    "gap-analysis.plan-post": _query(
        lambda hi, rt, tree, d: check_gap_analysis(
            tree,
            d or "",
            hi.config,
            phase_req_ids=hi.state.get("phase_req_ids") if isinstance(hi.state, Mapping) else None,
        )
    ),
    "ui.plan-gate": _query(lambda hi, rt, tree, d: check_ui_plan_gate(tree, hi.phase or "", d)),
    "ui.safety-gate": _query(lambda hi, rt, tree, d: check_ui_safety_gate(tree, hi.phase or "", d)),
    "verify.codebase-drift": _query(lambda hi, rt, tree, d: check_codebase_drift(tree, hi.config)),
    "verify.context-drift": _query(
        lambda hi, rt, tree, d: check_context_drift(tree, hi.phase or "", hi.config)
    ),
    "verify.schema-drift": _query(lambda hi, rt, tree, d: check_schema_drift_gate(tree, hi.phase or "")),
    "post-merge": _query(lambda hi, rt, tree, d: check_post_merge(rt.context.workspace, hi.config)),
    "regression": _query(lambda hi, rt, tree, d: check_regression(tree, d or "", hi.config)),
    "tdd.review-checkpoint": _query(lambda hi, rt, tree, d: check_tdd_review_checkpoint(tree, hi, d)),
    "api-coverage.verify-pre": _query(lambda hi, rt, tree, d: _api_coverage(tree, hi.phase or "", d)),
}
"""The check queries a capability manifest may name in ``check.query`` (dotted and hyphenated names)."""
