"""Verification verbs: ``verify``, ``verify-summary``, ``frontmatter``, ``verification``, ``validate`` and ``check``."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from gsd_langgraph.hooks import GateVerdict
from gsd_langgraph.planning import gates
from gsd_langgraph.planning.cli import core
from gsd_langgraph.planning.cli.args import ArgSpec
from gsd_langgraph.planning.cli.core import Ctx
from gsd_langgraph.planning.cli.dispatch import family, parse, parse_spec, verb
from gsd_langgraph.planning.cli.util import find_phase, mapping, read_roadmap, read_state
from gsd_langgraph.planning.frontmatter import (
    FRONTMATTER_SCHEMAS,
    FrontmatterWriteRefused,
    extract_frontmatter,
    is_unparseable,
    splice_frontmatter_field,
    validate_frontmatter,
)
from gsd_langgraph.planning.phase_id import extract_phase_token
from gsd_langgraph.planning.plans import find_orphan_summaries, find_unsummarized_plans, scan_phase_plans
from gsd_langgraph.planning.summary import verify_artifacts, verify_key_links, verify_summary
from gsd_langgraph.planning.verification import (
    VerificationStatusError,
    read_verification_status,
    resolve_verification_file,
)

# -- verify-summary and verify ---------------------------------------------------------------


@verb("verify-summary")
async def verify_summary_verb(ctx: Ctx, args: list[str]) -> None:
    """``verify-summary <path> [--check-count n]``: do the files and commits a SUMMARY claims exist."""
    parsed = parse(ctx, args, "verify-summary")
    path = args[1] if len(args) > 1 else None
    if not path:
        ctx.error("summary-path required")
    count = int(parsed["check-count"]) if parsed.get("check-count") is not None else 2
    result = await verify_summary(ctx.tree, ctx.rel(path), check_file_count=count)
    checks = {
        "summary_exists": result.summary_exists,
        "files_created": {
            "checked": result.files_checked,
            "found": result.files_found,
            "missing": result.files_missing,
        },
        "commits_exist": result.commits_exist,
        "self_check": result.self_check,
    }
    ctx.output(
        {"passed": result.passed, "checks": checks, "errors": result.errors},
        "passed" if result.passed else "failed",
    )


_TASK_RE = re.compile(r"<task\b([^>]*)>([\s\S]*?)</task>", re.I)


def _tag(body: str, tag: str) -> str | None:
    m = re.search(rf"<{tag}\b[^>]*>([\s\S]*?)</{tag}>", body, re.I)
    return m.group(1).strip() if m else None


async def _plan_structure(ctx: Ctx, args: list[str]) -> None:
    rest = args[2:]
    plan = next((a for a in rest if a != "--replay"), None)
    if not plan:
        ctx.error("file path required")
    content = await ctx.read(plan)
    if content is None:
        ctx.output({"error": "File not found", "path": plan})
        return
    fm = extract_frontmatter(content)
    errors: list[str] = []
    warnings: list[str] = []
    check = validate_frontmatter(content, "plan")
    for field in check["missing"]:
        errors.append(f"Missing required frontmatter field: {field}")
    tasks: list[dict[str, Any]] = []
    for attrs, body in _TASK_RE.findall(content):
        type_m = re.search(r'type="([^"]*)"', attrs)
        kind = type_m.group(1) if type_m else "auto"
        name = _tag(body, "name")
        entry = {
            "name": name or "unnamed",
            "type": kind,
            "hasFiles": _tag(body, "files") is not None,
            "hasAction": _tag(body, "action") is not None,
            "hasVerify": _tag(body, "verify") is not None,
            "hasDone": _tag(body, "done") is not None,
        }
        tasks.append(entry)
        label = f"Task {len(tasks)}"
        if not name:
            errors.append(f"{label}: missing <name>")
        if kind not in ("auto", "tdd") and not kind.startswith("checkpoint:"):
            errors.append(f"{label}: invalid type {kind!r} (expected auto, tdd or checkpoint:*)")
        if kind == "auto":
            for tag, key in (
                ("files", "hasFiles"),
                ("action", "hasAction"),
                ("verify", "hasVerify"),
                ("done", "hasDone"),
            ):
                if not entry[key]:
                    errors.append(f"{label}: auto task missing <{tag}>")
    if not tasks:
        warnings.append("No <task> elements found")
    wave = str(fm.get("wave", "")).strip()
    depends = fm.get("depends_on")
    if wave.isdigit() and int(wave) > 1 and (depends in (None, "", []) or depends == "[]"):
        warnings.append("Wave > 1 but depends_on is empty")
    has_checkpoint = any(t["type"].startswith("checkpoint:") for t in tasks)
    if has_checkpoint and str(fm.get("autonomous", "")).strip().lower() != "false":
        errors.append("Has checkpoint tasks but autonomous is not false")
    ctx.output(
        {
            "valid": not errors,
            "errors": errors,
            "warnings": warnings,
            "task_count": len(tasks),
            "tasks": tasks,
            "frontmatter_fields": list(fm.keys()),
        }
    )


async def _phase_completeness(ctx: Ctx, args: list[str]) -> None:
    phase = args[2] if len(args) > 2 else None
    if not phase:
        ctx.error("phase required")
    info = await find_phase(ctx, phase)
    if not info["found"]:
        ctx.output({"error": "Phase not found", "phase": phase})
        return
    scan = await scan_phase_plans(ctx.tree, info["directory"])
    incomplete = find_unsummarized_plans(scan.plan_files, scan.summary_files)
    orphans = find_orphan_summaries(scan.plan_files, scan.summary_files)
    errors = [f"Plans without summaries: {', '.join(incomplete)}"] if incomplete else []
    warnings = [f"Summaries without plans: {', '.join(orphans)}"] if orphans else []
    ctx.output(
        {
            "complete": not errors,
            "phase": info["phase_number"],
            "plan_count": len(scan.plan_files),
            "summary_count": len(scan.summary_files),
            "incomplete_plans": incomplete,
            "orphan_summaries": orphans,
            "errors": errors,
            "warnings": warnings,
        }
    )


async def _references(ctx: Ctx, args: list[str]) -> None:
    path = args[2] if len(args) > 2 else None
    if not path:
        ctx.error("file path required")
    content = await ctx.read(path)
    if content is None:
        ctx.output({"error": "File not found", "path": path})
        return
    refs = {m.group(1).rstrip(".,;:)") for m in re.finditer(r"@([\w./~-][^\s`'\"<>)]*)", content)}
    refs |= {m.group(1) for m in re.finditer(r"`((?:[\w.-]+/)+[\w.-]+\.[A-Za-z0-9]+)`", content)}
    found: list[str] = []
    missing: list[str] = []
    for ref in sorted(refs):
        if ref.startswith(("~", "$", "http")):
            continue
        (found if await ctx.exists(ref.lstrip("./") if not ref.startswith("/") else ref) else missing).append(
            ref
        )
    ctx.output(
        {"valid": not missing, "found": len(found), "missing": missing, "total": len(found) + len(missing)}
    )


async def _commits(ctx: Ctx, args: list[str]) -> None:
    hashes = args[2:]
    if not hashes:
        ctx.error("At least one commit hash required")
    valid: list[str] = []
    invalid: list[str] = []
    for h in hashes:
        result = await ctx.git("cat-file", "-t", h) if re.fullmatch(r"[0-9a-fA-F]{4,40}", h) else None
        (
            valid
            if result is not None and result.exit_code == 0 and result.stdout.strip() == "commit"
            else invalid
        ).append(h)
    ctx.output({"all_valid": not invalid, "valid": valid, "invalid": invalid, "total": len(hashes)})


async def _artifacts(ctx: Ctx, args: list[str]) -> None:
    path = args[2] if len(args) > 2 else None
    if not path:
        ctx.error("plan file path required")
    result = await verify_artifacts(ctx.tree, ctx.rel(path))
    if result.error:
        ctx.output({"error": result.error, "path": path})
        return
    ctx.output(
        {
            "all_passed": result.all_passed,
            "passed": result.passed,
            "total": result.total,
            "artifacts": [a.model_dump(mode="json") for a in result.artifacts],
        }
    )


async def _key_links(ctx: Ctx, args: list[str]) -> None:
    path = args[2] if len(args) > 2 else None
    if not path:
        ctx.error("plan file path required")
    result = await verify_key_links(ctx.tree, ctx.rel(path))
    if result.error:
        ctx.output({"error": result.error, "path": path})
        return
    ctx.output(
        {
            "all_verified": result.all_verified,
            "verified": result.verified,
            "pending": result.pending,
            "total": result.total,
            "links": [link.model_dump(mode="json", by_alias=True) for link in result.links],
        }
    )


# -- gates -----------------------------------------------------------------------------------------


def _partition(args: list[str]) -> tuple[dict[str, str], list[str]]:
    flags: dict[str, str] = {}
    positionals: list[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        if not a.startswith("--"):
            positionals.append(a)
        else:
            key = a[2:]
            nxt = args[i + 1] if i + 1 < len(args) else None
            if key and nxt is not None and not nxt.startswith("--"):
                flags[key] = nxt
                i += 1
            else:
                positionals.append(a)
        i += 1
    return flags, positionals


async def _emit_gate(ctx: Ctx, verdict: GateVerdict) -> None:
    payload = dict(verdict.data) if verdict.data else {}
    if verdict.message and "message" not in payload:
        payload["message"] = verdict.message
    ctx.output(payload)
    if verdict.outcome == "unavailable":
        # Upstream exits 69 here.  The shim never answers 69 to a verb a carried text calls: a gate that
        # cannot read its evidence is still never a pass, so it exits 1 with its payload.
        raise core.CliExit(1)


async def _phase_dir_of(ctx: Ctx, flags: dict[str, str], positionals: list[str], usage: str) -> str | None:
    if flags.get("dir"):
        return ctx.rel(flags["dir"])
    phase = next((p for p in positionals if not p.startswith("--")), "")
    if not phase:
        ctx.error(usage, core.USAGE)
    info = await find_phase(ctx, phase)
    return info["directory"] if info["found"] else None


async def _gate_verify_command_paths(ctx: Ctx, args: list[str]) -> GateVerdict:
    flags, pos = _partition(args)
    directory = await _phase_dir_of(
        ctx,
        flags,
        pos,
        "verify-command-paths requires a phase argument or --dir: check verify-command-paths <phase> | --dir <plan-dir>",
    )
    return await gates.check_verify_command_paths(ctx.tree, directory)


async def _gate_failure_directions(ctx: Ctx, args: list[str]) -> GateVerdict:
    flags, pos = _partition(args)
    directory = await _phase_dir_of(
        ctx,
        flags,
        pos,
        "verify-failure-directions requires a phase argument or --dir: check verify-failure-directions <phase> | --dir <plan-dir>",
    )
    return await gates.check_verify_failure_directions(ctx.tree, directory)


async def _gate_decision_plan(ctx: Ctx, args: list[str]) -> GateVerdict:
    _, pos = _partition(args)
    if len(pos) < 2:
        ctx.error("decision-coverage-plan requires <phase-dir> <context-path>", core.SDK_MISSING_ARG)
    return await gates.check_decision_coverage_plan(
        ctx.tree, ctx.rel(pos[0]), ctx.rel(pos[1]), await ctx.config()
    )


async def _gate_decision_verify(ctx: Ctx, args: list[str]) -> GateVerdict:
    _, pos = _partition(args)
    if len(pos) < 2:
        ctx.error("decision-coverage-verify requires <phase-dir> <context-path>", core.SDK_MISSING_ARG)
    return await gates.check_decision_coverage_verify(
        ctx.tree, ctx.rel(pos[0]), ctx.rel(pos[1]), await ctx.config()
    )


async def _gate_tdd_red(ctx: Ctx, args: list[str]) -> GateVerdict:
    record_path = args[0] if args else ""
    if not record_path:
        ctx.error(
            "tdd-red-evidence requires a record path: check tdd-red-evidence <record.json>",
            core.SDK_MISSING_ARG,
        )
    text = await ctx.read(record_path)
    record = None
    if text:
        try:
            record = json.loads(text) or {}
        except ValueError:
            record = None
    return await gates.check_tdd_red_evidence(record)


async def _info(ctx: Ctx, phase: str) -> dict[str, Any]:
    if not phase:
        return {"found": False, "directory": None}
    return await find_phase(ctx, phase)


async def _gate_ui_plan(ctx: Ctx, args: list[str]) -> GateVerdict:
    flags, pos = _partition(args)
    phase = next((p for p in pos if not p.startswith("--")), flags.get("phase", ""))
    info = await _info(ctx, phase)
    return await gates.check_ui_plan_gate(ctx.tree, phase, info["directory"] if info["found"] else None)


async def _gate_ui_safety(ctx: Ctx, args: list[str]) -> GateVerdict:
    flags, pos = _partition(args)
    phase = next((p for p in pos if not p.startswith("--")), flags.get("phase", ""))
    info = await _info(ctx, phase)
    return await gates.check_ui_safety_gate(ctx.tree, phase, info["directory"] if info["found"] else None)


async def _gate_evaluation_scope(ctx: Ctx, args: list[str]) -> GateVerdict:
    flags, pos = _partition(args)
    phase = flags.get("phase") or next((p for p in pos if not p.startswith("--")), "")
    info = await _info(ctx, phase)
    payload = await gates.phase_evaluation_scope(
        ctx.tree, info["directory"] if info["found"] else None, since=flags.get("since") or None
    )
    return GateVerdict("pass", "", payload)


async def _gate_auto_mode(ctx: Ctx, args: list[str]) -> GateVerdict:
    data = await ctx.config_json() or {}
    workflow = mapping(data.get("workflow"))
    chain = bool(workflow.get("_auto_chain_active"))
    advance = bool(workflow.get("auto_advance"))
    source = "chain" if chain else "config" if advance else "none"
    return GateVerdict(
        "pass",
        "",
        {"active": chain or advance, "source": source, "auto_chain_active": chain, "auto_advance": advance},
    )


async def _gate_gap_analysis(ctx: Ctx, args: list[str]) -> GateVerdict:
    flags, pos = _partition(args)
    phase = flags.get("phase") or next((p for p in pos if not p.startswith("--")), "")
    info = await _info(ctx, phase)
    directory = str(info["directory"]) if info["found"] else ""
    return await gates.check_gap_analysis(ctx.tree, directory, await ctx.config())


async def _gate_schema_drift(ctx: Ctx, args: list[str]) -> GateVerdict:
    _flags, pos = _partition(args)
    phase = next((p for p in pos if not p.startswith("--")), "")
    skip = "--skip" in args or ctx.env.get("GSD_SKIP_SCHEMA_CHECK") == "true"
    return await gates.check_schema_drift_gate(ctx.tree, phase, skip=skip)


async def _gate_codebase_drift(ctx: Ctx, args: list[str]) -> GateVerdict:
    return await gates.check_codebase_drift(ctx.tree, await ctx.config())


async def _gate_context_drift(ctx: Ctx, args: list[str]) -> GateVerdict:
    _, pos = _partition(args)
    phase = next((p for p in pos if not p.startswith("--")), "")
    return await gates.check_context_drift(ctx.tree, phase, await ctx.config())


_GATES = {
    "auto-mode": _gate_auto_mode,
    "decision-coverage-plan": _gate_decision_plan,
    "decision-coverage-verify": _gate_decision_verify,
    "evaluation-scope": _gate_evaluation_scope,
    "ui-plan-gate": _gate_ui_plan,
    "ui-safety-gate": _gate_ui_safety,
    "gap-analysis-plan-post": _gate_gap_analysis,
    "verify-command-paths": _gate_verify_command_paths,
    "verify-failure-directions": _gate_failure_directions,
    "tdd-red-evidence": _gate_tdd_red,
    "verify-schema-drift": _gate_schema_drift,
    "verify-codebase-drift": _gate_codebase_drift,
    "verify-context-drift": _gate_context_drift,
}


def _gate_handler(name: str) -> Any:
    async def run(ctx: Ctx, args: list[str]) -> None:
        verdict = await _GATES[name](ctx, args[2:])
        await _emit_gate(ctx, verdict)

    return run


family(
    "check",
    {name: _gate_handler(name) for name in _GATES},
    unknown=lambda sub, available: f"Unknown check subcommand. Available: {', '.join(sorted(available))}",
)


async def _verify_drift(ctx: Ctx, args: list[str], gate: str, extra: list[str]) -> None:
    verdict = await _GATES[gate](ctx, extra)
    await _emit_gate(ctx, verdict)


family(
    "verify",
    {
        "plan-structure": _plan_structure,
        "phase-completeness": _phase_completeness,
        "references": _references,
        "commits": _commits,
        "artifacts": _artifacts,
        "key-links": _key_links,
        "schema-drift": lambda ctx, args: _verify_drift(ctx, args, "verify-schema-drift", args[2:]),
        "codebase-drift": lambda ctx, args: _verify_drift(ctx, args, "verify-codebase-drift", []),
        "context-drift": lambda ctx, args: _verify_drift(ctx, args, "verify-context-drift", args[2:3]),
    },
    unknown=lambda sub, available: f"Unknown verify subcommand. Available: {', '.join(available)}",
)


# -- frontmatter -----------------------------------------------------------------------------------


def _parse_value(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return text


async def _fm_get(ctx: Ctx, args: list[str]) -> None:
    from gsd_langgraph.planning.cli.args import positional_words
    from gsd_langgraph.planning.cli.surface import spec_for

    spec = spec_for("frontmatter.get")
    parsed = parse_spec(ctx, args, spec)
    file = args[2] if len(args) > 2 else None
    if not file:
        ctx.error("file path required")
    words = positional_words(args, spec, 3)
    field = parsed.get("field") or (words[0] if words else None)
    content = await ctx.read(file)
    if not content:
        ctx.output({"error": "File not found", "path": file})
        return
    fm = extract_frontmatter(content)
    if is_unparseable(fm):
        ctx.output(
            {
                "error": "Frontmatter is not parseable YAML — fix the syntax error in the frontmatter block",
                "path": file,
            }
        )
        return
    if field:
        if field not in fm:
            ctx.output({"error": "Field not found", "field": field})
            return
        ctx.output({field: fm[field]}, json.dumps(fm[field], ensure_ascii=False))
        return
    ctx.output(dict(fm))


async def _fm_set(ctx: Ctx, args: list[str]) -> None:
    parsed = parse(ctx, args, "frontmatter.set")
    file = args[2] if len(args) > 2 else None
    field, value = parsed.get("field"), parsed.get("value")
    if not file or not field or value is None:
        ctx.error("file, field, and value required")
    if re.search(r"[\x00-\x1f\x7f]", field):
        ctx.error(
            "field name contains a control character (a line break, tab, NUL or other C0/DEL character) — use a plain key name"
        )
    content = await ctx.read(file)
    if content is None:
        ctx.output({"error": "File not found", "path": file})
        return
    new_value = _parse_value(value)
    try:
        updated = splice_frontmatter_field(content, field, new_value)
    except FrontmatterWriteRefused as exc:
        ctx.output({"error": str(exc), "code": "FRONTMATTER_WRITE_REFUSED", "path": file})
        return
    await ctx.write(file, updated)
    ctx.output({"updated": True, "field": field, "value": new_value}, "true")


async def _fm_merge(ctx: Ctx, args: list[str]) -> None:
    parsed = parse(ctx, args, "frontmatter.merge")
    file, data = (args[2] if len(args) > 2 else None), parsed.get("data")
    if not file or not data:
        ctx.error("file and data required")
    content = await ctx.read(file)
    if content is None:
        ctx.output({"error": "File not found", "path": file})
        return
    try:
        merge = json.loads(data)
    except ValueError:
        ctx.error("Invalid JSON for --data")
    if not isinstance(merge, dict):
        ctx.error("--data must be a JSON object of field names to values")
    for key, value in merge.items():
        try:
            content = splice_frontmatter_field(content, key, value)
        except FrontmatterWriteRefused as exc:
            ctx.output({"error": str(exc), "field": key})
            return
    await ctx.write(file, content)
    ctx.output({"merged": True, "fields": list(merge)}, "true")


async def _fm_validate(ctx: Ctx, args: list[str]) -> None:
    parsed = parse(ctx, args, "frontmatter.validate")
    file, schema = (args[2] if len(args) > 2 else None), parsed.get("schema")
    if not file or not schema:
        ctx.error("file and schema required")
    if schema not in FRONTMATTER_SCHEMAS:
        ctx.error(f"Unknown schema: {schema}. Available: {', '.join(FRONTMATTER_SCHEMAS)}")
    content = await ctx.read(file)
    if not content:
        ctx.output({"error": "File not found", "path": file})
        return
    result = validate_frontmatter(content, schema)
    result.setdefault("invalidValue", list(result.get("wrong_values", {})))
    ctx.output(result, "valid" if not result["missing"] else "invalid")


family(
    "frontmatter",
    {"get": _fm_get, "set": _fm_set, "merge": _fm_merge, "validate": _fm_validate},
    unknown=lambda sub, available: "Unknown frontmatter subcommand. Available: get, set, merge, validate",
)


# -- verification ----------------------------------------------------------------------------------


async def _verification_status(ctx: Ctx, args: list[str]) -> None:
    phase_dir = args[2] if len(args) > 2 else None
    if not phase_dir:
        ctx.error("phase directory required for verification.status")
    try:
        read = await read_verification_status(ctx.tree, ctx.rel(phase_dir).rstrip("/"))
    except VerificationStatusError as exc:
        ctx.error(str(exc), core.VERIFICATION_STATUS_INVALID)
    ctx.output(read.model_dump(mode="json", exclude_none=True))


async def _verification_resolve_file(ctx: Ctx, args: list[str]) -> None:
    phase_dir = args[2] if len(args) > 2 else None
    if not phase_dir:
        ctx.error("phase directory required for verification.resolve-file")
    rel = ctx.rel(phase_dir).rstrip("/")
    entries = await ctx.tree.files(rel)
    if not entries and not await ctx.exists(rel):
        ctx.output(
            {
                "verification_file": "",
                "status": "phase_dir_not_found",
                "message": f"Usage error: phase directory not found at {rel}",
            },
            "",
        )
        return
    base = rel.rsplit("/", 1)[-1]
    chosen = resolve_verification_file(
        entries, allow_bare=True, phase_token=extract_phase_token(base), phase_dir_name=base
    )
    path = f"{rel}/{chosen}" if chosen else ""
    ctx.output({"verification_file": path}, path)


async def _verification_fingerprint(ctx: Ctx, args: list[str]) -> None:
    phase_dir = args[2] if len(args) > 2 else None
    if not phase_dir:
        ctx.error("phase directory required for verification.fingerprint")
    files = [f for f in args[3:] if f]
    if not files:
        ctx.error("at least one covered file required for verification.fingerprint")
    covered = sorted(set(files))
    digest = hashlib.sha256()
    for file in covered:
        text = await ctx.read(file)
        if text is None:
            ctx.error(
                "could not compute fingerprint — a covered file is missing, unreadable, or escapes the project root"
            )
        digest.update(file.encode() + b"\0" + hashlib.sha256(text.encode()).digest())
    value = digest.hexdigest()
    ctx.output({"covered_files": covered, "covered_digest": value}, value)


async def _verification_append_audit(ctx: Ctx, args: list[str]) -> None:
    file = args[2] if len(args) > 2 else None
    if not file:
        ctx.error("file required for verification.append-audit")
    tokens = args[3:]
    heading = (
        tokens[tokens.index("--heading") + 1]
        if "--heading" in tokens and tokens.index("--heading") + 1 < len(tokens)
        else None
    )
    rows_raw = (
        tokens[tokens.index("--rows") + 1]
        if "--rows" in tokens and tokens.index("--rows") + 1 < len(tokens)
        else None
    )
    if not heading:
        ctx.error("--heading required for verification.append-audit")
    if not rows_raw:
        ctx.error("--rows required for verification.append-audit")
    try:
        rows = json.loads(rows_raw)
    except ValueError:
        ctx.error("--rows must be a JSON object for verification.append-audit")
    if not isinstance(rows, dict):
        ctx.error("--rows must be a JSON object for verification.append-audit")
    name = file.rsplit("/", 1)[-1]
    if name.endswith("VERIFICATION.md"):
        ctx.error("verification.append-audit refuses a verification report path")
    if not (
        name.endswith("-SECURITY.md")
        or name.endswith("-VALIDATION.md")
        or name in ("SECURITY.md", "VALIDATION.md")
    ):
        ctx.error("verification.append-audit target must be a *-SECURITY.md or *-VALIDATION.md file")
    content = await ctx.read(file)
    if content is None:
        ctx.error(f"file not found: {file}")
    cells = " | ".join(str(v) for v in rows.values())
    header = " | ".join(rows.keys())
    block = f"\n## {heading}\n\n| {header} |\n|{'---|' * len(rows)}\n| {cells} |\n"
    await ctx.write(file, content.rstrip("\n") + "\n" + block)
    ctx.output({"appended": 1})


family(
    "verification",
    {
        "status": _verification_status,
        "resolve-file": _verification_resolve_file,
        "fingerprint": _verification_fingerprint,
        "append-audit": _verification_append_audit,
    },
    unknown=lambda sub, available: f"Unknown verification subcommand. Available: {', '.join(available)}",
)


# -- validate ---------------------------------------------------------------------------------------


async def _validate_consistency(ctx: Ctx, args: list[str]) -> None:
    roadmap = await read_roadmap(ctx)
    errors: list[str] = []
    warnings: list[str] = []
    if roadmap is None:
        errors.append("ROADMAP.md not found")
    else:
        from gsd_langgraph.planning.roadmap import parse_phase_sections

        declared = {p.number for p in parse_phase_sections(roadmap)}
        on_disk = set()
        for d in await ctx.tree.phase_dirs():
            on_disk.add(extract_phase_token(d))
        for number in sorted(on_disk - declared):
            warnings.append(f"Phase {number} exists on disk but not in ROADMAP.md")
        for number in sorted(declared - on_disk):
            warnings.append(f"Phase {number} in ROADMAP.md has no directory on disk")
    ctx.output(
        {"passed": not errors, "errors": errors, "warnings": warnings, "warning_count": len(warnings)},
        "passed" if not errors else "failed",
    )


async def _validate_health(ctx: Ctx, args: list[str]) -> None:
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    if not await ctx.is_dir(ctx.planning):
        errors.append(
            {
                "code": "E001",
                "message": ".planning/ directory not found",
                "fix": "Run /gsd:new-project to initialize",
                "repairable": False,
            }
        )
        ctx.output({"status": "broken", "errors": errors, "warnings": [], "info": [], "repairable_count": 0})
        return
    for name, code in (("PROJECT.md", "E002"), ("ROADMAP.md", "E003"), ("STATE.md", "E004")):
        if not await ctx.exists(ctx.planning_path(name)):
            errors.append(
                {
                    "code": code,
                    "message": f"{name} not found in .planning/",
                    "fix": "Run /gsd:new-project to initialize",
                    "repairable": False,
                }
            )
    if not await ctx.exists(ctx.planning_path("config.json")):
        warnings.append(
            {
                "code": "W003",
                "message": "config.json not found",
                "fix": "Run gsd-tools config-ensure-section",
                "repairable": True,
            }
        )
    else:
        try:
            await ctx.config_json()
        except core.CliExit:
            raise
    status = "broken" if errors else "degraded" if warnings else "healthy"
    ctx.output(
        {
            "status": status,
            "errors": errors,
            "warnings": warnings,
            "info": [],
            "repairable_count": sum(1 for w in warnings if w.get("repairable")),
        }
    )


async def _validate_agents(ctx: Ctx, args: list[str]) -> None:
    from gsd_langgraph.prompts import PromptRegistry

    registry = PromptRegistry.default()
    agents = sorted(
        k.rsplit("/", 1)[-1]
        for k in registry.keys()
        if k.startswith("core/agents/") and not k.endswith(".compact")
    )
    ctx.output(
        {
            "agents_dir": "package data (core/agents)",
            "agents_found": True,
            "installed": agents,
            "missing": [],
            "incomplete": [],
        }
    )


async def _validate_context(ctx: Ctx, args: list[str]) -> None:
    config = await ctx.config()
    window = int(config.get("context_window") or 200000)
    ctx.output({"context_window": window, "status": "ok"})


family(
    "validate",
    {
        "consistency": _validate_consistency,
        "health": _validate_health,
        "agents": _validate_agents,
        "context": _validate_context,
    },
    unknown=lambda sub, available: f"Unknown validate subcommand. Available: {', '.join(available)}",
)


# -- small checks ----------------------------------------------------------------------------------


async def _user_story_validate(ctx: Ctx, args: list[str]) -> None:
    parsed = parse(ctx, args, "user-story.validate")
    trimmed = (parsed.get("story") or "").strip()
    errors: list[str] = []
    slots = None
    if not trimmed:
        errors.append(
            'Story is empty. Required format: "As a [role], I want to [capability], so that [outcome]."'
        )
    else:
        if not re.match(r"^As a \S", trimmed, re.I):
            errors.append('Story must start with "As a [user role]," (role must be non-empty).')
        if not re.search(r", I want to \S", trimmed, re.I):
            errors.append('Story must include ", I want to [capability]," (capability must be non-empty).')
        if not re.search(r", so that \S", trimmed, re.I):
            errors.append('Story must include ", so that [outcome]." (outcome must be non-empty).')
        if not trimmed.endswith("."):
            errors.append("Story must end with a period (.).")
        if not errors:
            m = re.match(r"^As a (\S.*?), I want to (\S.*?), so that (\S.*?)\.$", trimmed, re.S)
            if m is None:
                errors.append(
                    'Story does not match the canonical format: "As a [role], I want to [capability], so that [outcome]."'
                )
            else:
                slots = {"role": m.group(1), "capability": m.group(2), "outcome": m.group(3)}
    ctx.output({"valid": not errors, "errors": errors, "slots": slots})


family(
    "user-story",
    {"validate": _user_story_validate},
    unknown=lambda sub, available: f"Unknown user-story subcommand: {sub or '(none)'}. Available: validate",
)


def is_behavior_adding_task_content(content: str) -> dict[str, Any]:
    """Upstream's ``isBehaviorAddingTaskContent``: ``tdd="true"``, a non-empty ``<behavior>`` and a non-test source file."""
    tdd = re.search(r"\btdd\s*=\s*[\"']true[\"']", content, re.I) is not None
    behavior = re.search(r"<behavior>([\s\S]*?)</behavior>", content, re.I)
    has_behavior = bool(behavior and behavior.group(1).strip())
    files = re.search(r"<files>([\s\S]*?)</files>", content, re.I)
    has_source = False
    if files:
        lines = [re.sub(r"^[-*]\s*", "", ln.strip()) for ln in re.split(r"[\n,]", files.group(1))]
        for f in (ln for ln in lines if ln):
            if re.search(r"\.(md|json|yml|yaml|toml|ini|cfg|conf|properties)$", f, re.I):
                continue
            if re.search(r"(^|[\\/])\.env(\..+)?$", f, re.I):
                continue
            if re.search(
                r"(\.|_)(test|spec)\.[A-Za-z0-9]+$|(^|[\\/])(tests?|__tests__|spec)[\\/]|(^|[\\/])test_[^\\/]+$",
                f,
                re.I,
            ):
                continue
            has_source = True
            break
    adding = tdd and has_behavior and has_source
    missing = []
    if not tdd:
        missing.append('tdd="true" frontmatter absent')
    if not has_behavior:
        missing.append("<behavior> block missing or empty")
    if not has_source:
        missing.append("<files> has no non-test source file")
    return {
        "is_behavior_adding": adding,
        "checks": {"tdd_true": tdd, "has_behavior_block": has_behavior, "has_source_files": has_source},
        "reason": None if adding else f"Not behavior-adding: {'; '.join(missing)}",
    }


async def _task_is_behavior_adding(ctx: Ctx, args: list[str]) -> None:
    content: str | None = None
    if len(args) > 2 and args[2] == "--task-content":
        content = args[3] if len(args) > 3 and args[3] else None
    elif len(args) > 2 and args[2]:
        content = await ctx.read(args[2])
        if content is None:
            ctx.error(f"Task file not found: {args[2]}", core.USAGE)
    if not content:
        ctx.error('Usage: task.is-behavior-adding <plan-file-path> | --task-content "<xml>"', core.USAGE)
    ctx.output(is_behavior_adding_task_content(content))


async def _task_resolve_content(ctx: Ctx, args: list[str]) -> None:
    usage = "Usage: task resolve-content --plan <path> --task-id <tracker-id> --raw"
    plan = task_id = None
    i = 2
    while i < len(args):
        if args[i] == "--plan":
            plan = args[i + 1] if i + 1 < len(args) else None
            i += 1
        elif args[i] == "--task-id":
            task_id = args[i + 1] if i + 1 < len(args) else None
            i += 1
        i += 1
    if not plan or not task_id:
        ctx.error(usage, core.USAGE)
    content = await ctx.read(plan)
    if content is None:
        ctx.error(f"Plan file not found: {plan}", core.USAGE)
    from gsd_langgraph.planning.plans import parse_plan_document

    doc = parse_plan_document(content)
    if not any(t.tracker_id == task_id for t in doc.tasks):
        ctx.error(f"No task with tracker-id '{task_id}' found in plan: {plan}", core.USAGE)
    # no task-content resolver capability is installed in this package: upstream's "no-resolver" answer
    ctx.output({"resolved": False, "reason": "no-resolver"})


family(
    "task",
    {"is-behavior-adding": _task_is_behavior_adding, "resolve-content": _task_resolve_content},
    unknown=lambda sub, available: "Unknown task subcommand. Available: is-behavior-adding, resolve-content",
)


@verb("eval")
async def eval_verb(ctx: Ctx, args: list[str]) -> None:
    """``eval score --covered n --total n --infra a,b,c ...``: the AI-eval coverage score."""
    if len(args) < 2 or args[1] != "score":
        ctx.error("Unknown eval subcommand. Available: score", core.SDK_UNKNOWN_COMMAND)
    flags, _ = _partition(args[2:])
    try:
        covered, total = int(flags.get("covered", "")), int(flags.get("total", ""))
    except ValueError:
        ctx.error("eval score requires --covered <n> and --total <n>", core.USAGE)
    infra = [x for x in (flags.get("infra") or "").split(",") if x.strip()]
    infra_weight = min(len(infra), 5) / 5 * 100 if "infra" in flags else None
    coverage = round(covered / total * 100) if total else 0
    overall = round(coverage * 0.6 + infra_weight * 0.4) if infra_weight is not None else coverage
    verdict = (
        "PRODUCTION READY"
        if overall >= 80
        else "NEEDS WORK"
        if overall >= 60
        else "SIGNIFICANT GAPS"
        if overall >= 40
        else "NOT IMPLEMENTED"
    )
    ctx.output(
        {
            "covered": covered,
            "total": total,
            "coverage_score": coverage,
            "infrastructure_score": infra_weight,
            "overall_score": overall,
            "verdict": verdict,
        }
    )


@verb("estimate-check")
async def estimate_check(ctx: Ctx, args: list[str]) -> None:
    """``estimate-check --tokens n [--calibrated]``: is a plan within the smart zone (advisory)."""
    flags, _ = _partition(args[1:])
    try:
        tokens = int(flags.get("tokens", ""))
    except ValueError:
        ctx.error("estimate-check requires --tokens <n>", core.USAGE)
    config = await ctx.config()
    zone = int(config.get("workflow.smart_zone_tokens") or 100000)
    ctx.output(
        {
            "tokens": tokens,
            "smart_zone_tokens": zone,
            "within_zone": tokens <= zone,
            "advisory": True,
            "ratio": round(tokens / zone, 3) if zone else None,
        }
    )


@verb("estimate-calibrate")
async def estimate_calibrate(ctx: Ctx, args: list[str]) -> None:
    """``estimate-calibrate``: rebuild ``.planning/estimation-calibration.json`` from completed plans.

    Port of ``cmdEstimateCalibrate`` (``core:src/estimate-cli.cts``): every PLAN with an ``estimate``
    block whose SUMMARY has an ``actuals`` block is one sample; the document is rebuilt from scratch on
    each run (idempotent), and a failed write is reported, never raised.
    """
    from gsd_langgraph.planning import estimation

    files: dict[str, dict[str, str]] = {}
    for path in await ctx.workspace.glob(ctx.planning_path("phases", "*", "*.md")):
        parent, _, name = path.rpartition("/")
        if not (name.endswith("-PLAN.md") or name.endswith("-SUMMARY.md")):
            continue
        text = await ctx.read(path)
        if text is not None:
            files.setdefault(parent, {})[name] = text
    samples = estimation.collect_samples(files)
    calibration = estimation.compute_calibration(samples)
    written, write_error = True, None
    try:
        await ctx.write(
            ctx.planning_path(estimation.CALIBRATION_FILENAME),
            estimation.render_calibration_document(samples),
        )
    except OSError as exc:
        written, write_error = False, str(exc) or type(exc).__name__
    ctx.output(
        {
            "factor": calibration.factor,
            "applied": calibration.applied,
            "sample_count": calibration.sample_count,
            "confidence": calibration.confidence,
            "clamped": calibration.clamped,
            "min_samples": estimation.MIN_CALIBRATION_SAMPLES,
            "written": written,
            "write_error": write_error,
        }
    )


_ = (ArgSpec, read_state)


# -- drift-guard (plan source-grounding authority and phase-status drift) -------------------------------

_AUTHORITY_RUNGS = {"grep": 0, "intel": 1, "treesitter": 2, "lsp": 3, "scip": 4}
_STATUS_RANKS = {
    "ready to plan": 0,
    "planning": 0,
    "ready to execute": 1,
    "in progress": 1,
    "phase complete": 2,
    "not started": 0,
    "planned": 1,
    "complete": 2,
    "deferred": 0,
}


def _rank(value: str | None) -> int | None:
    return _STATUS_RANKS.get(value.strip().lower()) if value and value.strip() else None


def compare_phase_status(state_status: str | None, roadmap_status: str | None) -> dict[str, Any]:
    """Upstream's ``comparePhaseStatus``: are STATE.md and ROADMAP.md in step about a phase."""
    s, r = _rank(state_status), _rank(roadmap_status)
    if s is None or r is None:
        return {"verdict": "uncheckable", "stateRank": s, "roadmapRank": r}
    if (s == 2) != (r == 2):
        return {"verdict": "drifted", "stateRank": s, "roadmapRank": r}
    s_def = (state_status or "").strip().lower() == "deferred"
    r_def = (roadmap_status or "").strip().lower() == "deferred"
    if s_def != r_def and (r if s_def else s) >= 1:
        return {"verdict": "drifted", "stateRank": s, "roadmapRank": r}
    diff = abs(s - r)
    return {
        "verdict": "consistent" if diff == 0 else "lag" if diff == 1 else "drifted",
        "stateRank": s,
        "roadmapRank": r,
    }


async def _drift_authority(ctx: Ctx, args: list[str]) -> None:
    parse(ctx, args, "drift-guard.authority")
    data = await ctx.config_json() or {}
    configured = str((data.get("plan_review") or {}).get("source_grounding_authority") or "grep")
    intel = (data.get("intel") or {}).get("enabled") is True
    if configured not in _AUTHORITY_RUNGS:
        ctx.fail(
            f"TypeError: Unknown authority: {json.dumps(configured)}. Valid values: {', '.join(_AUTHORITY_RUNGS)}"
        )
    effective = "intel" if configured == "grep" and intel else configured
    ctx.output(effective, effective)


async def _drift_severity(ctx: Ctx, args: list[str]) -> None:
    parsed = parse(ctx, args, "drift-guard.severity")
    status = parsed["status"]
    if status not in ("VERIFIED", "MISSING", "AMBIGUOUS", "UNCHECKABLE"):
        ctx.fail(
            f"TypeError: Unknown status: {json.dumps(status)}. Valid values: VERIFIED, MISSING, AMBIGUOUS, UNCHECKABLE"
        )
    authority = parsed.get("authority")
    if not authority:
        data = await ctx.config_json() or {}
        authority = str((data.get("plan_review") or {}).get("source_grounding_authority") or "grep")
        if authority == "grep" and (data.get("intel") or {}).get("enabled") is True:
            authority = "intel"
    if authority not in _AUTHORITY_RUNGS:
        ctx.fail(
            f"TypeError: Unknown authority: {json.dumps(authority)}. Valid values: {', '.join(_AUTHORITY_RUNGS)}"
        )
    rung = _AUTHORITY_RUNGS[authority]
    result = {
        "VERIFIED": {"severity": "none", "hardBlock": False},
        "MISSING": {"severity": "HIGH", "hardBlock": True}
        if rung >= 3
        else {"severity": "needs-acknowledgement", "hardBlock": False},
        "AMBIGUOUS": {"severity": "MEDIUM", "hardBlock": False},
        "UNCHECKABLE": {"severity": "INFO", "hardBlock": False},
    }[status]
    ctx.output(result)


async def _drift_phase_status(ctx: Ctx, args: list[str]) -> None:
    from gsd_langgraph.planning.frontmatter import strip_frontmatter
    from gsd_langgraph.planning.phase_id import parse_phase_from_prose
    from gsd_langgraph.planning.roadmap import locate_progress_table
    from gsd_langgraph.planning.state import current_position_slice, state_extract_field

    parsed = parse(ctx, args, "drift-guard.phase-status")
    state = await read_state(ctx)

    def key(value: str | None) -> str | None:
        return parse_phase_from_prose(value) if value else None

    arg = parsed.get("phase")
    base: dict[str, Any] = {
        "phase": key(arg) if arg is not None else None,
        "stateStatus": None,
        "roadmapStatus": None,
        "authority": "STATE.md",
    }
    if state is None:
        ctx.output({"verdict": "uncheckable", "reason": "missing_state", **base})
        return
    body = strip_frontmatter(state)
    span = current_position_slice(body)
    if span is None:
        ctx.output({"verdict": "uncheckable", "reason": "no_current_position", **base})
        return
    position = body[span[0] : span[1]]
    phase = key(arg) if arg is not None else key(state_extract_field(position, "Phase"))
    roadmap = await read_roadmap(ctx)
    if roadmap is None:
        ctx.output({"verdict": "uncheckable", "reason": "missing_roadmap", **base, "phase": phase})
        return
    state_status = state_extract_field(position, "Status")
    found = locate_progress_table(roadmap)
    row = None
    if found and phase is not None:
        row = next((r for r in found[0].rows if key(r.get("Phase")) == phase), None)
    if row is None:
        result = compare_phase_status(state_status, None)
        ctx.output(
            {
                "verdict": "uncheckable",
                "reason": "phase_not_in_roadmap",
                "phase": phase,
                "stateStatus": state_status,
                "roadmapStatus": None,
                "stateRank": result["stateRank"],
                "roadmapRank": result["roadmapRank"],
                "authority": "STATE.md",
            }
        )
        return
    roadmap_status = row.get("Status")
    from gsd_langgraph.planning.status import match_roadmap_status_cell

    matched = match_roadmap_status_cell(roadmap_status)
    result = compare_phase_status(state_status, matched[0].lower() if matched else roadmap_status)
    ctx.output(
        {
            "verdict": result["verdict"],
            "phase": phase,
            "stateStatus": state_status,
            "roadmapStatus": roadmap_status,
            "stateRank": result["stateRank"],
            "roadmapRank": result["roadmapRank"],
            "authority": "STATE.md",
        }
    )


family(
    "drift-guard",
    {"authority": _drift_authority, "severity": _drift_severity, "phase-status": _drift_phase_status},
    unknown=lambda sub, available: (
        f"Unknown drift-guard subcommand: {sub or '(none)'}. Available: authority, severity, phase-status"
    ),
)
