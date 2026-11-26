"""Deterministic probes of a phase's plans: verify-command paths and failing directions.

Port of upstream ``verify-command-grounding`` (``check verify-command-paths``, #2401) and the failing
direction probe (``check verify-failure-directions``, #3172).  PLAN.md is LLM-authored and
untrusted: nothing here executes command text.  The path probe is a recognizer, not a shell
interpreter: exactly two forms are grounded (``cd <literal>`` chains and ``npm --prefix <literal>``);
anything else is ``unresolvable`` (a warning, never a blocker) and a ``readError`` means the probe
*could not look*, which is never a clean bill of health.
"""

from __future__ import annotations

import json
import posixpath
import re
from typing import Literal

from pydantic import BaseModel, Field

from gsd_langgraph.planning.markdown import extract_tagged_blocks, strip_tagged_blocks
from gsd_langgraph.planning.phase_id import (
    compare_phase_num,
    extract_phase_token,
    phase_sort_key,
    strip_project_code_prefix,
)
from gsd_langgraph.planning.tree import PlanningTree
from gsd_langgraph.workspace.protocol import Workspace

VerifyStatus = Literal["ok", "broken", "unresolvable", "not_applicable", "pending_creation"]
Severity = Literal["blocker", "warning", "none"]

_TASK_NAME = re.compile(r"<name>([\s\S]*?)</name>")
_AUTOMATED_BLOCK = re.compile(r"<automated[^>]{0,200}>((?:(?!<automated\b)[\s\S])*?)</automated>")
_VERIFY_TOKEN = re.compile(
    r"<(automated|fails_when)[^>]{0,200}>((?:(?!<(?:automated|fails_when)\b)[\s\S])*?)</\1>"
)
MAX_BLOCK_WALK = 20000
PLAN_FILE = re.compile(r"-PLAN\.md$", re.I)
_MISSING_SENTINEL = re.compile(r"^MISSING(?:\s|$)")
PLACEHOLDER_STATEMENTS = {"tbd", "todo", "n/a", "na", "none", "unknown", "tba", "?", "-"}


class AutomatedCommand(BaseModel):
    """An ``<automated>`` command with its plan file and task name."""

    plan: str = ""
    task: str = ""
    command: str


def _automated_from_text(text: str, task: str, out: list[AutomatedCommand], guard: list[int]) -> bool:
    for m in _AUTOMATED_BLOCK.finditer(text):
        raw = m.group(1).strip()
        if raw:
            out.append(AutomatedCommand(task=task, command=raw))
        guard[0] += 1
        if guard[0] > MAX_BLOCK_WALK:
            return False
    return True


def extract_automated_commands(plan_text: object) -> list[AutomatedCommand]:
    """Every ``<automated>`` command of a PLAN: those inside a ``<task>`` first (task by task), then those outside any task."""
    if not isinstance(plan_text, str) or not plan_text:
        return []
    out: list[AutomatedCommand] = []
    guard = [0]
    for body in extract_tagged_blocks(plan_text, "task", True):
        name = _TASK_NAME.search(body)
        if not _automated_from_text(body, name.group(1).strip() if name else "", out, guard):
            return out
    _automated_from_text(strip_tagged_blocks(plan_text, "task", True), "", out, guard)
    return out


# -- failing direction ------------------------------------------------------------------------

FailingStatus = Literal["ok", "missing", "empty", "placeholder", "sentinel", "orphan"]


class FailingDirectionEntry(BaseModel):
    """One ``<automated>`` command and the verdict on its stated ``<fails_when>``."""

    command: str
    statement: str | None = None
    status: FailingStatus
    severity: Severity
    plan: str = ""
    task: str = ""


def resolve_failing_direction(command: object, statement: object) -> FailingDirectionEntry:
    """Judge one command's stated failing direction (order matters: the sentinel exemption runs before the presence check)."""
    cmd = command.strip() if isinstance(command, str) else ""
    if cmd == "":
        return FailingDirectionEntry(
            command="",
            statement=statement if isinstance(statement, str) else None,
            status="orphan",
            severity="warning",
        )
    if _MISSING_SENTINEL.match(cmd):
        return FailingDirectionEntry(
            command=cmd,
            statement=statement.strip() if isinstance(statement, str) else None,
            status="sentinel",
            severity="none",
        )
    if not isinstance(statement, str):
        return FailingDirectionEntry(command=cmd, statement=None, status="missing", severity="blocker")
    trimmed = statement.strip()
    if trimmed == "":
        return FailingDirectionEntry(command=cmd, statement=statement, status="empty", severity="blocker")
    if trimmed.lower() in PLACEHOLDER_STATEMENTS:
        return FailingDirectionEntry(command=cmd, statement=trimmed, status="placeholder", severity="blocker")
    return FailingDirectionEntry(command=cmd, statement=trimmed, status="ok", severity="none")


def _failing_from_text(text: str, task: str, out: list[FailingDirectionEntry], guard: list[int]) -> bool:
    pending: FailingDirectionEntry | None = None
    bound = False
    for m in _VERIFY_TOKEN.finditer(text):
        kind, body = m.group(1), m.group(2)
        if kind == "automated":
            command = body.strip()
            if command:
                entry = resolve_failing_direction(command, None)
                entry.task = task
                out.append(entry)
                pending = entry
                bound = False
        elif pending is None:
            entry = resolve_failing_direction("", body)
            entry.task = task
            out.append(entry)
        elif not bound:
            resolved = resolve_failing_direction(pending.command, body)
            pending.statement, pending.status, pending.severity = (
                resolved.statement,
                resolved.status,
                resolved.severity,
            )
            bound = True
        guard[0] += 1
        if guard[0] > MAX_BLOCK_WALK:
            return False
    return True


def extract_failing_directions(plan_text: object) -> list[FailingDirectionEntry]:
    """Each ``<fails_when>`` binds to the nearest preceding ``<automated>`` (the first statement after a command wins); N commands need N statements."""
    if not isinstance(plan_text, str) or not plan_text:
        return []
    out: list[FailingDirectionEntry] = []
    guard = [0]
    for body in extract_tagged_blocks(plan_text, "task", True):
        name = _TASK_NAME.search(body)
        if not _failing_from_text(body, name.group(1).strip() if name else "", out, guard):
            return out
    _failing_from_text(strip_tagged_blocks(plan_text, "task", True), "", out, guard)
    return out


class Counts(BaseModel):
    """Findings by severity."""

    blocker: int = 0
    warning: int = 0
    total: int = 0


class FailingDirectionsProbe(BaseModel):
    """Result of ``check verify-failure-directions``: ``unresolvable`` when the phase directory could not be read."""

    status: Literal["ok", "blocked", "unresolvable"]
    commands: list[FailingDirectionEntry] = Field(default_factory=list)
    counts: Counts = Field(default_factory=Counts)
    read_error: str | None = None


async def _plan_files(tree: PlanningTree, phase_dir: str) -> list[str] | None:
    names = await tree.files(phase_dir)
    if not names and not await tree.exists(phase_dir):
        return None
    return sorted(n for n in names if PLAN_FILE.search(n))


async def probe_phase_failing_directions(tree: PlanningTree, phase_dir: str) -> FailingDirectionsProbe:
    """Probe every ``<automated>`` command of a phase for a stated failing direction.

    A read failure degrades to ``read_error`` with the file skipped; ``blocked`` outranks
    ``unresolvable`` and a populated ``read_error`` never yields ``ok``.
    """
    files = await _plan_files(tree, phase_dir)
    if files is None:
        return FailingDirectionsProbe(
            status="unresolvable", read_error=f"phase directory not found: {phase_dir}"
        )
    commands: list[FailingDirectionEntry] = []
    errors: list[str] = []
    for f in files:
        text = await tree.read(f"{phase_dir}/{f}")
        if text is None:
            errors.append(f"cannot read {f}")
            continue
        for entry in extract_failing_directions(text):
            entry.plan = f
            commands.append(entry)
    counts = Counts(
        blocker=sum(c.severity == "blocker" for c in commands),
        warning=sum(c.severity == "warning" for c in commands),
        total=len(commands),
    )
    read_error = "; ".join(errors) or None
    status: Literal["ok", "blocked", "unresolvable"] = (
        "blocked" if counts.blocker else ("unresolvable" if read_error else "ok")
    )
    return FailingDirectionsProbe(status=status, commands=commands, counts=counts, read_error=read_error)


# -- command path grounding --------------------------------------------------------------------

_DYNAMIC_ANYWHERE = re.compile(r"[$`*?\n]")
_DYNAMIC_LEADING_TILDE = re.compile(r"^[\"']?~")
_CD_SEGMENT = re.compile(r"^cd\s+(.+)$")
_PREFIX_FLAG = re.compile(r"(?:^|\s)--prefix(?:=|\s+)(\"[^\"]*\"|'[^']*'|\S+)")
_PREFIX_FLAG_STRIP = re.compile(r"(?:^|\s)--prefix(?:=|\s+)(?:\"[^\"]*\"|'[^']*'|\S+)")
_NEEDS_NPM = re.compile(r"^(npm|npx|pnpm|yarn|bun)\b")
_NEEDS_MAKE = re.compile(r"^make\b")
_NPM_RUN_SCRIPT = re.compile(r"\bnpm\s+run\s+([\w:@./-]+)")
MAX_MANIFEST_BYTES = 512 * 1024
_ARTIFACTS_HEADING = re.compile(r"^##[ \t]+Artifacts this phase produces\s*$", re.M)
_NEXT_HEADING = re.compile(r"^##[ \t]+", re.M)
_FILES_BLOCK = re.compile(r"<files>([\s\S]*?)</files>")


class ResolvedVerifyCommand(BaseModel):
    """The grounding verdict of one command."""

    command: str = ""
    status: VerifyStatus = "not_applicable"
    severity: Severity = "none"
    reason: str | None = None
    form: Literal["cd", "prefix"] | None = None
    raw_target: str | None = None
    target: str | None = None
    manifest: str | None = None
    script: str | None = None
    sentinel: bool = False
    base: str = ""


class ProbedVerifyCommand(ResolvedVerifyCommand):
    """A verdict with the plan and task it came from."""

    plan: str = ""
    task: str = ""


def _split_segments(cmd: str) -> list[str]:
    return [s.strip() for s in re.split(r"&&|\|\||;|\n", cmd) if s.strip()]


def _strip_quotes(s: str) -> str:
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        return s[1:-1]
    return s


def _to_slash(s: str) -> str:
    return s.replace("\\", "/")


def _is_abs(raw: str) -> bool:
    return posixpath.isabs(_to_slash(_strip_quotes(raw)))


def _fold_cd(args: list[str]) -> str:
    acc = ""
    for raw in args:
        acc = raw if acc == "" or _is_abs(raw) else f"{acc}/{raw}"
    return acc


def _pure_ancestor_climb(rel: str) -> bool:
    if not rel:
        return False
    segs = [s for s in re.split(r"[\\/]", rel) if s]
    return bool(segs) and all(s == ".." for s in segs)


def _declared_covers(declared: list[str] | None, norm: str) -> bool:
    if not declared:
        return False
    target = re.sub(r"^\./", "", norm)
    for p in declared:
        dp = re.sub(r"^\./", "", _to_slash(p))
        if dp == target or dp.startswith(target + "/"):
            return True
    return False


async def _is_dir(ws: Workspace, path: str) -> bool:
    if path in ("", "."):
        return True
    try:
        if not await ws.exists(path):
            return False
    except Exception:
        return False
    try:
        await ws.read_text(path)
    except IsADirectoryError:
        return True
    except (FileNotFoundError, NotADirectoryError):
        return False
    except Exception:
        return bool(await ws.glob(f"{path.rstrip('/')}/*"))
    return False


def _clean(command: str) -> str:
    return command.replace("&amp;", "&")


async def resolve_verify_command_target(
    ws: Workspace,
    command: object,
    *,
    declared_paths: list[str] | None = None,
    project_root: str | None = None,
) -> ResolvedVerifyCommand:
    """Resolve a command's target directory without executing it.

    ``project_root`` is the absolute root of the workspace when known (``LocalWorkspace`` has one):
    an absolute target outside it, and a bare ancestor climb (``cd ../..``), are ``outside_root``
    warnings; an absolute target when the root is unknown is ``outside_root`` too.  A relative
    target that names a missing directory is a ``missing_dir`` blocker unless a ``<files>`` entry
    of the plan covers it (``pending_creation``).  ``npm`` / ``make`` commands need a
    ``package.json`` / ``Makefile`` there (``no_manifest``) and ``npm run <script>`` needs the script
    (``script_missing``, a warning).
    """
    root = project_root if project_root is not None else getattr(ws, "root", None)
    root = str(root) if root is not None else None
    result = ResolvedVerifyCommand(base=root or "")
    if not isinstance(command, str):
        return result
    result.command = command
    trimmed = _clean(command.strip())
    if trimmed == "":
        return result
    if _MISSING_SENTINEL.match(trimmed):
        result.sentinel = True
        return result
    segments = _split_segments(trimmed)
    cd_args: list[str] = []
    i = 0
    while i < len(segments):
        m = _CD_SEGMENT.match(segments[i])
        if not m:
            break
        cd_args.append(m.group(1).strip())
        i += 1
    if cd_args:
        form: Literal["cd", "prefix"] = "cd"
        raw_target = _fold_cd(cd_args)
        rest = " && ".join(segments[i:])
    else:
        pm = _PREFIX_FLAG.search(trimmed)
        if not pm:
            return result
        form, raw_target, rest = "prefix", pm.group(1), trimmed
    if _DYNAMIC_ANYWHERE.search(raw_target) or _DYNAMIC_LEADING_TILDE.match(raw_target):
        result.status, result.reason, result.severity, result.form, result.raw_target = (
            "unresolvable",
            "dynamic_path",
            "warning",
            form,
            raw_target,
        )
        return result
    norm = _to_slash(_strip_quotes(raw_target))
    result.form, result.raw_target = form, raw_target
    if posixpath.isabs(norm):
        target = posixpath.normpath(norm)
        result.target = target
        inside = root is not None and (
            target == root.rstrip("/") or target.startswith(root.rstrip("/") + "/")
        )
        if not inside:
            result.status, result.severity, result.reason = "ok", "warning", "outside_root"
            return result
        rel = posixpath.relpath(target, root)
    else:
        rel = posixpath.normpath(norm)
        result.target = posixpath.join(root, rel) if root else rel
        if _pure_ancestor_climb(posixpath.normpath(norm)):
            result.status, result.severity, result.reason = "ok", "warning", "outside_root"
            return result
        if (rel.startswith("../") or rel == "..") and root is None:
            # a named sibling outside the root that the workspace cannot reach: ambiguous across checkouts
            result.status, result.severity, result.reason = "ok", "warning", "outside_root"
            return result
    rel = "" if rel == "." else rel
    if not await _is_dir(ws, rel):
        if _declared_covers(declared_paths, norm):
            result.status, result.severity, result.reason = "pending_creation", "none", None
        else:
            result.status, result.reason, result.severity = "broken", "missing_dir", "blocker"
        return result
    rest = rest.strip()
    needed = "package.json" if _NEEDS_NPM.match(rest) else ("Makefile" if _NEEDS_MAKE.match(rest) else None)
    if needed is None:
        result.status, result.severity = "ok", "none"
        return result
    manifest_path = f"{rel}/{needed}" if rel else needed
    if not await ws.exists(manifest_path):
        result.status, result.reason, result.severity = "broken", "no_manifest", "blocker"
        return result
    result.manifest = needed
    if needed == "Makefile":
        result.status, result.severity = "ok", "none"
        return result
    try:
        raw = await ws.read_text(manifest_path)
        parsed = json.loads(raw) if len(raw) <= MAX_MANIFEST_BYTES else None
    except Exception:
        parsed = None
    if not isinstance(parsed, dict):
        result.status, result.reason, result.severity = "ok", "manifest_unreadable", "warning"
        return result
    sm = _NPM_RUN_SCRIPT.search(_PREFIX_FLAG_STRIP.sub(" ", rest))
    if sm:
        result.script = sm.group(1)
        scripts = parsed.get("scripts")
        if not isinstance(scripts, dict) or sm.group(1) not in scripts:
            result.status, result.reason, result.severity = "ok", "script_missing", "warning"
            return result
    result.status, result.severity = "ok", "none"
    return result


def extract_declared_paths(text: str) -> list[str]:
    """Every ``<files>`` body entry plus every ``- `` bullet under ``## Artifacts this phase produces``."""
    out: list[str] = []
    for m in _FILES_BLOCK.finditer(text):
        out.extend(t.strip() for t in re.split(r"[,\s]+", m.group(1)) if t.strip())
    h = _ARTIFACTS_HEADING.search(text)
    if h:
        after = text[h.end() :]
        nxt = _NEXT_HEADING.search(after)
        section = after if nxt is None else after[: nxt.start()]
        out.extend(
            m.group(1).strip() for m in re.finditer(r"^-[ \t]+(.+)$", section, re.M) if m.group(1).strip()
        )
    return out


_STATUS_PRIORITY = ["broken", "unresolvable", "pending_creation", "ok", "not_applicable"]


class VerifyPathsProbe(BaseModel):
    """Result of ``check verify-command-paths``."""

    status: VerifyStatus
    commands: list[ProbedVerifyCommand] = Field(default_factory=list)
    counts: Counts = Field(default_factory=Counts)
    read_error: str | None = None


async def probe_phase_verify_commands(
    tree: PlanningTree, phase_dir: str, *, project_root: str | None = None
) -> VerifyPathsProbe:
    """Probe every ``<automated>`` command of a phase's plans against the workspace (never executing one)."""
    files = await _plan_files(tree, phase_dir)
    if files is None:
        return VerifyPathsProbe(status="unresolvable", read_error=f"phase directory not found: {phase_dir}")
    commands: list[ProbedVerifyCommand] = []
    errors: list[str] = []
    for f in files:
        text = await tree.read(f"{phase_dir}/{f}")
        if text is None:
            errors.append(f"cannot read {f}")
            continue
        declared = extract_declared_paths(text)
        for cmd in extract_automated_commands(text):
            resolved = await resolve_verify_command_target(
                tree.workspace, cmd.command, declared_paths=declared, project_root=project_root
            )
            commands.append(ProbedVerifyCommand(**resolved.model_dump(), plan=f, task=cmd.task))
    counts = Counts(
        blocker=sum(c.severity == "blocker" for c in commands),
        warning=sum(c.severity == "warning" for c in commands),
        total=len(commands),
    )
    status: VerifyStatus = "ok"
    if commands:
        present = {c.status for c in commands}
        status = next((s for s in _STATUS_PRIORITY if s in present), "ok")  # type: ignore[assignment]
    return VerifyPathsProbe(
        status=status, commands=commands, counts=counts, read_error="; ".join(errors) or None
    )


class HarvestedCommand(BaseModel):
    """A command harvested from a prior phase (the planner's ``prior_verify_commands``)."""

    phase: str
    plan: str
    task: str
    command: str


async def harvest_prior_verify_commands(
    tree: PlanningTree, before_phase: str, *, limit: int = 20, lookback: int = 3
) -> tuple[list[HarvestedCommand], str | None]:
    """The proven commands of the nearest prior phase that has any: at most ``lookback`` earlier phase directories, deduplicated, capped at ``limit``."""
    dirs = await tree.subdirs(tree.phases)
    candidates = []
    for d in dirs:
        if not re.match(r"^\d", strip_project_code_prefix(d)):
            continue
        token = extract_phase_token(d)
        if compare_phase_num(token, before_phase) < 0:
            candidates.append((token, d))
    candidates.sort(key=lambda c: phase_sort_key(c[0]), reverse=True)
    errors: list[str] = []
    for examined, (token, d) in enumerate(candidates):
        if examined >= lookback:
            break
        found: list[HarvestedCommand] = []
        seen: set[str] = set()
        directory = f"{tree.phases}/{d}"
        for f in sorted(n for n in await tree.files(directory) if PLAN_FILE.search(n)):
            text = await tree.read(f"{directory}/{f}")
            if text is None:
                errors.append(f"cannot read {f}")
                continue
            for cmd in extract_automated_commands(text):
                if cmd.command in seen:
                    continue
                seen.add(cmd.command)
                found.append(
                    HarvestedCommand(phase=token, plan=f"{directory}/{f}", task=cmd.task, command=cmd.command)
                )
        if found:
            return found[:limit], "; ".join(errors) or None
    return [], "; ".join(errors) or None
