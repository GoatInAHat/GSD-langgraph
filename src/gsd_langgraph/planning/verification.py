"""VERIFICATION reports: the closed status set, routing and phase completion.

Port of upstream ``verification``.  A report's frontmatter ``status`` is one of ``passed``,
``gaps_found`` or ``human_needed``; anything else is a :class:`VerificationStatusError`, never
folded into another status (#4817, #5118).  The reader adds the states that no report can carry:
``missing`` (no report or no status), ``unparseable`` (frontmatter is not YAML),
``phase_dir_not_found`` and ``stale``.

Staleness: a report that declares ``covered_files``/``covered_digest`` is checked upstream by
recomputing a SHA-256 fingerprint over the files; that digest (and the git commit-time clock of the
legacy check) is not ported.  A malformed fingerprint pair reads ``stale`` as upstream does; a
well-formed one is reported with ``stale_check_indeterminate`` set, which is upstream's own flag for
"could not look".
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel

from gsd_langgraph.planning.frontmatter import extract_frontmatter, is_unparseable
from gsd_langgraph.planning.phase_id import (
    derive_token_segments,
    extract_phase_token,
    strip_project_code_prefix,
)
from gsd_langgraph.planning.plans import scan_phase_plans
from gsd_langgraph.planning.status import PhaseStatus, phase_status_from_facts
from gsd_langgraph.planning.tree import PlanningTree

VerificationStatus = Literal[
    "passed", "gaps_found", "human_needed", "stale", "missing", "unparseable", "phase_dir_not_found"
]
VERIFIER_STATUSES: tuple[str, ...] = ("passed", "gaps_found", "human_needed")
"""The values a report's frontmatter ``status`` may carry (the closed set)."""
VERIFICATION_STATUS_VALUES: tuple[str, ...] = (
    *VERIFIER_STATUSES,
    "stale",
    "missing",
    "unparseable",
    "phase_dir_not_found",
)

STALE_REMEDY = (
    "Re-run execute-phase for this phase: it resumes at the verification gates and re-runs the verifier, "
    "regenerating VERIFICATION.md and its digest. verify-work alone cannot refresh a stale report."
)

# upstream VERIFICATION_ROUTES: status -> (next_action, bare command, argument tail)
VERIFICATION_ROUTES: dict[str, tuple[str, str, str]] = {
    "passed": ("Verification passed — continue.", "", ""),
    "gaps_found": (
        "Gaps found. Plan the fixes, then re-run execute-phase before shipping.",
        "plan-phase",
        " --gaps",
    ),
    "human_needed": (
        "Human verification required. Complete the manual tests in the phase's *-UAT.md, then re-run the verify step until status is passed.",
        "verify-work",
        "",
    ),
    "stale": (
        f"Verification is stale — covered source files changed after the verifier last ran. {STALE_REMEDY}",
        "execute-phase",
        "",
    ),
    "missing": (
        "No verification report found — the verify step never completed. Running execute-phase is safe here: it resumes at the verification gates and does not re-run plans that already have a SUMMARY.md (see #2868).",
        "execute-phase",
        "",
    ),
    "unparseable": (
        "The *-VERIFICATION.md frontmatter is not parseable YAML — fix the syntax error in the report itself. Re-running execute-phase cannot fix a YAML typo in an existing report.",
        "",
        "",
    ),
    "phase_dir_not_found": (
        "Usage error: the phase directory does not exist — pass an existing phase directory (resolve it with find-phase; phases archived by complete-milestone live under .planning/milestones/v<X.Y>-phases/).",
        "",
        "",
    ),
}


class VerificationStatusError(ValueError):
    """A report whose ``status`` is outside the closed set (``verification_status_invalid``)."""

    reason = "verification_status_invalid"

    def __init__(self, raw_status: object, file: str) -> None:
        self.raw_status = raw_status
        self.file = file
        self.accepted = list(VERIFIER_STATUSES)
        shown = _describe(raw_status)
        super().__init__(
            f"Verification report {file} has status {shown}, which is outside the closed set — accepted values: "
            f"{' | '.join(self.accepted)}. Recovery: set the report's frontmatter `status:` to one of "
            f"{' | '.join(self.accepted)}, or delete the report and re-run the phase's verification."
        )


def _describe(raw: object) -> str:
    text = raw if isinstance(raw, str) else repr(raw)
    text = re.sub(r"[\x00-\x1f\x7f  ​-‏‪-‮﻿]", lambda m: f"\\u{ord(m.group(0)):04x}", text)
    quoted = '"' + text + '"'
    return quoted if len(quoted) <= 120 else quoted[:120] + f"…({len(quoted) - 120} more)"


def is_verification_status(value: object) -> bool:
    """True exactly when ``value`` is a member of the closed enum (exact match)."""
    return isinstance(value, str) and value in VERIFICATION_STATUS_VALUES


def assert_verification_status(value: object, where: str) -> None:
    """Raise ``TypeError`` naming ``where`` when ``value`` is not a member of the closed enum."""
    if not is_verification_status(value):
        raise TypeError(
            f"{where}: {_describe(value)} is not a VerificationStatus (expected one of {', '.join(VERIFICATION_STATUS_VALUES)})"
        )


def report_status_of(fm: dict[str, object], file: str) -> str | None:
    """The writer-set status of a report's frontmatter, ``None`` when it carries none; raises for an out-of-set value."""
    if is_unparseable(fm):  # type: ignore[arg-type]
        return None
    raw = fm.get("status")
    if raw is None or raw == {}:  # a blank ``status:`` reads as an empty mapping
        return None
    if isinstance(raw, str):
        trimmed = raw.strip()
        if not trimmed:
            return None
        if trimmed in VERIFIER_STATUSES:
            return trimmed
        raise VerificationStatusError(trimmed, file)
    raise VerificationStatusError(raw, file)


class VerificationRead(BaseModel):
    """What :func:`read_verification_status` found, projected from the one routing table."""

    status: VerificationStatus | None
    next_action: str
    next_command: str = ""
    route: str = ""
    message: str | None = None
    stale_check_indeterminate: bool = False
    file: str | None = None


def _route(status: VerificationStatus, phase_arg: str, **extra: object) -> VerificationRead:
    next_action, command, tail = VERIFICATION_ROUTES[status]
    next_command = f"/gsd-{command}{phase_arg}{tail}" if command else ""
    return VerificationRead(
        status=status, next_action=next_action, next_command=next_command, route=command, **extra
    )  # type: ignore[arg-type]


def resolve_phase_artifact_file(
    entries: list[str],
    bare_name: str,
    *,
    phase_token: str | None = None,
    phase_dir_name: str | None = None,
    allow_bare: bool = False,
) -> str | None:
    """Which ``*-<bare_name>`` of a phase directory is the phase's own (token-pinned, then phase-scoped alphabetical)."""
    candidates = sorted(f for f in entries if f.endswith(f"-{bare_name}"))
    if candidates:
        if phase_token:
            pinned = f"{phase_token}-{bare_name}"
            if pinned in candidates:
                return pinned
        scoped = scope_to_phase(candidates, phase_dir_name) if phase_dir_name else candidates
        if scoped:
            return scoped[0]
    if allow_bare and bare_name in entries:
        return bare_name
    return None


def resolve_verification_file(entries: list[str], **kw: object) -> str | None:
    """The phase's ``*-VERIFICATION.md`` (a stray ad-hoc worksheet never outranks the real report, #3357)."""
    return resolve_phase_artifact_file(entries, "VERIFICATION.md", **kw)  # type: ignore[arg-type]


def resolve_uat_file(entries: list[str], **kw: object) -> str | None:
    """The phase's ``*-UAT.md``, by the same rule."""
    return resolve_phase_artifact_file(entries, "UAT.md", **kw)  # type: ignore[arg-type]


def is_phase_artifact(file_name: str, phase_dir_name: str) -> bool:
    """Whether ``file_name`` belongs to the phase of ``phase_dir_name`` (#3511)."""
    from gsd_langgraph.planning.phase_id import normalize_phase_name

    token = extract_phase_token(phase_dir_name)
    stripped = strip_project_code_prefix(phase_dir_name)
    stripped_token = extract_phase_token(stripped) if stripped != phase_dir_name else token
    run = re.match(r"^(\d+)(?:-|$)", stripped)
    raw = [t for t in (token, stripped_token, run.group(1) if run else None) if t]
    candidates: set[str] = set()
    for t in raw:
        candidates.update(
            {t.upper(), normalize_phase_name(t).upper(), (str(int(t)) if t.isdigit() else t).upper()}
        )
    upper = file_name.upper()
    if any(upper.startswith(f"{c}{sep}") for c in candidates for sep in ("-", ".", "_")):
        return True
    return not derive_token_segments(phase_dir_name).segments


def scope_to_phase(file_names: list[str], phase_dir_name: str) -> list[str]:
    """The files that belong to this phase."""
    return [f for f in file_names if is_phase_artifact(f, phase_dir_name)]


async def read_verification_status(
    tree: PlanningTree, phase_dir: str, *, phase_number: str | None = None
) -> VerificationRead:
    """The routed verification status of a phase directory (upstream ``readVerificationStatus``).

    Raises :class:`VerificationStatusError` for a report whose status is outside the closed set.
    """
    base = phase_dir.rstrip("/").rsplit("/", 1)[-1]
    token = extract_phase_token(base)
    derived = token if token else base
    arg_source = (
        phase_number
        if phase_number is not None
        else (derived if re.fullmatch(r"\d+(\.\d+)*", derived) else "")
    )
    phase_arg = f" {arg_source}" if arg_source else ""
    entries = await tree.files(phase_dir)
    if not entries and not await tree.exists(phase_dir):
        return _route(
            "phase_dir_not_found", phase_arg, message=f"Usage error: phase directory not found at {phase_dir}"
        )
    chosen = resolve_verification_file(entries, allow_bare=True, phase_token=token, phase_dir_name=base)
    if chosen is None:
        return _route("missing", phase_arg)
    path = f"{phase_dir}/{chosen}"
    text = await tree.read(path)
    if text is None:
        return _route("missing", phase_arg)
    fm = extract_frontmatter(text)
    if is_unparseable(fm):
        return _route("unparseable", phase_arg, file=path)
    status = report_status_of(fm, path)
    if status is None:
        return _route("missing", phase_arg, file=path)
    if status == "gaps_found":
        return _route("gaps_found", phase_arg, file=path)
    declares = "covered_files" in fm or "covered_digest" in fm
    indeterminate = False
    if declares:
        files, digest = fm.get("covered_files"), fm.get("covered_digest")
        well_formed = (
            isinstance(files, list)
            and bool(files)
            and all(isinstance(f, str) for f in files)
            and isinstance(digest, str)
            and bool(digest.strip())
        )
        if not well_formed:
            return _route("stale", phase_arg, file=path)
        indeterminate = True
    return _route(status, phase_arg, file=path, stale_check_indeterminate=indeterminate)  # type: ignore[arg-type]


class PhaseCompletion(BaseModel):
    """:func:`is_phase_complete`'s answer: complete exactly when the verification status is ``passed``."""

    complete: bool
    verification: VerificationRead
    readable: bool = True
    status_error: str | None = None


async def is_phase_complete(
    tree: PlanningTree, phase_dir: str, *, phase_number: str | None = None
) -> PhaseCompletion:
    """Is the phase complete?  Disk-strict (#2957): a ROADMAP checkbox is never consulted.

    An out-of-set report status does not raise: it reads ``complete=False``, ``verification.status
    None`` and the error's message as ``next_action``.
    """
    readable = bool(await tree.files(phase_dir)) or await tree.exists(phase_dir)
    try:
        verification = await read_verification_status(tree, phase_dir, phase_number=phase_number)
    except VerificationStatusError as err:
        return PhaseCompletion(
            complete=False,
            verification=VerificationRead(status=None, next_action=str(err)),
            readable=False,
            status_error=str(err),
        )
    return PhaseCompletion(
        complete=verification.status == "passed", verification=verification, readable=readable
    )


class PhaseStatusValue(BaseModel):
    """A phase's rung on the ladder and what it was derived from."""

    status: PhaseStatus
    plan_count: int
    summary_count: int
    verification: VerificationRead
    status_error: str | None = None


async def phase_status(tree: PlanningTree, phase_dir: str) -> PhaseStatusValue:
    """What state is the phase in ``phase_dir`` in (plans, summaries, then the verification report)."""
    scan = await scan_phase_plans(tree, phase_dir)
    completion = await is_phase_complete(tree, phase_dir)
    status = phase_status_from_facts(
        plan_count=scan.plan_count,
        summary_count=scan.summary_count,
        complete=completion.complete,
        verification_status=completion.verification.status,
    )
    return PhaseStatusValue(
        status=status,
        plan_count=scan.plan_count,
        summary_count=scan.summary_count,
        verification=completion.verification,
        status_error=completion.status_error,
    )


def report_next_action(read: VerificationRead) -> str:
    """The text to show when a status is not ``passed``: the report's ``next_action``, never "no results" (#5118)."""
    return read.next_action
