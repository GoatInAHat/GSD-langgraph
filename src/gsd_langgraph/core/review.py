"""Code review and its fix loop (design 3.11, graph 13): ``build_code_review_graph``.

The graph ports ``code-review.md`` and ``code-review-fix.md`` and the review disposition of
``execute-phase/steps/code-review-disposition.md``:

``init`` (phase validation, then the capability gate) -> ``scope`` (three tiers: ``--files`` >
SUMMARY key files > the phase's evaluation scope, with upstream's exclusions) -> ``depth``
(:func:`resolve_code_review_depth`) -> ``structural_pre_pass`` (only when a ``fallow`` analyzer is
configured and installed) -> reviewer lanes (``Send``, only the lanes a caller supplied and asked for)
-> ``reviewer`` (agent ``gsd-code-reviewer``) -> ``commit_review`` -> with ``fix``: ``fix_init``,
``fix_pass`` (agent ``gsd-code-fixer``) and, with ``auto``, at most three fix passes in all, each
re-review followed by a fix, as ``code-review-fix.md`` bounds it -> ``commit_fix`` ->
``disposition`` -> ``cleanup`` -> ``finish``.

The stage is advisory: it never raises into its caller for a review problem.  A failed agent, a
missing report and a malformed frontmatter are reported (in ``messages`` and on the custom stream)
and end the stage with a status; the loop point that runs it registers it with ``onError: skip``.

Replaceable steps: a caller who runs its own review panel registers ``Step(replaces="code_review_gate")``
at the loop point of the verify graph; this graph itself is replaced as a whole by passing another
compiled graph with the same input and output (the stage factories' ``overrides``).

Public pieces besides the factory: :func:`record_disposition` (the ledger of
``NN-REVIEW-DISPOSITION.md``, which the verify graph's ``code_review_gate`` runs after a review),
:func:`report_review_counts`, :func:`resolve_code_review_depth`, :func:`parse_code_review_flags`,
and the lane protocol :class:`ReviewLane`.
"""

from __future__ import annotations

import contextlib
import json
import operator
import posixpath
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Protocol, TypedDict, runtime_checkable

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import RetryPolicy, Send
from pydantic import BaseModel, Field

from gsd_langgraph.agents import AgentReply, AgentSpec, add_agent_node
from gsd_langgraph.context import GSDContext
from gsd_langgraph.core.capabilities.common import (
    PHASE_NUMBER_RE,
    AgentFailure,
    describe_failure,
    phase_facts,
    phase_files,
    read_optional,
    render,
)
from gsd_langgraph.core.nodes import DEFAULT_CODE_RETRY, commit_node, emit
from gsd_langgraph.core.state import PhaseRef, StageState, merge_dicts
from gsd_langgraph.hooks import HookInput
from gsd_langgraph.workspace.protocol import Workspace

STAGE = "code-review"
DEPTHS: tuple[str, ...] = ("quick", "standard", "deep")
"""The review depths, weakest to strongest."""
LARGE_SCOPE_THRESHOLD = 50
"""A ``deep`` review of more files than this downgrades to ``standard``."""
MAX_FIX_ITERATIONS = 3
"""``code-review-fix.md``'s cap: the initial fix pass is iteration 1, the loop runs 2..3."""
MAX_FINDINGS_SIZE = 50_000
"""The size above which the structural report is not embedded in the reviewer's prompt."""
FALLOW_TIMEOUT = 120.0
"""The bound of the structural pre-pass (``fallow audit``), in seconds."""
CAPABILITY_RULES_TAG = "capability_review_rules"
"""The element that wraps the contributions addressed to the reviewer (``code-review.md:816``)."""
_PLANNING_EXCLUSIONS = ("ROADMAP.md", "STATE.md")
_LOCKFILES = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "bun.lockb",
        "bun.lock",
        "uv.lock",
        "poetry.lock",
        "Pipfile.lock",
        "Cargo.lock",
        "Gemfile.lock",
        "composer.lock",
        "go.sum",
    }
)
_FALLOW_CRAP = {"minimal": 50, "standard": 30, "strict": 15}


# =============================================================================================
# flags and depth (ports of code-review-flags.cts and code-review-depth.cts)
# =============================================================================================
class CodeReviewFlags(BaseModel):
    """The parsed flags of ``/gsd:code-review``: ``--all`` and ``--auto`` imply ``--fix``."""

    fix: bool = False
    all: bool = False
    auto: bool = False
    depth: str = ""
    files: str = ""


def parse_code_review_flags(argv: Sequence[str]) -> CodeReviewFlags:
    """Parse code-review flags from an argument vector (unknown flags are ignored, as upstream does)."""
    flags = CodeReviewFlags()
    for arg in argv:
        if arg == "--fix":
            flags.fix = True
        elif arg == "--all":
            flags.all = True
        elif arg == "--auto":
            flags.auto = True
        elif arg.startswith("--depth="):
            flags.depth = arg[len("--depth=") :]
        elif arg.startswith("--files="):
            flags.files = arg[len("--files=") :]
    if flags.all or flags.auto:
        flags.fix = True
    return flags


class DepthError(BaseModel):
    """One validation failure of ``workflow.code_review_depth_overrides``."""

    reason: str
    rule_index: int | None = None
    path: str | None = None
    value: Any = None


class MatchedRule(BaseModel):
    """The path rule that decided the depth."""

    index: int
    path: str
    depth: str


class DepthResolution(BaseModel):
    """The result of :func:`resolve_code_review_depth` (``ok`` false: ``errors`` says why)."""

    ok: bool
    depth: str = "standard"
    resolved_depth: str = "standard"
    source: Literal["flag", "rule", "config", "default"] = "default"
    matched_rule: MatchedRule | None = None
    downgraded: bool = False
    file_count: int = 0
    invalid_flag_depth: bool = False
    invalid_config_depth: bool = False
    errors: list[DepthError] = Field(default_factory=list)

    @property
    def provenance(self) -> str:
        """How the depth was decided, as ``code-review.md`` prints it."""
        if self.source == "flag":
            return "from --depth flag"
        if self.source == "rule" and self.matched_rule:
            return f"matched rule {self.matched_rule.index}: {self.matched_rule.path}"
        if self.source == "config":
            return "from workflow.code_review_depth"
        return "default"


def _normalize_rel_path(value: Any, repo_root: str = "") -> str:
    text = value if isinstance(value, str) else ""
    text = re.sub(r"/+", "/", text.strip().replace("\\", "/"))
    absolute = text.startswith("/") or bool(re.match(r"^[A-Za-z]:/", text))
    relativized = False
    root = repo_root.strip().replace("\\", "/").rstrip("/")
    if root and text.startswith(root + "/"):
        text = text[len(root) + 1 :]
        relativized = True
    while text.startswith("./"):
        text = text[2:]
    if (relativized or not absolute) and text.startswith("/"):
        text = text[1:]
    if text.endswith("/") and text != "/":
        text = text[:-1]
    return text


def _rule_matches(rule_path: str, file_path: str) -> bool:
    return file_path == rule_path or file_path.startswith(rule_path + "/")


def _validate_rule_path(raw: str) -> tuple[str | None, str | None]:
    """``(reason, normalized)``: a rule path is a repo-relative directory or file, never a glob or an escape."""
    slashified = raw.strip().replace("\\", "/")
    if re.search(r"[*?]", slashified):
        return "glob_unsupported", None
    if re.search(r"[\x00-\x1f\x7f]", slashified):
        return "path_control_char", None
    collapsed = re.sub(r"/+", "/", slashified)
    if ".." in collapsed.split("/"):
        return "path_traversal", None
    looks_absolute = slashified.startswith("/") or bool(re.match(r"^[A-Za-z]:", slashified))
    normalized = collapsed
    while normalized.startswith("./"):
        normalized = normalized[2:]
    if normalized.startswith("/"):
        normalized = normalized[1:]
    if normalized.endswith("/"):
        normalized = normalized[:-1]
    if looks_absolute and normalized not in ("", "."):
        return "path_absolute", None
    if normalized in ("", "."):
        return "path_empty", None
    return None, normalized


def _validate_overrides(overrides: Any) -> tuple[list[tuple[int, list[str], str]], list[DepthError]]:
    value = [] if overrides is None else overrides
    if not isinstance(value, list):
        return [], [DepthError(reason="not_an_array")]
    errors: list[DepthError] = []
    rules: list[tuple[int, list[str], str]] = []
    for index, rule in enumerate(value):
        if not isinstance(rule, dict):
            errors.append(DepthError(reason="rule_not_object", rule_index=index))
            continue
        paths = rule.get("paths")
        if not isinstance(paths, list) or not paths or any(not isinstance(p, str) for p in paths):
            errors.append(DepthError(reason="paths_malformed", rule_index=index))
            continue
        normalized_paths: list[str] = []
        failed = False
        for raw in paths:
            reason, normalized = _validate_rule_path(raw)
            if reason:
                errors.append(DepthError(reason=reason, rule_index=index, path=raw))
                failed = True
                break
            assert normalized is not None
            normalized_paths.append(normalized)
        if failed:
            continue
        depth = rule.get("depth")
        if not isinstance(depth, str) or depth not in DEPTHS:
            errors.append(DepthError(reason="invalid_depth", rule_index=index, value=depth))
            continue
        rules.append((index, normalized_paths, depth))
    return rules, errors


def resolve_code_review_depth(
    *,
    flag_depth: str = "",
    config_depth: str = "",
    overrides: Any = None,
    files: Sequence[str] = (),
    repo_root: str = "",
) -> DepthResolution:
    """The effective review depth: the flag, the strongest matching path rule, the config value, ``standard``.

    The overrides are validated first even when the flag wins, so that a malformed configuration is
    never silently passed over; then the large-scope ``deep`` -> ``standard`` downgrade applies.
    Port of ``resolveCodeReviewDepth`` (``src/code-review-depth.cts``).
    """
    rules, errors = _validate_overrides(overrides)
    if errors:
        return DepthResolution(ok=False, errors=errors)
    count = len(files)

    def finish(
        depth: str,
        source: Literal["flag", "rule", "config", "default"],
        matched: MatchedRule | None = None,
        *,
        bad_flag: bool = False,
        bad_config: bool = False,
    ) -> DepthResolution:
        down = depth == "deep" and count > LARGE_SCOPE_THRESHOLD
        return DepthResolution(
            ok=True,
            depth="standard" if down else depth,
            resolved_depth=depth,
            source=source,
            matched_rule=matched,
            downgraded=down,
            file_count=count,
            invalid_flag_depth=bad_flag,
            invalid_config_depth=bad_config,
        )

    if flag_depth:
        if flag_depth in DEPTHS:
            return finish(flag_depth, "flag")
        return finish("standard", "flag", bad_flag=True)
    normalized_files = [_normalize_rel_path(f, repo_root) for f in files]
    best: MatchedRule | None = None
    best_tier = -1
    for index, paths, depth in rules:
        tier = DEPTHS.index(depth)
        hit = next((p for p in paths if any(_rule_matches(p, f) for f in normalized_files)), None)
        if hit is None:
            continue
        if best is None or tier > best_tier:
            best, best_tier = MatchedRule(index=index, path=hit, depth=depth), tier
    if best is not None:
        return finish(best.depth, "rule", best)
    if config_depth:
        if config_depth in DEPTHS:
            return finish(config_depth, "config")
        return finish("standard", "config", bad_config=True)
    return finish("standard", "default")


# =============================================================================================
# frontmatter reads (the shell and node scripts of the workflows)
# =============================================================================================
def frontmatter_text(content: str) -> str | None:
    """The leading frontmatter block: ``None`` unless the file opens with ``---`` and the block is closed."""
    lines = content.replace("\r\n", "\n").replace("\r", "").split("\n")
    if not lines or lines[0] != "---":
        return None
    block: list[str] = []
    for line in lines[1:]:
        if line == "---":
            return "\n".join(block) + ("\n" if block else "")
        block.append(line)
    return None


def _scalar(block: str, key: str, *, nested: bool = False) -> str | None:
    pattern = rf"^[ \t]*{key}:" if nested else rf"^{key}:"
    for line in block.split("\n"):
        if re.match(pattern, line):
            return line.split(":", 1)[1].strip()
    return None


def _findings_block(block: str) -> str:
    out: list[str] = []
    inside = False
    for line in block.split("\n"):
        if re.match(r"^findings:\s*$", line):
            inside = True
            continue
        if inside and re.match(r"^\S", line):
            break
        if inside:
            out.append(line)
    return "\n".join(out)


def _small_count(value: str | None) -> int | None:
    if value is None or not value.isdigit() or len(value) > 8:
        return None
    return int(value)


@dataclass(frozen=True)
class ReviewReading:
    """What the frontmatter of REVIEW.md says: ``read`` is true when the file was opened, even if it yielded nothing."""

    read: bool
    status: str | None = None
    depth: str | None = None
    files_reviewed: int | None = None
    files_list: tuple[str, ...] = ()
    critical: int | None = None
    warning: int | None = None
    info: int | None = None
    total: int | None = None
    necessity: int | None = None

    @property
    def counts_ok(self) -> bool:
        """Whether the four counts are numeric and mutually consistent (otherwise the breakdown is withheld)."""
        parts = (self.critical, self.warning, self.info, self.total)
        return all(p is not None for p in parts) and (
            (self.critical or 0) + (self.warning or 0) + (self.info or 0) == self.total
        )


def read_review(content: str | None) -> ReviewReading:
    """Parse REVIEW.md as ``code-review-disposition.md`` block 1 does: one parser for the status and the counts."""
    if content is None:
        return ReviewReading(read=False)
    block = frontmatter_text(content)
    if block is None:
        return ReviewReading(read=True)
    status = _scalar(block, "status")
    findings = _findings_block(block)
    critical = _small_count(
        next(
            (v for k in ("critical", "blocker") if (v := _scalar(findings, k, nested=True)) is not None), None
        )
    )
    warning = _small_count(_scalar(findings, "warning", nested=True))
    info = _small_count(_scalar(findings, "info", nested=True))
    total = _small_count(_scalar(findings, "total", nested=True))
    necessity = _small_count(
        (_scalar(findings, "necessity", nested=True) or "").split("#")[0].strip() or None
    )
    depth = _scalar(block, "depth")
    reviewed = _small_count(_scalar(block, "files_reviewed"))
    files: list[str] = []
    bracket = re.search(r"files_reviewed_list:\s*\[([^\]]+)\]", block)
    if bracket:
        files = [f.strip() for f in bracket.group(1).split(",") if f.strip()]
    else:
        listing = False
        for line in block.split("\n"):
            if re.search(r"files_reviewed_list:", line):
                listing = True
                continue
            item = re.match(r"^\s+-\s+(.+)", line)
            if listing and item:
                files.append(item.group(1).strip())
            elif listing and re.match(r"^\S", line):
                break
    return ReviewReading(
        read=True,
        status=status or None,
        depth=depth,
        files_reviewed=reviewed,
        files_list=tuple(files),
        critical=critical,
        warning=warning,
        info=info,
        total=total,
        necessity=necessity,
    )


def summary_key_files(content: str) -> list[str]:
    """The ``key_files`` ``created`` and ``modified`` entries of a SUMMARY's frontmatter (the extractor of ``code-review.md``).

    Prose bullets are rejected by the has-an-extension / known-extensionless-build-file rule, and the
    existence check that follows in the scope step is the backstop, as upstream has it.
    """
    match = re.match(r"^---\n([\s\S]*?)\n---", content.replace("\r\n", "\n"))
    if not match:
        return []
    files: list[str] = []
    section: str | None = None
    known = {"dockerfile", "containerfile", "makefile", "justfile", "procfile"}
    for line in match.group(1).split("\n"):
        if re.match(r"^\s+created:", line):
            section = "created"
            continue
        if re.match(r"^\s+modified:", line):
            section = "modified"
            continue
        if re.match(r"^\s*[\w-]+:", line) and not re.match(r"^\s*-", line):
            section = None
            continue
        item = re.match(r"^\s+-\s+(.+)", line)
        if section and item:
            raw = item.group(1).strip()
            raw = re.sub(r"""^['"]|['"]$""", "", raw)
            raw = re.sub(r"\s+\([^)]*\)\s*$", "", raw)
            raw = re.split(r"\s+—\s", raw)[0].strip()
            has_ext = bool(re.search(r"\.[A-Za-z0-9]+$", raw))
            if has_ext or raw.split("/")[-1].lower() in known:
                files.append(raw)
    return files


def pad_phase_number(phase_number: str | None) -> str | None:
    """The padded phase of ``code-review-disposition.md``: validate, then pad the integer part as a string.

    ``3.1`` -> ``03.1``, ``23.1.2`` -> ``23.1.2``, ``3`` -> ``03``, ``008`` stays ``008``; an unusable
    value (empty, a letter outside the grammar, an empty segment, a segment of nine or more digits)
    yields ``None`` and no path is built from it.
    """
    if not phase_number or not PHASE_NUMBER_RE.match(phase_number):
        return None
    for segment in phase_number.split("."):
        if len(segment.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ")) >= 9:
            return None
    integer, dot, rest = phase_number.partition(".")
    digits = integer.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    letter = integer[len(digits) :]
    padded = ("0" + digits if len(digits) == 1 else digits) + letter
    return padded + (dot + rest)


# =============================================================================================
# the review disposition (code-review-disposition.md, both scripts)
# =============================================================================================
def report_review_counts(reading: ReviewReading, phase_number: str | None) -> str | None:
    """The message of block 1: the severity breakdown, ``None`` when the review is clean, skipped or absent."""
    status = reading.status
    if status is None:
        if reading.read:
            return (
                "Code review status unparsed: REVIEW.md is present but its frontmatter has no parseable "
                "status; severity counts unavailable."
            )
        return None
    if status in ("clean", "skipped"):
        return None
    if reading.counts_ok:
        head = (
            f"Code review: {reading.total} findings — {reading.critical} critical, "
            f"{reading.warning} warning, {reading.info} info."
        )
    else:
        head = "Code review found issues."
    return f"{head}\nConsider running: /gsd:code-review {phase_number or ''} --fix"


_ID_RE = re.compile(r"^###\s+((?:CR|BL|WR|IN)-\d+)\s*:\s*(.*)$")
_SECTION_SEV = (
    (re.compile(r"^##\s+Critical Issues\s*$"), "critical"),
    (re.compile(r"^##\s+Warnings\s*$"), "warning"),
    (re.compile(r"^##\s+Info\s*$"), "info"),
)
_ROW_RE = re.compile(
    r"^\|\s*((?:CR|BL|WR|IN)-\d+)\s*\|\s*([^|]*?)\s*\|\s*(open|fixed|skipped|deferred)\s*\|\s*(.*?)\s*\|?\s*$"
)
_CARRIED = re.compile(r"\s*\(not in the current review\)\s*$")


def _prefix_severity(finding_id: str) -> str:
    return {"CR": "critical", "BL": "critical", "WR": "warning"}.get(finding_id.split("-")[0], "info")


def _headings(text: str) -> list[dict[str, Any]]:
    """The lines of a review or fix report, fenced code skipped as CommonMark fences it (the marker is remembered)."""
    out: list[dict[str, Any]] = []
    fence: tuple[str, int] | None = None
    for line in text.replace("\r\n", "\n").split("\n"):
        opener = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
        if opener:
            marker = opener.group(1)
            if fence is None:
                fence = (marker[0], len(marker))
                out.append({"fence": True})
                continue
            rest = line[line.index(marker) + len(marker) :]
            if marker[0] == fence[0] and len(marker) >= fence[1] and not rest.strip():
                fence = None
                out.append({"fence": True})
                continue
            out.append({"skip": True, "line": line})
            continue
        if fence is not None:
            out.append({"skip": True, "line": line})
            continue
        found = _ID_RE.match(line)
        out.append(
            {"id": found.group(1), "title": found.group(2).strip(), "line": line} if found else {"line": line}
        )
    return out


def _same_title(a: str | None, b: str | None) -> bool:
    return re.sub(r"\s+", " ", a or "").strip() == re.sub(r"\s+", " ", b or "").strip()


def _escape_pipes(text: str) -> str:
    return re.sub(r"\\.|\|", lambda m: "\\|" if m.group(0) == "|" else m.group(0), text)


@dataclass
class _Row:
    id: str
    severity: str
    disposition: str
    source: str
    title: str | None
    carried: bool = False


@dataclass(frozen=True)
class DispositionOutcome:
    """What :func:`record_disposition` did: a console message, the ledger's path and whether it was (re)written."""

    message: str
    path: str | None = None
    written: bool = False
    open_findings: int | None = None
    total_findings: int | None = None


def _iter_number(stem: str, name: str) -> int | None:
    marker = stem + ".iter"
    if name.startswith(marker) and name.endswith(".md"):
        digits = name[len(marker) : -3]
        return int(digits) if digits.isdigit() else None
    return None


async def record_disposition(
    workspace: Workspace,
    phase_dir: str | None,
    phase_number: str | None,
    *,
    now: Callable[[], str] | None = None,
) -> DispositionOutcome:
    """Reconcile the per-finding disposition ledger ``NN-REVIEW-DISPOSITION.md`` (advisory: it never raises for a review problem).

    One row per finding id of REVIEW.md, ``open`` by default, ``fixed`` or ``skipped`` from
    REVIEW-FIX.md (and from the ``.iterN.md`` backups of an ``--auto`` run), a recorded decision kept
    with its Source text, severity from the review's own section, else the recorded value, else the id
    prefix; a finding the review no longer reports is carried and marked.  The file is rewritten only
    on a real change (the timestamp alone is not one).  A port of both scripts of
    ``execute-phase/steps/code-review-disposition.md``.
    """
    padded = pad_phase_number(phase_number)
    if not phase_dir or padded is None:
        return DispositionOutcome(
            f"Code review disposition skipped (unusable phase number or directory: '{phase_number or ''}')"
        )
    review_file = f"{phase_dir}/{padded}-REVIEW.md"
    ledger = f"{phase_dir}/{padded}-REVIEW-DISPOSITION.md"
    fix_final = f"{phase_dir}/{padded}-REVIEW-FIX.md"
    review_text = await read_optional(workspace, review_file)
    reading = read_review(review_text)
    status = reading.status
    declared_total = reading.total
    # the declared total is trusted only when it agrees with the tiers it is made of
    tiers = [reading.critical, reading.warning, reading.info]
    if declared_total is not None:
        known = [t for t in tiers if t is not None]
        if (len(known) == 3 and sum(known) != declared_total) or (
            len(known) < 3 and sum(known) > declared_total
        ):
            declared_total = None
    siblings = await workspace.glob(f"{phase_dir}/*")
    stem = f"{padded}-REVIEW-FIX"
    iter_files = sorted(
        (
            (n, p)
            for p in siblings
            if (n := _iter_number(stem, posixpath.basename(p))) is not None
            and "/" not in p[len(phase_dir) + 1 :]
        ),
        key=lambda t: -t[0],
    )
    ledger_text = await read_optional(workspace, ledger)
    fix_reports = [fix_final] if await workspace.exists(fix_final) else []
    fix_reports += [p for _, p in iter_files]
    label = status or ("unparsed" if reading.read else "none")
    if status in (None, "clean", "skipped") and ledger_text is None and not fix_reports:
        return DispositionOutcome(f"Code review disposition skipped (status: {label})")
    notices = (
        [f"Code review status {label}; reconciling the fix report and any existing disposition ledger."]
        if status in (None, "clean", "skipped")
        else []
    )

    order: list[str] = []
    titles: dict[str, str] = {}
    section_sev: dict[str, str] = {}
    current: str | None = None
    for h in _headings(review_text or ""):
        if h.get("fence") or h.get("skip"):
            continue
        line = h.get("line")
        if line is not None and re.match(r"^##\s+", line):
            hit = next((sev for rx, sev in _SECTION_SEV if rx.match(line)), None)
            current = hit
        if h.get("id") and h["id"] not in order:
            order.append(h["id"])
            titles[h["id"]] = h["title"]
            if current:
                section_sev[h["id"]] = current
    unparsed = (
        declared_total - len(order) if declared_total is not None and declared_total > len(order) else 0
    )
    unparsed_note = (
        f" ({unparsed} finding(s) recorded NOWHERE: the review reports {declared_total}, but only "
        f"{len(order)} matched the expected heading shape `### <CR|BL|WR|IN>-NN: <title>`)"
        if unparsed
        else ""
    )
    if not order and not unparsed and ledger_text is None and not fix_reports:
        return DispositionOutcome(" ".join(notices) or "Code review disposition skipped (nothing to record)")

    prior: dict[str, tuple[str, str]] = {}
    prior_title: dict[str, str] = {}
    prior_sev: dict[str, str] = {}
    if ledger_text is not None:
        fm_id: str | None = None
        fm_section: str | None = None
        titles_json = False
        for line in ledger_text.replace("\r\n", "\n").split("\n"):
            row = _ROW_RE.match(line)
            if row:
                prior[row.group(1)] = (row.group(3), _CARRIED.sub("", row.group(4)))
                if row.group(2) in ("critical", "warning", "info"):
                    prior_sev[row.group(1)] = row.group(2)
            if re.match(r"^titles: json\s*$", line):
                titles_json = True
                continue
            section = re.match(r"^(findings):\s*$", line)
            if section:
                fm_section, fm_id = section.group(1), None
                continue
            ident = re.match(r"^  - id: ((?:CR|BL|WR|IN)-\d+)\s*$", line)
            if ident and fm_section:
                fm_id = ident.group(1)
                continue
            sev = re.match(r"^    severity: (critical|warning|info)\s*$", line)
            if sev and fm_id and fm_section == "findings":
                prior_sev.setdefault(fm_id, sev.group(1))
                continue
            kv = re.match(r"^    title: (.*)$", line)
            if kv and fm_id and fm_section == "findings":
                value: Any = kv.group(1)
                if titles_json:
                    with contextlib.suppress(json.JSONDecodeError):
                        value = json.loads(value)
                prior_title[fm_id] = str(value)

    applied: dict[str, tuple[str, str, str]] = {}
    stale: list[str] = []
    for fix_path in fix_reports:
        section_name: str | None = None
        for h in _headings(await read_optional(workspace, fix_path) or ""):
            if h.get("fence") or h.get("skip"):
                continue
            line = h.get("line", "")
            if re.match(r"^##\s+Fixed Issues\s*$", line):
                section_name = "fixed"
                continue
            if re.match(r"^##\s+Skipped Issues\s*$", line):
                section_name = "skipped"
                continue
            if re.match(r"^##\s+", line):
                section_name = None
                continue
            fid = h.get("id")
            if fid and section_name and fid not in applied:
                acted = (section_name, posixpath.basename(fix_path), h["title"])
                if fid not in titles or _same_title(titles[fid], h["title"]):
                    applied[fid] = acted
                elif fid not in stale:
                    stale.append(fid)

    def same_finding(fid: str) -> bool:
        return fid not in prior_title or fid not in titles or _same_title(prior_title[fid], titles[fid])

    def severity(fid: str) -> str:
        return section_sev.get(fid) or (
            prior_sev[fid] if fid in prior_sev and same_finding(fid) else _prefix_severity(fid)
        )

    reused: list[str] = []

    def make_row(fid: str) -> _Row:
        if fid in applied:
            d, src, t = applied[fid]
            return _Row(fid, severity(fid), d, src, titles.get(fid, t))
        was = prior.get(fid)
        if was and was[0] != "open" and same_finding(fid):
            return _Row(fid, severity(fid), was[0], was[1] or "recorded", titles.get(fid))
        if was and was[0] != "open" and f"{fid}={was[0]}" not in reused:
            reused.append(f"{fid}={was[0]}")
        return _Row(fid, severity(fid), "open", "-", titles.get(fid))

    rows = [make_row(fid) for fid in order]
    carried_ids = [fid for fid in prior if fid not in order]
    carried_ids += [fid for fid in applied if fid not in order and fid not in carried_ids]
    for fid in carried_ids:
        act, was = applied.get(fid), prior.get(fid)
        d = act[0] if act else (was[0] if was else "open")
        src = act[1] if act else ((was[1] if was else "") or ("-" if d == "open" else "recorded"))
        carried_title = act[2] if act and isinstance(act[2], str) else prior_title.get(fid)
        rows.append(_Row(fid, severity(fid), d, src, carried_title, carried=True))
    open_count = sum(1 for r in rows if r.disposition == "open")
    reused_note = (
        f" ({len(reused)} recorded decision(s) DROPPED -- the id now names a different finding, so the "
        f"decision no longer has a row: {', '.join(reused)})"
        if reused
        else ""
    )
    stale_note = (
        f" ({len(stale)} fix-report entr{'y titles its' if len(stale) == 1 else 'ies title their'} finding "
        f"differently from the review, so {'it was' if len(stale) == 1 else 'they were'} not reconciled -- "
        f"a stale report, or a re-titled one: {', '.join(stale)})"
        if stale
        else ""
    )
    if not rows and not unparsed and ledger_text is None:
        return DispositionOutcome(" ".join(notices))

    def one_line(value: Any) -> str:
        return re.sub(r"[\r\n]+", " ", "" if value is None else str(value)).strip()

    body = (
        [
            f"# Phase {padded}: Code Review Disposition",
            "",
            "| Finding | Severity | Disposition | Source |",
            "|---------|----------|-------------|--------|",
        ]
        + [
            "| {} | {} | {} | {}{} |".format(
                r.id,
                r.severity,
                r.disposition,
                _escape_pipes(r.source or "-"),
                " (not in the current review)"
                if r.carried and not _CARRIED.search(_escape_pipes(r.source or "-"))
                else "",
            )
            for r in rows
        ]
        + [
            "",
            "Dispositions: `open` (recorded, not yet triaged), `fixed`, `skipped`, `deferred`.",
            "Set `deferred` by hand and put the reason in the Source cell; both are preserved. A `|` in the reason is kept as prose and escaped on the next run.",
            "Re-running the gate keeps every row it can. A row the current review no longer reports is kept and its Source cell flagged, so a finding does not leave this record silently. ONE exception: when a finding id is REUSED by a different finding, the earlier decision cannot keep a row — the id is taken — and it is dropped. A RECORDED decision (anything but `open`) is named on the console when that happens; a row still at `open` is replaced silently, because `open` records no decision to lose.",
            "",
        ]
    )
    head_lines = [
        "---",
        f"phase: {padded}",
        f"review: {posixpath.basename(review_file)}",
        "titles: json",
        "findings:",
    ]
    for r in rows:
        head_lines.append(f"  - id: {r.id}\n    severity: {r.severity}\n    disposition: {r.disposition}")
        if r.title is not None:
            head_lines[-1] += f"\n    title: {json.dumps(one_line(r.title), ensure_ascii=False)}"
    head_lines += [f"open: {open_count}", f"total: {len(rows)}"]
    if unparsed:
        head_lines.append(f"unparsed: {unparsed}")
    head = "\n".join(head_lines)

    def render_ledger(stamp: str) -> str:
        return head + "\nrecorded: " + stamp + "\n---\n\n" + "\n".join(body)

    def strip_stamp(text: str) -> str:
        return re.sub(r"^recorded:.*$", "recorded:", text, flags=re.M)

    previous = ledger_text.replace("\r\n", "\n") if ledger_text is not None else ""
    summary = f"{open_count} of {len(rows)} finding(s) open{stale_note}{unparsed_note}{reused_note}"
    if previous and strip_stamp(previous) == strip_stamp(render_ledger("")):
        return DispositionOutcome(
            "\n".join([*notices, f"Code review disposition unchanged: {summary}"]),
            ledger,
            False,
            open_count,
            len(rows),
        )
    from datetime import UTC, datetime

    stamp = (
        now
        or (
            lambda: (
                datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.")
                + f"{datetime.now(UTC).microsecond // 1000:03d}Z"
            )
        )
    )()
    await workspace.write_text(ledger, render_ledger(stamp))
    return DispositionOutcome(
        "\n".join([*notices, f"Code review disposition recorded: {summary} — {ledger}"]),
        ledger,
        True,
        open_count,
        len(rows),
    )


# =============================================================================================
# reviewer lanes (the extension point that replaces upstream's external reviewer CLIs)
# =============================================================================================
@dataclass(frozen=True)
class LaneRequest:
    """What a reviewer lane is asked: the resolved scope, never more (upstream's ``review-lane dispatch-step`` inputs)."""

    slug: str
    files: tuple[str, ...]
    depth: str
    base_sha: str
    phase_dir: str
    run_dir: str


@runtime_checkable
class ReviewLane(Protocol):
    """An independent reviewer of the same scope: a chat model, a CLI, a review panel.

    ``slug`` names the lane (the input ``lanes`` selects it).  ``review`` returns the workspace path
    of the review file it wrote under ``request.run_dir``, or ``None`` when it produced none.  Its
    findings reach ``gsd-code-reviewer`` as *unverified evidence* (the block of
    ``external-evidence.md``), never as REVIEW.md: the internal reviewer alone verifies each claim.
    """

    slug: str

    async def review(self, request: LaneRequest, runtime: Runtime[GSDContext]) -> str | None: ...


# =============================================================================================
# state and graph
# =============================================================================================
class CodeReviewInput(TypedDict, total=False):
    """Input of the code-review graph.

    ``phase`` is a :class:`~gsd_langgraph.core.state.PhaseRef`, a phase number or a mapping with
    ``number``.  ``files`` is the ``--files`` override (highest scoping precedence), ``depth`` the
    ``--depth`` override, ``fix`` / ``fix_all`` / ``auto`` the flags ``--fix``, ``--all``, ``--auto``
    (the last two imply ``fix``), ``lanes`` the slugs of reviewer lanes to run, ``disposition``
    records the disposition ledger after a review without ``fix``.  ``hook_point`` and ``paths`` are
    what the capability step runner passes; they are not read.
    """

    phase: Any
    files: list[str]
    depth: str
    fix: bool
    fix_all: bool
    auto: bool
    lanes: list[str]
    disposition: bool
    hook_point: str
    paths: dict[str, str]


class ReviewCounts(BaseModel):
    """The severity counts of REVIEW.md."""

    status: str | None = None
    files_reviewed: int | None = None
    critical: int | None = None
    warning: int | None = None
    info: int | None = None
    total: int | None = None
    necessity: int | None = None


class FixSummary(BaseModel):
    """The frontmatter of REVIEW-FIX.md and the loop's iteration count."""

    status: str | None = None
    findings_in_scope: int | None = None
    fixed: int | None = None
    skipped: int | None = None
    iterations: int = 0


class CodeReviewOutput(TypedDict, total=False):
    """Output of the code-review graph.

    ``status`` is ``skipped`` (capability inactive, nothing to review), ``invalid`` (no such phase, an
    unusable phase number, a misconfigured depth rule), ``failed`` (the reviewer or the fixer failed),
    ``clean`` or ``findings``.  ``fix_result`` is present when the fix loop ran.  Nothing here ever blocks.
    """

    status: str
    reason: str
    review_path: str | None
    fix_report_path: str | None
    review_depth: str | None
    review_files: list[str]
    findings: dict[str, Any] | None
    fix_result: dict[str, Any] | None
    disposition: str | None
    messages: list[str]


class ReviewState(StageState, total=False):
    """State of the code-review graph (the input keys of :class:`CodeReviewInput`, then the derived ones)."""

    files: list[str]
    depth: str
    fix: bool
    fix_all: bool
    auto: bool
    lanes: list[str]
    disposition: bool
    hook_point: str
    paths: dict[str, str]
    phase_arg: str
    phase_number: str
    phase_name: str
    padded_phase: str
    phase_dir: str
    commit_docs: bool
    fix_flag: bool
    review_path: str
    fix_report_path: str
    fix_scope: str
    review_files: list[str]
    scope_tier: str
    diff_base: str | None
    review_depth: str
    depth_provenance: str
    structural_block: str
    lane_reviews: Annotated[dict[str, str], merge_dicts]
    evidence_block: str
    iteration: int
    no_scope_left: bool
    reviewed_files: list[str]
    review_fault: str | None
    fix_fault: str | None
    messages: Annotated[list[str], operator.add]
    stop: str | None
    loop: str
    reason: str
    status: str
    findings: dict[str, Any] | None
    fix_result: dict[str, Any] | None
    review_ok: bool
    disposition_message: str | None
    lane: str


def _say(
    runtime: Runtime[GSDContext], state: Mapping[str, Any], text: str, kind: str = "review"
) -> list[str]:
    emit(runtime, kind, stage=STAGE, phase=state.get("phase_number"), message=text)
    return [text]


def _phase_arg(state: Mapping[str, Any]) -> str:
    """The phase as the caller wrote it (upstream's ``PHASE_ARG``), for messages that tell the person what to run."""
    return str(state.get("phase_arg") or state.get("phase_number") or "")


async def review_init(state: ReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """``initialize`` and ``check_config_gate``: the phase is validated before the capability gate, as upstream orders them."""
    from gsd_langgraph.core.capabilities.common import phase_arg

    ctx = runtime.context
    requested = phase_arg(state.get("phase"))
    fix = bool(state.get("fix") or state.get("fix_all") or state.get("auto"))
    base: dict[str, Any] = {"fix_flag": fix, "iteration": 1, "no_scope_left": False}
    if requested is None:
        return {
            **base,
            "stop": "invalid",
            "reason": "a phase is required",
            "messages": _say(runtime, state, "Error: a phase is required."),
        }
    facts = await phase_facts(runtime, requested)
    padded = facts.padded or ""
    if facts.found and padded and not PHASE_NUMBER_RE.match(padded):
        text = (
            f"Error: Invalid phase number format: '{padded}'. Expected digits with an optional letter suffix "
            "(e.g., 02, 03.1, 23.1.2, 12A)."
        )
        return {**base, "stop": "invalid", "reason": text, "messages": _say(runtime, state, text)}
    if not facts.found:
        text = f"Error: Phase {requested} not found. Run /gsd:progress to see available phases."
        return {**base, "stop": "invalid", "reason": text, "messages": _say(runtime, state, text)}
    config = await ctx.gsd_config()
    if config.workflow.code_review is False:
        text = (
            "Code review fix skipped (code-review capability inactive)"
            if fix
            else "Code review skipped (code-review capability inactive)"
        )
        return {**base, "stop": "skipped", "reason": text, "messages": _say(runtime, state, text)}
    assert facts.directory
    return {
        **base,
        "phase": facts.ref(),
        "phase_arg": requested,
        "phase_number": facts.number or requested,
        "phase_name": facts.name or "",
        "padded_phase": padded,
        "phase_dir": facts.directory,
        "commit_docs": facts.commit_docs,
        "review_path": f"{facts.directory}/{padded}-REVIEW.md",
        "fix_report_path": f"{facts.directory}/{padded}-REVIEW-FIX.md",
        "fix_scope": "all" if state.get("fix_all") else "critical_warning",
    }


async def _sh(workspace: Workspace, command: str) -> str | None:
    """Standard output of a shell command, ``None`` when it fails (every use of it fails open, as upstream's do)."""
    try:
        result = await workspace.run(command)
    except Exception:
        return None
    return result.stdout.strip() if result.exit_code == 0 else None


def _outside(root: str | None, path: str) -> str | None:
    """The repository-relative form of ``path``, or ``None`` when it points outside the repository."""
    if path.startswith("/"):
        if root and (path == root or path.startswith(root.rstrip("/") + "/")):
            return posixpath.relpath(path, root)
        return None
    normal = posixpath.normpath(path)
    if normal == ".." or normal.startswith("../") or "/../" in normal:
        return None
    return normal


def _excluded(path: str) -> bool:
    """Planning artifacts and lockfiles are never reviewed (``code-review.md`` post-processing 2; the resolver's own exclusions)."""
    return (
        path.startswith(".planning/")
        or path in _PLANNING_EXCLUSIONS
        or path.endswith(("-SUMMARY.md", "-VERIFICATION.md", "-PLAN.md"))
        or posixpath.basename(path) in _LOCKFILES
    )


async def compute_scope(state: ReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """``compute_file_scope``: ``--files`` > SUMMARY.md key files > the phase's evaluation scope, then the exclusions."""
    from gsd_langgraph.planning import PlanningTree
    from gsd_langgraph.planning.gates import phase_evaluation_scope

    ws = runtime.context.workspace
    messages: list[str] = []
    phase_dir = state["phase_dir"]
    review_path = state["review_path"]
    last_review = await _sh(ws, f"git log --format=%H -1 -- '{review_path}'") or ""
    override = [f for f in (state.get("files") or []) if f]
    root = None
    resolve = getattr(ws, "resolve", None)
    if callable(resolve):
        try:
            root = str(resolve("."))
        except Exception:
            root = None
    files: list[str] = []
    tier = ""
    summaries: list[str] = []
    if override:
        tier = "--files override"
        for given in override:
            rel = _outside(root, given)
            if rel is None:
                messages.append(f"Error: File path outside repository, skipping: {given}")
            elif await ws.exists(rel):
                files.append(rel)
            else:
                messages.append(f"Warning: File not found, skipping: {given}")
        messages.append(f"File scope: {len(files)} files from --files override")
    else:
        summaries = await phase_files(ws, phase_dir, "-SUMMARY.md")
        for summary in summaries:
            if (
                last_review
                and await _sh(ws, f"git diff --quiet {last_review} HEAD -- '{summary}' && echo same")
                == "same"
            ):
                continue
            text = await read_optional(ws, summary)
            files.extend(summary_key_files(text or ""))
        if summaries and not files:
            messages.append(
                "Warning: SUMMARY artifacts found but contained no file paths. Falling back to the phase evaluation scope."
            )
    scope = await phase_evaluation_scope(PlanningTree(ws), phase_dir, since=last_review or None)
    status = str(scope.get("status") or "unresolvable")
    scope_files = [f for f in (str(x) for x in scope.get("changed_files") or []) if not _excluded(f)]
    diff_base = last_review or None
    if diff_base is None:
        added = await _sh(ws, f"git log --diff-filter=A --format=%H -- '{phase_dir}'")
        if added:
            diff_base = await _sh(ws, f"git rev-parse {added.splitlines()[-1]}^")
    if not override:
        if status != "resolved":
            reason = scope.get("reason")
            messages.append(
                f"Warning: evaluation scope is {status}{f' ({reason})' if reason else ''}; the file scope below "
                "comes from wider evidence or is unavailable."
            )
        if not files:
            if scope_files:
                files.extend(scope_files)
                tier = "evaluation scope"
                messages.append(
                    f"File scope: {len(files)} files from evaluation scope (base: {diff_base or '<none>'})"
                )
            else:
                tier = "evaluation scope"
                reason = scope.get("reason")
                messages.append(
                    f"Warning: No evaluation scope found for '{state['padded_phase']}' ({status}{f': {reason}' if reason else ''}). "
                    "Cannot determine reliable scope."
                )
                messages.append(
                    f"Use --files flag to specify files explicitly: /gsd:code-review {_phase_arg(state)} --files=file1,file2,..."
                )
        else:
            tier = "SUMMARY.md"
            present = set(files)
            missing = [f for f in scope_files if f not in present]
            if missing:
                files.extend(missing)
                messages.append(
                    f"Warning: SUMMARY scope was missing {len(missing)} in-scope file(s) the evaluation scope "
                    "surfaced; adding them to the review scope:"
                )
                messages.extend(f"  - {f}" for f in missing)
    home = None
    expanded: list[str] = []
    for f in files:
        if f.startswith("~/"):
            home = home or (await _sh(ws, 'printf %s "$HOME"')) or ""
            f = home + f[1:]
        expanded.append(f)
    kept = [f for f in expanded if not _excluded(f)]
    existing: list[str] = []
    deleted: list[str] = []
    for f in kept:
        rel = f
        (existing if await ws.exists(rel) else deleted).append(f)
    if deleted:
        messages.append(f"Filtered {len(deleted)} deleted files from review scope:")
        messages.extend(f"  - {f}" for f in deleted)
    final = sorted({f for f in existing if f})
    messages.append(f"File scope: {len(final)} files from {tier or 'evaluation scope'}")
    if len(final) > 50:
        messages.append(f"Warning: {len(final)} files is a large review scope.")
        messages.append("Consider using --files to narrow scope, or --depth=quick for a faster pass.")
    for text in messages:
        emit(runtime, "review", stage=STAGE, phase=state.get("phase_number"), message=text)
    return {"review_files": final, "scope_tier": tier, "diff_base": diff_base, "messages": messages}


async def resolve_depth(state: ReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """``resolve_depth``: a misconfigured override stops the stage before any agent is spawned."""
    ctx = runtime.context
    config = await ctx.gsd_config()
    root = ""
    resolve = getattr(ctx.workspace, "resolve", None)
    if callable(resolve):
        try:
            root = str(resolve("."))
        except Exception:
            root = ""
    result = resolve_code_review_depth(
        flag_depth=state.get("depth") or "",
        config_depth=str(config.workflow.code_review_depth or ""),
        overrides=config.workflow.code_review_depth_overrides,
        files=state.get("review_files") or [],
        repo_root=root,
    )
    if not result.ok:
        lines = []
        for err in result.errors:
            parts = []
            if err.rule_index is not None:
                parts.append(f"rule {err.rule_index}")
            if err.path is not None:
                parts.append(f'path "{err.path}"')
            if err.value is not None:
                parts.append(f'depth "{err.value}"')
            lines.append(
                "Error: workflow.code_review_depth_overrides"
                + (f" ({', '.join(parts)})" if parts else "")
                + f": {err.reason}"
            )
        lines += [
            "Error: Fix workflow.code_review_depth_overrides and retry.",
            'Error: Depth resolution failed (DEPTH_OK="false"). Halting before agent spawn.',
        ]
        for text in lines:
            emit(runtime, "review", stage=STAGE, phase=state.get("phase_number"), message=text)
        return {"stop": "invalid", "reason": lines[0], "messages": lines}
    notes = [f"Review depth: {result.depth} ({result.provenance})"]
    if result.invalid_flag_depth:
        notes.append(
            f"Warning: Invalid depth '{state.get('depth')}'. Valid values: quick, standard, deep. Using 'standard'."
        )
    if result.invalid_config_depth:
        notes.append(
            f"Warning: Invalid depth '{config.workflow.code_review_depth}'. Valid values: quick, standard, deep. Using 'standard'."
        )
    if result.downgraded:
        if result.matched_rule:
            notes.append(
                f"Switching from deep to standard depth for large file count (overrides matched rule "
                f"{result.matched_rule.index}: {result.matched_rule.path})."
            )
        else:
            notes.append("Switching from deep to standard depth for large file count.")
    for text in notes:
        emit(runtime, "review", stage=STAGE, phase=state.get("phase_number"), message=text)
    return {"review_depth": result.depth, "depth_provenance": result.provenance, "messages": notes}


async def _review_exists(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> bool:
    return await runtime.context.workspace.exists(state["review_path"])


def route_after_stop(next_node: str) -> Callable[[Mapping[str, Any]], str]:
    """A router: to ``finish`` when a node stopped the stage, else to ``next_node``."""

    def route(state: Mapping[str, Any]) -> str:
        return "finish" if state.get("stop") else next_node

    return route


async def check_empty_scope(state: ReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """``check_empty_scope``: nothing to review ends the stage, except ``--fix`` over an existing REVIEW.md (``dispatch_fix``)."""
    if state.get("review_files"):
        return {}
    if state.get("fix_flag") and await _review_exists(state, runtime):
        return {"review_ok": True}
    text = f"No source files changed in phase {_phase_arg(state)}. Skipping review."
    return {"stop": "skipped", "reason": text, "messages": _say(runtime, state, text)}


def _after_empty_scope(state: Mapping[str, Any]) -> str:
    if state.get("stop"):
        return "finish"
    if not state.get("review_files"):
        return "fix_init"
    return "structural_pre_pass"


async def structural_pre_pass(state: ReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """``structural_pre_pass``: the optional ``fallow`` audit; any failure continues with no structural findings.

    Enabled by ``code_quality.fallow.enabled`` (fail-closed, opt-in); ``scope`` (``phase`` bounds the
    audit to the phase's changed files by ``--changed-since`` the phase base), ``profile`` (minimal 50,
    standard 30, strict 15 for ``--max-crap``).  The raw report is embedded when it is at most 50,000
    bytes (upstream's normalizer is not carried).  ``code_quality.fallow.mcp`` has no effect here.
    """
    ctx = runtime.context
    config = await ctx.gsd_config()
    if not config.get("code_quality.fallow.enabled", False):
        return {"structural_block": ""}
    ws = ctx.workspace
    notes: list[str] = []
    binary = ""
    if await ws.exists("node_modules/.bin/fallow"):
        binary = "node_modules/.bin/fallow"
    else:
        found = await _sh(ws, "command -v fallow")
        binary = found or ""
    if not binary:
        notes += [
            "Error: fallow is enabled but no binary was found.",
            "Install fallow via `npm install -D fallow` or `cargo install fallow`.",
            "WARNING: fallow structural pre-pass failed (not found, exit 127): no binary",
        ]
        for text in notes:
            emit(runtime, "review", stage=STAGE, phase=state.get("phase_number"), message=text)
        return {"structural_block": "", "messages": notes}
    profile = str(config.get("code_quality.fallow.profile", "standard") or "standard")
    max_crap = _FALLOW_CRAP.get(profile, 30)
    scope_args = ""
    if str(config.get("code_quality.fallow.scope", "phase") or "phase") == "phase" and state.get("diff_base"):
        scope_args = f" --changed-since {state['diff_base']}"
    elif str(config.get("code_quality.fallow.scope", "phase") or "phase") == "phase":
        notes.append("NOTE: no phase base commit found; fallow audits the whole repository.")
    out_path = f"{state['phase_dir']}/FALLOW.json"
    result = await ws.run(
        f"{binary} audit --format json --quiet --max-crap {max_crap}{scope_args}", timeout=FALLOW_TIMEOUT
    )
    report: Any = None
    try:
        report = json.loads(result.stdout)
    except json.JSONDecodeError:
        report = None
    if not (isinstance(report, dict) and "verdict" in report):
        kind = (
            "timed out"
            if result.timed_out
            else {2: "usage error", 125: "spawn failure", 126: "not executable", 127: "not found"}.get(
                result.exit_code, "crashed"
            )
        )
        head = "\n".join(result.stderr.splitlines()[:5])
        notes.append(f"WARNING: fallow structural pre-pass failed ({kind}, exit {result.exit_code}): {head}")
        for text in notes:
            emit(runtime, "review", stage=STAGE, phase=state.get("phase_number"), message=text)
        return {"structural_block": "", "messages": notes}
    await ws.write_text(out_path, result.stdout)
    if len(result.stdout.encode("utf-8")) > MAX_FINDINGS_SIZE:
        notes.append(
            f"Warning: skipping structural findings embed ({len(result.stdout.encode('utf-8'))} bytes > "
            f"{MAX_FINDINGS_SIZE} bytes). Re-run with narrower scope/profile if needed."
        )
        block = ""
    else:
        safe = result.stdout.replace("</structural_findings>", "<\\/structural_findings>")
        block = render(
            ctx.prompts, "core/workflows/code-review/structural-findings", {"findings": safe.rstrip("\n")}
        )
    for text in notes:
        emit(runtime, "review", stage=STAGE, phase=state.get("phase_number"), message=text)
    return {"structural_block": block, "messages": notes}


def dispatch_lanes(lanes: Mapping[str, ReviewLane]) -> Callable[[ReviewState], Any]:
    def route(state: ReviewState) -> Any:
        requested = [s for s in (state.get("lanes") or []) if s]
        if not requested:
            return "evidence"
        known = [s for s in dict.fromkeys(requested) if s in lanes]
        if not known or not state.get("diff_base"):
            return "evidence"
        return [Send("lane", {**state, "lane": slug}) for slug in known]

    return route


def _lane_node(lanes: Mapping[str, ReviewLane]) -> Callable[..., Awaitable[dict[str, Any]]]:
    async def lane(state: ReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
        slug = str(state.get("lane"))
        request = LaneRequest(
            slug=slug,
            files=tuple(state.get("review_files") or ()),
            depth=str(state.get("review_depth") or "standard"),
            base_sha=str(state.get("diff_base") or ""),
            phase_dir=str(state["phase_dir"]),
            run_dir=f"{state['phase_dir']}/.review-lane-{slug}",
        )
        try:
            produced = await lanes[slug].review(request, runtime)
        except Exception as error:
            text = f"Warning: external reviewer lane '{slug}' failed ({type(error).__name__}: {error}) — no fallback attempted (SAFE-07)."
            return {"messages": _say(runtime, state, text)}
        return {"lane_reviews": {slug: produced}} if produced else {}

    return lane


async def run_lane(
    state: ReviewState, runtime: Runtime[GSDContext]
) -> dict[str, Any]:  # pragma: no cover - the lane node is built per graph
    """Named by the cuts of the command text; the lane node itself is :func:`_lane_node` (one per compiled graph)."""
    return {}


async def evidence(state: ReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The end of ``dispatch_reviewer_lanes``: the evidence block (or the empty string; both are success)."""
    ctx = runtime.context
    notes: list[str] = []
    requested = [s for s in (state.get("lanes") or []) if s]
    if requested and not state.get("diff_base"):
        notes.append(
            f"Warning: external reviewer lane(s) requested ({' '.join(requested)}) but no diff base could be "
            "resolved (no prior review, no phase-start commit) — skipping external dispatch."
        )
    reviews = {k: v for k, v in (state.get("lane_reviews") or {}).items() if v}
    block = ""
    if reviews:
        line = glue_line(ctx)
        listing = "\n".join(
            line.replace("{{slug}}", slug).replace("{{review_path}}", path) for slug, path in reviews.items()
        )
        block = render(
            ctx.prompts, "core/workflows/code-review/external-evidence", {"evidence_list": listing}
        )
    for text in notes:
        emit(runtime, "review", stage=STAGE, phase=state.get("phase_number"), message=text)
    return {"evidence_block": block, "messages": notes}


def glue_line(ctx: GSDContext) -> str:
    """The form of one evidence line (glue ``review_lane_line``)."""
    from gsd_langgraph.core.capabilities.common import glue

    return glue(ctx.prompts, "review_lane_line")


async def reviewer_contributions(state: Mapping[str, Any], runtime: Runtime[GSDContext]) -> str:
    """The capability review rules addressed to the reviewer: active ``contribution`` hooks with ``into: code-reviewer``.

    Read from the loop point the review step is registered at (``workflow.code_review_point``, else
    ``execute:post``); advisory by construction: any failure leaves the prompt without them.
    """
    ctx = runtime.context
    try:
        config = await ctx.gsd_config()
        point = str(config.workflow.code_review_point or "execute:post")
        if point not in ("execute:post", "execute:wave:post"):
            point = "execute:post"
        hook_input = HookInput(
            point=point,
            stage=STAGE,
            phase=state.get("phase_number"),
            paths={},
            state=dict(state),
            config=config,
        )
        texts: list[str] = []
        from gsd_langgraph.hooks import Contribution

        for hook in ctx.hooks.active(point, config):
            if isinstance(hook, Contribution) and hook.into == "code-reviewer":
                text = hook.text(hook_input) if callable(hook.text) else hook.text
                if text:
                    texts.append(text.replace(f"</{CAPABILITY_RULES_TAG}>", f"<\\/{CAPABILITY_RULES_TAG}>"))
        if not texts:
            return ""
        return f"<{CAPABILITY_RULES_TAG}>\n" + "\n\n".join(texts) + f"\n</{CAPABILITY_RULES_TAG}>"
    except Exception:
        return ""


REVIEWER = AgentSpec(role="core/agents/gsd-code-reviewer", result=None)
FIXER = AgentSpec(role="core/agents/gsd-code-fixer", result=None)


async def spawn_reviewer(state: ReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """``spawn_reviewer``: one run of ``gsd-code-reviewer`` with upstream's prompt; a failure is reported and ends the stage."""
    from gsd_langgraph.core.capabilities.common import run_role

    ctx = runtime.context
    files = state.get("review_files") or []
    values = {
        "files_to_read": "".join(f"- {f}\n" for f in files),
        "structural_findings_block": state.get("structural_block") or "",
        "external_evidence_block": state.get("evidence_block") or "",
        "review_depth": state["review_depth"],
        "phase_dir": state["phase_dir"],
        "review_path": state["review_path"],
        "diff_base": state.get("diff_base") or "",
        "config_files": "".join(f"  - {f}\n" for f in files),
        "reviewer_contributions": await reviewer_contributions(state, runtime),
    }
    task = render(ctx.prompts, "core/workflows/code-review/reviewer", values)
    emit(runtime, "agent", stage=STAGE, phase=state.get("phase_number"), message="Spawning code reviewer")
    result = await run_role(
        REVIEWER, task, runtime, stage=STAGE, phase=state.get("phase_number"), state=state
    )
    fault = describe_failure(result)
    if fault is None:
        return {"review_fault": None}
    text = (
        f"Error: Code review agent failed: {fault}\n\nNo REVIEW.md created. You can retry with "
        f"/gsd:code-review {_phase_arg(state)} or check agent logs."
    )
    return {"review_fault": fault, "stop": "failed", "reason": text, "messages": _say(runtime, state, text)}


def counts_of(reading: ReviewReading) -> dict[str, Any]:
    """The counts of a reading, as the plain dict that the state and the output carry."""
    return ReviewCounts(
        status=reading.status,
        files_reviewed=reading.files_reviewed,
        critical=reading.critical,
        warning=reading.warning,
        info=reading.info,
        total=reading.total,
        necessity=reading.necessity,
    ).model_dump()


async def commit_review(state: ReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """``commit_review``: the lane evidence is removed, REVIEW.md is validated and committed (``commit_docs``)."""
    ws = runtime.context.workspace
    messages: list[str] = []
    for path in (state.get("lane_reviews") or {}).values():
        with contextlib.suppress(Exception):
            await ws.remove(path)
    review_path = state["review_path"]
    text = await read_optional(ws, review_path)
    if text is None:
        messages.append(
            f"Warning: Agent completed but REVIEW.md not found at {review_path}. This may indicate an agent issue."
        )
        messages.append(f"No REVIEW.md to commit. Please retry with /gsd:code-review {_phase_arg(state)}")
        return {"review_ok": False, "messages": [m for t in messages for m in _say(runtime, state, t)]}
    block = frontmatter_text(text)
    if block is None or not re.search(r"status:", block):
        messages.append("Warning: REVIEW.md exists but has invalid or missing frontmatter (no status field).")
        messages.append(
            f"Agent may have produced malformed output. Not committing. Review manually: {review_path}"
        )
        return {"review_ok": False, "messages": [m for t in messages for m in _say(runtime, state, t)]}
    messages.append(f"REVIEW.md created at {review_path}")
    update = await commit_node(
        f"docs({state['padded_phase']}): add code review report",
        [review_path],
        respect_commit_docs=True,
    )(state, runtime)
    return {
        "review_ok": True,
        "findings": counts_of(read_review(text)),
        "messages": [m for t in messages for m in _say(runtime, state, t)],
        **update,
    }


def dispatch_fix(state: Mapping[str, Any]) -> str:
    if state.get("stop"):
        return "finish"
    if not state.get("review_ok"):
        return "finish"
    if state.get("fix_flag"):
        return "fix_init"
    return "disposition" if state.get("disposition") else "present_review"


async def present_review(state: ReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """``present_results`` of a review-only run: the summary is a progress event; the counts are the output."""
    reading = read_review(await read_optional(runtime.context.workspace, state["review_path"]))
    lines = [
        f"Code Review Complete: Phase {state.get('phase_number')} ({state.get('phase_name')})",
        f"Depth: {state.get('review_depth')} ({state.get('depth_provenance')})",
        f"Files Reviewed: {reading.files_reviewed}",
    ]
    if reading.status == "clean":
        lines.append(
            f"✓ No issues found. All {reading.files_reviewed} files pass review at {state.get('review_depth')} depth."
        )
    elif reading.total:
        lines.append("⚠ Issues found. Review the report for details.")
        lines.append(f"Next steps:\n  /gsd:code-review {state.get('phase_number')} --fix  — Auto-fix issues")
    emit(
        runtime,
        "review",
        stage=STAGE,
        phase=state.get("phase_number"),
        message="\n".join(lines),
        counts=counts_of(reading),
    )
    return {"findings": counts_of(reading)}


# -- the fix loop ------------------------------------------------------------------------------
async def fix_init(state: ReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """``check_review_exists`` and ``check_review_status`` of ``code-review-fix.md``: the re-review scope is read from the report."""
    ws = runtime.context.workspace
    phase = _phase_arg(state)
    if not await _review_exists(state, runtime):
        text = f"Error: No REVIEW.md found for Phase {phase}. Run /gsd:code-review {phase} first."
        return {"stop": "invalid", "reason": text, "messages": _say(runtime, state, text)}
    reading = read_review(await read_optional(ws, state["review_path"]))
    status = reading.status or "unknown"
    if status in ("clean", "skipped"):
        text = f"No issues to fix in Phase {phase} REVIEW.md (status: {status})."
        return {
            "stop": status,
            "reason": text,
            "findings": counts_of(reading),
            "messages": _say(runtime, state, text),
        }
    notes = []
    if status == "unknown":
        notes = _say(
            runtime, state, "Warning: Could not parse REVIEW.md status. Proceeding with fix attempt."
        )
    return {
        "reviewed_files": list(reading.files_list),
        "review_depth": reading.depth or state.get("review_depth") or "standard",
        "findings": counts_of(reading),
        "iteration": 1,
        "messages": notes,
    }


def _fix_values(state: Mapping[str, Any]) -> dict[str, object]:
    return {
        "review_path": state["review_path"],
        "phase_dir": state["phase_dir"],
        "padded_phase": state["padded_phase"],
        "fix_scope": state.get("fix_scope", "critical_warning"),
        "fix_report_path": state["fix_report_path"],
        "iteration": state.get("iteration", 1),
    }


async def fix_pass(state: ReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """``spawn_fixer`` (the first pass) and the fixer of the loop: one run of ``gsd-code-fixer`` per node."""
    from gsd_langgraph.core.capabilities.common import run_role

    ctx = runtime.context
    iteration = int(state.get("iteration", 1))
    key = (
        "core/workflows/code-review-fix/fixer"
        if iteration == 1
        else "core/workflows/code-review-fix/fixer-iteration"
    )
    text = (
        f"Applying fixes from {state['review_path']}..."
        if iteration == 1
        else f"Issues remain. Applying fixes for iteration {iteration}..."
    )
    messages = _say(runtime, state, text)
    if iteration == 1:
        messages += _say(runtime, state, f"Fix scope: {state.get('fix_scope')}")
    result = await run_role(
        FIXER,
        render(ctx.prompts, key, _fix_values(state)),
        runtime,
        stage=STAGE,
        phase=state.get("phase_number"),
        state=state,
    )
    fault = describe_failure(result)
    if fault is None:
        return {"fix_fault": None, "messages": messages}
    ws = ctx.workspace
    partial = (
        "Partial success — some fixes may have been committed."
        if await ws.exists(state["fix_report_path"])
        else "No fixes applied."
    )
    padded = state["padded_phase"]
    text = (
        f"Error: Code fix agent failed: {fault}\n{partial}\n"
        f"Some fix commits may already exist in git history — check git log for fix({padded}) commits.\n"
        f"You can retry with /gsd:code-review {_phase_arg(state)} --fix."
    )
    update: dict[str, Any] = {"fix_fault": fault, "messages": [*messages, *_say(runtime, state, text)]}
    if iteration == 1:
        update.update(stop="failed", reason=text)
    else:
        update["no_scope_left"] = False
    return update


def fix_scope_empty(text: str | None) -> bool:
    """``_gsd_fix_scope_empty``: only a ``findings_in_scope`` of exactly 0 in the report's frontmatter proves zero scope."""
    if text is None:
        return False
    block = frontmatter_text(text)
    if block is None:
        return False
    found = re.search(r"^findings_in_scope:[ \t]*([0-9]+)[ \t]*$", block, re.M)
    return found is not None and int(found.group(1)) == 0


async def after_fix(state: ReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """After a fixer pass: the loop's stop conditions (no report, nothing in scope, the cap), else a re-review."""
    ws = runtime.context.workspace
    iteration = int(state.get("iteration", 1))
    report = await read_optional(ws, state["fix_report_path"])
    scope = state.get("fix_scope", "critical_warning")
    if not state.get("auto"):
        return {"loop": "commit"}
    if iteration > 1 and (state.get("fix_fault") or report is None):
        text = f"Warning: Iteration {iteration} fixer failed to produce fix report. Stopping auto-loop."
        return {"loop": "commit", "messages": _say(runtime, state, text)}
    if fix_scope_empty(report):
        text = (
            f"No findings in fix scope ({scope}) — skipping the re-review loop. Out-of-scope findings remain in {state['review_path']}."
            if iteration == 1
            else f"✓ No in-scope findings remain after iteration {iteration} (scope: {scope}). Out-of-scope findings remain in {state['review_path']}."
        )
        return {"no_scope_left": True, "loop": "commit", "messages": _say(runtime, state, text)}
    if iteration >= MAX_FIX_ITERATIONS:
        return {"loop": "commit"}
    return {"loop": "rereview"}


def _loop_router(state: Mapping[str, Any]) -> str:
    if state.get("stop"):
        return "finish"
    return "prepare_rereview" if state.get("loop") == "rereview" else "commit_fix"


async def prepare_rereview(state: ReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The head of a loop iteration: the counter, the banner and the backups of REVIEW.md and REVIEW-FIX.md."""
    ws = runtime.context.workspace
    iteration = int(state.get("iteration", 1)) + 1
    messages = _say(
        runtime,
        state,
        f"--auto: Starting iteration {iteration}/{MAX_FIX_ITERATIONS}\nRe-reviewing phase {_phase_arg(state)} at {state.get('review_depth')} depth...",
    )
    for path in (state["review_path"], state["fix_report_path"]):
        text = await read_optional(ws, path)
        if text is not None:
            with contextlib.suppress(Exception):
                await ws.write_text(f"{path[:-3]}.iter{iteration}.md", text)
    return {"iteration": iteration, "messages": messages}


async def re_review(state: ReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The re-review of the ``--auto`` loop: the reviewer again, with the original file scope persisted in REVIEW.md."""
    from gsd_langgraph.core.capabilities.common import run_role

    ctx = runtime.context
    files = state.get("reviewed_files") or []
    files_config = ("files:\n" + "".join(f"  - {f}\n" for f in files)).rstrip("\n") if files else ""
    values = {
        "review_depth": state.get("review_depth") or "standard",
        "phase_dir": state["phase_dir"],
        "review_path": state["review_path"],
        "files_config": files_config,
    }
    result = await run_role(
        REVIEWER,
        render(ctx.prompts, "core/workflows/code-review-fix/re-reviewer", values),
        runtime,
        stage=STAGE,
        phase=state.get("phase_number"),
        state=state,
    )
    fault = describe_failure(result)
    if fault is not None:
        text = f"Warning: the re-review of iteration {state.get('iteration')} failed ({fault}). Stopping auto-loop."
        return {"review_fault": fault, "messages": _say(runtime, state, text)}
    return {"review_fault": None}


async def after_re_review(state: ReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The review's new status decides: clean ends the loop, anything else goes to another fixer pass."""
    if state.get("review_fault"):
        return {"loop": "commit"}
    reading = read_review(await read_optional(runtime.context.workspace, state["review_path"]))
    if reading.status == "clean":
        text = f"✓ All issues resolved after iteration {state.get('iteration')}."
        return {"loop": "commit", "messages": _say(runtime, state, text)}
    return {"loop": "fix"}


def _after_re_review_router(state: Mapping[str, Any]) -> str:
    return "fix_pass" if state.get("loop") == "fix" else "commit_fix"


async def commit_fix(state: ReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """``commit_fix_report``: once, after all iterations; the converged REVIEW.md rides along in an ``--auto`` run."""
    ws = runtime.context.workspace
    messages: list[str] = []
    iteration = int(state.get("iteration", 1))
    if (
        state.get("auto")
        and not state.get("no_scope_left")
        and iteration >= MAX_FIX_ITERATIONS
        and read_review(await read_optional(ws, state["review_path"])).status != "clean"
    ):
        messages += _say(
            runtime,
            state,
            f"⚠ Reached maximum iterations ({MAX_FIX_ITERATIONS}). Remaining issues documented in REVIEW-FIX.md.",
        )
    path = state["fix_report_path"]
    text = await read_optional(ws, path)
    padded = state["padded_phase"]
    if text is None:
        messages += _say(runtime, state, f"Warning: REVIEW-FIX.md not found at {path}.")
        messages += _say(runtime, state, "Agent may have failed before writing report.")
        messages += _say(runtime, state, f"Check git log for any fix({padded}) commits that were applied.")
        return {"messages": messages}
    block = frontmatter_text(text)
    if block is None or not re.search(r"status:", block):
        messages += _say(
            runtime,
            state,
            "Warning: REVIEW-FIX.md has invalid frontmatter (no status field). Not committing.",
        )
        messages += _say(runtime, state, f"Agent may have produced malformed output. Review manually: {path}")
        return {"messages": messages}
    messages += _say(runtime, state, f"REVIEW-FIX.md created at {path}")
    files = [path]
    if state.get("auto") and await ws.exists(state["review_path"]):
        files.append(state["review_path"])
    update = await commit_node(f"docs({padded}): add code review fix report", files)(state, runtime)
    return {"messages": messages, **update}


async def disposition(state: ReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """``record_disposition``: the ledger, advisory, then committed when ``commit_docs`` holds."""
    ws = runtime.context.workspace
    try:
        outcome = await record_disposition(ws, state.get("phase_dir"), state.get("phase_number"))
    except Exception:
        text = "Code review disposition record skipped (non-blocking)."
        return {"disposition_message": text, "messages": _say(runtime, state, text)}
    messages = [m for line in outcome.message.splitlines() for m in _say(runtime, state, line)]
    update: dict[str, Any] = {}
    if outcome.path and await ws.exists(outcome.path):
        update = await commit_node(
            f"docs({pad_phase_number(state.get('phase_number'))}): record code review disposition",
            [outcome.path],
        )(state, runtime)
    return {"disposition_message": outcome.message, "messages": messages, **update}


async def cleanup_backups(state: ReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """``cleanup_iteration_backups``: only after the ledger has read them, and only on a proven-clean final review."""
    if not state.get("auto"):
        return {}
    ws = runtime.context.workspace
    final = read_review(await read_optional(ws, state["review_path"])).status or "unknown"
    if final != "clean":
        return {
            "messages": _say(
                runtime,
                state,
                f"Iteration backups retained (final review status: {final}) — post-mortem trail.",
            )
        }
    phase_dir = state["phase_dir"]
    for path in await ws.glob(f"{phase_dir}/*"):
        name = posixpath.basename(path)
        if re.search(r"-REVIEW(-FIX)?\.iter[^/]*\.md$", name):
            with contextlib.suppress(Exception):
                await ws.remove(path)
    return {}


async def present_fix(state: ReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """``present_results`` of ``code-review-fix.md``: the fix summary and the next step, as a progress event."""
    ws = runtime.context.workspace
    phase = _phase_arg(state)
    text = await read_optional(ws, state["fix_report_path"])
    block = frontmatter_text(text) if text is not None else None
    if block is None:
        lines = [
            "⚠ No fix report generated",
            "The fixer agent may have failed before completing.",
            f"Check git log for any fix({state['padded_phase']}) commits.",
            f"Retry: /gsd:code-review {phase} --fix",
        ]
        return {"messages": _say(runtime, state, "\n".join(lines))}
    status = _scalar(block, "status")
    in_scope = _scalar(block, "findings_in_scope")
    lines = [
        f"Code Review Fix Complete: Phase {state.get('phase_number')} ({state.get('phase_name')})",
        f"Fix Scope:       {state.get('fix_scope')}",
        f"Findings:        {in_scope}",
        f"Fixed:           {_scalar(block, 'fixed')}",
        f"Skipped:         {_scalar(block, 'skipped')}",
    ]
    if state.get("auto"):
        lines.append(f"Iterations:      {_scalar(block, 'iteration')}")
    lines.append(f"Status:          {status}")
    if in_scope == "0":
        lines.append(
            f"○ No findings were in fix scope ({state.get('fix_scope')}). Out-of-scope findings (Info, and necessity unless --all) remain in {state['review_path']}."
        )
        if state.get("fix_scope") != "all":
            lines.append(
                f"Next step:\n  /gsd:code-review {state.get('phase_number')} --fix --all  — Include them in the fix scope"
            )
    elif status == "all_fixed":
        lines.append(
            f"✓ All issues resolved.\nFull report: {state['fix_report_path']}\nNext step:\n  /gsd:verify-work  — Verify phase completion"
        )
    elif status in ("partial", "none_fixed"):
        lines.append(
            "⚠ Some issues could not be fixed automatically.\n"
            f"Full report: {state['fix_report_path']}\nNext steps:\n  cat {state['fix_report_path']}                     — View fix report\n"
            f"  /gsd:code-review {state.get('phase_number')}           — Re-review code\n  /gsd:verify-work                           — Verify phase completion"
        )
    return {"messages": _say(runtime, state, "\n".join(lines))}


async def finish(state: ReviewState, runtime: Runtime[GSDContext]) -> dict[str, Any]:
    """The output of the stage: its status, the paths, the counts and the fix summary (the fix report's frontmatter)."""
    ws = runtime.context.workspace
    status = state.get("stop")
    reading = None
    if state.get("review_path") and await ws.exists(state["review_path"]):
        reading = read_review(await read_optional(ws, state["review_path"]))
    if status is None:
        if state.get("review_ok") is False:
            status = "failed"
        else:
            status = "clean" if reading is not None and reading.status == "clean" else "findings"
    fix_result: dict[str, Any] | None = None
    if state.get("fix_flag") and state.get("fix_report_path") and status not in ("invalid", "skipped"):
        text = await read_optional(ws, state["fix_report_path"])
        block = frontmatter_text(text) if text is not None else None
        if block is not None:
            fix_result = FixSummary(
                status=_scalar(block, "status"),
                findings_in_scope=_small_count(_scalar(block, "findings_in_scope")),
                fixed=_small_count(_scalar(block, "fixed")),
                skipped=_small_count(_scalar(block, "skipped")),
                iterations=int(state.get("iteration", 1)),
            ).model_dump()
    return {
        "status": status,
        "findings": counts_of(reading) if reading else state.get("findings"),
        "fix_result": fix_result,
    }


check_review_exists = fix_init
"""Upstream's ``check_review_exists`` step of ``code-review-fix.md`` is the first check of :func:`fix_init`."""
check_review_status = fix_init
"""Upstream's ``check_review_status`` step is the second check of :func:`fix_init` (status, depth, the persisted file list)."""
spawn_fixer = fix_pass
"""Upstream's ``spawn_fixer`` step is the first pass of :func:`fix_pass`."""
auto_iteration_loop = after_fix
"""Upstream's ``--auto`` loop is the edges ``after_fix`` -> ``prepare_rereview`` -> ``re_review`` -> ``after_re_review`` -> ``fix_pass``; :func:`after_fix` holds its stop conditions."""
commit_fix_report = commit_fix
"""Upstream's ``commit_fix_report`` step."""
cleanup_iteration_backups = cleanup_backups
"""Upstream's ``cleanup_iteration_backups`` step."""


def build_code_review_graph(
    *,
    lanes: Sequence[ReviewLane] = (),
    checkpointer: Any = None,
    store: Any = None,
    retry_policy: RetryPolicy | None = DEFAULT_CODE_RETRY,
    name: str = "code-review",
) -> Any:
    """The code-review stage as a compiled graph (module docstring).

    ``lanes`` are the reviewer lanes a caller supplies (:class:`ReviewLane`); a run uses the ones
    its input ``lanes`` names.  ``retry_policy`` applies to the deterministic nodes only.  The graph
    inherits the checkpointer of a parent when mounted as a subgraph; pass ``checkpointer`` to run it
    alone.
    """
    lane_map = {lane.slug: lane for lane in lanes}
    builder: StateGraph[Any, Any, Any, Any] = StateGraph(
        ReviewState, context_schema=GSDContext, input_schema=CodeReviewInput, output_schema=CodeReviewOutput
    )
    code_nodes: dict[str, Callable[..., Any]] = {
        "init": review_init,
        "scope": compute_scope,
        "depth": resolve_depth,
        "empty_scope": check_empty_scope,
        "structural_pre_pass": structural_pre_pass,
        "evidence": evidence,
        "commit_review": commit_review,
        "present_review": present_review,
        "fix_init": fix_init,
        "after_fix": after_fix,
        "prepare_rereview": prepare_rereview,
        "after_re_review": after_re_review,
        "commit_fix": commit_fix,
        "disposition": disposition,
        "cleanup": cleanup_backups,
        "present_fix": present_fix,
        "finish": finish,
    }
    for node_name, fn in code_nodes.items():
        builder.add_node(node_name, fn, retry_policy=retry_policy)
    builder.add_node("lane", _lane_node(lane_map), retry_policy=None)
    add_agent_node(builder, "reviewer", spawn_reviewer)
    add_agent_node(builder, "fix_pass", fix_pass)
    add_agent_node(builder, "re_review", re_review)

    builder.add_edge(START, "init")
    builder.add_conditional_edges("init", route_after_stop("scope"), ["scope", "finish"])
    builder.add_edge("scope", "depth")
    builder.add_conditional_edges("depth", route_after_stop("empty_scope"), ["empty_scope", "finish"])
    builder.add_conditional_edges(
        "empty_scope", _after_empty_scope, ["structural_pre_pass", "fix_init", "finish"]
    )
    builder.add_conditional_edges("structural_pre_pass", dispatch_lanes(lane_map), ["lane", "evidence"])
    builder.add_edge("lane", "evidence")
    builder.add_edge("evidence", "reviewer")
    builder.add_conditional_edges("reviewer", route_after_stop("commit_review"), ["commit_review", "finish"])
    builder.add_conditional_edges(
        "commit_review", dispatch_fix, ["fix_init", "disposition", "present_review", "finish"]
    )
    builder.add_edge("present_review", "finish")
    builder.add_conditional_edges("fix_init", route_after_stop("fix_pass"), ["fix_pass", "finish"])
    builder.add_edge("fix_pass", "after_fix")
    builder.add_conditional_edges("after_fix", _loop_router, ["prepare_rereview", "commit_fix", "finish"])
    builder.add_edge("prepare_rereview", "re_review")
    builder.add_edge("re_review", "after_re_review")
    builder.add_conditional_edges("after_re_review", _after_re_review_router, ["fix_pass", "commit_fix"])
    builder.add_edge("commit_fix", "disposition")
    builder.add_edge("disposition", "cleanup")
    builder.add_edge("cleanup", "present_fix")
    builder.add_edge("present_fix", "finish")
    builder.add_edge("finish", END)
    return builder.compile(checkpointer=checkpointer, store=store, name=name)


__all__ = [
    "DEPTHS",
    "LARGE_SCOPE_THRESHOLD",
    "MAX_FIX_ITERATIONS",
    "AgentFailure",
    "AgentReply",
    "CodeReviewFlags",
    "CodeReviewInput",
    "CodeReviewOutput",
    "DepthResolution",
    "DispositionOutcome",
    "FixSummary",
    "LaneRequest",
    "PhaseRef",
    "ReviewCounts",
    "ReviewLane",
    "ReviewReading",
    "build_code_review_graph",
    "frontmatter_text",
    "pad_phase_number",
    "parse_code_review_flags",
    "read_review",
    "record_disposition",
    "report_review_counts",
    "resolve_code_review_depth",
    "summary_key_files",
]
