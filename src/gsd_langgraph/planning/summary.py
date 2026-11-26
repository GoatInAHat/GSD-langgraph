"""SUMMARY files and the checks the executor and the spot-check run on them.

Port of upstream ``extractOneLinerFromBody``, ``verifySummaryCore``, ``verify artifacts`` and
``verify key-links`` (``src/verify.cts``).  A SUMMARY is a completion record: its frontmatter carries
the plan's provides, tech stack, key files, decisions, ``requirements-completed``, ``duration``,
``completed`` and ``status`` (``complete``, ``halted`` for a designed stop, ``blocked`` for a failure
record that does not count as completion); its body carries ``## Self-Check: PASSED|FAILED``.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from gsd_langgraph.planning.frontmatter import extract_frontmatter, locate_fence, parse_must_haves_block
from gsd_langgraph.planning.tree import PlanningTree

SelfCheck = Literal["passed", "failed", "not_found"]


class SummaryDocument(BaseModel):
    """The frontmatter of a SUMMARY that the flow reads."""

    phase: str | None = None
    plan: str | None = None
    subsystem: str | None = None
    tags: list[str] = Field(default_factory=list)
    provides: list[str] = Field(default_factory=list)
    affects: list[str] = Field(default_factory=list)
    key_files_created: list[str] = Field(default_factory=list)
    key_files_modified: list[str] = Field(default_factory=list)
    key_decisions: list[str] = Field(default_factory=list)
    requirements_completed: list[str] = Field(default_factory=list)
    duration: str | None = None
    completed: str | None = None
    status: str = "complete"
    one_liner: str | None = None
    self_check: SelfCheck = "not_found"
    files_modified: list[str] = Field(default_factory=list)


def _list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value if str(v)]
    if isinstance(value, str):
        inner = value.strip()
        if inner.startswith("[") and inner.endswith("]"):
            inner = inner[1:-1]
        return [p.strip() for p in inner.split(",") if p.strip()]
    return []


def extract_one_liner_from_body(content: str | None) -> str | None:
    """The bold one-liner under a Summary / Overview / Accomplishments heading (#3170); ``None`` rather than the wrong text."""
    if not content:
        return None
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    fence = locate_fence(normalized)
    body = normalized[fence.closing_fence_end :].lstrip("\n") if fence and fence.closed else normalized
    for m in re.finditer(r"^#+\s*([^\n]*)\n+\*\*([^*\n]+)\*\*([^\n]*)", body, re.M):
        if not re.search(r"summary|overview|accomplish", m.group(1), re.I):
            continue
        inner = m.group(2).strip()
        if re.search(r":\s*$", inner):
            prose = m.group(3).strip()
            if prose:
                return prose
        elif inner:
            return inner
    return None


def self_check_status(content: str) -> SelfCheck:
    """``failed`` when the ``## Self-Check`` (or Verification / Quality Check) section reads as a failure, ``passed`` when it reads as a pass."""
    m = re.search(r"##\s*(?:Self[- ]?Check|Verification|Quality Check)", content, re.I)
    if not m:
        return "not_found"
    section = content[m.start() :]
    if re.search(r"(?:fail|✗|❌|incomplete|blocked)", section, re.I):
        return "failed"
    if re.search(r"(?:all\s+)?(?:pass|✓|✅|complete|succeeded)", section, re.I):
        return "passed"
    return "not_found"


def parse_summary(content: str) -> SummaryDocument:
    """Parse a SUMMARY document."""
    fm = extract_frontmatter(content)
    one = fm.get("one-liner")
    key_files = fm.get("key-files") if isinstance(fm.get("key-files"), dict) else {}
    fm_files = fm.get("files_modified")
    return SummaryDocument(
        phase=fm.get("phase") if isinstance(fm.get("phase"), str) else None,
        plan=fm.get("plan") if isinstance(fm.get("plan"), str) else None,
        subsystem=fm.get("subsystem") if isinstance(fm.get("subsystem"), str) else None,
        tags=_list(fm.get("tags")),
        provides=_list(fm.get("provides")),
        affects=_list(fm.get("affects")),
        key_files_created=_list(key_files.get("created")) if isinstance(key_files, dict) else [],
        key_files_modified=_list(key_files.get("modified")) if isinstance(key_files, dict) else [],
        key_decisions=_list(fm.get("key-decisions")),
        requirements_completed=_list(fm.get("requirements-completed")),
        duration=fm.get("duration") if isinstance(fm.get("duration"), str) else None,
        completed=fm.get("completed") if isinstance(fm.get("completed"), str) else None,
        status=(re.sub(r"\s+#.*$", "", str(fm.get("status", "complete"))).strip().lower() or "complete"),
        one_liner=(one if isinstance(one, str) and one else None) or extract_one_liner_from_body(content),
        self_check=self_check_status(content),
        files_modified=_list(fm_files),
    )


def _probable_project_file(candidate: str) -> bool:
    if (
        "/" not in candidate
        or candidate.startswith(("http", "//"))
        or re.match(r"^[a-z][a-z0-9+.-]*://", candidate, re.I)
    ):
        return False
    if re.search(r"[*?]", candidate):
        return False
    first = candidate.split("/")[0]
    if first.find(".") > 0:
        return False
    return not (candidate.startswith("/") or ".." in candidate.split("/"))


_FUTURE = re.compile(
    r"\b(?:will(?:\s+(?:add|create|build|land))?(?:[^.])?|(?:next|later|future)\s+phase|planned?|would\s+(?:be|add|create|build)|to\s+be\s+(?:added|created|built)|eventually|not\s+yet)\b",
    re.I,
)


class SummaryVerification(BaseModel):
    """Outcome of :func:`verify_summary` (``gsd-tools verify summary``)."""

    passed: bool
    summary_exists: bool = True
    files_checked: int = 0
    files_found: int = 0
    files_missing: list[str] = Field(default_factory=list)
    commits_exist: bool = False
    commit_hashes: list[str] = Field(default_factory=list)
    self_check: SelfCheck = "not_found"
    errors: list[str] = Field(default_factory=list)


async def verify_summary(
    tree: PlanningTree, summary_path: str, *, check_file_count: int = 2, check_commits: bool = True
) -> SummaryVerification:
    """Check a SUMMARY against the workspace: files it mentions exist, a commit it cites exists, its self-check does not say FAILED.

    Only the first ``check_file_count`` mentioned files are checked, and a mention that reads as a
    future plan ("will add", "next phase") is skipped.  Commits are checked with ``git cat-file``
    through the workspace when it can run commands.
    """
    content = await tree.read(summary_path)
    if content is None:
        return SummaryVerification(passed=False, summary_exists=False, errors=["SUMMARY.md not found"])
    mentioned: list[str] = []
    for pattern in (
        re.compile(r"`([^`]+\.[a-zA-Z]+)`"),
        re.compile(r"(?:Created|Modified|Added|Updated|Edited):\s*`?([^\s`\[\]]+\.[a-zA-Z]+)`?", re.I),
    ):
        for m in pattern.finditer(content):
            path = m.group(1)
            if not path or not _probable_project_file(path):
                continue
            line_start = content.rfind("\n", 0, m.start()) + 1
            line_end = content.find("\n", m.start())
            line = content[line_start : None if line_end == -1 else line_end]
            if _FUTURE.search(line):
                continue
            if path not in mentioned:
                mentioned.append(path)
    to_check = mentioned[: check_file_count or 2]
    missing = [f for f in to_check if not await tree.exists(f)]
    hashes = re.findall(r"\b[0-9a-f]{7,40}\b", content) if check_commits else []
    commits_exist = False
    for h in hashes[:3]:
        try:
            result = await tree.workspace.run(f"git cat-file -t {h}")
        except Exception:
            break
        if result.exit_code == 0 and result.stdout.strip() == "commit":
            commits_exist = True
            break
    check = self_check_status(content)
    errors: list[str] = []
    if missing:
        errors.append("Missing files: " + ", ".join(missing))
    if not commits_exist and hashes:
        errors.append("Referenced commit hashes not found in git history")
    if check == "failed":
        errors.append("Self-check section indicates failure")
    return SummaryVerification(
        passed=not missing and check != "failed",
        files_checked=len(to_check),
        files_found=len(to_check) - len(missing),
        files_missing=missing,
        commits_exist=commits_exist,
        commit_hashes=hashes[:3],
        self_check=check,
        errors=errors,
    )


# -- must_haves checks -----------------------------------------------------------------------


class ArtifactCheck(BaseModel):
    """One ``must_haves.artifacts`` entry checked."""

    path: str
    exists: bool
    issues: list[str] = Field(default_factory=list)
    passed: bool = False


class ArtifactsVerification(BaseModel):
    """Outcome of :func:`verify_artifacts`."""

    status: Literal["valid", "invalid", "empty", "unreadable"]
    all_passed: bool = False
    passed: int = 0
    total: int = 0
    artifacts: list[ArtifactCheck] = Field(default_factory=list)
    error: str | None = None


async def verify_artifacts(tree: PlanningTree, plan_path: str) -> ArtifactsVerification:
    """Check each ``must_haves.artifacts`` of a plan: exists, ``min_lines``, ``contains``, ``exports``."""
    content = await tree.read(plan_path)
    if content is None:
        return ArtifactsVerification(status="unreadable", error=f"{plan_path} not found")
    artifacts = parse_must_haves_block(content, "artifacts")
    if not artifacts:
        return ArtifactsVerification(status="empty", error="No must_haves.artifacts found in frontmatter")
    results: list[ArtifactCheck] = []
    for art in artifacts:
        if not isinstance(art, dict) or not art.get("path"):
            continue
        path = str(art["path"])
        text = await tree.read(path)
        exists = text is not None or await tree.exists(path)
        check = ArtifactCheck(path=path, exists=exists)
        if text is not None:
            lines = text.count("\n") + 1
            min_lines = art.get("min_lines")
            if min_lines is not None and lines < int(min_lines):
                check.issues.append(f"Only {lines} lines, need {int(min_lines)}")
            if art.get("contains") and str(art["contains"]) not in text:
                check.issues.append(f"Missing pattern: {art['contains']}")
            exports = art.get("exports")
            for exp in exports if isinstance(exports, list) else [exports] if exports else []:
                if str(exp) not in text:
                    check.issues.append(f"Missing export: {exp}")
            check.passed = not check.issues
        elif exists:
            check.issues.append("Not a file: path is a directory")
        else:
            check.issues.append("File not found")
        results.append(check)
    passed = sum(1 for r in results if r.passed)
    ok = bool(results) and passed == len(results)
    return ArtifactsVerification(
        status="valid" if ok else "invalid",
        all_passed=ok,
        passed=passed,
        total=len(results),
        artifacts=results,
    )


class KeyLinkCheck(BaseModel):
    """One ``must_haves.key_links`` entry checked."""

    from_: str | None = Field(default=None, alias="from")
    to: str | None = None
    via: str = ""
    verified: bool = False
    pending: bool = False
    detail: str = ""

    model_config = {"populate_by_name": True}


class KeyLinksVerification(BaseModel):
    """Outcome of :func:`verify_key_links`; ``exit_code`` follows upstream: 0 all verified, 1 a link failed, 66 none declared, 69 plan unreadable."""

    status: Literal["valid", "invalid", "empty", "unreadable"]
    exit_code: int
    all_verified: bool = False
    verified: int = 0
    pending: int = 0
    total: int = 0
    links: list[KeyLinkCheck] = Field(default_factory=list)
    error: str | None = None


async def verify_key_links(tree: PlanningTree, plan_path: str) -> KeyLinksVerification:
    """Check each ``must_haves.key_links`` of a plan (the pre-wave dependency check, ``execute-phase-between-wave-reset``).

    A link whose source file does not exist yet but is declared in ``files_modified`` of a plan of
    the same or a later wave is *pending*, not failed.  Exit status (#5170): 0 verified, 1 a link
    failed, 66 no ``key_links`` declared (nothing to check), 69 the plan is unreadable (could not look,
    never treated as wired).
    """
    content = await tree.read(plan_path)
    if content is None:
        return KeyLinksVerification(status="unreadable", exit_code=69, error=f"{plan_path} not found")
    links = parse_must_haves_block(content, "key_links")
    if not links:
        return KeyLinksVerification(
            status="empty", exit_code=66, error="No must_haves.key_links found in frontmatter"
        )
    fm = extract_frontmatter(content)
    try:
        current_wave = int(str(fm.get("wave", "1")))
    except ValueError:
        current_wave = 1
    phase_dir = plan_path.rsplit("/", 1)[0]
    promised: set[str] | None = None

    async def promised_files() -> set[str]:
        nonlocal promised
        if promised is None:
            promised = set()
            for name in await tree.files(phase_dir):
                if not name.endswith("-PLAN.md"):
                    continue
                text = await tree.read(f"{phase_dir}/{name}") or ""
                pfm = extract_frontmatter(text)
                try:
                    wave = int(str(pfm.get("wave")))
                except ValueError:
                    continue
                if wave < current_wave:
                    continue
                files = pfm.get("files_modified")
                for f in files if isinstance(files, list) else [files] if isinstance(files, str) else []:
                    if isinstance(f, str) and f.strip():
                        promised.add(f.strip())
        return promised

    results: list[KeyLinkCheck] = []
    pending_count = 0
    for link in links:
        if not isinstance(link, dict):
            continue
        check = KeyLinkCheck(
            **{"from": link.get("from"), "to": link.get("to"), "via": str(link.get("via") or "")}
        )
        from_path = link.get("from") if isinstance(link.get("from"), str) else ""
        source = None
        if from_path:
            if from_path.startswith("/") or ".." in from_path.split("/"):
                check.detail = "Source path rejected — resolves outside the project directory"
                results.append(check)
                continue
            source = await tree.read(from_path)
        if not source:
            if from_path and from_path.strip() in await promised_files():
                check.pending = True
                check.detail = (
                    "Source file not yet created — declared in files_modified of a same-or-later-wave plan"
                )
                pending_count += 1
            else:
                check.detail = "Source file not found (from: must be a relative file path; describe components/endpoints in via:)"
        elif link.get("pattern"):
            try:
                pat = re.compile(str(link["pattern"]))
            except re.error:
                check.detail = "Pattern not verified (pattern is not a valid regular expression)"
                results.append(check)
                continue
            if pat.search(source):
                check.verified, check.detail = True, "Pattern found in source"
            else:
                target = None
                to_path = link.get("to") if isinstance(link.get("to"), str) else ""
                if to_path and not to_path.startswith("/") and ".." not in to_path.split("/"):
                    target = await tree.read(to_path)
                if target and pat.search(target):
                    check.verified, check.detail = True, "Pattern found in target"
                else:
                    check.detail = f'Pattern "{link["pattern"]}" not found in source or target'
        elif str(link.get("to") or "") in source:
            check.verified, check.detail = True, "Target referenced in source"
        else:
            check.detail = "Target not referenced in source"
        results.append(check)
    verified = sum(1 for r in results if r.verified)
    hard_failed = sum(1 for r in results if not r.verified and not r.pending)
    ok = bool(results) and hard_failed == 0
    return KeyLinksVerification(
        status="valid" if ok else "invalid",
        exit_code=0 if ok else 1,
        all_verified=ok,
        verified=verified,
        pending=pending_count,
        total=len(results),
        links=results,
    )
