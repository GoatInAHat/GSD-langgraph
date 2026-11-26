"""The TDD review checkpoint: whether each ``type: tdd`` plan of a phase has its RED and GREEN gate commits in order.

Port of upstream ``gate-tdd-review-checkpoint`` (``check tdd-review-checkpoint``, the ``tdd``
capability's ``execute:post`` gate ``tdd.review-checkpoint``).  A plan's commits are the reachable
commits whose subject is ``<type>(<phase>-<plan>):`` (zero-padding tolerant, an optional configured
project code), found in ``git log``; ``test(...)`` is RED, ``feat(...)`` is GREEN, ``refactor(...)``
is REFACTOR.  GREEN counts only when a ``feat`` commit descends from a ``test`` commit (ancestry,
never log position), and when a plan's own GREEN is missing or precedes RED, a GREEN commit of a
plan that depends on it, transitively, supplies it.

The outcome is ``skip`` (no ``type: tdd`` plan), ``pass`` (every plan has RED, GREEN and the order),
``advisory`` with ``block`` true (one or more plans violate the sequence: the workflow makes it
blocking under ``workflow.tdd_mode``) or ``unreadable`` (a plan could not be read).  A git that
cannot answer reads a plan as having no commits; a ``planning.sub_repos`` workspace, whose history
lives in several repositories, is reported ``unreadable`` instead of being reviewed on the wrong one.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from gsd_langgraph.planning.frontmatter import extract_frontmatter, frontmatter_key_has_value
from gsd_langgraph.planning.plans import scan_phase_plans
from gsd_langgraph.planning.tree import PlanningTree
from gsd_langgraph.workspace.protocol import Workspace

GREEN_BEFORE_RED = "green_before_red"
_MAX_COMMITS = 200
_LOG_FORMAT = "--format=%H%x1f%P%x1f%s%x1e"
_PLAN_SUFFIX = re.compile(r"-PLAN(?:\.md)?$", re.I)
_ERE_META = re.compile(r"[.*+?^${}()|\[\]\\]")


class TddPlanRow(BaseModel):
    """One ``type: tdd`` plan: which gate commits it has and whether it passes."""

    plan_id: str
    red: bool
    green: bool
    refactor: bool
    status: Literal["Pass", "FAIL"]
    missing: list[str] = Field(default_factory=list)
    reason: str | None = None
    green_from: list[str] | None = None

    def payload(self) -> dict[str, Any]:
        """The row as upstream's JSON (``planId``, ``greenFrom`` and ``reason`` only when present)."""
        row: dict[str, Any] = {
            "planId": self.plan_id,
            "red": self.red,
            "green": self.green,
            "refactor": self.refactor,
            "status": self.status,
            "missing": self.missing,
        }
        if self.reason:
            row["reason"] = self.reason
        if self.green_from:
            row["greenFrom"] = self.green_from
        return row


class TddReview(BaseModel):
    """The checkpoint's verdict: ``outcome`` (``skip``, ``pass``, ``advisory`` or ``unreadable``) and upstream's payload."""

    outcome: Literal["skip", "pass", "advisory", "unreadable"]
    block: bool = False
    passed: bool = True
    tdd_plans: int = 0
    violations: int = 0
    table: str = ""
    rows: list[TddPlanRow] = Field(default_factory=list)
    unreadable: list[dict[str, str]] = Field(default_factory=list)
    message: str = ""

    def payload(self) -> dict[str, Any]:
        """The data a gate verdict carries (upstream's JSON keys)."""
        data: dict[str, Any] = {
            "block": self.block,
            "passed": self.passed,
            "tddPlans": self.tdd_plans,
            "violations": self.violations,
            "table": self.table,
            "rows": [r.payload() for r in self.rows],
            "message": self.message,
        }
        if self.unreadable:
            data["unreadable"] = self.unreadable
        return data


def _escape_ere(value: str) -> str:
    return _ERE_META.sub(lambda m: "\\" + m.group(0), value)


def _padded(value: str) -> str:
    found = re.match(r"^(\d+)(.*)$", value, re.S)
    if not found:
        return _escape_ere(value)
    return f"0*{_escape_ere(re.sub(r'^0+(?=\d)', '', found.group(1)))}{_escape_ere(found.group(2))}"


def _phase_plan_pattern(plan_id: str) -> str | None:
    dash = plan_id.find("-")
    phase, plan = (plan_id[:dash], plan_id[dash + 1 :]) if dash > 0 else ("", "")
    if re.fullmatch(r"[0-9A-Za-z.]+", phase) and re.fullmatch(r"[0-9A-Za-z.]+", plan):
        return f"{_padded(phase)}-{_padded(plan)}"
    return None


def _qualified(fragment: str, qualifier: str | None = None) -> str:
    group = "" if qualifier is None else f"({_escape_ere(qualifier)}-)?"
    return rf"^[a-z]+\({group}{fragment}\)!?:"


def plan_subject_pattern(plan_id: str, project_code: str | None = None) -> str | None:
    """The anchored subject pattern (POSIX ERE, also valid in Python) of a plan's commits, or ``None`` for an unusable id.

    ``03-01`` matches ``feat(03-01):``, ``test(3-1):`` and ``fix(03-01)!:`` but not ``feat(03-010):``.  An
    id that starts with the configured project code also matches the spelling without it; any other id
    is matched literally.
    """
    if not plan_id or len(plan_id) > 200 or re.search(r"[\s\x00-\x1f\x7f]", plan_id):
        return None
    direct = _phase_plan_pattern(plan_id)
    if direct:
        return _qualified(direct)
    usable = project_code is not None and re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{0,31}", project_code)
    if usable and project_code is not None and plan_id.startswith(f"{project_code}-"):
        stripped = plan_id[len(project_code) + 1 :]
        coded = _phase_plan_pattern(stripped)
        shaped = coded is not None or re.fullmatch(r"\d[0-9A-Za-z.]*(-[0-9A-Za-z.]+){2,}", stripped)
        if not shaped:
            return _qualified(_escape_ere(plan_id))
        return _qualified(coded or _escape_ere(stripped), project_code)
    return _qualified(_escape_ere(plan_id))


async def _git(workspace: Workspace, *args: str) -> tuple[int | None, str]:
    try:
        result = await workspace.run("git " + " ".join(shlex.quote(a) for a in args))
    except Exception:
        return None, ""
    return (None if result.timed_out else result.exit_code), result.stdout


async def commit_is_ancestor(workspace: Workspace, sha: str, of: str) -> bool | None:
    """Whether ``sha`` is an ancestor of ``of`` (``None`` when git could not answer)."""
    if not re.fullmatch(r"[0-9a-fA-F]{4,64}", sha) or not re.fullmatch(r"[0-9a-fA-F]{4,64}", of):
        return None
    code, _ = await _git(workspace, "merge-base", "--is-ancestor", sha, of)
    if code == 0:
        return True
    if code == 1:
        return False
    return None


async def plan_commits(
    workspace: Workspace, plan_id: str, project_code: str | None = None
) -> list[tuple[str, str]]:
    """``(sha, kind)`` of each reachable commit whose subject is ``<kind>(<plan>):``, newest first; empty when git cannot look."""
    pattern = plan_subject_pattern(plan_id, project_code)
    if pattern is None:
        return []
    code, out = await _git(
        workspace,
        "log",
        "HEAD",
        _LOG_FORMAT,
        "-n",
        str(_MAX_COMMITS * 2),
        "--extended-regexp",
        f"--grep={pattern}",
        "--",
        ".",
    )
    if code != 0:
        return []
    anchored = re.compile(pattern)
    commits: list[tuple[str, str]] = []
    for record in out.split("\x1e"):
        parts = record.lstrip("\n").split("\x1f")
        if len(parts) < 3 or not re.fullmatch(r"[0-9a-f]{40}", parts[0]):
            continue
        subject = parts[2]
        if not anchored.search(subject):
            continue
        kind = re.match(r"^([a-z]+)\(", subject)
        if kind:
            commits.append((parts[0], kind.group(1)))
        if len(commits) >= _MAX_COMMITS:
            break
    return commits


def _plan_id(token: str) -> str:
    return _PLAN_SUFFIX.sub("", token.strip())


def _depends_on(content: str) -> list[str]:
    value = extract_frontmatter(content).get("depends_on")
    tokens = (
        [str(v) for v in value]
        if isinstance(value, list)
        else value.split(",")
        if isinstance(value, str)
        else []
    )
    return [i for i in (_plan_id(t) for t in tokens) if i]


def _transitive_dependents(plan_id: str, dependents: dict[str, list[str]]) -> list[str]:
    seen: set[str] = set()
    queue = [plan_id]
    while queue:
        for nxt in dependents.get(queue.pop(0), []):
            if nxt != plan_id and nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return sorted(seen)


def _unreadable(phase: str, tdd_plans: int, sources: list[dict[str, str]]) -> TddReview:
    names = ", ".join(f"{s['source']} ({s['reason']})" for s in sources)
    return TddReview(
        outcome="unreadable",
        passed=False,
        tdd_plans=tdd_plans,
        unreadable=sources,
        message=f"TDD review could not read: {names}. Phase {phase} was not reviewed.",
    )


def _table(phase: str, tdd_plans: int, rows: list[TddPlanRow], violations: int) -> str:
    lines = [
        f"### TDD REVIEW — Phase {phase}",
        "",
        f"TDD Plans: {tdd_plans} | Gate violations: {violations}",
        "",
        "| Plan | RED | GREEN | REFACTOR | Status |",
        "|------|-----|-------|----------|--------|",
    ]
    for r in rows:
        red = " ✓ " if r.red else " ✗ "
        green = "  ✓  " if r.green else "  ✗  "
        refactor = "   ✓    " if r.refactor else "   —    "
        lines.append(f"| {r.plan_id.ljust(4)} | {red} | {green} | {refactor} | {r.status.ljust(6)} |")
    table = "\n".join(lines)
    for r in rows:
        if r.green_from:
            table += f"\n\nPlan {r.plan_id} GREEN is supplied by dependent plan {', '.join(r.green_from)}."
    if violations > 0:
        table += "\n\n⚠ Gate violations are advisory — review before advancing."
        for r in rows:
            if r.status != "FAIL":
                continue
            if r.reason == GREEN_BEFORE_RED:
                table += f"\n  Plan {r.plan_id} GREEN precedes RED: no feat(...) commit descends from a test(...) commit."
            else:
                table += f"\n  Plan {r.plan_id} missing: {', '.join(r.missing)} gate commit(s)."
            table += f"\n  Expected commit pattern: test({r.plan_id}): ... → feat({r.plan_id}): ..."
    return table


async def tdd_review_checkpoint(
    tree: PlanningTree,
    phase: str,
    phase_dir: str | None,
    *,
    project_code: str | None = None,
    sub_repos: Sequence[str] = (),
) -> TddReview:
    """``check tdd-review-checkpoint <phase>`` over ``phase_dir`` (``None`` when the phase has no directory)."""
    if not phase:
        raise ValueError(
            "tdd.review-checkpoint requires a phase argument: check tdd.review-checkpoint <phase>"
        )
    workspace = tree.workspace
    if [s for s in sub_repos if s.strip()]:
        return _unreadable(
            phase, 0, [{"source": "planning.sub_repos", "reason": "sub-repo history is not read"}]
        )

    tdd_plans: list[str] = []
    dependents: dict[str, list[str]] = {}
    unreadable: list[dict[str, str]] = []
    if phase_dir:
        scan = await scan_phase_plans(tree, phase_dir)
        for file in scan.plan_files if scan.readable else []:
            plan_path = f"{phase_dir}/{file}"
            text = await tree.read(plan_path)
            if text is None:
                unreadable.append({"source": plan_path, "reason": "unreadable"})
                continue
            plan_id = _plan_id_of(file)
            if frontmatter_key_has_value(text, "type", "tdd"):
                tdd_plans.append(plan_id)
            for dep in _depends_on(text):
                dependents[dep] = [*dependents.get(dep, []), plan_id]
    if unreadable:
        return _unreadable(phase, len(tdd_plans), unreadable)
    if not tdd_plans:
        return TddReview(
            outcome="skip", message=f"No type:tdd plans found in phase {phase}. TDD review skipped."
        )

    cache: dict[str, list[tuple[str, str]]] = {}

    async def commits_of(plan_id: str) -> list[tuple[str, str]]:
        if plan_id not in cache:
            cache[plan_id] = await plan_commits(workspace, plan_id, project_code)
        return cache[plan_id]

    def of_kind(commits: list[tuple[str, str]], kind: str) -> list[str]:
        return [sha for sha, k in commits if k == kind]

    async def green_follows_red(reds: list[str], greens: list[str]) -> bool | None:
        unanswered = False
        for red in reds:
            for green in greens:
                ancestor = await commit_is_ancestor(workspace, red, green)
                if ancestor is True:
                    return True
                if ancestor is None:
                    unanswered = True
        return None if unanswered else False

    rows: list[TddPlanRow] = []
    for plan_id in tdd_plans:
        commits = await commits_of(plan_id)
        reds = of_kind(commits, "test")
        red = bool(reds)
        refactor = any(k == "refactor" for _, k in commits)

        async def in_order(greens: list[str], reds: list[str] = reds, red: bool = red) -> bool:
            return bool(greens) and (not red or await green_follows_red(reds, greens) is not False)

        own_greens = of_kind(commits, "feat")
        own_ok = await in_order(own_greens)
        dependent_greens: list[tuple[str, list[str]]] = []
        if not own_ok:
            for dep in _transitive_dependents(plan_id, dependents):
                dependent_greens.append((dep, of_kind(await commits_of(dep), "feat")))
        green_from = [dep for dep, greens in dependent_greens if await in_order(greens)]
        green = own_ok or bool(green_from)
        any_green = bool(own_greens) or any(greens for _, greens in dependent_greens)

        missing = [*(["RED"] if not red else []), *(["GREEN"] if not any_green else [])]
        status: Literal["Pass", "FAIL"] = "Pass" if not missing and green else "FAIL"
        reason = GREEN_BEFORE_RED if status == "FAIL" and not missing else None
        rows.append(
            TddPlanRow(
                plan_id=plan_id,
                red=red,
                green=green,
                refactor=refactor,
                status=status,
                missing=missing,
                reason=reason,
                green_from=green_from or None,
            )
        )

    violations = sum(1 for r in rows if r.status == "FAIL")
    table = _table(phase, len(tdd_plans), rows, violations)
    return TddReview(
        outcome="advisory" if violations else "pass",
        block=violations > 0,
        tdd_plans=len(tdd_plans),
        violations=violations,
        table=table,
        rows=rows,
        message=table,
    )


def _plan_id_of(file: str) -> str:
    name = file.rsplit("/", 1)[-1]
    return name[: -len("-PLAN.md")] if name.endswith("-PLAN.md") else name
