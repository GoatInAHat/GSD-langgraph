"""Checks the auto loop runs around units (ports of ``auto-post-unit.ts``, ``pre-execution-checks.ts``,
``verification-gate.ts`` and ``post-execution-checks.ts``).

* :func:`verify_unit_artifacts`: after every unit, the unit's expected rows exist and every pending
  gate the unit owns has a verdict; otherwise the unit is dispatched again (at most 3 times, then the
  loop pauses), as upstream's artifact verification does.
* :func:`pre_execution_checks`: after a slice is planned, deterministic checks of its task plans
  (no planning artifacts in task paths, every input exists or is produced by an earlier task,
  verify commands that the gate can run); failures go back to the planner with the findings, at
  most 2 times.
* :func:`verification_gate`: after a task, its verify command and the configured
  ``verification_commands`` run in the workspace; a failure re-dispatches the task with
  ``formatFailureContext`` of the failed checks (``verification_auto_fix``, at most
  ``verification_max_retries``, default 2).
* :func:`post_execution_checks`: relative imports in the files a task produced resolve
  (blocking); a file listed in ``expectedOutput`` that does not exist is a warning.

Not ported: the npm registry lookup of package names (needs the network), the interface-contract
comparison across tasks and the signature-drift heuristics, which depend on upstream's TypeScript
parsers.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from gsd_langgraph.config import PiConfig
from gsd_langgraph.pi.gates import OWNER_UNITS, pending_gates
from gsd_langgraph.pi.literals import lit
from gsd_langgraph.pi.state import PiRows, UnitRequest
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.workspace.protocol import Workspace

MAX_ARTIFACT_RETRIES = 3
MAX_PRE_EXECUTION_RETRIES = 2
DEFAULT_VERIFICATION_RETRIES = 2
_PLANNING = re.compile(
    r"(^|/)(\.gsd|\.planning|\.audits)(/|$)|\b[MS]\d{2,3}-[A-Z-]+\.md$|\bT\d{2}-(PLAN|SUMMARY)\.md$"
)
_DESTRUCTIVE = re.compile(
    r"\brm\s+-rf\s+(/|~|\$HOME)(\s|$)|\bmkfs\b|\bdd\s+if=|:\(\)\s*\{|\bshutdown\b|\breboot\b"
)


@dataclass(frozen=True)
class Finding:
    """One finding of a check: its check name, the task it concerns, the message, and whether it blocks."""

    check: str
    message: str
    task: str = ""
    blocking: bool = True


@dataclass
class CheckReport:
    """The findings of a check run."""

    findings: list[Finding] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """No blocking finding."""
        return not any(f.blocking for f in self.findings)

    def render(self) -> str:
        """The findings as the markdown list sent back to the unit."""
        return "\n".join(
            f"- [{'BLOCKING' if f.blocking else 'warning'}] {f.check}{' ' + f.task if f.task else ''}: {f.message}"
            for f in self.findings
        )


def verify_unit_artifacts(unit: UnitRequest, rows: PiRows) -> list[str]:
    """What a unit was expected to leave and did not (empty when it passed)."""
    mid, sid, tid = unit.milestone or "", unit.slice or "", unit.task or ""
    missing: list[str] = []
    t = unit.unit_type
    if t in ("discuss-milestone", "discuss", "discuss-headless"):
        if not (rows.has_artifact(mid, None, "CONTEXT") or rows.has_artifact(mid, None, "CONTEXT-DRAFT")):
            missing.append(f"{mid} CONTEXT")
        if t in ("discuss", "discuss-headless") and not rows.milestone_slices(mid):
            missing.append(f"{mid} roadmap (gsd_plan_milestone)")
    elif t == "discuss-project" and not rows.has_artifact(None, None, "PROJECT"):
        missing.append("PROJECT")
    elif t == "discuss-requirements" and not rows.has_artifact(None, None, "REQUIREMENTS"):
        missing.append("REQUIREMENTS")
    elif t == "discuss-slice" and not rows.has_artifact(mid, sid, "CONTEXT"):
        missing.append(f"{mid}/{sid} CONTEXT")
    elif t == "research-milestone" and not rows.has_artifact(mid, None, "RESEARCH"):
        missing.append(f"{mid} RESEARCH")
    elif t == "plan-milestone" and not rows.milestone_slices(mid):
        missing.append(f"{mid} slices (gsd_plan_milestone)")
    elif t in ("research-slice", "guided-research-slice"):
        for slice_id in unit.params.get("slices", [sid]):
            if not rows.has_artifact(mid, slice_id, "RESEARCH"):
                missing.append(f"{mid}/{slice_id} RESEARCH")
    elif t in ("plan-slice", "refine-slice"):
        if not rows.slice_tasks(mid, sid):
            missing.append(f"{mid}/{sid} tasks (gsd_plan_slice / gsd_plan_task)")
    elif t == "execute-task":
        task = rows.tasks.get(f"{mid}/{sid}/{tid}")
        if task is None or not task.done:
            missing.append(f"{mid}/{sid}/{tid} completion (gsd_task_complete)")
    elif t == "reactive-execute":
        for task_id in unit.params.get("tasks", []):
            task = rows.tasks.get(f"{mid}/{sid}/{task_id}")
            handed_back = rows.meta.get(f"retry/verification/{mid}/{sid}/{task_id}") is not None
            if (
                (task is None or not task.done)
                and rows.artifact(mid, sid, task_id, "SUMMARY") is None
                and not handed_back
            ):
                missing.append(f"{mid}/{sid}/{task_id} summary")
    elif t == "complete-slice":
        s = rows.slices.get(f"{mid}/{sid}")
        handed_off = any(not x.done for x in rows.slice_tasks(mid, sid)) or bool(
            s and s.replan_history and not s.done
        )
        if s is None or (not s.done and not handed_off):
            missing.append(f"{mid}/{sid} closeout (gsd_slice_complete, gsd_task_reopen or gsd_replan_slice)")
    elif t == "run-uat":
        s = rows.slices.get(f"{mid}/{sid}")
        if s is None or not s.uat_result:
            missing.append(f"{mid}/{sid} UAT result (gsd_uat_result_save)")
    elif t == "reassess-roadmap":
        done = unit.params.get("completed_slice", sid)
        if not rows.counter(f"reassessed:{mid}/{done}") and not rows.counters.get(f"reassessed:{mid}/{done}"):
            missing.append(f"{mid}/{done} ASSESSMENT (gsd_reassess_roadmap)")
    elif t == "replan-slice":
        s = rows.slices.get(f"{mid}/{sid}")
        if s is None or len(s.replan_history) <= int(unit.params.get("replans_before", 0)):
            missing.append(f"{mid}/{sid} replan (gsd_replan_slice)")
    elif t == "replan-task":
        task = rows.tasks.get(f"{mid}/{sid}/{tid}")
        if task is None or task.recovery is not None:
            missing.append(f"{mid}/{sid}/{tid} replacement plan (gsd_replan_task)")
    elif t == "validate-milestone":
        m = rows.milestones.get(mid)
        if m is None or not m.validation:
            missing.append(f"{mid} validation (gsd_validate_milestone)")
    elif t == "complete-milestone":
        m = rows.milestones.get(mid)
        if m is None or not m.closed:
            missing.append(f"{mid} completion (gsd_complete_milestone)")
    elif t == "triage-captures":
        if any(c.status == "pending" for c in rows.captures.values()):
            missing.append("capture classifications (gsd_capture_resolve)")
    elif t == "research-project":
        for dim in ("STACK", "FEATURES", "ARCHITECTURE", "PITFALLS"):
            if not unit.params.get("files", {}).get(dim):
                missing.append(f".gsd/research/{dim}.md")
    owner = "gate-evaluate" if t == "gate-evaluate" else t
    if owner in OWNER_UNITS and mid:
        gate_slice = None if owner == "validate-milestone" else sid
        gate_task = tid if owner == "execute-task" else None
        task = rows.tasks.get(f"{mid}/{sid}/{tid}") if tid else None
        if owner == "execute-task" and (task is None or task.blocker_discovered):
            return missing
        if owner == "complete-slice":
            s = rows.slices.get(f"{mid}/{sid}")
            if s is None or not s.done:
                return missing
        for gate in pending_gates(rows, mid, gate_slice, owner, gate_task):
            missing.append(f"gate {gate.gate_id} verdict")
    return missing


async def pre_execution_checks(rows: PiRows, mid: str, sid: str, workspace: Workspace) -> CheckReport:
    """Deterministic checks of a freshly planned slice's tasks."""
    report = CheckReport()
    produced: set[str] = set()
    for task in rows.slice_tasks(mid, sid):
        for label, values in (
            ("inputs", task.inputs),
            ("files", task.files),
            ("expectedOutput", task.expected_output),
        ):
            for value in values:
                if _PLANNING.search(value.strip()):
                    report.findings.append(
                        Finding(
                            "planning-artifact",
                            f"{label} lists the GSD planning artifact `{value}`; planning artifacts are "
                            "preloaded as context and written by workflow tools, never by tasks",
                            task.id,
                        )
                    )
        for path in task.inputs:
            clean = path.strip().strip("`")
            if not clean or _PLANNING.search(clean) or any(ch in clean for ch in "*?"):
                continue
            if clean in produced or await workspace.exists(clean):
                continue
            later = [
                t.id for t in rows.slice_tasks(mid, sid) if clean in t.expected_output and t.id > task.id
            ]
            message = (
                f"input `{clean}` is produced only by a later task ({', '.join(later)}); reorder the tasks"
                if later
                else f"input `{clean}` does not exist and no earlier task lists it in expectedOutput"
            )
            report.findings.append(Finding("file-path", message, task.id))
        produced.update(p.strip() for p in task.expected_output)
        if _DESTRUCTIVE.search(task.verify):
            report.findings.append(
                Finding("verify-command", f"verify command is destructive: `{task.verify}`", task.id)
            )
        if not task.verify.strip():
            report.findings.append(Finding("verify-command", "verify command is empty", task.id))
    return report


@dataclass(frozen=True)
class CommandOutcome:
    """One command of the verification gate."""

    command: str
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False

    @property
    def failed(self) -> bool:
        """The command exited non-zero or timed out."""
        return self.exit_code != 0 or self.timed_out


async def verification_gate(
    rows: PiRows,
    mid: str,
    sid: str,
    tid: str,
    workspace: Workspace,
    config: PiConfig,
    *,
    timeout: float = 600.0,
) -> list[CommandOutcome]:
    """Run the task's verify command and the configured verification commands; returns every outcome."""
    task = rows.tasks.get(f"{mid}/{sid}/{tid}")
    commands: list[str] = []
    if task is not None and task.verify.strip() and not task.verify.strip().startswith("-"):
        commands.append(task.verify.strip())
    commands.extend(c for c in config.verification_commands if c.strip())
    outcomes = []
    for command in commands:
        result = await workspace.run(command, timeout=timeout)
        outcomes.append(
            CommandOutcome(command, result.exit_code, result.stdout, result.stderr, result.timed_out)
        )
    return outcomes


MAX_FAILURE_OUTPUT_PER_CHECK = 2_000
MAX_FAILURE_CONTEXT_CHARS = 10_000


def format_failure_context(prompts: PromptRegistry, outcomes: Sequence[CommandOutcome]) -> str:
    """``formatFailureContext`` (``verification-gate.ts:473``): each failed check with its stderr, else its stdout."""
    failures = [o for o in outcomes if o.failed]
    if not failures:
        return ""
    blocks: list[str] = []
    for check in failures:
        has_stderr = bool(check.stderr.strip())
        label = lit(prompts, "verification.stderr") if has_stderr else lit(prompts, "verification.stdout")
        output = check.stderr if has_stderr else check.stdout
        if len(output) > MAX_FAILURE_OUTPUT_PER_CHECK:
            output = output[:MAX_FAILURE_OUTPUT_PER_CHECK] + lit(prompts, "verification.output_truncated")
        blocks.append(lit(prompts, "verification.failure", check.command, check.exit_code, label, output))
    body = "\n\n".join(blocks)
    header = lit(prompts, "verification.heading")
    if len(header) + len(body) > MAX_FAILURE_CONTEXT_CHARS:
        body = body[: MAX_FAILURE_CONTEXT_CHARS - len(header)] + lit(
            prompts, "verification.remaining_truncated"
        )
    return header + body


def post_execution_failure_summary(prompts: PromptRegistry, report: CheckReport) -> str:
    """``postExecFailureSummary`` (``auto-verification.ts:1232``): the first blocking post-execution finding."""
    first = next((f for f in report.findings if f.blocking), None)
    return lit(prompts, "verification.post_exec", first.check, first.task, first.message) if first else ""


def pre_execution_retry_context(
    prompts: PromptRegistry, unit_type: str, unit_id: str, report: CheckReport
) -> str:
    """``formatPreExecutionRetryContext`` (``auto-post-unit.ts:279``) over the blocking findings of a failed check run."""
    checks = [f for f in report.findings if f.blocking]
    count = len(checks)
    verdict = lit(
        prompts, "pre_exec.verdict", "fail", count, "" if count == 1 else lit(prompts, "pre_exec.plural")
    )

    def finding(f: Finding) -> str:
        category = f.check.strip() or lit(prompts, "pre_exec.unknown_category")
        target = f.task.strip() or lit(prompts, "pre_exec.unknown_target")
        message = f.message.splitlines()[0].strip() if f.message.strip() else ""
        return lit(
            prompts, "pre_exec.finding", category, target, message or lit(prompts, "pre_exec.no_details")
        )

    findings = (
        "\n".join(lit(prompts, "pre_exec.finding_item", finding(f)) for f in checks)
        if checks
        else lit(prompts, "pre_exec.no_findings")
    )
    return "\n".join(
        [
            lit(prompts, "pre_exec.failed", unit_type, unit_id, verdict),
            lit(prompts, "pre_exec.findings"),
            findings,
        ]
    )


_JS_IMPORT = re.compile(
    r"""(?:import\s[^'"]*?from\s*|import\s*\(\s*|require\s*\(\s*)['"](\.{1,2}/[^'"]+)['"]"""
)
_PY_IMPORT = re.compile(r"^\s*from\s+(\.+)([\w.]*)\s+import\s", re.MULTILINE)


async def post_execution_checks(
    rows: PiRows, mid: str, sid: str, tid: str, workspace: Workspace
) -> CheckReport:
    """Import resolution of the files a task produced (blocking) and missing outputs (warning)."""
    report = CheckReport()
    task = rows.tasks.get(f"{mid}/{sid}/{tid}")
    if task is None:
        return report
    for path in [*task.expected_output, *task.files]:
        clean = path.strip().strip("`")
        if not clean or _PLANNING.search(clean):
            continue
        if not await workspace.exists(clean):
            if clean in task.expected_output:
                report.findings.append(
                    Finding("expected-output", f"`{clean}` was not created", tid, blocking=False)
                )
            continue
        try:
            text = await workspace.read_text(clean)
        except (OSError, UnicodeDecodeError):
            continue
        folder = clean.rsplit("/", 1)[0] if "/" in clean else ""
        for spec in _JS_IMPORT.findall(text):
            target = _join(folder, spec)
            candidates = [
                target,
                *(target + ext for ext in (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".json")),
                *(f"{target}/index{ext}" for ext in (".ts", ".js")),
            ]
            if not any([await workspace.exists(c) for c in candidates]):
                report.findings.append(
                    Finding("import-resolution", f"`{clean}` imports `{spec}`, which does not resolve", tid)
                )
        for dots, module in _PY_IMPORT.findall(text):
            base = folder
            for _ in range(len(dots) - 1):
                base = base.rsplit("/", 1)[0] if "/" in base else ""
            target = _join(base, module.replace(".", "/")) if module else base
            if module and not (
                await workspace.exists(f"{target}.py") or await workspace.exists(f"{target}/__init__.py")
            ):
                report.findings.append(
                    Finding(
                        "import-resolution",
                        f"`{clean}` imports `{dots}{module}`, which does not resolve",
                        tid,
                    )
                )
    return report


def _join(folder: str, rel: str) -> str:
    parts = [p for p in folder.split("/") if p]
    for piece in rel.split("/"):
        if piece in ("", "."):
            continue
        if piece == "..":
            if parts:
                parts.pop()
        else:
            parts.append(piece)
    return "/".join(parts)


__all__ = [
    "DEFAULT_VERIFICATION_RETRIES",
    "MAX_ARTIFACT_RETRIES",
    "MAX_PRE_EXECUTION_RETRIES",
    "CheckReport",
    "CommandOutcome",
    "Finding",
    "format_failure_context",
    "post_execution_checks",
    "post_execution_failure_summary",
    "pre_execution_checks",
    "pre_execution_retry_context",
    "verification_gate",
    "verify_unit_artifacts",
]
