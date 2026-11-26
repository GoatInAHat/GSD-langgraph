"""Prompt builders of the gsd-pi units (port of ``auto-prompts.ts`` and the helpers it calls).

Each builder renders a carried unit prompt (``pi/prompts/<unit>``) with the values upstream's
builder computes for it, block by block and in upstream's order: the inlined context (narrative
artifacts, excerpts, on-demand notes, templates), the overrides, recovery, reopen and rework blocks,
the tool surface and Context Mode guidance, the skill activation and discovery blocks, the gates
block, and the task-count and verification budgets of ``context-budget.ts``.

Every heading and sentence a builder writes is an upstream string literal, carried verbatim in
``prompts/data/pi/builders.toml`` (``prompts/pi-builders.toml`` names its file and line) and rendered
by :func:`gsd_langgraph.pi.literals.lit`; this module writes no text of its own
(``tests/pi/test_prompt_literals.py`` checks that).  The port reads the rows where upstream read its
database, and the workspace where upstream read the disk (``KNOWLEDGE.md``, ``RUNTIME.md``,
``QUEUE.md``).  What is not carried, with the reason, is in ``docs/ADAPTATIONS.md`` under
"gsd-pi prompt assembly": the project classification and codebase snapshot of the research and
planning prompts, the knowledge-graph subgraph, the web-app UAT guidance, the Context Snapshot, the
runtime-harness override of run-uat, the multi-repository registry block, and the forbidden-tool line
of the tool surface.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from gsd_langgraph.config import PiConfig, parse_frontmatter
from gsd_langgraph.pi import paths
from gsd_langgraph.pi.gates import gate_child_prompt, gates_for_turn, pending_gates, render_gates_to_close
from gsd_langgraph.pi.literals import lit
from gsd_langgraph.pi.skills import skill_activation_block, skill_discovery_vars
from gsd_langgraph.pi.state import (
    Checkpoint,
    Decision,
    Override,
    PiRows,
    Requirement,
    Slice,
    Task,
    TaskRecovery,
    UnitRequest,
)
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.skills import SkillCatalog
from gsd_langgraph.workspace.protocol import Workspace

# auto-prompts.ts:107, context-budget.ts:23-35, 65-73
MAX_PREAMBLE_CHARS = 20_000
SUMMARY_RATIO = 0.15
INLINE_CONTEXT_RATIO = 0.40
VERIFICATION_RATIO = 0.10
CHARS_PER_TOKEN = 4
TASK_COUNT_MIN = 2
TASK_COUNT_TIERS = ((500_000, 8), (200_000, 6), (128_000, 5), (0, 3))
SEP = "\n\n---\n\n"

InlineLevel = Literal["minimal", "standard", "full"]


@dataclass(frozen=True)
class Budgets:
    """``computeBudgets`` (``context-budget.ts:124``) for a context window."""

    summary_chars: int
    inline_context_chars: int
    verification_chars: int
    task_count_max: int
    task_count_min: int = TASK_COUNT_MIN


def compute_budgets(context_window: int) -> Budgets:
    """Budgets of a window, four characters per token (upstream's default without a tokenizer)."""
    window = context_window if context_window > 0 else 200_000
    total = window * CHARS_PER_TOKEN
    task_max = next(n for threshold, n in TASK_COUNT_TIERS if window >= threshold)
    return Budgets(
        int(total * SUMMARY_RATIO),
        int(total * INLINE_CONTEXT_RATIO),
        int(total * VERIFICATION_RATIO),
        task_max,
    )


def inline_level(config: PiConfig) -> InlineLevel:
    """``resolveInlineLevel`` (``preferences-models.ts``): budget → minimal, balanced → standard, quality → full."""
    profile = config.token_profile or "balanced"
    if profile == "budget":
        return "minimal"
    if profile in ("quality", "burn-max"):
        return "full"
    return "standard"


def _split_sections(content: str) -> list[str]:
    return [p for p in re.split(r"(?m)^(?=### |-{3,}\s*$)", content) if p]


def truncate_at_section_boundary(content: str, budget: int, prompts: PromptRegistry | None = None) -> str:
    """``truncateAtSectionBoundary`` (``context-budget.ts:169``)."""
    if not content or len(content) <= budget:
        return content
    registry = prompts or PromptRegistry.default()
    sections = _split_sections(content)
    if len(sections) <= 1:
        return content[:budget] + lit(registry, "truncate.one_section")
    used = kept = 0
    for section in sections:
        if used + len(section) > budget and kept > 0:
            break
        used += len(section)
        kept += 1
        if used >= budget:
            break
    dropped = len(sections) - kept
    if dropped == 0:
        return content
    return "".join(sections[:kept]).rstrip() + lit(registry, "truncate.sections", dropped)


def language_directive(language: str | None, prompts: PromptRegistry | None = None) -> str:
    """``renderLanguageDirectiveForPrompt`` (``preferences.ts:1195``)."""
    if not language:
        return ""
    safe = re.sub(r"[\r\n]", " ", language)[:50]
    return lit(prompts or PromptRegistry.default(), "language.directive", safe)


def apply_language_directive(prompt: str, language: str | None, prompts: PromptRegistry | None = None) -> str:
    """``applyLanguageDirectiveToDispatch``: the directive, a blank line, the prompt."""
    directive = language_directive(language, prompts)
    if not directive or prompt.startswith(directive):
        return prompt
    return f"{directive}\n\n{prompt}"


@dataclass
class PromptInputs:
    """What a unit prompt builder reads."""

    rows: PiRows
    unit: UnitRequest
    prompts: PromptRegistry
    config: PiConfig
    workspace: Workspace
    catalog: SkillCatalog = field(default_factory=SkillCatalog)
    context_window: int = 200_000
    structured_questions: bool = True
    working_directory: str = "."
    gsd_tools: tuple[str, ...] = ()
    """The ``gsd_*`` tools the unit is given (its tool surface)."""

    @property
    def mid(self) -> str:
        return self.unit.milestone or ""

    @property
    def sid(self) -> str:
        return self.unit.slice or ""

    @property
    def tid(self) -> str:
        return self.unit.task or ""

    @property
    def level(self) -> InlineLevel:
        return inline_level(self.config)

    def milestone_title(self) -> str:
        m = self.rows.milestones.get(self.mid)
        return m.title if m and m.title else self.mid

    def slice_row(self) -> Slice | None:
        return self.rows.slices.get(f"{self.mid}/{self.sid}")

    def slice_title(self) -> str:
        s = self.slice_row()
        return s.title if s and s.title else self.sid

    def t(self, key: str, *values: object) -> str:
        """The upstream literal ``key`` rendered with ``values``."""
        return lit(self.prompts, key, *values)


# ---------------------------------------------------------------------------------- narrative
@dataclass(frozen=True)
class Narrative:
    """``Narrative`` (``auto-prompts.ts:750``): the text of one artifact (``None`` when not saved) and its path."""

    content: str | None
    rel_path: str


def _artifact_text(rows: PiRows, mid: str | None, sid: str | None, kind: str) -> str | None:
    art = rows.artifact(mid, sid, None, kind)
    return art.content if art else None


def milestone_narrative(rows: PiRows, mid: str, kind: str) -> Narrative:
    """``milestoneNarrative``: ROADMAP and VALIDATION are rendered from the rows; the rest are saved artifacts."""
    from gsd_langgraph.pi.render import render_roadmap, render_validation, roadmap_slices

    rel = paths.milestone_file(mid, kind)
    m = rows.milestones.get(mid)
    if kind == "ROADMAP":
        shown = roadmap_slices(rows, mid)
        return Narrative(
            render_roadmap(m, shown)
            if m and (shown or m.vision.strip())
            else _artifact_text(rows, mid, None, kind),
            rel,
        )
    if kind == "VALIDATION":
        return Narrative(render_validation(m) if m and m.validation else None, rel)
    if kind == "SUMMARY" and m is not None and m.summary:
        from gsd_langgraph.pi.render import render_milestone_summary

        return Narrative(render_milestone_summary(m), rel)
    return Narrative(_artifact_text(rows, mid, None, kind), rel)


def slice_narrative(rows: PiRows, mid: str, sid: str, kind: str) -> Narrative:
    """``sliceNarrative``: PLAN rendered from the rows, SUMMARY only of a done slice, UAT from the slice row."""
    from gsd_langgraph.pi.render import plan_tasks, render_slice_plan, slice_scope_gates

    rel = paths.slice_file(mid, sid, kind)
    s = rows.slices.get(f"{mid}/{sid}")
    if kind == "PLAN":
        tasks = plan_tasks(rows, mid, sid)
        if s is None or not tasks:
            return Narrative(None, rel)
        return Narrative(render_slice_plan(s, tasks, slice_scope_gates(rows, mid, sid)), rel)
    if kind == "SUMMARY":
        return Narrative(s.full_summary_md if s is not None and s.done and s.full_summary_md else None, rel)
    if kind == "UAT":
        return Narrative(
            s.full_uat_md if s is not None and s.full_uat_md else _artifact_text(rows, mid, sid, kind), rel
        )
    return Narrative(_artifact_text(rows, mid, sid, kind), rel)


def _task_plan(rows: PiRows, mid: str, sid: str, tid: str) -> Narrative:
    from gsd_langgraph.pi.render import render_task_plan, task_scope_gates

    task = rows.tasks.get(f"{mid}/{sid}/{tid}")
    rel = paths.task_file(mid, sid, tid, "PLAN")
    if task is None:
        return Narrative(None, rel)
    return Narrative(render_task_plan(task, task_scope_gates(rows, mid, sid, tid)), rel)


@dataclass(frozen=True)
class TaskSummary:
    """``TaskSummaryNarrative``: a done task's SUMMARY and its path."""

    task_id: str
    content: str
    rel_path: str


def done_task_summaries(rows: PiRows, mid: str, sid: str) -> list[TaskSummary]:
    """``doneTaskSummaries``: the SUMMARY narrative of the done tasks of a slice, in id order."""
    return [
        TaskSummary(t.id, t.full_summary_md, paths.task_file(mid, sid, t.id, "SUMMARY"))
        for t in sorted(rows.slice_tasks(mid, sid), key=lambda t: t.id)
        if t.done and t.full_summary_md
    ]


def _task_number(tid: str) -> int:
    digits = re.sub(r"^T", "", tid)
    return int(digits) if digits.isdigit() else 0


def prior_task_summaries(rows: PiRows, mid: str, sid: str, tid: str) -> list[TaskSummary]:
    """``getPriorTaskSummaries``: the done tasks before ``tid``."""
    current = _task_number(tid)
    return [s for s in done_task_summaries(rows, mid, sid) if _task_number(s.task_id) < current]


def inline_narrative(p: PromptRegistry, narrative: Narrative, label: str) -> str:
    """``inlineNarrative``: the block, or the not-found note."""
    return inline_narrative_optional(p, narrative, label) or lit(
        p, "inline.not_found", label, narrative.rel_path
    )


def inline_narrative_optional(p: PromptRegistry, narrative: Narrative, label: str) -> str | None:
    """``inlineNarrativeOptional``."""
    if not narrative.content:
        return None
    return lit(p, "inline.block", label, narrative.rel_path, narrative.content.strip())


def inline_content_smart(
    p: PromptRegistry, content: str, rel: str, label: str, query: str | None, threshold: int = 3000
) -> str:
    """``inlineContentSmart``: whole when small or without a query, else cut at a section boundary."""
    if len(content) <= threshold or not query:
        return lit(p, "inline.block", label, rel, content.strip())
    return lit(p, "inline.smart_truncated", label, rel, truncate_at_section_boundary(content, threshold, p))


def template(prompts: PromptRegistry, name: str, label: str) -> str:
    """``inlineTemplate`` (``prompt-loader.ts:260``): the template, then its labelled footer."""
    content = prompts.text(f"pi/templates/{name}").strip()
    return lit(prompts, "inline.template", content, label, name)


def compact_template(
    prompts: PromptRegistry, name: Literal["plan", "task-summary", "slice-summary"], label: str
) -> str:
    """``inlineCompactTemplate`` (``auto-prompts.ts:893``): the minimal-level template."""
    key = {
        "plan": "compact.plan",
        "task-summary": "compact.task_summary",
        "slice-summary": "compact.slice_summary",
    }[name]
    return lit(prompts, "compact.footer", lit(prompts, key), label, name)


async def _read_optional(ws: Workspace, path: str) -> str | None:
    try:
        if await ws.exists(path):
            return await ws.read_text(path)
    except OSError:
        return None
    return None


# ---------------------------------------------------------------------------------- summaries
@dataclass(frozen=True)
class Summary:
    """``parseSummary`` (``files.ts:281``): the fields the excerpt and carry-forward builders read."""

    frontmatter: Mapping[str, Any]
    title: str
    one_liner: str
    deviations: str
    follow_ups: str
    known_limitations: str

    def list(self, key: str) -> list[str]:
        value = self.frontmatter.get(key)
        if isinstance(value, list):
            return [str(v) for v in value]
        return [str(value)] if isinstance(value, str) and value else []

    def text(self, key: str, default: str = "") -> str:
        value = self.frontmatter.get(key)
        return str(value) if value not in (None, "") else default

    @property
    def blocker(self) -> bool:
        value = self.frontmatter.get("blocker_discovered")
        return value is True or value == "true"


def extract_section(body: str, heading: str, level: int = 2) -> str | None:
    """``extractSection`` (``files.ts:98``)."""
    prefix = "#" * level + " "
    match = re.search(rf"^{re.escape(prefix)}{re.escape(heading)}\s*$", body, re.MULTILINE)
    if not match:
        return None
    rest = body[match.end() :]
    nxt = re.search(rf"^#{{1,{level}}} ", rest, re.MULTILINE)
    return rest[: nxt.start() if nxt else len(rest)].strip()


def extract_markdown_section(content: str, heading: str) -> str | None:
    """``extractMarkdownSection`` (``auto-prompts.ts:1565``)."""
    match = re.search(rf"^## {re.escape(heading)}\s*$", content, re.MULTILINE)
    if not match:
        return None
    rest = content[match.end() :]
    nxt = re.search(r"^##\s+", rest, re.MULTILINE)
    return rest[: nxt.start() if nxt else len(rest)].strip()


def parse_summary(content: str) -> Summary:
    """``parseSummary``: frontmatter, the ``# `` title, the bold one-liner and three sections."""
    try:
        meta, body = parse_frontmatter(content)
    except Exception:  # an unparseable frontmatter reads as none, as upstream's parser yields empty fields
        meta, body = {}, content
    lines = body.split("\n")
    h1 = next((ln for ln in lines if ln.startswith("# ")), None)
    title = h1[2:].strip() if h1 else ""
    one_liner = ""
    start = lines.index(h1) + 1 if h1 is not None else 0
    for raw in lines[start:]:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("**") and line.endswith("**") and len(line) >= 4:
            one_liner = line[2:-2]
        break
    return Summary(
        dict(meta or {}),
        title,
        one_liner,
        extract_section(body, "Deviations") or "",
        extract_section(body, "Follow-ups") or "",
        extract_section(body, "Known Limitations") or "",
    )


def _normalize_verdict(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    verdict = value.strip().lower()
    return "pass" if verdict == "passed" else verdict


def _case_insensitive(data: Mapping[str, Any], key: str) -> Any:
    return next((v for k, v in data.items() if str(k).lower() == key), None)


def extract_verdict(content: str) -> str | None:
    """``extractVerdict`` (``verdict-parser.ts:72``): the frontmatter verdict, else ``**Verdict:** X`` in the body."""
    if content.startswith("---"):
        try:
            meta, _ = parse_frontmatter(content)
        except Exception:  # unparseable frontmatter has no verdict, as upstream's parser returns none
            return None
        data = dict(meta or {})
        top = _normalize_verdict(_case_insensitive(data, "verdict"))
        if top:
            return top
        outcome = _case_insensitive(data, "outcome")
        return (
            _normalize_verdict(_case_insensitive(outcome, "verdict"))
            if isinstance(outcome, Mapping)
            else None
        )
    match = re.search(r"\*\*Verdict:?\*\*\s*(?:✅\s*)?(\w[\w-]*)", content, re.IGNORECASE)
    return _normalize_verdict(match.group(1)) if match else None


def _one_line(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _cap(p: PromptRegistry, key: str, body: str, cap: int, rel: str) -> str:
    trimmed = body.strip()
    return trimmed if len(trimmed) <= cap else lit(p, key, trimmed[:cap], rel)


def _cap_malformed(p: PromptRegistry, content: str, rel: str) -> str:
    """``capMalformedSummary``."""
    trimmed = content.strip()
    return trimmed if len(trimmed) <= 1500 else lit(p, "malformed.truncated", trimmed[:1500].rstrip(), rel)


def slice_summary_excerpt(p: PromptRegistry, content: str | None, rel: str, sid: str) -> str:
    """``buildSliceSummaryExcerpt`` (``auto-prompts.ts:1074``)."""
    header = lit(p, "summary_excerpt.header", sid, rel)
    if not content:
        return lit(p, "summary_excerpt.not_found", header)
    s = parse_summary(content)
    if not s.text("id"):
        return lit(p, "summary_excerpt.full", sid, rel, content.strip())
    lines = [header, ""]
    if s.title:
        lines.append(lit(p, "summary_excerpt.title", s.title))
    if s.one_liner:
        lines.append(lit(p, "summary_excerpt.one_liner", s.one_liner))
    lines.append(lit(p, "summary_excerpt.verification", s.text("verification_result", "untested")))
    blockers = (
        lit(p, "summary_excerpt.blocker_recorded") if s.blocker else lit(p, "summary_excerpt.blocker_none")
    )
    lines.append(lit(p, "summary_excerpt.blockers", blockers))
    if s.text("duration"):
        lines.append(lit(p, "summary_excerpt.duration", s.text("duration")))
    for key, field_name in (
        ("summary_excerpt.provides", "provides"),
        ("summary_excerpt.affects", "affects"),
        ("summary_excerpt.key_decisions", "key_decisions"),
        ("summary_excerpt.patterns", "patterns_established"),
    ):
        if s.list(field_name):
            lines.append(lit(p, key, "; ".join(s.list(field_name))))
    key_files = s.list("key_files")
    if key_files:
        files = key_files[:8]
        more = (
            lit(p, "summary_excerpt.more", len(key_files) - len(files)) if len(key_files) > len(files) else ""
        )
        lines.append(lit(p, "summary_excerpt.key_files", ", ".join(files), more))
    for key, body in (
        ("summary_excerpt.deviations", s.deviations),
        ("summary_excerpt.known_limitations", s.known_limitations),
        ("summary_excerpt.follow_ups", s.follow_ups),
    ):
        if body.strip():
            lines += ["", lit(p, key), _cap(p, "summary_excerpt.section_truncated", body, 800, rel)]
    lines += ["", lit(p, "summary_excerpt.on_demand", rel)]
    return "\n".join(lines)


def slice_assessment_excerpt(p: PromptRegistry, content: str | None, rel: str, sid: str) -> str | None:
    """``buildSliceAssessmentExcerpt`` (``auto-prompts.ts:1138``)."""
    if not content:
        return None
    verdict = extract_verdict(content)
    edge_cases = extract_markdown_section(content, "Edge Cases")
    checks = re.search(r"\b(\d+\s*/\s*\d+)\s+checks?\s+passed\b", content, re.IGNORECASE)
    lines = [lit(p, "assessment_excerpt.heading", sid), lit(p, "assessment_excerpt.source", rel), ""]
    if verdict:
        lines.append(lit(p, "assessment_excerpt.verdict", verdict.upper()))
    if checks:
        lines.append(lit(p, "assessment_excerpt.checks", checks.group(1)))
    if edge_cases and edge_cases.strip():
        lines += [
            "",
            lit(p, "assessment_excerpt.edge_cases"),
            _cap(p, "assessment_excerpt.truncated", edge_cases, 600, rel),
        ]
    lines += ["", lit(p, "assessment_excerpt.on_demand", rel)]
    return "\n".join(lines)


def task_summary_excerpt(
    p: PromptRegistry, content: str | None, rel: str, tid: str, *, blocker: bool = False
) -> str:
    """``buildTaskSummaryExcerpt`` (``auto-prompts.ts:1166``)."""
    label = lit(p, "task_excerpt.blocker_label") if blocker else lit(p, "task_excerpt.label")
    header = lit(p, "task_excerpt.header", label, tid, rel)
    if not content:
        return lit(p, "task_excerpt.not_found", header)
    s = parse_summary(content)
    if not s.text("id"):
        return lit(p, "task_excerpt.malformed", label, tid, rel, _cap_malformed(p, content, rel))
    lines = [header, ""]
    if s.title:
        lines.append(lit(p, "task_excerpt.title", s.title))
    if s.one_liner:
        lines.append(lit(p, "task_excerpt.one_liner", s.one_liner))
    lines.append(lit(p, "task_excerpt.verification", s.text("verification_result", "untested")))
    answer = lit(p, "task_excerpt.blocker_yes") if s.blocker else lit(p, "task_excerpt.blocker_no")
    lines.append(lit(p, "task_excerpt.blocker", answer))
    for key, field_name in (
        ("task_excerpt.provides", "provides"),
        ("task_excerpt.key_decisions", "key_decisions"),
        ("task_excerpt.patterns", "patterns_established"),
    ):
        if s.list(field_name):
            lines.append(lit(p, key, "; ".join(s.list(field_name)[:4])))
    key_files = s.list("key_files")
    if key_files:
        files = key_files[:6]
        more = lit(p, "task_excerpt.more", len(key_files) - len(files)) if len(key_files) > len(files) else ""
        lines.append(lit(p, "task_excerpt.key_files", ", ".join(files), more))
    for key, body in (
        ("task_excerpt.verification_heading", extract_markdown_section(content, "Verification")),
        ("task_excerpt.diagnostics_heading", extract_markdown_section(content, "Diagnostics")),
        ("task_excerpt.deviations_heading", s.deviations),
        ("task_excerpt.known_issues_heading", extract_markdown_section(content, "Known Issues")),
    ):
        if body and body.strip():
            lines += ["", lit(p, key), _cap(p, "task_excerpt.section_truncated", body, 500, rel)]
    lines += ["", lit(p, "task_excerpt.on_demand", rel)]
    return "\n".join(lines)


def carry_forward_section(summaries: Sequence[TaskSummary], prompts: PromptRegistry | None = None) -> str:
    """``buildCarryForwardSection`` (``auto-prompts.ts:1591``)."""
    p = prompts or PromptRegistry.default()
    if not summaries:
        return "\n".join([lit(p, "carry.heading"), lit(p, "carry.none")])
    items = []
    for summary in summaries:
        s = parse_summary(summary.content)
        parts = [s.title or summary.rel_path]
        if s.one_liner:
            parts.append(s.one_liner)
        for key, field_name in (
            ("carry.provides", "provides"),
            ("carry.decisions", "key_decisions"),
            ("carry.patterns", "patterns_established"),
        ):
            joined = "; ".join(s.list(field_name)[:2])
            if joined:
                parts.append(lit(p, key, joined))
        key_files = "; ".join(s.list("key_files")[:3])
        if key_files:
            parts.append(lit(p, "carry.key_files", key_files))
        diagnostics = extract_markdown_section(summary.content, "Diagnostics")
        if diagnostics:
            parts.append(lit(p, "carry.diagnostics", _one_line(diagnostics)))
        items.append(lit(p, "carry.item", summary.rel_path, " | ".join(parts)))
    return "\n".join([lit(p, "carry.heading"), *items])


def slice_execution_excerpt(content: str | None, rel: str, prompts: PromptRegistry | None = None) -> str:
    """``extractSliceExecutionExcerpt`` (``auto-prompts.ts:1618``)."""
    p = prompts or PromptRegistry.default()
    if not content:
        return "\n".join([lit(p, "slice_excerpt.heading"), lit(p, "slice_excerpt.not_found", rel)])
    lines = content.split("\n")
    parts = [lit(p, "slice_excerpt.heading"), lit(p, "slice_excerpt.source", rel)]
    for prefix in ("**Goal:**", "**Demo:**"):
        line = next((ln.strip() for ln in lines if ln.startswith(prefix)), None)
        if line:
            parts.append(line)
    verification = extract_markdown_section(content, "Verification")
    if verification:
        parts += ["", lit(p, "slice_excerpt.verification"), verification.strip()]
    observability = extract_markdown_section(content, "Observability / Diagnostics")
    if observability:
        parts += ["", lit(p, "slice_excerpt.observability"), observability.strip()]
    return "\n".join(parts)


# ---------------------------------------------------------------------------------- decisions, requirements
def _decision_fields(d: Decision) -> list[str]:
    return [
        d.id,
        d.when_context,
        d.scope,
        d.decision,
        d.choice,
        d.rationale,
        d.revisable,
        d.made_by or "agent",
    ]


def format_decisions(p: PromptRegistry, decisions: Sequence[Decision], level: InlineLevel) -> str:
    """``formatDecisionsForPrompt`` (full level) or ``formatDecisionsCompact`` (``structured-data-formatter.ts``)."""
    if level == "full":
        if not decisions:
            return ""
        rows = [lit(p, "fmt.decision_row", *_decision_fields(d)) for d in decisions]
        return "\n".join([lit(p, "fmt.decisions_header"), lit(p, "fmt.decisions_separator"), *rows])
    if not decisions:
        return lit(p, "fmt.decisions_compact_none")
    return lit(
        p,
        "fmt.decisions_compact",
        lit(p, "fmt.decisions_compact_header"),
        "\n".join(" | ".join(_decision_fields(d)) for d in decisions),
    )


def _req_class(r: Requirement) -> str:
    return r.cls


def format_requirements(p: PromptRegistry, requirements: Sequence[Requirement], *, compact: bool) -> str:
    """``formatRequirementsForPrompt`` or ``formatRequirementsCompact``."""
    if compact:
        if not requirements:
            return lit(p, "fmt.requirements_compact_none")
        blocks = [
            "\n".join(
                [
                    lit(p, "fmt.requirement_compact_head", r.id, _req_class(r), r.status, r.primary_owner),
                    lit(p, "fmt.requirement_compact_description", r.description),
                    lit(p, "fmt.requirement_compact_why", r.why),
                    lit(p, "fmt.requirement_compact_validate", r.validation),
                ]
            )
            for r in requirements
        ]
        return lit(
            p, "fmt.requirements_compact", lit(p, "fmt.requirements_compact_header"), "\n\n".join(blocks)
        )
    out = []
    for r in requirements:
        lines = [
            lit(p, "fmt.requirement_heading", r.id, r.description),
            "",
            lit(p, "fmt.requirement_class", _req_class(r)),
            lit(p, "fmt.requirement_status", r.status),
            lit(p, "fmt.requirement_why", r.why),
            lit(p, "fmt.requirement_source", r.source),
            lit(p, "fmt.requirement_owner", r.primary_owner),
        ]
        if r.supporting_slices:
            lines.append(lit(p, "fmt.requirement_supporting", r.supporting_slices))
        lines.append(lit(p, "fmt.requirement_validation", r.validation))
        if r.notes:
            lines.append(lit(p, "fmt.requirement_notes", r.notes))
        out.append("\n".join(lines))
    return "\n\n".join(out)


def _active_decisions(rows: PiRows) -> list[Decision]:
    return [d for d in rows.decisions.values() if not d.superseded_by]


def query_decisions(rows: PiRows, mid: str | None = None, scope: str | None = None) -> list[Decision]:
    """``queryDecisionsFromMemories``: milestone by ``when_context`` (or project-wide), scope by equality."""
    out = []
    for d in _active_decisions(rows):
        if mid and not (mid in d.when_context or not d.when_context.strip()):
            continue
        if scope and d.scope != scope:
            continue
        out.append(d)
    return out


def inline_decisions(
    p: PromptRegistry, rows: PiRows, mid: str | None, scope: str | None, level: InlineLevel
) -> str | None:
    """``inlineDecisionsFromDb``: scoped, then milestone-wide when the scope finds none; ``None`` when empty."""
    decisions = query_decisions(rows, mid, scope)
    if not decisions and scope:
        decisions = query_decisions(rows, mid)
    if not decisions:
        return None
    return lit(p, "db.decisions", format_decisions(p, decisions, level))


def _owned(r: Requirement, pattern: str) -> bool:
    return pattern in r.primary_owner or pattern in r.supporting_slices


def query_requirements(
    rows: PiRows, mid: str | None = None, sid: str | None = None, status: str | None = None
) -> list[Requirement]:
    """``queryRequirements`` (``context-store.ts:270``)."""
    out = []
    for r in sorted(rows.requirements.values(), key=lambda r: r.id):
        if getattr(r, "superseded_by", None):
            continue
        if mid and sid and not _owned(r, f"{mid}/{sid}"):
            continue
        if sid and not mid and not _owned(r, sid):
            continue
        if mid and not sid and not _owned(r, mid):
            continue
        if status and r.status != status:
            continue
        out.append(r)
    return out


def inline_requirements(
    p: PromptRegistry, rows: PiRows, mid: str | None, sid: str | None, level: InlineLevel
) -> str | None:
    """``inlineRequirementsFromDb``: slice-scoped, then milestone, then every active requirement."""
    requirements = query_requirements(rows, mid, sid)
    broadened = False
    if not requirements and sid:
        requirements = query_requirements(rows, mid)
        broadened = True
    if not requirements and mid:
        requirements = query_requirements(rows, status="active")
        broadened = True
    if not requirements:
        return None
    compact = level != "full" or not sid or broadened
    return lit(p, "db.requirements", format_requirements(p, requirements, compact=compact))


def inline_project(p: PromptRegistry, rows: PiRows) -> str | None:
    """``inlineProjectFromDb``."""
    content = _artifact_text(rows, None, None, "PROJECT")
    return lit(p, "db.project", content) if content else None


def on_demand_project(p: PromptRegistry, reason: str) -> str:
    """``onDemandProjectBlock``."""
    return "\n".join(
        [
            lit(p, "ondemand.project.heading"),
            "",
            lit(p, "ondemand.project.text", paths.root_file("PROJECT"), reason),
        ]
    )


def on_demand_decisions(p: PromptRegistry, reason: str) -> str:
    """``onDemandDecisionsBlock``."""
    return "\n".join(
        [
            lit(p, "ondemand.decisions.heading"),
            "",
            lit(p, "ondemand.decisions.text", paths.root_file("DECISIONS"), reason),
        ]
    )


def on_demand_milestone_context(p: PromptRegistry, rel: str, reason: str) -> str:
    """``onDemandMilestoneContextBlock``."""
    return "\n".join(
        [
            lit(p, "ondemand.milestone_context.heading"),
            "",
            lit(p, "ondemand.milestone_context.text", rel, reason),
        ]
    )


# slice-scope.ts
STOPWORDS = frozenset({"of", "the", "and", "a", "for", "+", "-", "to", "in", "on", "with", "is", "as", "by"})
_GENERIC_WORDS = frozenset(
    {
        "setup", "integration", "implementation", "testing", "test", "tests", "config", "configuration", "init",
        "initial", "basic", "core", "main", "primary", "final", "complete", "finish", "end", "start", "begin",
        "first", "last", "update", "updates", "fix", "fixes", "add", "adds", "remove", "removes", "create",
        "creates", "build", "builds", "deploy", "deployment", "refactor", "refactoring", "cleanup", "polish",
        "review", "hardening", "validation", "verification", "optimization", "improvement", "enhancement",
        "infrastructure",
    }
)  # fmt: skip
_UNIT_ID = re.compile(r"^[msTt]\d+$|^[mst]\d{2,}$", re.IGNORECASE)


def derive_slice_scope(title: str) -> str | None:
    """``deriveSliceScope`` (``slice-scope.ts:24``): the first distinctive word of a slice title."""
    for raw in re.split(r"[\s&+,;:|/\\()-]+", title):
        word = re.sub(r"[^a-z0-9]", "", raw.lower())
        if len(word) < 3 or word in STOPWORDS or word in _GENERIC_WORDS or _UNIT_ID.match(word):
            continue
        return word
    return None


def extract_keywords(title: str) -> list[str]:
    """``extractKeywords`` (``auto-prompts.ts:1455``)."""
    words = [re.sub(r"[^a-z0-9]", "", w.lower()) for w in title.split()]
    return [w for w in words if w and w not in STOPWORDS]


def _all_sections(body: str, level: int) -> list[tuple[str, str]]:
    prefix = "#" * level + " "
    matches = list(re.finditer(rf"^{re.escape(prefix)}(.+)$", body, re.MULTILINE))
    out = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        out.append((m.group(1).strip(), body[m.end() : end].strip()))
    return out


def query_knowledge(content: str, keywords: Sequence[str]) -> str:
    """``queryKnowledge`` (``context-store.ts:444``): the H3 (else H2) sections a keyword matches."""
    if not content or not keywords:
        return ""
    sections = _all_sections(content, 3)
    prefix = "###"
    if not sections:
        sections, prefix = _all_sections(content, 2), "##"
    wanted = list(dict.fromkeys(k.strip().lower() for k in keywords if k.strip()))
    if not sections or not wanted:
        return ""
    out = []
    for header, body in sections:
        first = re.split(r"\n\s*\n|\n#", body)[0] if body else ""
        if any(k in header.lower() or k in first.lower() for k in wanted):
            out.append(f"{prefix} {header}\n\n{body}")
    return "\n\n".join(out)


async def _knowledge(ws: Workspace) -> str:
    return (await _read_optional(ws, paths.root_file("KNOWLEDGE"))) or ""


async def knowledge_scoped(inp: PromptInputs, keywords: Sequence[str]) -> str | None:
    """``inlineKnowledgeScoped``."""
    scoped = query_knowledge(await _knowledge(inp.workspace), keywords)
    return inp.t("knowledge.scoped", paths.root_file("KNOWLEDGE"), scoped.strip()) if scoped else None


async def knowledge_budgeted(
    inp: PromptInputs, keywords: Sequence[str], max_chars: int = 12_000
) -> str | None:
    """``inlineKnowledgeBudgeted`` (12 000 characters by default)."""
    scoped = query_knowledge(await _knowledge(inp.workspace), keywords)
    if not scoped:
        return None
    trimmed = scoped.strip()
    text = (
        trimmed
        if len(trimmed) <= max_chars
        else inp.t("knowledge.truncated", trimmed[:max_chars], len(trimmed) - max_chars)
    )
    return inp.t("knowledge.budgeted", paths.root_file("KNOWLEDGE"), text)


def format_roadmap_excerpt(p: PromptRegistry, roadmap: str, sid: str, rel: str) -> str:
    """``formatRoadmapExcerpt`` (``context-store.ts:510``): header, the predecessor and the slice's table row."""
    if not roadmap or not sid:
        return ""
    lines = roadmap.split("\n")
    header = next(
        (i for i, ln in enumerate(lines) if re.match(r"^\s*\|\s*ID\s*\|\s*Slice\s*\|", ln, re.IGNORECASE)), -1
    )
    if header < 0 or header + 1 >= len(lines) or not re.match(r"^\s*\|[\s:\-|]+\|", lines[header + 1]):
        return ""
    rows: list[tuple[str, str, str]] = []
    for line in lines[header + 2 :]:
        if not line or not line.strip().startswith("|"):
            break
        cells = [c.strip() for c in line.split("|")]
        if len(cells) < 5:
            continue
        rows.append((line, cells[1], cells[4]))
    target = next((r for r in rows if r[1] == sid), None)
    if target is None:
        return ""
    out = [lines[header], lines[header + 1]]
    depends = target[2]
    if depends and depends not in ("—", "-"):
        dep = re.search(r"S\d+", depends)
        pred = next((r for r in rows if dep and r[1] == dep.group(0)), None)
        if pred is not None:
            out.append(pred[0])
    out += [target[0], "", lit(p, "roadmap.see_full", rel)]
    return "\n".join(out)


def roadmap_excerpt(inp: PromptInputs) -> str | None:
    """``inlineRoadmapExcerpt``."""
    roadmap = milestone_narrative(inp.rows, inp.mid, "ROADMAP")
    if not roadmap.content:
        return None
    excerpt = format_roadmap_excerpt(inp.prompts, roadmap.content, inp.sid, roadmap.rel_path)
    return inp.t("roadmap.excerpt", roadmap.rel_path, excerpt) if excerpt else None


def dependency_summaries(inp: PromptInputs, sid: str | None = None) -> str:
    """``inlineDependencySummaries`` with the summary budget."""
    rows, mid = inp.rows, inp.mid
    s = rows.slices.get(f"{mid}/{sid or inp.sid}")
    if s is None or not s.depends:
        return inp.t("deps.none")
    sections = []
    for dep in dict.fromkeys(s.depends):
        summary = slice_narrative(rows, mid, dep, "SUMMARY")
        if summary.content:
            sections.append(inp.t("deps.summary", dep, summary.rel_path, summary.content.strip()))
        else:
            sections.append(inp.t("deps.not_found", summary.rel_path))
    result = "\n\n".join(sections)
    budget = compute_budgets(inp.context_window).summary_chars
    return truncate_at_section_boundary(result, budget, inp.prompts) if len(result) > budget else result


# ---------------------------------------------------------------------------------- blocks
def overrides_section(inp: PromptInputs) -> str:
    """``formatOverridesSection`` (``files.ts:643``) over the unresolved overrides."""
    active: list[Override] = [o for o in inp.rows.overrides.values() if not o.resolved]
    if not active:
        return ""
    entries = "\n".join(
        "\n".join(
            [inp.t("overrides.entry", i + 1, o.content), inp.t("overrides.issued", o.issued_at, o.applied_at)]
        )
        for i, o in enumerate(active)
    )
    return "\n".join([inp.t("overrides.heading"), "", inp.t("overrides.rule"), "", entries, ""])


def task_recovery_block(p: PromptRegistry, recovery: TaskRecovery) -> str:
    """``renderTaskRecoveryDispatchContext`` (``auto-prompts.ts:191``)."""
    if recovery.action == "replan":
        contract = lit(
            p,
            "recovery.contract.replan_done"
            if recovery.replan_completed
            else "recovery.contract.replan_pending",
        )
    else:
        contract = lit(p, f"recovery.contract.{recovery.action}")
    cp = recovery.checkpoint
    lines = [
        lit(p, "recovery.heading"),
        "",
        lit(p, "recovery.required_action", recovery.action),
        lit(p, "recovery.action_id", recovery.recovery_action_id),
        lit(p, "recovery.attempt", recovery.attempt_id, recovery.result_id),
        lit(p, "recovery.failure_kind", recovery.failure_kind),
        lit(p, "recovery.failure", recovery.summary),
        lit(p, "recovery.rationale", recovery.rationale),
        lit(p, "recovery.checkpoint", cp.checkpoint_id),
        lit(
            p,
            "recovery.repair_summary" if recovery.resume_authorized else "recovery.confirmed_context",
            cp.confirmed_context,
        ),
        lit(p, "recovery.unresolved", cp.unresolved_summary),
        lit(p, "recovery.next_action", cp.suggested_next_action),
        "",
        lit(p, "recovery.evidence_heading"),
        "",
        lit(p, "recovery.fence_json"),
        json.dumps(recovery.evidence, indent=2),
        lit(p, "recovery.fence"),
    ]
    if recovery.resume_authorized:
        lines += [
            "",
            lit(p, "recovery.authorized_heading"),
            "",
            lit(p, "recovery.fence_json"),
            cp.evidence_summary,
            lit(p, "recovery.fence"),
        ]
    lines += ["", contract]
    return "\n".join(lines)


def reopen_block(p: PromptRegistry, tid: str, reason: str) -> str:
    """``formatReopenReasonBlock`` (``reopen-reason.ts:29``)."""
    return "\n".join(
        [
            lit(p, "reopen.heading", tid),
            "",
            lit(p, "reopen.rule"),
            "",
            lit(p, "reopen.diagnosis"),
            "",
            reason.strip(),
        ]
    )


def rework_block(p: PromptRegistry, task: Task) -> str:
    """``renderBlockingReworkFindingsBlock`` (``auto-prompts.ts:164``) over the task's pending findings."""
    findings = [f for f in task.rework_findings if f.status == "pending"]
    if not findings:
        return ""
    lines = [lit(p, "rework.heading"), "", lit(p, "rework.rule"), ""]
    for f in findings:
        lines += [
            lit(p, "rework.finding", f.finding_id, f.severity),
            lit(p, "rework.status", f.status),
            lit(p, "rework.description", f.description),
            lit(p, "rework.required_fix", f.required_fix),
        ]
        if f.verification_commands:
            lines.append(lit(p, "rework.required_verification"))
            lines += [lit(p, "rework.command", c) for c in f.verification_commands]
        lines.append("")
    return "\n".join(lines).strip()


def resume_section(p: PromptRegistry, rows: PiRows, mid: str, sid: str, tid: str) -> str:
    """``buildResumeSection`` (``work-checkpoint.ts:280``): the head Work Checkpoint of the task."""
    entity = "/".join(x for x in (mid, sid, tid) if x)
    head: Checkpoint | None = None
    for key, cp in rows.checkpoints.items():
        if key.split("#", 1)[0] == entity:
            head = cp
    if head is None:
        return "\n".join([lit(p, "resume.heading"), lit(p, "resume.none_line", lit(p, "resume.none_task"))])
    lines = [
        lit(p, "resume.heading"),
        lit(p, "resume.source", entity, head.created_at, head.kind),
        lit(p, "resume.completed", _one_line(head.confirmed_context)),
    ]
    if head.unresolved:
        lines.append(lit(p, "resume.remaining", _one_line(head.unresolved)))
    if head.evidence:
        lines.append(lit(p, "resume.evidence", _one_line(head.evidence)))
    lines.append(lit(p, "resume.next_action", _one_line(head.next_action)))
    return "\n".join(lines)


def phase_anchor(inp: PromptInputs, phase: str) -> str:
    """``readPhaseAnchor`` + ``formatAnchorForPrompt`` (``phase-anchor.ts:53``): the handoff of an earlier phase."""
    anchor = inp.rows.meta.get(f"anchor/{inp.mid}/{phase}")
    if not isinstance(anchor, Mapping):
        return ""
    lines = [
        inp.t("anchor.heading", anchor.get("phase", phase)),
        "",
        inp.t("anchor.intent", anchor.get("intent", "")),
    ]
    for key, items in (
        ("anchor.decisions", "decisions"),
        ("anchor.blockers", "blockers"),
        ("anchor.next_steps", "next_steps"),
    ):
        values = list(anchor.get(items) or [])
        if values:
            lines += ["", inp.t(key)] + [f"- {v}" for v in values]
    lines += ["", inp.t("anchor.rule")]
    return "\n".join(lines)


def anchor_row(prompts: PromptRegistry, unit: UnitRequest) -> dict[str, Any]:
    """The anchor upstream writes after a verified research or planning unit (``unit-phase.ts:1003-1019``)."""
    return {
        "phase": unit.unit_type,
        "milestone_id": unit.milestone,
        "intent": lit(prompts, "anchor.completed", unit.unit_type, unit.unit_id),
        "decisions": [],
        "blockers": [],
        "next_steps": [],
    }


ANCHOR_PHASES = frozenset({"research-milestone", "research-slice", "plan-milestone", "plan-slice"})


# ---------------------------------------------------------------------------------- tool surface, Context Mode
_POLICY: dict[str, tuple[str, tuple[str, ...]]] = {
    # unit-context-manifest.ts: tools policy (mode, allowed subagents) of each unit
    "research-milestone": ("planning", ()),
    "plan-milestone": ("planning", ()),
    "discuss-milestone": ("planning", ()),
    "validate-milestone": ("workflow-only", ("reviewer", "security", "tester")),
    "complete-milestone": ("all", ()),
    "research-slice": ("planning-dispatch", ("scout", "planner")),
    "plan-slice": ("planning-dispatch", ("scout", "planner")),
    "refine-slice": ("planning-dispatch", ("scout", "planner")),
    "replan-slice": ("planning", ()),
    "complete-slice": ("all", ()),
    "reassess-roadmap": ("planning", ()),
    "execute-task": ("all", ()),
    "replan-task": ("workflow-only", ()),
    "reactive-execute": ("all", ()),
    "run-uat": ("verification", ("mnemo", "scout", "reviewer", "tester")),
    "gate-evaluate": ("planning-dispatch", ("tester",)),
    "rewrite-docs": ("docs", ()),
    "triage-captures": ("planning", ()),
    "discuss-project": ("planning", ()),
    "discuss-requirements": ("planning", ()),
    "research-project": ("planning-dispatch", ("scout",)),
}
_LANE: dict[str, str] = {
    # unit-context-manifest.ts: contextMode of each unit
    "research-milestone": "research", "plan-milestone": "planning", "discuss-milestone": "interview",
    "validate-milestone": "verification", "complete-milestone": "verification", "research-slice": "research",
    "plan-slice": "planning", "refine-slice": "planning", "replan-slice": "planning",
    "complete-slice": "verification", "reassess-roadmap": "planning", "execute-task": "execution",
    "replan-task": "planning", "reactive-execute": "execution", "run-uat": "verification",
    "gate-evaluate": "verification", "rewrite-docs": "docs", "triage-captures": "triage",
    "discuss-project": "interview", "discuss-requirements": "interview", "research-project": "research",
}  # fmt: skip


def _agents(p: PromptRegistry, agents: Sequence[str]) -> str:
    return ", ".join(lit(p, "surface.agent", a) for a in agents)


def tool_surface(inp: PromptInputs, unit_type: str, nested: bool = False) -> str:
    """``composeToolSurfaceInstructions`` (``unit-context-composer.ts:395``), standalone render mode.

    The allowed-tools line lists the ``gsd_*`` tools the port gives the unit (``units.UNIT_TOOLS``) in
    place of upstream's unit-registry contract; the forbidden-tool line is not rendered, since the port
    binds no forbidden tool (docs/ADAPTATIONS.md).
    """
    p = inp.prompts
    policy = _POLICY.get(unit_type)
    mode, agents = policy if policy else ("", ())
    parts_allowed = []
    tools = [t for t in inp.gsd_tools if t.startswith("gsd_")]
    if tools:
        parts_allowed.append(
            lit(
                p,
                "surface.allowed_tools_line",
                lit(p, "surface.allowed_tools"),
                ", ".join(f"`{t}`" for t in tools),
            )
        )
    if agents:
        parts_allowed.append(
            lit(
                p,
                "surface.allowed_agents_line",
                lit(p, "surface.allowed_agents"),
                ", ".join(f"`{a}`" for a in agents),
            )
        )
    allowed = " ".join(parts_allowed)
    sync = lit(p, "surface.sync_dispatch")
    unit_guidance: str | None = None
    if policy:
        if unit_type == "research-slice" and mode == "planning-dispatch":
            unit_guidance = lit(p, "surface.research_slice_dispatch", _agents(p, agents), sync)
        elif unit_type == "plan-slice":
            dispatch = (
                lit(p, "surface.plan_slice_dispatch", _agents(p, agents))
                if mode == "planning-dispatch"
                else lit(p, "surface.plan_slice_no_dispatch")
            )
            unit_guidance = lit(p, "surface.plan_slice", dispatch)
        elif unit_type == "refine-slice":
            dispatch = (
                lit(p, "surface.refine_slice_dispatch", _agents(p, agents), sync)
                if mode == "planning-dispatch"
                else lit(p, "surface.refine_slice_no_dispatch")
            )
            unit_guidance = lit(p, "surface.refine_slice", dispatch)
        elif unit_type == "plan-milestone":
            dispatch = (
                lit(p, "surface.plan_milestone_dispatch", _agents(p, agents), sync)
                if mode == "planning-dispatch"
                else ""
            )
            unit_guidance = lit(p, "surface.plan_milestone", dispatch)
    if unit_guidance is None and f"surface.unit.{unit_type}" in _table_keys(p):
        key = f"surface.unit.{unit_type}"
        unit_guidance = (
            lit(p, key, sync) if unit_type in ("reactive-execute", "validate-milestone") else lit(p, key)
        )
    policy_guidance: str | None = None
    if not unit_guidance and policy:
        if mode == "planning":
            policy_guidance = lit(p, "surface.policy.planning")
        elif mode == "planning-dispatch":
            policy_guidance = lit(p, "surface.policy.planning_dispatch", _agents(p, agents))
        elif mode == "docs":
            policy_guidance = lit(p, "surface.policy.docs")
        elif mode == "verification":
            line = (
                lit(p, "surface.policy.verification_agents", _agents(p, agents))
                if agents
                else lit(p, "surface.policy.verification_none")
            )
            policy_guidance = lit(p, "surface.policy.verification", line)
    prose = " ".join(x for x in (unit_guidance, policy_guidance) if x)
    if not prose and not allowed:
        return ""
    sections = "\n\n".join(x for x in (allowed, prose) if x)
    return lit(p, "surface.heading", sections)


def _table_keys(p: PromptRegistry) -> Mapping[str, Any]:
    table: Mapping[str, Any] = p.data("pi/builders.toml")
    return table


def context_mode_enabled(config: PiConfig) -> bool:
    """``isContextModeEnabled``: on unless ``context_mode.enabled`` is false."""
    value = getattr(config, "context_mode", None)
    return not (isinstance(value, Mapping) and value.get("enabled") is False)


def context_mode(inp: PromptInputs, unit_type: str, *, nested: bool = False) -> str:
    """``composeContextModeInstructions`` (``unit-context-composer.ts:183``).

    Rendered only when every ``gsd_*`` tool its guidance names is a tool the port gives the unit: the
    lanes name ``gsd_exec``, ``gsd_exec_search`` and ``gsd_resume``, which most units of the port do not
    have, and a guidance naming a tool the model cannot call would cost a refused call (docs/ADAPTATIONS.md).
    """
    lane = _LANE.get(unit_type)
    if not lane or not context_mode_enabled(inp.config):
        return ""
    keys = _table_keys(inp.prompts)
    guidance_key = (
        f"context_mode.nested.{unit_type}"
        if nested and f"context_mode.nested.{unit_type}" in keys
        else f"context_mode.unit.{unit_type}"
        if f"context_mode.unit.{unit_type}" in keys
        else f"context_mode.guidance.{lane}"
    )
    guidance = inp.t(guidance_key)
    named = set(re.findall(r"`(gsd_\w+)`", guidance))
    if not named <= set(inp.gsd_tools):
        return ""
    label = inp.t(f"context_mode.lane.{lane}")
    if nested:
        return inp.t("context_mode.nested", label, guidance)
    return "\n".join([inp.t("context_mode.heading"), "", inp.t("context_mode.lane", label), guidance])


def prepend_context_mode(inp: PromptInputs, unit_type: str, block: str) -> str:
    """``prependContextModeToBlock``: the tool surface and Context Mode guidance before ``block``."""
    guidance = "\n\n".join(x for x in (tool_surface(inp, unit_type), context_mode(inp, unit_type)) if x)
    if not guidance:
        return block
    if not block.strip():
        return guidance
    return f"{guidance}\n\n{block}"


def cap_preamble(inp: PromptInputs, preamble: str) -> str:
    """``capPreamble``: min(20 000, the inline budget) characters, cut at a section boundary."""
    budget = min(MAX_PREAMBLE_CHARS, compute_budgets(inp.context_window).inline_context_chars)
    return (
        preamble if len(preamble) <= budget else truncate_at_section_boundary(preamble, budget, inp.prompts)
    )


def _inlined(inp: PromptInputs, unit_type: str, blocks: Sequence[str | None]) -> str:
    """The ``## Inlined Context`` preamble of ``blocks``, capped, with the tool surface and Context Mode before it."""
    raw = inp.t("inline.heading", SEP.join(b for b in blocks if b))
    return prepend_context_mode(inp, unit_type, cap_preamble(inp, raw))


# ---------------------------------------------------------------------------------- shared values
def _executor_constraints(inp: PromptInputs) -> str:
    """``formatExecutorConstraints`` (``auto-prompts.ts:627``)."""
    b = compute_budgets(inp.context_window)
    return "\n".join(
        [
            inp.t("executor.heading"),
            "",
            inp.t("executor.window", round(inp.context_window / 1000)),
            inp.t("executor.task_count", b.task_count_min, b.task_count_max),
            inp.t("executor.inline", round(b.inline_context_chars / 1000)),
            inp.t("executor.split"),
        ]
    )


async def _source_file_paths(inp: PromptInputs, sid: str | None = None) -> str:
    """``buildSourceFilePaths`` (``auto-prompts.ts:699``): root files on disk or in the rows, then saved artifacts."""
    rows, mid = inp.rows, inp.mid
    lines: list[str] = []

    async def present(kind: str, in_rows: bool) -> bool:
        return in_rows or await inp.workspace.exists(paths.root_file(kind))

    if await present("PROJECT", rows.has_artifact(None, None, "PROJECT")):
        lines.append(inp.t("source_paths.project", paths.root_file("PROJECT")))
    if await present("REQUIREMENTS", bool(rows.requirements)):
        lines.append(inp.t("source_paths.requirements", paths.root_file("REQUIREMENTS")))
    if await present("DECISIONS", bool(rows.decisions)):
        lines.append(inp.t("source_paths.decisions", paths.root_file("DECISIONS")))
    if await present("QUEUE", False):
        lines.append(inp.t("source_paths.queue", paths.root_file("QUEUE")))
    label_milestone_context = inp.t("label.milestone_context")
    if rows.has_artifact(mid, None, "CONTEXT"):
        lines.append(
            inp.t("source_paths.saved", label_milestone_context, paths.milestone_file(mid, "CONTEXT"))
        )
    if rows.milestone_slices(mid) or rows.has_artifact(mid, None, "ROADMAP"):
        lines.append(
            inp.t("source_paths.saved", inp.t("label.roadmap"), paths.milestone_file(mid, "ROADMAP"))
        )
    if sid and rows.has_artifact(mid, sid, "RESEARCH"):
        lines.append(
            inp.t("source_paths.saved", inp.t("label.slice_research"), paths.slice_file(mid, sid, "RESEARCH"))
        )
    elif not sid and rows.has_artifact(mid, None, "RESEARCH"):
        lines.append(
            inp.t(
                "source_paths.saved", inp.t("label.milestone_research"), paths.milestone_file(mid, "RESEARCH")
            )
        )
    return "\n".join(lines) if lines else inp.t("source_paths.fallback")


def _activation(inp: PromptInputs, unit_type: str, skills_used: Sequence[str] = ()) -> str:
    block = skill_activation_block(
        inp.prompts,
        inp.catalog,
        inp.config,
        unit_type=unit_type,
        context=[
            inp.mid,
            inp.milestone_title(),
            inp.sid,
            inp.slice_title() if inp.sid else None,
            inp.tid,
            _task_title(inp) if inp.tid else None,
        ],
        skills_used=skills_used,
    )
    return block or inp.t("skill_activation.default")


def _task_title(inp: PromptInputs) -> str:
    t = inp.rows.tasks.get(f"{inp.mid}/{inp.sid}/{inp.tid}")
    return t.title if t and t.title else inp.tid


def _render(inp: PromptInputs, name: str, values: Mapping[str, Any]) -> str:
    """``loadPrompt``: upstream's defaults, the values, strict placeholders, trimmed."""
    tdir = paths.TEMPLATES_VIRTUAL
    defaults = {
        "templatesDir": tdir,
        "planTemplatePath": f"{tdir}/plan.md",
        "taskPlanTemplatePath": f"{tdir}/task-plan.md",
        "taskSummaryTemplatePath": f"{tdir}/task-summary.md",
        "visionAsk": inp.t("vision.ask"),
        "skillActivation": inp.t("skill_activation.default"),
    }
    merged = {**defaults, **{k: ("" if v is None else str(v)) for k, v in values.items()}}
    return inp.prompts.render(f"pi/prompts/{name}", merged).strip()


# ---------------------------------------------------------------------------------- unit builders
async def build_research_milestone(inp: PromptInputs) -> str:
    """``buildResearchMilestonePrompt`` (``auto-prompts.ts:2030``)."""
    p, rows, mid = inp.prompts, inp.rows, inp.mid
    # composeUnitContext("research-milestone"): inline milestone-context, templates
    composed = SEP.join(
        [
            inline_narrative(p, milestone_narrative(rows, mid, "CONTEXT"), inp.t("label.milestone_context")),
            template(p, "research", inp.t("label.research")),
        ]
    )
    knowledge = await knowledge_budgeted(inp, extract_keywords(inp.milestone_title()))
    parts: list[str] = []
    resume = _research_resume(inp)
    if resume:
        parts.append(resume)
    if knowledge:
        idx = composed.rfind("### Output Template:")
        before = re.sub(r"\n\n---\n\n$", "", composed[:idx])
        parts += [before, knowledge, composed[idx:]]
    else:
        parts.append(composed)
    parts.append(
        "\n".join(
            [
                inp.t("research.on_demand_heading"),
                "",
                inp.t("research.on_demand_text"),
                "",
                inp.t("research.on_demand_project", paths.root_file("PROJECT")),
                inp.t("research.on_demand_requirements", paths.root_file("REQUIREMENTS")),
                inp.t("research.on_demand_decisions", paths.root_file("DECISIONS")),
            ]
        )
    )
    inlined = _inlined(inp, "research-milestone", parts)
    return _render(
        inp,
        "research-milestone",
        {
            "workingDirectory": inp.working_directory,
            "milestoneId": mid,
            "milestoneTitle": inp.milestone_title(),
            "milestonePath": paths.milestone_dir(mid),
            "contextPath": paths.milestone_file(mid, "CONTEXT"),
            "outputPath": paths.milestone_file(mid, "RESEARCH"),
            "inlinedContext": inlined,
            "skillActivation": _activation(inp, "research-milestone"),
            **skill_discovery_vars(p, inp.config),
        },
    )


def _research_resume(inp: PromptInputs) -> str | None:
    """``buildResearchResumeBlock`` (``auto-prompts.ts:2015``)."""
    partial = inline_narrative_optional(
        inp.prompts, milestone_narrative(inp.rows, inp.mid, "RESEARCH"), inp.t("research.resume_label")
    )
    anchor = phase_anchor(inp, "research-milestone")
    if not partial and not anchor:
        return None
    lines = [inp.t("research.resume_heading"), "", inp.t("research.resume_text"), ""]
    if anchor:
        lines += [anchor, ""]
    if partial:
        lines.append(partial)
    return "\n".join(lines).rstrip()


async def build_plan_milestone(inp: PromptInputs) -> str:
    """``buildPlanMilestonePrompt`` (``auto-prompts.ts:2163``)."""
    p, rows, mid, level = inp.prompts, inp.rows, inp.mid, inp.level
    blocks: list[str | None] = [phase_anchor(inp, "research-milestone") or None]
    blocks.append(
        inline_narrative(p, milestone_narrative(rows, mid, "CONTEXT"), inp.t("label.milestone_context"))
    )
    blocks.append(
        inline_narrative_optional(
            p, milestone_narrative(rows, mid, "RESEARCH"), inp.t("label.milestone_research")
        )
    )
    order = [
        m for m in rows.milestones if m in rows.meta.get("milestone_order", list(rows.milestones))
    ] or list(rows.milestones)
    prior = order[order.index(mid) - 1] if mid in order and order.index(mid) > 0 else None
    if prior:
        blocks.append(
            inline_narrative_optional(
                p, milestone_narrative(rows, prior, "SUMMARY"), inp.t("label.prior_milestone_summary")
            )
        )
    if level == "full":
        blocks += [
            inline_project(p, rows),
            inline_requirements(p, rows, mid, None, level),
            inline_decisions(p, rows, mid, None, level),
        ]
    elif level == "standard":
        blocks.append(inline_requirements(p, rows, mid, None, level))
    if level != "full":
        blocks.append(
            "\n".join(
                [
                    inp.t("plan_milestone.on_demand_heading"),
                    "",
                    inp.t("plan_milestone.on_demand_text"),
                    "",
                    inp.t("plan_milestone.on_demand_project", paths.root_file("PROJECT")),
                    inp.t("plan_milestone.on_demand_decisions", paths.root_file("DECISIONS")),
                ]
            )
        )
    queue = await _read_optional(inp.workspace, paths.root_file("QUEUE"))
    if queue:
        blocks.append(
            inline_content_smart(
                p,
                queue,
                paths.root_file("QUEUE"),
                inp.t("label.project_queue"),
                f"{mid} {inp.milestone_title()}",
            )
        )
    blocks.append(await knowledge_budgeted(inp, extract_keywords(inp.milestone_title())))
    blocks.append(template(p, "roadmap", inp.t("label.roadmap")))
    if level in ("full", "standard"):
        blocks += [
            template(p, "decisions", inp.t("label.decisions")),
            template(p, "plan", inp.t("label.slice_plan")),
            template(p, "task-plan", inp.t("label.task_plan")),
        ]
    if level == "full":
        blocks.append(template(p, "secrets-manifest", inp.t("label.secrets_manifest")))
    inlined = _inlined(inp, "plan-milestone", blocks)
    return _render(
        inp,
        "plan-milestone",
        {
            "workingDirectory": inp.working_directory,
            "projectGsdPath": paths.GSD,
            "milestoneId": mid,
            "milestoneTitle": inp.milestone_title(),
            "milestonePath": paths.milestone_dir(mid),
            "contextPath": paths.milestone_file(mid, "CONTEXT"),
            "researchPath": paths.milestone_file(mid, "RESEARCH"),
            "outputPath": paths.milestone_file(mid, "ROADMAP"),
            "secretsOutputPath": paths.milestone_file(mid, "SECRETS"),
            "inlinedContext": inlined,
            "sourceFilePaths": await _source_file_paths(inp),
            "skillActivation": _activation(inp, "plan-milestone"),
            **skill_discovery_vars(p, inp.config),
        },
    )


def _on_demand_decisions_scope(inp: PromptInputs, key: str) -> str:
    return "\n".join(
        [
            inp.t("slice.on_demand_decisions_heading"),
            "",
            inp.t(key, inp.slice_title(), paths.root_file("DECISIONS")),
        ]
    )


async def build_research_slice(inp: PromptInputs) -> str:
    """``buildResearchSlicePrompt`` (``auto-prompts.ts:2363``)."""
    p, rows, mid, sid = inp.prompts, inp.rows, inp.mid, inp.sid
    roadmap = milestone_narrative(rows, mid, "ROADMAP")
    blocks: list[str | None] = [
        roadmap_excerpt(inp) or inline_narrative(p, roadmap, inp.t("label.milestone_roadmap"))
    ]
    blocks.append(
        inline_narrative_optional(
            p, milestone_narrative(rows, mid, "CONTEXT"), inp.t("label.milestone_context")
        )
    )
    blocks.append(
        inline_narrative_optional(
            p, slice_narrative(rows, mid, sid, "CONTEXT"), inp.t("label.slice_context_discussion")
        )
    )
    blocks.append(
        inline_narrative_optional(
            p, milestone_narrative(rows, mid, "RESEARCH"), inp.t("label.milestone_research")
        )
    )
    scope = derive_slice_scope(inp.slice_title())
    if scope:
        blocks.append(inline_decisions(p, rows, mid, scope, inp.level))
    else:
        blocks.append(_on_demand_decisions_scope(inp, "slice.on_demand_decisions_research"))
    blocks.append(inline_requirements(p, rows, mid, sid, inp.level))
    blocks.append(await knowledge_scoped(inp, extract_keywords(inp.slice_title())))
    blocks.append(template(p, "research", inp.t("label.research")))
    deps = dependency_summaries(inp)
    overrides = overrides_section(inp)
    if overrides:
        blocks.insert(0, overrides)
    inlined = _inlined(inp, "research-slice", blocks)
    return _render(
        inp,
        "research-slice",
        {
            "workingDirectory": inp.working_directory,
            "milestoneId": mid,
            "sliceId": sid,
            "sliceTitle": inp.slice_title(),
            "slicePath": paths.slice_dir(mid, sid),
            "roadmapPath": roadmap.rel_path,
            "contextPath": paths.milestone_file(mid, "CONTEXT"),
            "milestoneResearchPath": paths.milestone_file(mid, "RESEARCH"),
            "outputPath": paths.slice_file(mid, sid, "RESEARCH"),
            "inlinedContext": inlined,
            "dependencySummaries": deps,
            "scoutAgentType": "scout",
            "skillActivation": _activation(inp, "research-slice"),
            **skill_discovery_vars(p, inp.config),
        },
    )


async def build_plan_slice(inp: PromptInputs, *, refine: bool = False) -> str:
    """``buildPlanSlicePrompt`` / ``buildRefineSlicePrompt`` through ``renderSlicePrompt`` (``auto-prompts.ts:2522``)."""
    p, rows, mid, sid, level = inp.prompts, inp.rows, inp.mid, inp.sid, inp.level
    name = "refine-slice" if refine else "plan-slice"
    current = inp.slice_row()
    prepend: list[str] = []
    sketch_scope = (current.sketch_scope if current else "") or ""
    if refine and sketch_scope.strip():
        prepend.append(
            inp.t("slice.hard_scope_heading", sketch_scope.strip()) + inp.t("slice.hard_scope_text")
        )
    soft = str(inp.unit.params.get("soft_scope") or "")
    if not refine and soft.strip():
        prepend.append(inp.t("slice.soft_scope_heading", soft.strip()) + inp.t("slice.soft_scope_text"))
    roadmap = milestone_narrative(rows, mid, "ROADMAP")
    research = slice_narrative(rows, mid, sid, "RESEARCH")
    blocks: list[str | None] = [*prepend, phase_anchor(inp, "research-slice") or None]
    blocks.append(roadmap_excerpt(inp) or inline_narrative(p, roadmap, inp.t("label.milestone_roadmap")))
    blocks.append(
        inline_narrative_optional(
            p, slice_narrative(rows, mid, sid, "CONTEXT"), inp.t("label.slice_context_discussion")
        )
    )
    blocks.append(inline_narrative_optional(p, research, inp.t("label.slice_research")))
    if level != "minimal":
        scope = derive_slice_scope(inp.slice_title())
        if scope:
            blocks.append(inline_decisions(p, rows, mid, scope, level))
        else:
            blocks.append(_on_demand_decisions_scope(inp, "slice.on_demand_decisions_planning"))
        blocks.append(inline_requirements(p, rows, mid, sid, level))
    blocks.append(await knowledge_scoped(inp, extract_keywords(inp.slice_title())))
    blocks.append(
        compact_template(p, "plan", inp.t("label.slice_plan"))
        if level == "minimal"
        else template(p, "plan", inp.t("label.slice_plan"))
    )
    if level == "full":
        blocks.append(template(p, "task-plan", inp.t("label.task_plan")))
    deps = dependency_summaries(inp)
    overrides = overrides_section(inp)
    if overrides:
        blocks.insert(0, overrides)
    inlined = _inlined(inp, name, blocks)
    values: dict[str, Any] = {
        "workingDirectory": inp.working_directory,
        "milestoneId": mid,
        "sliceId": sid,
        "sliceTitle": inp.slice_title(),
        "slicePath": paths.slice_dir(mid, sid),
        "roadmapPath": roadmap.rel_path,
        "researchPath": research.rel_path,
        "outputPath": paths.slice_file(mid, sid, "PLAN"),
        "inlinedContext": inlined,
        "dependencySummaries": deps,
        "sourceFilePaths": await _source_file_paths(inp, sid),
        "repoRegistry": "",
        "executorContextConstraints": _executor_constraints(inp),
        "commitInstruction": inp.t("commit.not_tracked"),
        "skillActivation": _activation(inp, name),
    }
    if refine:
        values["sketchScope"] = sketch_scope
    return _render(inp, name, values)


async def build_execute_task(inp: PromptInputs) -> str:
    """``buildExecuteTaskPrompt`` (``auto-prompts.ts:2890``)."""
    p, rows, mid, sid, tid, level = inp.prompts, inp.rows, inp.mid, inp.sid, inp.tid, inp.level
    task = rows.tasks.get(f"{mid}/{sid}/{tid}")
    if task is None:
        raise KeyError(f"task {mid}/{sid}/{tid} not in rows")
    prior = prior_task_summaries(rows, mid, sid, tid)
    prior_lines = (
        "\n".join(inp.t("execute.prior_line", s.rel_path) for s in prior)
        if prior
        else inp.t("execute.no_prior")
    )
    slice_plan = slice_narrative(rows, mid, sid, "PLAN")
    plan = _task_plan(rows, mid, sid, tid)
    source = inp.t("task_plan.source_saved", plan.rel_path)
    task_plan_context = (
        "\n".join(
            [
                inp.t("execute.task_plan_heading"),
                inp.t("execute.task_plan_source", source),
                "",
                plan.content.strip(),
            ]
        )
        if plan.content
        else "\n".join([inp.t("execute.task_plan_heading"), inp.t("execute.task_plan_missing", source)])
    )
    slice_plan_context = slice_execution_excerpt(slice_plan.content, slice_plan.rel_path, p)
    resume = resume_section(p, rows, mid, sid, tid)
    effective_prior = prior[-1:] if level == "minimal" and len(prior) > 1 else prior
    carry = carry_forward_section(effective_prior, p)
    knowledge_text = await _knowledge(inp.workspace)
    knowledge = (
        inline_content_smart(
            p,
            knowledge_text,
            paths.root_file("KNOWLEDGE"),
            inp.t("label.project_knowledge"),
            f"{task.title or tid} {inp.slice_title()}",
        )
        if knowledge_text
        else None
    )
    decisions_on_demand = "\n".join(
        [inp.t("execute.decisions_template_heading"), "", inp.t("execute.decisions_template_text")]
    )
    if level == "minimal":
        templates = compact_template(p, "task-summary", inp.t("label.task_summary"))
    else:
        templates = SEP.join(
            [
                template(p, "task-summary", inp.t("label.task_summary")),
                decisions_on_demand,
                *([knowledge] if knowledge else []),
            ]
        )
    budgets = compute_budgets(inp.context_window)
    carry_budget = int(budgets.inline_context_chars * 0.4)
    if len(carry) > carry_budget:
        carry = truncate_at_section_boundary(carry, carry_budget, p)
    runtime = await _read_optional(inp.workspace, paths.root_file("RUNTIME"))
    runtime_context = inp.t("execute.runtime_context", runtime.strip()) if runtime else ""
    anchor = phase_anchor(inp, "plan-slice")
    if task.recovery is not None:
        block = task_recovery_block(p, task.recovery)
        anchor = f"{block}{SEP}{anchor}" if anchor else block
    if task.reopen_reason.strip():
        block = reopen_block(p, tid, task.reopen_reason) + SEP
        anchor = f"{block}{anchor}" if anchor else block
    rework = rework_block(p, task)
    if rework:
        anchor = f"{rework}{SEP}{anchor}" if anchor else rework + SEP
    escalation = escalation_override(inp)
    if escalation:
        anchor = f"{escalation}{SEP}{anchor}" if anchor else escalation + SEP
    pending = {g.gate_id for g in pending_gates(rows, mid, sid, "execute-task", tid)}
    gates_block = render_gates_to_close(
        gates_for_turn(p, "execute-task"), pending, allow_omit=True, prompts=p
    )
    anchor = prepend_context_mode(inp, "execute-task", anchor)
    # capExecuteTaskInlineBlocks: the task plan first and whole, then the slice excerpt, then templates
    budget = min(MAX_PREAMBLE_CHARS, budgets.inline_context_chars)
    remaining = budget - len(task_plan_context)
    if remaining <= 0:
        slice_excerpt, capped_templates = "", ""
    else:
        slice_excerpt = (
            slice_plan_context
            if len(slice_plan_context) <= remaining
            else truncate_at_section_boundary(slice_plan_context, remaining, p)
        )
        remaining -= len(slice_excerpt)
        capped_templates = (
            ""
            if remaining <= 0
            else templates
            if len(templates) <= remaining
            else truncate_at_section_boundary(templates, remaining, p)
        )
    on_demand = ""
    research = slice_narrative(rows, mid, sid, "RESEARCH")
    if research.content:
        on_demand = "\n".join(
            [inp.t("execute.on_demand_heading"), "", inp.t("execute.on_demand_text", research.rel_path)]
        )
    return _render(
        inp,
        "execute-task",
        {
            "overridesSection": overrides_section(inp),
            "runtimeContext": runtime_context,
            "phaseAnchorSection": anchor,
            "workingDirectory": inp.working_directory,
            "milestoneId": mid,
            "sliceId": sid,
            "sliceTitle": inp.slice_title(),
            "taskId": tid,
            "taskTitle": task.title or tid,
            "planPath": slice_plan.rel_path,
            "slicePath": paths.slice_dir(mid, sid),
            "taskPlanPath": plan.rel_path,
            "taskPlanInline": task_plan_context,
            "slicePlanExcerpt": slice_excerpt,
            "carryForwardSection": carry,
            "resumeSection": resume,
            "priorTaskLines": prior_lines,
            "onDemandContext": on_demand,
            "taskSummaryPath": paths.task_file(mid, sid, tid, "SUMMARY"),
            "inlinedTemplates": capped_templates,
            "verificationBudget": f"~{round(budgets.verification_chars / 1000)}K chars",
            "gatesToClose": gates_block,
            "skillActivation": _activation(inp, "execute-task"),
        },
    )


def escalation_override(inp: PromptInputs) -> str:
    """The escalation override block of ``claimOverrideForInjection`` (``escalation.ts:624``): not carried.

    Upstream injects a resolved escalation of the slice into the next task's prompt when
    ``phases.mid_execution_escalation`` is on (it is off by default).  The port does not carry it
    (docs/ADAPTATIONS.md): its text is in ``escalation.ts``, which is not vendored, and the port's
    escalation pause hands the person's answer to the escalating task itself.  Always ``""``.
    """
    del inp
    return ""


async def build_complete_slice(inp: PromptInputs) -> str:
    """``buildCompleteSlicePrompt`` (``auto-prompts.ts:3178``)."""
    p, rows, mid, sid, level = inp.prompts, inp.rows, inp.mid, inp.sid, inp.level
    # composeInlinedContext("complete-slice"): roadmap, slice-context, slice-plan, requirements,
    # prior-task-summaries, templates
    task_excerpts = [
        task_summary_excerpt(p, s.content, s.rel_path, s.task_id) for s in done_task_summaries(rows, mid, sid)
    ]
    templates = [
        compact_template(p, "slice-summary", inp.t("label.slice_summary"))
        if level == "minimal"
        else template(p, "slice-summary", inp.t("label.slice_summary"))
    ]
    if level != "minimal":
        templates.append(template(p, "uat", inp.t("label.uat")))
    blocks = [
        inline_narrative(p, milestone_narrative(rows, mid, "ROADMAP"), inp.t("label.milestone_roadmap")),
        inline_narrative_optional(
            p, slice_narrative(rows, mid, sid, "CONTEXT"), inp.t("label.slice_context_discussion")
        ),
        inline_narrative(p, slice_narrative(rows, mid, sid, "PLAN"), inp.t("label.slice_plan")),
        None if level == "minimal" else inline_requirements(p, rows, mid, sid, level),
        SEP.join(task_excerpts) if task_excerpts else None,
        SEP.join(templates),
    ]
    body = SEP.join(b for b in blocks if b)
    knowledge = await knowledge_budgeted(
        inp, [*extract_keywords(inp.milestone_title()), *extract_keywords(inp.slice_title())]
    )
    if knowledge and body:
        task_idx = body.find("### Task Summary:")
        tpl_idx = body.rfind("### Output Template: Slice Summary")
        idx = task_idx if task_idx > -1 else tpl_idx
        if idx > 0:
            before = re.sub(r"\n\n---\n\n$", "", body[:idx])
            body = SEP.join([before, knowledge, body[idx:]])
        else:
            body = f"{body}{SEP}{knowledge}"
    overrides = overrides_section(inp)
    final = f"{overrides}{SEP}{body}" if overrides else body
    inlined = prepend_context_mode(inp, "complete-slice", cap_preamble(inp, inp.t("inline.heading", final)))
    pending = {g.gate_id for g in pending_gates(rows, mid, sid, "complete-slice")}
    return _render(
        inp,
        "complete-slice",
        {
            "workingDirectory": inp.working_directory,
            "milestoneId": mid,
            "sliceId": sid,
            "sliceTitle": inp.slice_title(),
            "slicePath": paths.slice_dir(mid, sid),
            "roadmapPath": paths.milestone_file(mid, "ROADMAP"),
            "inlinedContext": inlined,
            "sliceSummaryPath": paths.slice_file(mid, sid, "SUMMARY"),
            "sliceUatPath": paths.slice_file(mid, sid, "UAT"),
            "gatesToClose": render_gates_to_close(
                gates_for_turn(p, "complete-slice"), pending, allow_omit=True, prompts=p
            ),
            "skillActivation": _activation(inp, "complete-slice"),
        },
    )


async def build_run_uat(inp: PromptInputs) -> str:
    """``buildRunUatPrompt`` (``auto-prompts.ts:3885``)."""
    p, rows, mid, sid = inp.prompts, inp.rows, inp.mid, inp.sid
    uat = slice_narrative(rows, mid, sid, "UAT")
    content = (uat.content or "").strip()
    uat_block = (
        inp.t("uat.block", sid, uat.rel_path, content)
        if content
        else inp.t("uat.not_found", sid, uat.rel_path)
    )
    summary = slice_narrative(rows, mid, sid, "SUMMARY")
    excerpt = slice_summary_excerpt(p, summary.content, summary.rel_path, sid) if summary.content else None
    project = "\n".join(
        [inp.t("uat.project_heading"), "", inp.t("uat.project_text", paths.root_file("PROJECT"))]
    )
    inlined = _inlined(inp, "run-uat", [uat_block, excerpt, project])
    uat_type = inp.unit.params.get("uat_type", "artifact-driven")
    presentation = {
        "surface": "provider-tools",
        "presentedTools": ["gsd_uat_exec", "gsd_uat_result_save"],
        "toolPresentationPlanId": "run-uat/default-v1",
    }
    return _render(
        inp,
        "run-uat",
        {
            "workingDirectory": inp.working_directory,
            "milestoneId": mid,
            "sliceId": sid,
            "uatPath": uat.rel_path,
            "uatResultPath": paths.slice_file(mid, sid, "ASSESSMENT"),
            "uatType": uat_type,
            "toolPresentationPlanId": presentation["toolPresentationPlanId"],
            "canonicalPresentation": json.dumps(presentation, indent=2),
            "inlinedContext": inlined,
            "skillActivation": _activation(inp, "run-uat"),
        },
    )


async def build_reassess_roadmap(inp: PromptInputs) -> str:
    """``buildReassessRoadmapPrompt`` (``auto-prompts.ts:4008``)."""
    p, rows, mid = inp.prompts, inp.rows, inp.mid
    done = str(inp.unit.params.get("completed_slice", inp.sid))
    summary = slice_narrative(rows, mid, done, "SUMMARY")
    blocks: list[str | None] = [
        inline_narrative(p, milestone_narrative(rows, mid, "ROADMAP"), inp.t("label.current_roadmap")),
        inline_narrative_optional(
            p, slice_narrative(rows, mid, done, "CONTEXT"), inp.t("label.slice_context_discussion")
        ),
        slice_summary_excerpt(p, summary.content, summary.rel_path, done),
        "\n".join(
            [
                inp.t("reassess.on_demand_heading"),
                "",
                inp.t("reassess.on_demand_text"),
                "",
                inp.t("reassess.on_demand_project", paths.root_file("PROJECT")),
                inp.t("reassess.on_demand_requirements", paths.root_file("REQUIREMENTS")),
                inp.t("reassess.on_demand_decisions", paths.root_file("DECISIONS")),
            ]
        ),
        await knowledge_budgeted(inp, extract_keywords(inp.milestone_title())),
    ]
    deferred = [c for c in rows.captures.values() if c.classification == "defer"]
    captures = (
        "\n".join(
            inp.t("reassess.capture", c.id, c.text, c.rationale or inp.t("reassess.capture_default"))
            for c in deferred
        )
        if deferred
        else inp.t("none")
    )
    return _render(
        inp,
        "reassess-roadmap",
        {
            "workingDirectory": inp.working_directory,
            "milestoneId": mid,
            "milestoneTitle": inp.milestone_title(),
            "completedSliceId": done,
            "roadmapPath": paths.milestone_file(mid, "ROADMAP"),
            "assessmentPath": paths.slice_file(mid, done, "ASSESSMENT"),
            "inlinedContext": _inlined(inp, "reassess-roadmap", blocks),
            "deferredCaptures": captures,
            "commitInstruction": inp.t("commit.not_tracked"),
            "skillActivation": _activation(inp, "reassess-roadmap"),
        },
    )


async def build_replan_slice(inp: PromptInputs) -> str:
    """``buildReplanSlicePrompt`` (``auto-prompts.ts:3811``)."""
    p, rows, mid, sid = inp.prompts, inp.rows, inp.mid, inp.sid
    plan = slice_narrative(rows, mid, sid, "PLAN")
    blocks: list[str | None] = [
        inline_narrative(p, milestone_narrative(rows, mid, "ROADMAP"), inp.t("label.milestone_roadmap")),
        inline_narrative_optional(
            p, slice_narrative(rows, mid, sid, "CONTEXT"), inp.t("label.slice_context_discussion")
        ),
        inline_narrative(p, plan, inp.t("label.current_slice_plan")),
    ]
    blocker_id = ""
    for done in done_task_summaries(rows, mid, sid):
        s = parse_summary(done.content)
        if s.blocker:
            blocker_id = s.text("id") or done.task_id
            blocks.append(task_summary_excerpt(p, done.content, done.rel_path, blocker_id, blocker=True))
    blocks.append(inline_decisions(p, rows, mid, None, inp.level))
    overrides = overrides_section(inp)
    if overrides:
        blocks.insert(0, overrides)
    captures = [c for c in rows.captures.values() if c.classification == "replan"]
    capture_context = (
        "\n".join(
            inp.t("replan_slice.capture", c.id, c.text, c.rationale or inp.t("replan_slice.capture_default"))
            for c in captures
        )
        if captures
        else inp.t("none")
    )
    return _render(
        inp,
        "replan-slice",
        {
            "workingDirectory": inp.working_directory,
            "milestoneId": mid,
            "sliceId": sid,
            "sliceTitle": inp.slice_title(),
            "slicePath": paths.slice_dir(mid, sid),
            "planPath": plan.rel_path,
            "blockerTaskId": blocker_id,
            "inlinedContext": _inlined(inp, "replan-slice", blocks),
            "replanPath": paths.slice_file(mid, sid, "REPLAN"),
            "captureContext": capture_context,
            "skillActivation": _activation(inp, "replan-slice"),
        },
    )


async def build_replan_task(inp: PromptInputs) -> str:
    """``buildTaskRecoveryReplanPrompt`` (``auto-prompts.ts:2857``)."""
    task = inp.rows.tasks[f"{inp.mid}/{inp.sid}/{inp.tid}"]
    recovery = task.recovery
    if recovery is None or recovery.action != "replan" or recovery.replan_completed:
        raise ValueError(f"Task recovery replan is not pending for {inp.mid}/{inp.sid}/{inp.tid}")
    plan = _task_plan(inp.rows, inp.mid, inp.sid, inp.tid)
    return _render(
        inp,
        "replan-task",
        {
            "workingDirectory": inp.working_directory,
            "milestoneId": inp.mid,
            "sliceId": inp.sid,
            "sliceTitle": inp.slice_title(),
            "taskId": inp.tid,
            "taskTitle": task.title or inp.tid,
            "taskPlanPath": plan.rel_path,
            "taskPlanInline": (plan.content or "").strip() or inp.t("replan_task.missing_plan"),
            "recoveryContext": task_recovery_block(inp.prompts, recovery),
        },
    )


def _milestone_slice_ids(rows: PiRows, mid: str) -> list[str]:
    return list(dict.fromkeys(s.id for s in rows.milestone_slices(mid) if s.status != "skipped"))


def _closeout_instructions(inp: PromptInputs, validation: Narrative, current: list[str]) -> str:
    """``formatCloseoutReviewInstructions`` (``auto-prompts.ts:378``) over the validation row."""
    from gsd_langgraph.pi.derive import validation_verdict

    m = inp.rows.milestones.get(inp.mid)
    data = (m.validation or {}) if m else {}
    verdict = validation_verdict(m) if m else None
    rel = validation.rel_path
    receipt_id = data.get("eventId") or data.get("event_id")
    waiver_id = data.get("waiverId") or data.get("waiver_id")
    if verdict == "pass" and (receipt_id or waiver_id):
        revision = data.get("revision", "")
        tested = data.get("testedSourceRevision") or data.get("tested_source_revision") or ""
        receipt = (
            inp.t("closeout.receipt_validated", receipt_id, revision, tested)
            if receipt_id
            else inp.t("closeout.receipt_waived", waiver_id, revision, tested)
        )
        return "\n".join(
            [
                inp.t("closeout.satisfied_heading"),
                "",
                inp.t("closeout.satisfied", receipt),
                "",
                inp.t("closeout.satisfied_artifact", rel)
                if validation.content
                else inp.t("closeout.satisfied_no_artifact", rel),
            ]
        )
    covered = set(data.get("coveredArtifacts") or data.get("covered_artifacts") or [])
    fresh = bool(validation.content) and bool(covered) and all(a in covered for a in current)
    if verdict == "pass" and fresh:
        return "\n".join(
            [
                inp.t("closeout.passing_heading"),
                "",
                inp.t("closeout.passing", rel),
                "",
                inp.t("closeout.passing_rule"),
            ]
        )
    if verdict:
        return "\n".join([inp.t("closeout.attention_heading"), "", inp.t("closeout.attention", rel, verdict)])
    return "\n".join([inp.t("closeout.none_heading"), "", inp.t("closeout.none", rel)])


async def build_complete_milestone(inp: PromptInputs) -> str:
    """``buildCompleteMilestonePrompt`` (``auto-prompts.ts:3351``)."""
    p, rows, mid, level = inp.prompts, inp.rows, inp.mid, inp.level
    roadmap = milestone_narrative(rows, mid, "ROADMAP")
    blocks: list[str | None] = [inline_narrative(p, roadmap, inp.t("label.milestone_roadmap"))]
    summary_paths: list[str] = []
    for sid in _milestone_slice_ids(rows, mid):
        summary = slice_narrative(rows, mid, sid, "SUMMARY")
        summary_paths.append(summary.rel_path)
        blocks.append(slice_summary_excerpt(p, summary.content, summary.rel_path, sid))
    if summary_paths:
        blocks.append(
            inp.t("complete_milestone.on_demand_summaries", "\n".join(f"- `{x}`" for x in summary_paths))
        )
    validation = milestone_narrative(rows, mid, "VALIDATION")
    head = [_closeout_instructions(inp, validation, [validation.rel_path, roadmap.rel_path, *summary_paths])]
    if validation.content:
        head.append(inp.t("complete_milestone.validation", validation.rel_path, validation.content.strip()))
    blocks = [*head, *blocks]
    if level == "full":
        blocks += [
            inline_requirements(p, rows, mid, None, level),
            inline_decisions(p, rows, mid, None, level),
            inline_project(p, rows),
        ]
    elif level == "standard":
        blocks += [
            inline_requirements(p, rows, mid, None, level),
            on_demand_decisions(p, inp.t("complete_milestone.decisions_standard")),
            on_demand_project(p, inp.t("complete_milestone.project_standard")),
        ]
    else:
        blocks += [
            on_demand_decisions(p, inp.t("complete_milestone.decisions_minimal")),
            on_demand_project(p, inp.t("complete_milestone.project_minimal")),
        ]
    blocks.append(await knowledge_budgeted(inp, extract_keywords(inp.milestone_title())))
    context = milestone_narrative(rows, mid, "CONTEXT")
    if level == "full" and context.content:
        blocks.append(inline_narrative_optional(p, context, inp.t("label.milestone_context")))
    elif context.content:
        blocks.append(
            on_demand_milestone_context(p, context.rel_path, inp.t("complete_milestone.context_reason"))
        )
    blocks.append(template(p, "milestone-summary", inp.t("label.milestone_summary")))
    learnings_rel = paths.milestone_file(mid, "LEARNINGS")
    raw = p.data("pi/extract-learnings.toml")["steps.raw"]["text"]
    steps = (
        raw.replace("\\`", "`")
        .replace("${ctx.milestoneId}", mid)
        .replace("${ctx.relativeOutputPath}", learnings_rel)
    )
    return _render(
        inp,
        "complete-milestone",
        {
            "workingDirectory": inp.working_directory,
            "milestoneId": mid,
            "milestoneTitle": inp.milestone_title(),
            "roadmapPath": roadmap.rel_path,
            "inlinedContext": _inlined(inp, "complete-milestone", blocks),
            "milestoneSummaryPath": paths.milestone_file(mid, "SUMMARY"),
            "verificationFailedPath": paths.milestone_file(mid, "VERIFICATION-FAILED"),
            "extractLearningsSteps": steps,
            "skillActivation": _activation(inp, "complete-milestone"),
        },
    )


def _escape_cell(value: str) -> str:
    return re.sub(r"\r?\n", " ", re.sub(r"([\\|])", r"\\\1", value))


async def validate_milestone_context(inp: PromptInputs) -> str:
    """The ``{{inlinedContext}}`` of ``buildValidateMilestonePrompt`` (``auto-prompts.ts:3529``), also the reviewers' evidence."""
    p, rows, mid, level = inp.prompts, inp.rows, inp.mid, inp.level
    blocks: list[str | None] = [
        inline_narrative(p, milestone_narrative(rows, mid, "ROADMAP"), inp.t("label.milestone_roadmap"))
    ]
    m = rows.milestones.get(mid)
    if m is not None:
        classes = [
            inp.t(key, _escape_cell(value))
            for key, value in (
                ("validate.class_contract", m.verification_contract),
                ("validate.class_integration", m.verification_integration),
                ("validate.class_operational", m.verification_operational),
                ("validate.class_uat", m.verification_uat),
            )
            if value
        ]
        if classes:
            blocks.append(
                "\n".join(
                    [
                        inp.t("validate.classes_heading"),
                        "",
                        inp.t("validate.classes_rule"),
                        "",
                        inp.t("validate.classes_header"),
                        inp.t("validate.classes_separator"),
                        *classes,
                    ]
                )
            )
    slice_ids = _milestone_slice_ids(rows, mid)
    on_demand: list[str] = []
    for sid in slice_ids:
        summary = slice_narrative(rows, mid, sid, "SUMMARY")
        blocks.append(slice_summary_excerpt(p, summary.content, summary.rel_path, sid))
        on_demand.append(summary.rel_path)
        assessment = slice_narrative(rows, mid, sid, "ASSESSMENT")
        blocks.append(slice_assessment_excerpt(p, assessment.content, assessment.rel_path, sid))
        on_demand.append(assessment.rel_path)
    if on_demand:
        blocks.append(
            "\n".join(
                [
                    inp.t("validate.on_demand_heading"),
                    "",
                    inp.t("validate.on_demand_text"),
                    "",
                    "\n".join(f"- `{x}`" for x in on_demand),
                ]
            )
        )
    outstanding: list[str] = []
    for sid in slice_ids:
        content = slice_narrative(rows, mid, sid, "SUMMARY").content
        if not content:
            continue
        s = parse_summary(content)
        if s.follow_ups:
            outstanding.append(inp.t("validate.follow_ups", sid, s.follow_ups.strip()))
        if s.known_limitations:
            outstanding.append(inp.t("validate.known_limitations", sid, s.known_limitations.strip()))
    if outstanding:
        blocks.append(inp.t("validate.outstanding", "\n".join(outstanding)))
    labels = {"Q3": inp.t("validate.gate_label_q3"), "Q4": inp.t("validate.gate_label_q4")}
    flags: list[str] = []
    for sid in slice_ids:
        for gate in rows.slice_gates(mid, sid):
            if gate.gate_id not in labels or gate.scope != "slice":
                continue
            findings, rationale, verdict = gate.findings.strip(), gate.rationale.strip(), gate.verdict or ""
            non_pass = verdict not in ("", "pass", "omitted")
            if not findings and not non_pass:
                continue
            detail = findings or rationale or inp.t("validate.gate_no_findings")
            flags.append(
                inp.t(
                    "validate.gate_flag",
                    sid,
                    gate.gate_id,
                    labels[gate.gate_id],
                    verdict or gate.status,
                    detail,
                )
            )
            if findings and rationale:
                flags.append(inp.t("validate.gate_rationale", rationale))
    if flags:
        blocks.append(
            "\n".join(
                [inp.t("validate.gate_flags_heading"), "", inp.t("validate.gate_flags_text"), "", *flags]
            )
        )
    validation = milestone_narrative(rows, mid, "VALIDATION")
    if validation.content:
        blocks.append(
            inp.t(
                "validate.previous", _remediation_round(inp), validation.rel_path, validation.content.strip()
            )
        )
    if level == "full":
        blocks += [
            inline_requirements(p, rows, mid, None, level),
            inline_decisions(p, rows, mid, None, level),
            inline_project(p, rows),
        ]
    elif level == "standard":
        blocks += [
            inline_requirements(p, rows, mid, None, level),
            on_demand_decisions(p, inp.t("validate.decisions_standard")),
            on_demand_project(p, inp.t("validate.project_standard")),
        ]
    else:
        blocks += [
            on_demand_decisions(p, inp.t("validate.decisions_minimal")),
            on_demand_project(p, inp.t("validate.project_minimal")),
        ]
    blocks.append(await knowledge_budgeted(inp, extract_keywords(inp.milestone_title())))
    context = milestone_narrative(rows, mid, "CONTEXT")
    if level == "full" and context.content:
        blocks.append(inline_narrative_optional(p, context, inp.t("label.milestone_context")))
    elif context.content:
        blocks.append(on_demand_milestone_context(p, context.rel_path, inp.t("validate.context_reason")))
    return _inlined(inp, "validate-milestone", blocks)


def _remediation_round(inp: PromptInputs) -> int:
    m = inp.rows.milestones.get(inp.mid)
    if m is None:
        return 0
    data = m.validation or {}
    if data:
        return int(data.get("remediationRound", data.get("remediation_round", m.remediation_rounds)) or 0) + 1
    return m.remediation_rounds


async def build_validate_milestone(inp: PromptInputs, reviewer_reports: str = "") -> str:
    """``buildValidateMilestonePrompt`` (``auto-prompts.ts:3529``), the synthesis prompt with the reviewers' reports."""
    mv = gates_for_turn(inp.prompts, "validate-milestone")
    return _render(
        inp,
        "validate-milestone",
        {
            "workingDirectory": inp.working_directory,
            "milestoneId": inp.mid,
            "milestoneTitle": inp.milestone_title(),
            "currentSourceRevision": inp.unit.params.get("source_revision", "sha256:unavailable"),
            "roadmapPath": paths.milestone_file(inp.mid, "ROADMAP"),
            "inlinedContext": await validate_milestone_context(inp),
            "validationPath": paths.milestone_file(inp.mid, "VALIDATION"),
            "remediationRound": str(_remediation_round(inp)),
            "gatesToEvaluate": render_gates_to_close(
                mv, {g.id for g in mv}, allow_omit=False, prompts=inp.prompts
            ),
            "skillActivation": _activation(inp, "validate-milestone"),
            "reviewerReports": reviewer_reports,
        },
    )


def reviewer_prompt(inp: PromptInputs, letter: str) -> str:
    """One of the three reviewer prompts (S2 extracts of ``validate-milestone.md``)."""
    return inp.prompts.render(
        f"pi/prompts/validate-milestone/reviewer-{letter}",
        {
            "milestoneId": inp.mid,
            "workingDirectory": inp.working_directory,
            "roadmapPath": paths.milestone_file(inp.mid, "ROADMAP"),
        },
    ).strip()


async def build_rewrite_docs(inp: PromptInputs) -> str:
    """``buildRewriteDocsPrompt`` (``auto-prompts.ts:4520``)."""
    rows, mid = inp.rows, inp.mid
    overrides = [o for o in rows.overrides.values() if not o.resolved]
    active = next((s for s in rows.milestone_slices(mid) if not s.done), None) if mid else None
    docs: list[str] = []
    if active is not None and slice_narrative(rows, mid, active.id, "PLAN").content:
        docs.append(inp.t("rewrite.slice_plan", paths.slice_file(mid, active.id, "PLAN")))
        for t in rows.slice_tasks(mid, active.id):
            if not t.done:
                docs.append(inp.t("rewrite.task_plan", paths.task_file(mid, active.id, t.id, "PLAN")))
    if rows.decisions:
        docs.append(inp.t("rewrite.decisions", paths.root_file("DECISIONS")))
    if rows.requirements or rows.has_artifact(None, None, "REQUIREMENTS"):
        docs.append(inp.t("rewrite.requirements", paths.root_file("REQUIREMENTS")))
    if rows.has_artifact(None, None, "PROJECT"):
        docs.append(inp.t("rewrite.project", paths.root_file("PROJECT")))
    if mid and rows.has_artifact(mid, None, "CONTEXT"):
        docs.append(inp.t("rewrite.context", paths.milestone_file(mid, "CONTEXT")))
    if mid and milestone_narrative(rows, mid, "ROADMAP").content:
        docs.append(inp.t("rewrite.roadmap", paths.milestone_file(mid, "ROADMAP")))
    content = "\n\n".join(
        "\n".join(
            [
                inp.t("rewrite.override_heading", i + 1),
                inp.t("rewrite.override_change", o.content),
                inp.t("rewrite.override_issued", o.issued_at),
                inp.t("rewrite.override_during", o.applied_at),
            ]
        )
        for i, o in enumerate(overrides)
    )
    prompt = _render(
        inp,
        "rewrite-docs",
        {
            "workingDirectory": inp.working_directory,
            "milestoneId": mid,
            "milestoneTitle": inp.milestone_title(),
            "sliceId": active.id if active else inp.t("rewrite.no_slice"),
            "sliceTitle": active.title if active else "",
            "overrideContent": content,
            "documentList": "\n".join(docs) if docs else inp.t("rewrite.no_documents"),
        },
    )
    return prepend_context_mode(inp, "rewrite-docs", prompt)


async def build_triage_captures(inp: PromptInputs) -> str:
    """The triage prompt over the pending captures (``auto-post-unit.ts:3115-3137``)."""
    pending = [c for c in inp.rows.captures.values() if c.status == "pending"]
    return _render(
        inp,
        "triage-captures",
        {
            "pendingCaptures": "\n".join(
                inp.t("triage.capture", c.id, c.text, c.captured_at) for c in pending
            ),
            "currentPlan": (slice_narrative(inp.rows, inp.mid, inp.sid, "PLAN").content if inp.sid else None)
            or inp.t("triage.no_plan"),
            "roadmapContext": (milestone_narrative(inp.rows, inp.mid, "ROADMAP").content if inp.mid else None)
            or inp.t("triage.no_roadmap"),
        },
    )


def structured_flag(inp: PromptInputs) -> str:
    """``{{structuredQuestionsAvailable}}``: ``"true"`` when the unit has the ask tool."""
    return "true" if inp.structured_questions else "false"


def chat_note(inp: PromptInputs) -> str:
    """``discussionChatPromptNote`` (``question-transport.ts:114``): appended to a discussion prompt in chat mode."""
    mode = str(dict(inp.config.discussion).get("question_mode", "dialog"))
    if mode != "chat" or structured_flag(inp) != "false":
        return ""
    return inp.t("chat.note")


def discuss_milestone_context(inp: PromptInputs) -> str:
    """``buildDiscussMilestoneInlinedContext`` (``auto-prompts.ts:1792``)."""
    p, rows, mid = inp.prompts, inp.rows, inp.mid
    blocks = [
        inline_narrative_optional(
            p, milestone_narrative(rows, mid, "ROADMAP"), inp.t("label.milestone_roadmap")
        ),
        inline_narrative_optional(
            p, milestone_narrative(rows, mid, "CONTEXT"), inp.t("label.milestone_context")
        ),
        inline_narrative_optional(
            p, milestone_narrative(rows, mid, "RESEARCH"), inp.t("label.milestone_research")
        ),
    ]
    from gsd_langgraph.pi.render import render_decisions

    if rows.decisions:
        blocks.append(
            inp.t("label.decisions_register", paths.root_file("DECISIONS"), render_decisions(rows, p).strip())
        )
    order = list(rows.meta.get("milestone_order") or rows.milestones)
    prior = order[: order.index(mid)] if mid in order else order
    for prior_mid in prior:
        blocks.append(
            inline_narrative_optional(
                p,
                milestone_narrative(rows, prior_mid, "SUMMARY"),
                inp.t("label.prior_milestone_summary_of", prior_mid),
            )
        )
    present = [b for b in blocks if b]
    return inp.t("inline.heading", SEP.join(present)) if present else inp.t("inline.heading_empty")


async def build_guided_discuss_milestone(inp: PromptInputs) -> str:
    """``buildDiscussMilestonePrompt`` (``auto-prompts.ts:1829``)."""
    ctx = cap_preamble(inp, discuss_milestone_context(inp))
    prompt = _render(
        inp,
        "guided-discuss-milestone",
        {
            "workingDirectory": inp.working_directory,
            "milestoneId": inp.mid,
            "milestoneTitle": inp.milestone_title(),
            "inlinedTemplates": SEP.join([ctx, template(inp.prompts, "context", inp.t("label.context"))]),
            "structuredQuestionsAvailable": structured_flag(inp),
            "commitInstruction": inp.t("commit.planning_artifacts"),
            "fastPathInstruction": "",
        },
    ) + chat_note(inp)
    prompt = prepend_context_mode(inp, "discuss-milestone", prompt)
    draft = milestone_narrative(inp.rows, inp.mid, "CONTEXT-DRAFT")
    if draft.content and not milestone_narrative(inp.rows, inp.mid, "CONTEXT").content:
        seed = inp.t("discuss.draft_seed_heading", draft.rel_path, draft.content.strip())
        capped = cap_preamble(inp, seed)
        note = inp.t("discuss.draft_truncated", draft.rel_path) if capped != seed else ""
        prompt = inp.t("discuss.draft_seed", prompt, capped, note)
    return prompt


async def build_guided_discuss_slice(inp: PromptInputs) -> str:
    """``buildDiscussSlicePrompt`` (``guided-flow.ts:1360``): the slice interview with its milestone context."""
    p, rows, mid, sid = inp.prompts, inp.rows, inp.mid, inp.sid
    blocks = [
        inline_narrative_optional(
            p, milestone_narrative(rows, mid, "ROADMAP"), inp.t("label.milestone_roadmap")
        ),
        inline_narrative_optional(
            p, milestone_narrative(rows, mid, "CONTEXT"), inp.t("label.milestone_context")
        ),
        inline_narrative_optional(
            p, milestone_narrative(rows, mid, "RESEARCH"), inp.t("label.milestone_research")
        ),
    ]
    from gsd_langgraph.pi.render import render_decisions

    if rows.decisions:
        blocks.append(
            inp.t("label.decisions_register", paths.root_file("DECISIONS"), render_decisions(rows, p).strip())
        )
    for s in rows.milestone_slices(mid):
        if s.status != "complete" or s.id == sid:
            continue
        blocks.append(
            inline_narrative_optional(
                p, slice_narrative(rows, mid, s.id, "SUMMARY"), inp.t("guided.completed_summary", s.id)
            )
        )
    present = [b for b in blocks if b]
    inlined = (
        cap_preamble(inp, inp.t("inline.heading", SEP.join(present)))
        if present
        else inp.t("guided.inline_empty")
    )
    context_rel = paths.slice_file(mid, sid, "CONTEXT")
    if rows.has_artifact(mid, sid, "CONTEXT"):
        inlined += inp.t("guided.rediscuss", context_rel)
    return _render(
        inp,
        "guided-discuss-slice",
        {
            "milestoneId": mid,
            "sliceId": sid,
            "sliceTitle": inp.slice_title(),
            "inlinedContext": inlined,
            "sliceDirPath": paths.slice_dir(mid, sid),
            "contextPath": context_rel,
            "projectRoot": inp.working_directory,
            "inlinedTemplates": template(p, "slice-context", inp.t("label.slice_context")),
            "structuredQuestionsAvailable": structured_flag(inp),
            "commitInstruction": inp.t("commit.planning_artifacts"),
        },
    ) + chat_note(inp)


async def build_guided_research_slice(inp: PromptInputs) -> str:
    """The interactive slice research (``guided-research-slice.md``)."""
    return _render(
        inp,
        "guided-research-slice",
        {
            "milestoneId": inp.mid,
            "sliceId": inp.sid,
            "sliceTitle": inp.slice_title(),
            "scoutAgentType": "scout",
            "skillActivation": _activation(inp, "research-slice"),
            "inlinedTemplates": template(inp.prompts, "research", inp.t("label.research")),
        },
    )


async def build_guided_discuss_project(inp: PromptInputs) -> str:
    """``buildDiscussProjectPrompt`` (``auto-prompts.ts:1934``)."""
    prompt = _render(
        inp,
        "guided-discuss-project",
        {
            "workingDirectory": inp.working_directory,
            "inlinedTemplates": template(inp.prompts, "project", inp.t("label.project")),
            "structuredQuestionsAvailable": structured_flag(inp),
            "commitInstruction": inp.t("commit.planning_artifacts"),
        },
    ) + chat_note(inp)
    return prepend_context_mode(inp, "discuss-project", prompt)


async def build_guided_discuss_requirements(inp: PromptInputs) -> str:
    """``buildDiscussRequirementsPrompt`` (``auto-prompts.ts:1954``)."""
    prompt = _render(
        inp,
        "guided-discuss-requirements",
        {
            "workingDirectory": inp.working_directory,
            "inlinedTemplates": template(inp.prompts, "requirements", inp.t("label.requirements")),
            "structuredQuestionsAvailable": structured_flag(inp),
            "commitInstruction": inp.t("commit.planning_artifacts"),
        },
    ) + chat_note(inp)
    return prepend_context_mode(inp, "discuss-requirements", prompt)


def _discuss_templates(inp: PromptInputs) -> str:
    # guided-flow.ts:1082-1090
    return SEP.join(
        template(inp.prompts, n, inp.t(label))
        for n, label in (
            ("project", "label.project"),
            ("requirements", "label.requirements"),
            ("context", "label.context"),
            ("roadmap", "label.roadmap"),
            ("decisions", "label.decisions"),
        )
    )


async def build_discuss(inp: PromptInputs, *, preamble: str = "") -> str:
    """``buildDiscussPrompt`` (``guided-flow.ts:1082``): the interactive new-project / new-milestone discussion.

    The preamble is upstream's (``guided-flow.ts:1222``, ``:326``): a greenfield project's when no
    milestone exists yet, else a new milestone's; ``preamble`` replaces it.  A vision the caller
    supplies is the person's first message of the conversation, not part of this prompt.
    """
    if not preamble:
        greenfield = not any(m != inp.mid for m in inp.rows.milestones)
        preamble = inp.t("guided.preamble_greenfield" if greenfield else "guided.preamble_milestone", inp.mid)
    return _render(
        inp,
        "discuss",
        {
            "milestoneId": inp.mid,
            "preamble": preamble,
            "preparationContext": "",
            "structuredQuestionsAvailable": structured_flag(inp),
            "contextPath": paths.milestone_file(inp.mid, "CONTEXT"),
            "roadmapPath": paths.milestone_file(inp.mid, "ROADMAP"),
            "inlinedTemplates": _discuss_templates(inp),
            "commitInstruction": inp.t("commit.planning_artifacts"),
            "multiMilestoneCommitInstruction": inp.t("commit.planning_artifacts"),
            "visionAsk": inp.t("vision.ask"),
        },
    ) + chat_note(inp)


async def build_discuss_headless(inp: PromptInputs, seed: str) -> str:
    """``buildHeadlessDiscussPrompt`` (``guided-flow.ts:1119``): milestone creation from a specification."""
    return _render(
        inp,
        "discuss-headless",
        {
            "milestoneId": inp.mid,
            "seedContext": seed,
            "contextPath": paths.milestone_file(inp.mid, "CONTEXT"),
            "roadmapPath": paths.milestone_file(inp.mid, "ROADMAP"),
            "inlinedTemplates": _discuss_templates(inp),
            "commitInstruction": inp.t("commit.planning_artifacts"),
            "multiMilestoneCommitInstruction": inp.t("commit.planning_artifacts"),
        },
    )


# workflow-protocol.ts:9-73 (buildWorkflowDispatchContent and its prioritized excerpt)
_WORKFLOW_SECTIONS = (
    r"^# ",
    r"^## Quick Start\b",
    r"^## The Hierarchy\b",
    r"^## The Phases\b",
    r"^### Phase 4: Execute\b",
    r"^### Phase 5: Verify\b",
    r"^### Observable Truths\b",
    r"^### Artifacts\b",
    r"^### Key Links\b",
    r"^### Phase 6: Summarize\b",
    r"^### Phase 7: Advance\b",
)
WORKFLOW_PATH = (
    "~/.gsd/agent/extensions/gsd/GSD-WORKFLOW.md"  # served by `read` (the registry's virtual path)
)


def workflow_excerpt(workflow: str, limit: int = 4000, prompts: PromptRegistry | None = None) -> str:
    """``buildWorkflowProtocolExcerpt``: the prioritized sections, capped."""
    p = prompts or PromptRegistry.default()
    text = workflow.strip()
    if len(text) <= limit:
        body = text
    else:
        sections = [s for s in re.split(r"(?m)^(?=#{1,3} )", text) if s.strip()]
        chosen: list[str] = []
        used: set[int] = set()
        for pattern in _WORKFLOW_SECTIONS:
            for i, section in enumerate(sections):
                if i not in used and re.match(pattern, section.splitlines()[0], re.IGNORECASE):
                    used.add(i)
                    chosen.append(section.strip())
                    break
        body = "\n\n".join(chosen) if chosen else text
        if len(body) > limit:
            body = body[:limit].rstrip()
    lines = [lit(p, "workflow.heading"), lit(p, "workflow.source", WORKFLOW_PATH), "", body]
    if len(text) > limit:
        lines += ["", lit(p, "workflow.truncated"), lit(p, "workflow.truncated_text")]
    return "\n".join(lines)


def workflow_dispatch(prompts: PromptRegistry, task: str) -> str:
    """``buildWorkflowDispatchContent``: the protocol excerpt and the task, as a guided dispatch sends them."""
    return "\n".join(
        [
            lit(prompts, "workflow.dispatch"),
            "",
            workflow_excerpt(prompts.text("pi/GSD-WORKFLOW"), prompts=prompts),
            "",
            lit(prompts, "workflow.task"),
            "",
            task.strip(),
        ]
    )


def gate_child(inp: PromptInputs, gate_id: str) -> str:
    """The ``tester`` prompt for one pending gate of ``gate-evaluate``."""
    gate = next(g for g in gates_for_turn(inp.prompts, "gate-evaluate") if g.id == gate_id)
    plan = slice_narrative(inp.rows, inp.mid, inp.sid, "PLAN").content or inp.t("gate_child.plan_missing")
    return gate_child_prompt(
        gate, inp.mid, inp.sid, inp.slice_title(), inp.working_directory, plan, inp.prompts
    )


def scout_dimension_prompt(prompts: PromptRegistry, dimension: str) -> str:
    """The prompt of one project-research dimension (S2 extract of ``guided-research-project.md``)."""
    return prompts.text(f"pi/prompts/guided-research-project/{dimension}").strip()


BUILDERS = {
    "research-milestone": build_research_milestone,
    "plan-milestone": build_plan_milestone,
    "research-slice": build_research_slice,
    "plan-slice": build_plan_slice,
    "execute-task": build_execute_task,
    "complete-slice": build_complete_slice,
    "run-uat": build_run_uat,
    "reassess-roadmap": build_reassess_roadmap,
    "replan-slice": build_replan_slice,
    "replan-task": build_replan_task,
    "complete-milestone": build_complete_milestone,
    "rewrite-docs": build_rewrite_docs,
    "triage-captures": build_triage_captures,
    "discuss-milestone": build_guided_discuss_milestone,
    "discuss-slice": build_guided_discuss_slice,
    "discuss-project": build_guided_discuss_project,
    "discuss-requirements": build_guided_discuss_requirements,
    "guided-research-slice": build_guided_research_slice,
}


async def build_prompt(inp: PromptInputs, language: str | None = None) -> str:
    """The dispatched prompt of a unit, with the language directive prepended when a language is set."""
    unit_type = inp.unit.unit_type
    if unit_type == "refine-slice":
        prompt = await build_plan_slice(inp, refine=True)
    else:
        prompt = await BUILDERS[unit_type](inp)
    return apply_language_directive(prompt, language, inp.prompts)


async def inlined_context(inp: PromptInputs, unit_type: str) -> str:
    """The ``{{inlinedContext}}`` of a unit type (used for the reviewers' evidence of ``validate-milestone``)."""
    if unit_type == "validate-milestone":
        return await validate_milestone_context(inp)
    raise ValueError(f"no shared inlined context for {unit_type}")


__all__ = [
    "ANCHOR_PHASES",
    "BUILDERS",
    "Budgets",
    "PromptInputs",
    "anchor_row",
    "apply_language_directive",
    "build_discuss",
    "build_discuss_headless",
    "build_prompt",
    "build_validate_milestone",
    "carry_forward_section",
    "compute_budgets",
    "gate_child",
    "inline_level",
    "inlined_context",
    "language_directive",
    "overrides_section",
    "reopen_block",
    "resume_section",
    "reviewer_prompt",
    "rework_block",
    "scout_dimension_prompt",
    "slice_execution_excerpt",
    "task_recovery_block",
    "template",
    "tool_surface",
    "truncate_at_section_boundary",
    "workflow_dispatch",
    "workflow_excerpt",
]
