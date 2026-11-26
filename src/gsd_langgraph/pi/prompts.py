"""Prompt builders of the gsd-pi units (port of ``auto-prompts.ts`` and the guided builders of ``guided-flow.ts``).

Each builder renders a carried unit prompt (``pi/prompts/<unit>``) with the values upstream computes
for it: the inlined context of the unit's context manifest (``unit-context-manifest.ts``: inline,
excerpt and on-demand artifacts), the inlined templates, the skill activation and discovery blocks,
the gates block, the task-count and verification budgets of ``context-budget.ts`` (four characters
per token), and the commit instruction.  The response-language directive is prepended to every
dispatched prompt when a language is configured (``applyLanguageDirectiveToDispatch``).

Strings that upstream's builders write (block headings, on-demand notes, the Carry-Forward lines)
are upstream's code strings, quoted here with their source lines.  The port reads the rows where
upstream read its database, and the workspace where upstream read the disk (``KNOWLEDGE.md``,
``RUNTIME.md``).  Not ported: the codebase snapshot and project classification of research and
planning prompts, the graph and Context Mode blocks, the per-provider tokenizer probe (four
characters per token is upstream's default), the multi-repository registry block (an empty string,
as upstream renders it for a single-repository project).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from gsd_langgraph.config import PiConfig
from gsd_langgraph.pi import paths
from gsd_langgraph.pi.gates import gate_child_prompt, gates_for_turn, pending_gates, render_gates_to_close
from gsd_langgraph.pi.skills import skill_activation_block, skill_discovery_vars
from gsd_langgraph.pi.state import PiRows, Slice, UnitRequest
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.skills import SkillCatalog
from gsd_langgraph.workspace.protocol import Workspace

# auto-prompts.ts:107, context-budget.ts:23-35
MAX_PREAMBLE_CHARS = 20_000
SUMMARY_RATIO = 0.15
INLINE_CONTEXT_RATIO = 0.40
VERIFICATION_RATIO = 0.10
CHARS_PER_TOKEN = 4
TASK_COUNT_TIERS = ((500_000, 8), (200_000, 6), (128_000, 5), (0, 3))
# guided-flow.ts:376 and auto-prompts.ts:1836 (the pinned commit always returns this sentence)
COMMIT_INSTRUCTION = "Do not commit planning artifacts — .gsd/ is managed externally."
# prompt-loader.ts:213 (loadPrompt's default for {{skillActivation}})
DEFAULT_SKILL_ACTIVATION = (
    "If a `GSD Skill Preferences` block is present in system context, use it and the `<available_skills>` catalog "
    "in your system prompt to decide which skills to load and follow for this unit, without relaxing required "
    "verification or artifact rules."
)
# vision-ask.ts:10 (the port takes the first variant: a replayable run has no randomness)
VISION_ASK = "What are we building?"
INLINED_CONTEXT_HEADING = "## Inlined Context (preloaded — do not re-read these files)"


@dataclass(frozen=True)
class Budgets:
    """``computeBudgets`` (``context-budget.ts:124``) for a context window."""

    summary_chars: int
    inline_context_chars: int
    verification_chars: int
    task_count_max: int


def compute_budgets(context_window: int) -> Budgets:
    """Budgets of a window, four characters per token."""
    window = context_window if context_window > 0 else 200_000
    total = window * CHARS_PER_TOKEN
    task_max = next(n for threshold, n in TASK_COUNT_TIERS if window >= threshold)
    return Budgets(
        int(total * SUMMARY_RATIO),
        int(total * INLINE_CONTEXT_RATIO),
        int(total * VERIFICATION_RATIO),
        task_max,
    )


def _split_sections(content: str) -> list[str]:
    return [p for p in re.split(r"(?m)^(?=### |-{3,}\s*$)", content) if p]


def truncate_at_section_boundary(content: str, budget: int) -> str:
    """``truncateAtSectionBoundary`` (``context-budget.ts:158``)."""
    if not content or len(content) <= budget:
        return content
    sections = _split_sections(content)
    if len(sections) <= 1:
        return content[:budget] + "\n\n[...truncated 1 sections]"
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
    return "".join(sections[:kept]).rstrip() + f"\n\n[...truncated {dropped} sections]"


def language_directive(language: str | None) -> str:
    """``renderLanguageDirectiveForPrompt`` (``preferences.ts:1195``)."""
    if not language:
        return ""
    safe = re.sub(r"[\r\n]", " ", language)[:50]
    return f"## Response Language\n\nAlways respond in {safe} — questions, explanations, and summaries."


def apply_language_directive(prompt: str, language: str | None) -> str:
    """``applyLanguageDirectiveToDispatch``: the directive, a blank line, the prompt."""
    directive = language_directive(language)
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

    @property
    def mid(self) -> str:
        return self.unit.milestone or ""

    @property
    def sid(self) -> str:
        return self.unit.slice or ""

    @property
    def tid(self) -> str:
        return self.unit.task or ""

    def milestone_title(self) -> str:
        m = self.rows.milestones.get(self.mid)
        return m.title if m and m.title else self.mid

    def slice_row(self) -> Slice | None:
        return self.rows.slices.get(f"{self.mid}/{self.sid}")

    def slice_title(self) -> str:
        s = self.slice_row()
        return s.title if s and s.title else self.sid


def template(prompts: PromptRegistry, name: str, label: str) -> str:
    """``inlineTemplate`` (``prompt-loader.ts:260``): the template, then its labelled footer."""
    content = prompts.text(f"pi/templates/{name}").strip()
    return f"{content}\n\n### Output Template: {label}\nSource: `templates/{name}.md`"


def inline_block(label: str, rel_path: str, content: str | None, *, optional: bool = False) -> str | None:
    """``inlineNarrative`` / ``inlineFileOptional`` (``auto-prompts.ts:833-866``)."""
    if not content or not content.strip():
        if optional:
            return None
        return f"### {label}\nSource: `{rel_path}`\n\n_(not found — file does not exist yet)_"
    return f"### {label}\nSource: `{rel_path}`\n\n{content.strip()}"


def _on_demand(kind: str, rel: str, reason: str) -> str:
    # auto-prompts.ts:1425-1453
    titles = {
        "project": ("On-demand Project Context", "Project context is available at"),
        "decisions": ("On-demand Decisions", "Decision records are available at"),
        "milestone-context": ("On-demand Milestone Context", "Milestone context is available at"),
        "requirements": ("On-demand Requirements", "Requirements are available at"),
    }
    heading, lead = titles[kind]
    verb = "them" if kind == "decisions" else "it"
    return f"### {heading}\n\n{lead} `{rel}`. Read {verb} only if {reason}."


def _artifact_text(rows: PiRows, mid: str | None, sid: str | None, kind: str) -> str | None:
    art = rows.artifact(mid, sid, None, kind)
    return art.content if art else None


async def _read_optional(ws: Workspace, path: str) -> str | None:
    try:
        if await ws.exists(path):
            return await ws.read_text(path)
    except OSError:
        return None
    return None


def _project_text(rows: PiRows) -> str | None:
    return _artifact_text(rows, None, None, "PROJECT")


def _requirements_text(rows: PiRows) -> str | None:
    from gsd_langgraph.pi.render import render_requirements

    return (
        render_requirements(rows) if rows.requirements else _artifact_text(rows, None, None, "REQUIREMENTS")
    )


def _decisions_text(rows: PiRows) -> str | None:
    from gsd_langgraph.pi.render import render_decisions

    return render_decisions(rows) if rows.decisions else None


def _roadmap_text(rows: PiRows, mid: str) -> str | None:
    from gsd_langgraph.pi.render import render_roadmap

    m = rows.milestones.get(mid)
    return render_roadmap(m, rows.milestone_slices(mid)) if m else None


def _slice_plan_text(rows: PiRows, mid: str, sid: str) -> str | None:
    from gsd_langgraph.pi.render import render_slice_plan

    s = rows.slices.get(f"{mid}/{sid}")
    if s is None or not (s.planned or rows.slice_tasks(mid, sid)):
        return None
    return render_slice_plan(s, rows.slice_tasks(mid, sid), rows.slice_gates(mid, sid))


def _task_summaries(rows: PiRows, mid: str, sid: str, before: str | None = None) -> list[tuple[str, str]]:
    """(relPath, content) of the done tasks of a slice in id order, optionally only those before a task."""
    out = []
    for t in rows.slice_tasks(mid, sid):
        if before is not None and t.id == before:
            break
        if t.done and t.full_summary_md:
            out.append((paths.task_file(mid, sid, t.id, "SUMMARY"), t.full_summary_md))
    return out


def carry_forward_section(summaries: Sequence[tuple[str, str]]) -> str:
    """``buildCarryForwardSection`` (``auto-prompts.ts:1591``)."""
    if not summaries:
        return "## Carry-Forward Context\n- No prior task summaries in this slice."
    items = []
    for rel, content in summaries:
        title = next((ln[2:].strip() for ln in content.splitlines() if ln.startswith("# ")), rel)
        one = re.search(r"^\*\*(.+)\*\*\s*$", content, re.MULTILINE)
        keys = (
            re.findall(
                r"^  - (.+)$", content.split("key_decisions:")[0].split("key_files:")[-1], re.MULTILINE
            )
            if "key_files:" in content
            else []
        )
        parts = [title]
        if one:
            parts.append(one.group(1))
        if keys and keys != ["(none)"]:
            parts.append(f"key_files: {'; '.join(keys[:3])}")
        items.append(f"- `{rel}` — {' | '.join(parts)}")
    return "\n".join(["## Carry-Forward Context", *items])


def _section(content: str, heading: str) -> str | None:
    match = re.search(rf"^##\s+{re.escape(heading)}\s*$(.*?)(?=^##\s|\Z)", content, re.MULTILINE | re.DOTALL)
    return match.group(1).strip() if match else None


def slice_execution_excerpt(content: str | None, rel: str) -> str:
    """``extractSliceExecutionExcerpt`` (``auto-prompts.ts:1618``)."""
    if not content:
        return (
            "## Slice Plan Excerpt\n"
            f"Slice plan not found at dispatch time. Read `{rel}` before running slice-level verification."
        )
    lines = content.split("\n")
    parts = ["## Slice Plan Excerpt", f"Source: `{rel}`"]
    for prefix in ("**Goal:**", "**Demo:**"):
        line = next((ln.strip() for ln in lines if ln.startswith(prefix)), None)
        if line:
            parts.append(line)
    verification = _section(content, "Verification")
    if verification:
        parts += ["", "### Slice Verification", verification]
    observability = _section(content, "Observability / Diagnostics")
    if observability:
        parts += ["", "### Slice Observability / Diagnostics", observability]
    return "\n".join(parts)


def _dependency_summaries(rows: PiRows, mid: str, sid: str) -> str:
    s = rows.slices.get(f"{mid}/{sid}")
    blocks = []
    for dep in s.depends if s else []:
        dep_row = rows.slices.get(f"{mid}/{dep}")
        if dep_row and dep_row.full_summary_md:
            blocks.append(
                inline_block(f"{dep} Summary", paths.slice_file(mid, dep, "SUMMARY"), dep_row.full_summary_md)
            )
    return "\n\n---\n\n".join(b for b in blocks if b) or "(no dependency summaries)"


_TEMPLATES: dict[str, tuple[tuple[str, str], ...]] = {
    "research-milestone": (("research", "Research"),),
    "plan-milestone": (
        ("roadmap", "Roadmap"),
        ("plan", "Slice Plan"),
        ("task-plan", "Task Plan"),
        ("secrets-manifest", "Secrets Manifest"),
    ),
    "research-slice": (("research", "Research"),),
    "plan-slice": (("plan", "Slice Plan"), ("task-plan", "Task Plan")),
    "refine-slice": (("plan", "Slice Plan"), ("task-plan", "Task Plan")),
    "replan-slice": (("plan", "Slice Plan"),),
    "complete-slice": (("slice-summary", "Slice Summary"), ("uat", "UAT")),
    "reassess-roadmap": (("reassessment", "Reassessment"),),
    "validate-milestone": (("milestone-validation", "Milestone Validation"),),
    "complete-milestone": (("milestone-summary", "Milestone Summary"),),
    "rewrite-docs": (("decisions", "Decisions"),),
}


async def inlined_context(inp: PromptInputs, unit_type: str) -> str:
    """The ``{{inlinedContext}}`` of a unit: its manifest's inline artifacts, excerpts, on-demand notes, templates."""
    rows, mid, sid = inp.rows, inp.mid, inp.sid
    blocks: list[str | None] = []

    def add(block: str | None) -> None:
        if block:
            blocks.append(block)

    ctx_rel = paths.milestone_file(mid, "CONTEXT")
    if unit_type == "research-milestone":
        add(inline_block("Milestone Context", ctx_rel, _artifact_text(rows, mid, None, "CONTEXT")))
    elif unit_type == "plan-milestone":
        add(inline_block("Milestone Context", ctx_rel, _artifact_text(rows, mid, None, "CONTEXT")))
        add(
            inline_block(
                "Requirements", paths.root_file("REQUIREMENTS"), _requirements_text(rows), optional=True
            )
        )
        add(
            inline_block(
                "Milestone Research",
                paths.milestone_file(mid, "RESEARCH"),
                _artifact_text(rows, mid, None, "RESEARCH"),
                optional=True,
            )
        )
    elif unit_type in ("validate-milestone", "complete-milestone"):
        add(inline_block("Roadmap", paths.milestone_file(mid, "ROADMAP"), _roadmap_text(rows, mid)))
        add(
            inline_block(
                "Requirements", paths.root_file("REQUIREMENTS"), _requirements_text(rows), optional=True
            )
        )
        for s in rows.milestone_slices(mid):
            add(
                inline_block(
                    f"{s.id} Summary (excerpt)",
                    paths.slice_file(mid, s.id, "SUMMARY"),
                    truncate_at_section_boundary(s.full_summary_md, 3000) if s.full_summary_md else None,
                    optional=True,
                )
            )
            if unit_type == "validate-milestone":
                add(
                    inline_block(
                        f"{s.id} Assessment (excerpt)",
                        paths.slice_file(mid, s.id, "ASSESSMENT"),
                        _artifact_text(rows, mid, s.id, "ASSESSMENT"),
                        optional=True,
                    )
                )
        m = rows.milestones.get(mid)
        if m is not None and unit_type == "validate-milestone":
            classes = [
                ("Contract", m.verification_contract),
                ("Integration", m.verification_integration),
                ("Operational", m.verification_operational),
                ("UAT", m.verification_uat),
            ]
            rows_md = [f"| {c} | {v} |" for c, v in classes if v.strip()]
            add(
                "### Verification Classes (from planning)\n\n"
                + (
                    "| Class | Planned Check |\n|---|---|\n" + "\n".join(rows_md)
                    if rows_md
                    else "No verification classes were planned."
                )
            )
        if m is not None and unit_type == "complete-milestone":
            verdict = (m.validation or {}).get("verdict", "missing")
            add(f"### Validation Status\n\nCurrent DB-backed validation verdict: `{verdict}`.")
        add(_on_demand("decisions", paths.root_file("DECISIONS"), "a decision needs re-evaluation"))
        add(_on_demand("project", paths.root_file("PROJECT"), "the closeout needs project-level context"))
        add(_on_demand("milestone-context", ctx_rel, "a criterion's intent is unclear"))
    elif unit_type == "research-slice":
        add(inline_block("Roadmap", paths.milestone_file(mid, "ROADMAP"), _roadmap_text(rows, mid)))
        add(
            inline_block(
                "Milestone Research",
                paths.milestone_file(mid, "RESEARCH"),
                _artifact_text(rows, mid, None, "RESEARCH"),
                optional=True,
            )
        )
        add(
            inline_block(
                "Slice Context",
                paths.slice_file(mid, sid, "CONTEXT"),
                _artifact_text(rows, mid, sid, "CONTEXT"),
                optional=True,
            )
        )
        add(_on_demand("decisions", paths.root_file("DECISIONS"), "a decision constrains the research"))
    elif unit_type in ("plan-slice", "refine-slice"):
        add(inline_block("Roadmap", paths.milestone_file(mid, "ROADMAP"), _roadmap_text(rows, mid)))
        add(
            inline_block(
                "Slice Research",
                paths.slice_file(mid, sid, "RESEARCH"),
                _artifact_text(rows, mid, sid, "RESEARCH"),
                optional=True,
            )
        )
        add(
            inline_block(
                "Slice Context",
                paths.slice_file(mid, sid, "CONTEXT"),
                _artifact_text(rows, mid, sid, "CONTEXT"),
                optional=True,
            )
        )
        current = inp.slice_row()
        if unit_type == "refine-slice" and current is not None:
            add(f"### Sketch Scope\n\n{current.sketch_scope or current.goal}")
        elif current is not None and current.sketch_scope and inp.unit.params.get("soft_scope"):
            add(f"### Sketch Scope (soft hint)\n\n{current.sketch_scope}")
        add(
            inline_block(
                "Requirements", paths.root_file("REQUIREMENTS"), _requirements_text(rows), optional=True
            )
        )
        add(inline_block("Decisions", paths.root_file("DECISIONS"), _decisions_text(rows), optional=True))
    elif unit_type == "replan-slice":
        add(inline_block("Roadmap", paths.milestone_file(mid, "ROADMAP"), _roadmap_text(rows, mid)))
        add(
            inline_block(
                "Current Slice Plan", paths.slice_file(mid, sid, "PLAN"), _slice_plan_text(rows, mid, sid)
            )
        )
        blocker = next((t for t in rows.slice_tasks(mid, sid) if t.done and t.blocker_discovered), None)
        if blocker is not None:
            add(
                inline_block(
                    f"Blocker Task Summary: {blocker.id}",
                    paths.task_file(mid, sid, blocker.id, "SUMMARY"),
                    truncate_at_section_boundary(blocker.full_summary_md, 4000),
                )
            )
        add(inline_block("Decisions", paths.root_file("DECISIONS"), _decisions_text(rows), optional=True))
    elif unit_type == "complete-slice":
        add(inline_block("Roadmap", paths.milestone_file(mid, "ROADMAP"), _roadmap_text(rows, mid)))
        add(
            inline_block(
                "Slice Context",
                paths.slice_file(mid, sid, "CONTEXT"),
                _artifact_text(rows, mid, sid, "CONTEXT"),
                optional=True,
            )
        )
        add(inline_block("Slice Plan", paths.slice_file(mid, sid, "PLAN"), _slice_plan_text(rows, mid, sid)))
        add(
            inline_block(
                "Requirements", paths.root_file("REQUIREMENTS"), _requirements_text(rows), optional=True
            )
        )
        for rel, content in _task_summaries(rows, mid, sid):
            add(
                inline_block(
                    f"Task Summary: {rel.rsplit('/', 1)[-1][:-11]}",
                    rel,
                    truncate_at_section_boundary(content, 3000),
                )
            )
    elif unit_type == "reassess-roadmap":
        done = inp.unit.params.get("completed_slice", sid)
        add(inline_block("Current Roadmap", paths.milestone_file(mid, "ROADMAP"), _roadmap_text(rows, mid)))
        add(
            inline_block(
                "Slice Context",
                paths.slice_file(mid, done, "CONTEXT"),
                _artifact_text(rows, mid, done, "CONTEXT"),
                optional=True,
            )
        )
        done_row = rows.slices.get(f"{mid}/{done}")
        add(
            inline_block(
                f"{done} Summary (excerpt)",
                paths.slice_file(mid, done, "SUMMARY"),
                truncate_at_section_boundary(done_row.full_summary_md, 4000) if done_row else None,
            )
        )
        add(_on_demand("project", paths.root_file("PROJECT"), "the assessment needs project-level context"))
        add(
            _on_demand("requirements", paths.root_file("REQUIREMENTS"), "requirement coverage needs checking")
        )
        add(
            _on_demand(
                "decisions", paths.root_file("DECISIONS"), "a decision constrains the remaining slices"
            )
        )
    elif unit_type == "run-uat":
        uat_slice = inp.slice_row()
        add(
            inline_block(
                "UAT Spec",
                paths.slice_file(mid, sid, "UAT"),
                uat_slice.uat_content if uat_slice else None,
            )
        )
        add(
            inline_block(
                f"{sid} Summary (excerpt)",
                paths.slice_file(mid, sid, "SUMMARY"),
                truncate_at_section_boundary(uat_slice.full_summary_md, 3000) if uat_slice else None,
                optional=True,
            )
        )
        add(_on_demand("project", paths.root_file("PROJECT"), "a check needs project-level context"))
    for name, label in _TEMPLATES.get(unit_type, ()):
        add(template(inp.prompts, name, label))
    knowledge = await _read_optional(inp.workspace, paths.root_file("KNOWLEDGE"))
    if knowledge and unit_type in (
        "research-milestone",
        "plan-milestone",
        "plan-slice",
        "research-slice",
        "refine-slice",
    ):
        add(inline_block("Project Knowledge", paths.root_file("KNOWLEDGE"), knowledge))
    raw = INLINED_CONTEXT_HEADING + "\n\n" + "\n\n---\n\n".join(b for b in blocks if b)
    budget = min(MAX_PREAMBLE_CHARS, compute_budgets(inp.context_window).inline_context_chars)
    return truncate_at_section_boundary(raw, budget)  # capPreamble


def _executor_constraints(inp: PromptInputs) -> str:
    """``formatExecutorConstraints`` (``auto-prompts.ts:627``)."""
    b = compute_budgets(inp.context_window)
    return "\n".join(
        [
            "## Executor Context Constraints",
            "",
            f"The agent that executes each task has a **{round(inp.context_window / 1000)}K token** context window.",
            f"- Recommended task count for this slice: **1–{b.task_count_max} tasks**",
            f"- Each task gets ~{round(b.inline_context_chars / 1000)}K chars of inline context (plans, code, decisions)",
            "- Keep individual tasks completable within a single context window — if a task needs more context than fits, split it",
        ]
    )


def _source_file_paths(inp: PromptInputs, unit_type: str) -> str:
    """``buildSourceFilePaths`` (``auto-prompts.ts:699``) over the rows."""
    rows, mid, sid = inp.rows, inp.mid, inp.sid
    lines: list[str] = []
    if _project_text(rows):
        lines.append(f"- **Project**: `{paths.root_file('PROJECT')}`")
    if rows.requirements:
        lines.append(f"- **Requirements**: `{paths.root_file('REQUIREMENTS')}`")
    if rows.decisions:
        lines.append(f"- **Decisions**: `{paths.root_file('DECISIONS')}`")
    if rows.has_artifact(mid, None, "CONTEXT"):
        lines.append(f"- **Milestone Context**: `{paths.milestone_file(mid, 'CONTEXT')}`")
    if rows.milestone_slices(mid):
        lines.append(f"- **Roadmap**: `{paths.milestone_file(mid, 'ROADMAP')}`")
    if sid and rows.has_artifact(mid, sid, "RESEARCH"):
        lines.append(f"- **Slice Research**: `{paths.slice_file(mid, sid, 'RESEARCH')}`")
    elif not sid and rows.has_artifact(mid, None, "RESEARCH"):
        lines.append(f"- **Milestone Research**: `{paths.milestone_file(mid, 'RESEARCH')}`")
    return (
        "\n".join(lines)
        or "- Use the Grep/Glob/Read tools to identify the relevant source files before planning."
    )


def _activation(
    inp: PromptInputs, unit_type: str, extra: Sequence[str | None] = (), skills_used: Sequence[str] = ()
) -> str:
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
    return block or DEFAULT_SKILL_ACTIVATION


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
        "visionAsk": VISION_ASK,
        "skillActivation": DEFAULT_SKILL_ACTIVATION,
    }
    merged = {**defaults, **{k: ("" if v is None else str(v)) for k, v in values.items()}}
    return inp.prompts.render(f"pi/prompts/{name}", merged).strip()


# ---------------------------------------------------------------------------------- unit builders
async def build_research_milestone(inp: PromptInputs) -> str:
    """``buildResearchMilestonePrompt`` (``auto-prompts.ts:2030``)."""
    ctx = await inlined_context(inp, "research-milestone")
    on_demand = (
        "### On-demand Planning Context\n\nBroader project context is available if the research needs it. "
        "Read only the specific source that answers the question:\n\n"
        f"- `{paths.root_file('PROJECT')}` — product/project narrative\n"
        f"- `{paths.root_file('REQUIREMENTS')}` — requirement status and acceptance criteria\n"
        f"- `{paths.root_file('DECISIONS')}` — active architecture/product decisions"
    )
    return _render(
        inp,
        "research-milestone",
        {
            "workingDirectory": inp.working_directory,
            "milestoneId": inp.mid,
            "milestoneTitle": inp.milestone_title(),
            "inlinedContext": f"{ctx}\n\n---\n\n{on_demand}",
            "skillActivation": _activation(inp, "research-milestone"),
            **skill_discovery_vars(inp.prompts, inp.config),
        },
    )


async def build_plan_milestone(inp: PromptInputs) -> str:
    """``buildPlanMilestonePrompt`` (``auto-prompts.ts:2163``)."""
    return _render(
        inp,
        "plan-milestone",
        {
            "workingDirectory": inp.working_directory,
            "milestoneId": inp.mid,
            "milestoneTitle": inp.milestone_title(),
            "inlinedContext": await inlined_context(inp, "plan-milestone"),
            "outputPath": paths.milestone_file(inp.mid, "ROADMAP"),
            "projectGsdPath": paths.GSD,
            "secretsOutputPath": paths.milestone_file(inp.mid, "SECRETS"),
            "sourceFilePaths": _source_file_paths(inp, "plan-milestone"),
            "skillActivation": _activation(inp, "plan-milestone"),
            **skill_discovery_vars(inp.prompts, inp.config),
        },
    )


async def build_research_slice(inp: PromptInputs) -> str:
    """``buildResearchSlicePrompt`` (``auto-prompts.ts:2363``)."""
    return _render(
        inp,
        "research-slice",
        {
            "workingDirectory": inp.working_directory,
            "milestoneId": inp.mid,
            "sliceId": inp.sid,
            "sliceTitle": inp.slice_title(),
            "inlinedContext": await inlined_context(inp, "research-slice"),
            "dependencySummaries": _dependency_summaries(inp.rows, inp.mid, inp.sid),
            "scoutAgentType": "scout",
            "slicePath": paths.slice_dir(inp.mid, inp.sid),
            "skillActivation": _activation(inp, "research-slice"),
            **skill_discovery_vars(inp.prompts, inp.config),
        },
    )


async def build_plan_slice(inp: PromptInputs, *, refine: bool = False) -> str:
    """``buildPlanSlicePrompt`` / ``buildRefineSlicePrompt`` (``auto-prompts.ts:2704``, ``2742``)."""
    name = "refine-slice" if refine else "plan-slice"
    return _render(
        inp,
        name,
        {
            "workingDirectory": inp.working_directory,
            "milestoneId": inp.mid,
            "sliceId": inp.sid,
            "sliceTitle": inp.slice_title(),
            "inlinedContext": await inlined_context(inp, name),
            "dependencySummaries": _dependency_summaries(inp.rows, inp.mid, inp.sid),
            "outputPath": paths.slice_file(inp.mid, inp.sid, "PLAN"),
            "sourceFilePaths": _source_file_paths(inp, name),
            "repoRegistry": "",
            "executorContextConstraints": _executor_constraints(inp),
            "commitInstruction": COMMIT_INSTRUCTION,
            "skillActivation": _activation(inp, name),
        },
    )


async def build_execute_task(inp: PromptInputs) -> str:
    """``buildExecuteTaskPrompt`` (``auto-prompts.ts:2890``)."""
    rows, mid, sid, tid = inp.rows, inp.mid, inp.sid, inp.tid
    task = rows.tasks.get(f"{mid}/{sid}/{tid}")
    if task is None:
        raise KeyError(f"task {mid}/{sid}/{tid} not in rows")
    from gsd_langgraph.pi.render import render_task_plan

    plan_rel = paths.slice_file(mid, sid, "PLAN")
    task_rel = paths.task_file(mid, sid, tid, "PLAN")
    task_plan = render_task_plan(task, [g for g in rows.slice_gates(mid, sid) if g.task_id == tid])
    task_plan_inline = "\n".join(
        [
            "## Inlined Task Plan (authoritative local execution contract)",
            f"Source: {task_rel}",
            "",
            task_plan.strip(),
        ]
    )
    prior = _task_summaries(rows, mid, sid, before=tid)
    budgets = compute_budgets(inp.context_window)
    carry = carry_forward_section(prior)
    if len(carry) > int(budgets.inline_context_chars * 0.4):
        carry = truncate_at_section_boundary(carry, int(budgets.inline_context_chars * 0.4))
    knowledge = await _read_optional(inp.workspace, paths.root_file("KNOWLEDGE"))
    decisions_on_demand = (
        "### On-demand Decisions Template\n\nIf this task records a durable architecture or product decision, read "
        "`templates/decisions.md` before calling `capture_thought` or `gsd_decision_save`."
    )
    templates = "\n\n---\n\n".join(
        b
        for b in (
            template(inp.prompts, "task-summary", "Task Summary"),
            decisions_on_demand,
            inline_block("Project Knowledge", paths.root_file("KNOWLEDGE"), knowledge, optional=True),
        )
        if b
    )
    runtime = await _read_optional(inp.workspace, paths.root_file("RUNTIME"))
    runtime_ctx = f"### Runtime Context\nSource: `.gsd/RUNTIME.md`\n\n{runtime.strip()}" if runtime else ""
    overrides = [o for o in rows.overrides.values() if not o.resolved]
    overrides_section = (
        "## Active Overrides\n\n" + "\n\n".join(f"- {o.content}" for o in overrides) if overrides else ""
    )
    phase_anchor = ""
    if task.reopen_reason:
        phase_anchor = f"## Reopen Reason\n\n{task.reopen_reason}\n\n---\n\n"
    if task.recovery:
        phase_anchor = f"## Task Recovery\n\n{json.dumps(task.recovery, indent=2)}\n\n---\n\n" + phase_anchor
    pending = {g.gate_id for g in pending_gates(rows, mid, sid, "execute-task", tid)}
    gates_block = render_gates_to_close(gates_for_turn(inp.prompts, "execute-task"), pending, allow_omit=True)
    research_rel = paths.slice_file(mid, sid, "RESEARCH")
    on_demand = (
        f"## On-demand Slice Research\n\nSlice research is available at `{research_rel}`. Read it only if the task plan "
        "lacks a detail you need."
        if rows.has_artifact(mid, sid, "RESEARCH")
        else ""
    )
    inline_budget = min(MAX_PREAMBLE_CHARS, budgets.inline_context_chars)
    remaining = max(0, inline_budget - len(task_plan_inline))
    slice_excerpt = truncate_at_section_boundary(
        slice_execution_excerpt(_slice_plan_text(rows, mid, sid), plan_rel), remaining
    )
    remaining = max(0, remaining - len(slice_excerpt))
    templates = truncate_at_section_boundary(templates, remaining) if remaining else ""
    return _render(
        inp,
        "execute-task",
        {
            "overridesSection": overrides_section,
            "runtimeContext": runtime_ctx,
            "phaseAnchorSection": phase_anchor,
            "workingDirectory": inp.working_directory,
            "milestoneId": mid,
            "sliceId": sid,
            "sliceTitle": inp.slice_title(),
            "taskId": tid,
            "taskTitle": task.title or tid,
            "planPath": plan_rel,
            "taskPlanPath": task_rel,
            "taskPlanInline": task_plan_inline,
            "slicePlanExcerpt": slice_excerpt,
            "carryForwardSection": carry,
            "resumeSection": "",
            "priorTaskLines": "\n".join(f"- `{rel}`" for rel, _ in prior) or "- (no prior tasks)",
            "onDemandContext": on_demand,
            "taskSummaryPath": paths.task_file(mid, sid, tid, "SUMMARY"),
            "inlinedTemplates": templates,
            "verificationBudget": f"~{round(budgets.verification_chars / 1000)}K chars",
            "gatesToClose": gates_block,
            "skillActivation": _activation(inp, "execute-task", skills_used=()),
        },
    )


async def build_complete_slice(inp: PromptInputs) -> str:
    """``buildCompleteSlicePrompt`` (``auto-prompts.ts:3178``)."""
    pending = {g.gate_id for g in pending_gates(inp.rows, inp.mid, inp.sid, "complete-slice")}
    return _render(
        inp,
        "complete-slice",
        {
            "workingDirectory": inp.working_directory,
            "milestoneId": inp.mid,
            "sliceId": inp.sid,
            "sliceTitle": inp.slice_title(),
            "slicePath": paths.slice_dir(inp.mid, inp.sid),
            "inlinedContext": await inlined_context(inp, "complete-slice"),
            "gatesToClose": render_gates_to_close(
                gates_for_turn(inp.prompts, "complete-slice"), pending, allow_omit=True
            ),
            "sliceSummaryPath": paths.slice_file(inp.mid, inp.sid, "SUMMARY"),
            "sliceUatPath": paths.slice_file(inp.mid, inp.sid, "UAT"),
            "skillActivation": _activation(inp, "complete-slice"),
        },
    )


async def build_run_uat(inp: PromptInputs) -> str:
    """``buildRunUatPrompt`` (``auto-prompts.ts:3885``)."""
    uat_type = inp.unit.params.get("uat_type", "artifact-driven")
    presentation = {
        "surface": "provider-tools",
        "presentedTools": ["gsd_uat_exec", "gsd_uat_result_save"],
        "toolPresentationPlanId": f"run-uat:{inp.mid}/{inp.sid}",
    }
    return _render(
        inp,
        "run-uat",
        {
            "workingDirectory": inp.working_directory,
            "milestoneId": inp.mid,
            "sliceId": inp.sid,
            "inlinedContext": await inlined_context(inp, "run-uat"),
            "uatPath": paths.slice_file(inp.mid, inp.sid, "UAT"),
            "uatResultPath": paths.slice_file(inp.mid, inp.sid, "ASSESSMENT"),
            "uatType": uat_type,
            "toolPresentationPlanId": presentation["toolPresentationPlanId"],
            "canonicalPresentation": json.dumps(presentation, indent=2),
            "skillActivation": _activation(inp, "run-uat"),
        },
    )


async def build_reassess_roadmap(inp: PromptInputs) -> str:
    """``buildReassessRoadmapPrompt`` (``auto-prompts.ts:4008``)."""
    done = inp.unit.params.get("completed_slice", inp.sid)
    deferred = [c for c in inp.rows.captures.values() if c.classification == "defer"]
    return _render(
        inp,
        "reassess-roadmap",
        {
            "workingDirectory": inp.working_directory,
            "milestoneId": inp.mid,
            "completedSliceId": done,
            "inlinedContext": await inlined_context(inp, "reassess-roadmap"),
            "deferredCaptures": "\n".join(f"- {c.id}: {c.text}" for c in deferred) or "(none)",
            "assessmentPath": paths.slice_file(inp.mid, done, "ASSESSMENT"),
            "roadmapPath": paths.milestone_file(inp.mid, "ROADMAP"),
            "commitInstruction": COMMIT_INSTRUCTION,
            "skillActivation": _activation(inp, "reassess-roadmap"),
        },
    )


async def build_replan_slice(inp: PromptInputs) -> str:
    """``buildReplanSlicePrompt`` (``auto-prompts.ts:3811``)."""
    captures = [c for c in inp.rows.captures.values() if c.classification == "replan"]
    return _render(
        inp,
        "replan-slice",
        {
            "workingDirectory": inp.working_directory,
            "milestoneId": inp.mid,
            "sliceId": inp.sid,
            "sliceTitle": inp.slice_title(),
            "inlinedContext": await inlined_context(inp, "replan-slice"),
            "captureContext": "\n".join(f"- {c.id}: {c.text}" for c in captures) or "(none)",
            "planPath": paths.slice_file(inp.mid, inp.sid, "PLAN"),
            "replanPath": paths.slice_file(inp.mid, inp.sid, "REPLAN"),
        },
    )


async def build_replan_task(inp: PromptInputs) -> str:
    """``buildTaskRecoveryReplanPrompt`` (``auto-prompts.ts:2857``)."""
    from gsd_langgraph.pi.render import render_task_plan

    task = inp.rows.tasks[f"{inp.mid}/{inp.sid}/{inp.tid}"]
    recovery = task.recovery or {}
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
            "recoveryContext": "## Recovery Context\n\n" + json.dumps(recovery, indent=2),
            "taskPlanPath": paths.task_file(inp.mid, inp.sid, inp.tid, "PLAN"),
            "taskPlanInline": render_task_plan(task, []).strip(),
        },
    )


async def build_validate_milestone(inp: PromptInputs, reviewer_reports: str = "") -> str:
    """``buildValidateMilestonePrompt`` (``auto-prompts.ts:3529``), the synthesis prompt with the reviewers' reports."""
    m = inp.rows.milestones.get(inp.mid)
    mv = gates_for_turn(inp.prompts, "validate-milestone")
    return _render(
        inp,
        "validate-milestone",
        {
            "workingDirectory": inp.working_directory,
            "milestoneId": inp.mid,
            "milestoneTitle": inp.milestone_title(),
            "remediationRound": str(m.remediation_rounds if m else 0),
            "inlinedContext": await inlined_context(inp, "validate-milestone"),
            "gatesToEvaluate": render_gates_to_close(mv, {g.id for g in mv}, allow_omit=False),
            "roadmapPath": paths.milestone_file(inp.mid, "ROADMAP"),
            "validationPath": paths.milestone_file(inp.mid, "VALIDATION"),
            "currentSourceRevision": inp.unit.params.get("source_revision", "sha256:unavailable"),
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


async def build_complete_milestone(inp: PromptInputs) -> str:
    """``buildCompleteMilestonePrompt`` (``auto-prompts.ts:3351``)."""
    learnings_rel = paths.milestone_file(inp.mid, "LEARNINGS")
    raw = inp.prompts.data("pi/extract-learnings.toml")["steps.raw"]["text"]
    steps = (
        raw.replace("\\`", "`")
        .replace("${ctx.milestoneId}", inp.mid)
        .replace("${ctx.relativeOutputPath}", learnings_rel)
    )
    return _render(
        inp,
        "complete-milestone",
        {
            "workingDirectory": inp.working_directory,
            "milestoneId": inp.mid,
            "milestoneTitle": inp.milestone_title(),
            "roadmapPath": paths.milestone_file(inp.mid, "ROADMAP"),
            "inlinedContext": await inlined_context(inp, "complete-milestone"),
            "milestoneSummaryPath": paths.milestone_file(inp.mid, "SUMMARY"),
            "verificationFailedPath": paths.milestone_file(inp.mid, "VERIFICATION-FAILED"),
            "extractLearningsSteps": steps,
            "skillActivation": _activation(inp, "complete-milestone"),
        },
    )


async def build_rewrite_docs(inp: PromptInputs) -> str:
    """``buildRewriteDocsPrompt`` (``auto-prompts.ts:4520``)."""
    overrides = [o for o in inp.rows.overrides.values() if not o.resolved]
    docs = [paths.root_file("DECISIONS"), paths.root_file("REQUIREMENTS"), paths.root_file("PROJECT")]
    if inp.mid:
        docs.insert(0, paths.milestone_file(inp.mid, "ROADMAP"))
        for s in inp.rows.milestone_slices(inp.mid):
            if not s.done and (s.planned or inp.rows.slice_tasks(inp.mid, s.id)):
                docs.append(paths.slice_file(inp.mid, s.id, "PLAN"))
    return _render(
        inp,
        "rewrite-docs",
        {
            "workingDirectory": inp.working_directory,
            "milestoneId": inp.mid,
            "milestoneTitle": inp.milestone_title(),
            "overrideContent": "\n\n".join(f"### {o.id}\n\n{o.content}" for o in overrides),
            "documentList": "\n".join(f"- `{d}`" for d in docs),
        },
    )


async def build_triage_captures(inp: PromptInputs) -> str:
    """The triage prompt (``triage-captures.md``) over the pending captures."""
    pending = [c for c in inp.rows.captures.values() if c.status == "pending"]
    return _render(
        inp,
        "triage-captures",
        {
            "pendingCaptures": "\n".join(f"- **{c.id}**: {c.text}" for c in pending),
            "currentPlan": (_slice_plan_text(inp.rows, inp.mid, inp.sid) if inp.sid else None)
            or "(no active slice plan)",
            "roadmapContext": (_roadmap_text(inp.rows, inp.mid) if inp.mid else None) or "(no roadmap)",
        },
    )


def structured_flag(inp: PromptInputs) -> str:
    """``{{structuredQuestionsAvailable}}``: ``"true"`` when the unit has the ask tool."""
    return "true" if inp.structured_questions else "false"


async def build_guided_discuss_milestone(inp: PromptInputs) -> str:
    """``buildDiscussMilestonePrompt`` (``auto-prompts.ts:1829``)."""
    ctx = await _discuss_milestone_context(inp)
    return _render(
        inp,
        "guided-discuss-milestone",
        {
            "workingDirectory": inp.working_directory,
            "milestoneId": inp.mid,
            "milestoneTitle": inp.milestone_title(),
            "structuredQuestionsAvailable": structured_flag(inp),
            "inlinedTemplates": f"{ctx}\n\n---\n\n{template(inp.prompts, 'context', 'Context')}",
            "fastPathInstruction": "",
            "commitInstruction": COMMIT_INSTRUCTION,
        },
    )


async def _discuss_milestone_context(inp: PromptInputs) -> str:
    # unit-context-manifest.ts:391-402 (discuss-milestone inlines project, requirements, decisions, context)
    blocks = [
        inline_block("Project", paths.root_file("PROJECT"), _project_text(inp.rows), optional=True),
        inline_block(
            "Requirements", paths.root_file("REQUIREMENTS"), _requirements_text(inp.rows), optional=True
        ),
        inline_block("Decisions", paths.root_file("DECISIONS"), _decisions_text(inp.rows), optional=True),
        inline_block(
            "Milestone Context (draft)",
            paths.milestone_file(inp.mid, "CONTEXT-DRAFT"),
            _artifact_text(inp.rows, inp.mid, None, "CONTEXT-DRAFT"),
            optional=True,
        ),
    ]
    present = [b for b in blocks if b]
    return (
        INLINED_CONTEXT_HEADING + "\n\n" + "\n\n---\n\n".join(present) if present else INLINED_CONTEXT_HEADING
    )


async def build_guided_discuss_slice(inp: PromptInputs) -> str:
    """The guided slice discussion (``guided-discuss-slice.md``)."""
    ctx = await inlined_context(inp, "research-slice")
    return _render(
        inp,
        "guided-discuss-slice",
        {
            "milestoneId": inp.mid,
            "sliceId": inp.sid,
            "sliceTitle": inp.slice_title(),
            "inlinedContext": ctx,
            "inlinedTemplates": template(inp.prompts, "slice-context", "Slice Context"),
            "sliceDirPath": paths.slice_dir(inp.mid, inp.sid),
            "structuredQuestionsAvailable": structured_flag(inp),
            "commitInstruction": COMMIT_INSTRUCTION,
        },
    )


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
            "inlinedTemplates": template(inp.prompts, "research", "Research"),
        },
    )


async def build_guided_discuss_project(inp: PromptInputs) -> str:
    """``buildDiscussProjectPrompt`` (``auto-prompts.ts:1934``)."""
    return _render(
        inp,
        "guided-discuss-project",
        {
            "workingDirectory": inp.working_directory,
            "structuredQuestionsAvailable": structured_flag(inp),
            "inlinedTemplates": template(inp.prompts, "project", "Project"),
            "commitInstruction": COMMIT_INSTRUCTION,
        },
    )


async def build_guided_discuss_requirements(inp: PromptInputs) -> str:
    """``buildDiscussRequirementsPrompt`` (``auto-prompts.ts:1954``)."""
    return _render(
        inp,
        "guided-discuss-requirements",
        {
            "workingDirectory": inp.working_directory,
            "structuredQuestionsAvailable": structured_flag(inp),
            "inlinedTemplates": template(inp.prompts, "requirements", "Requirements"),
            "commitInstruction": COMMIT_INSTRUCTION,
        },
    )


def _discuss_templates(prompts: PromptRegistry) -> str:
    # guided-flow.ts:1082-1090
    return "\n\n---\n\n".join(
        template(prompts, n, label)
        for n, label in (
            ("project", "Project"),
            ("requirements", "Requirements"),
            ("context", "Context"),
            ("roadmap", "Roadmap"),
            ("decisions", "Decisions"),
        )
    )


async def build_discuss(inp: PromptInputs, *, preamble: str = "", vision: str = "") -> str:
    """``buildDiscussPrompt`` (``guided-flow.ts:1082``): the interactive new-project / new-milestone discussion."""
    return _render(
        inp,
        "discuss",
        {
            "milestoneId": inp.mid,
            "preamble": preamble or (f"The user opened with: {vision}" if vision else ""),
            "preparationContext": "",
            "structuredQuestionsAvailable": structured_flag(inp),
            "contextPath": paths.milestone_file(inp.mid, "CONTEXT"),
            "roadmapPath": paths.milestone_file(inp.mid, "ROADMAP"),
            "inlinedTemplates": _discuss_templates(inp.prompts),
            "commitInstruction": COMMIT_INSTRUCTION,
            "multiMilestoneCommitInstruction": COMMIT_INSTRUCTION,
            "visionAsk": VISION_ASK,
        },
    )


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
            "inlinedTemplates": _discuss_templates(inp.prompts),
            "commitInstruction": COMMIT_INSTRUCTION,
            "multiMilestoneCommitInstruction": COMMIT_INSTRUCTION,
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


def workflow_excerpt(workflow: str, limit: int = 4000) -> str:
    """``buildWorkflowProtocolExcerpt``: the prioritized sections, capped."""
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
            body = (
                body[:limit].rstrip()
                + "\n\n[Workflow protocol excerpt capped; read the source path for omitted details.]"
            )
    lines = ["## GSD Workflow Protocol Excerpt", f"Source: `{WORKFLOW_PATH}`", "", body]
    if len(text) > limit:
        lines += [
            "",
            "[Workflow Protocol Truncated]",
            "The full workflow protocol remains available at the source path above. Read it only if this excerpt "
            "lacks a rule required for the dispatched task.",
        ]
    return "\n".join(lines)


def workflow_dispatch(prompts: PromptRegistry, task: str) -> str:
    """``buildWorkflowDispatchContent``: the protocol excerpt and the task, as a guided dispatch sends them."""
    return "\n".join(
        [
            "Read the following GSD workflow protocol excerpt and execute exactly. Use the source path for a full protocol "
            "read only if the excerpt lacks a required rule.",
            "",
            workflow_excerpt(prompts.text("pi/GSD-WORKFLOW")),
            "",
            "## Your Task",
            "",
            task.strip(),
        ]
    )


def gate_child(inp: PromptInputs, gate_id: str) -> str:
    """The ``tester`` prompt for one pending gate of ``gate-evaluate``."""
    gate = next(g for g in gates_for_turn(inp.prompts, "gate-evaluate") if g.id == gate_id)
    plan = _slice_plan_text(inp.rows, inp.mid, inp.sid) or "(plan file not found)"
    return gate_child_prompt(gate, inp.mid, inp.sid, inp.slice_title(), inp.working_directory, plan)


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
    return apply_language_directive(prompt, language)


__all__ = [
    "BUILDERS",
    "COMMIT_INSTRUCTION",
    "Budgets",
    "PromptInputs",
    "apply_language_directive",
    "build_discuss",
    "build_discuss_headless",
    "build_prompt",
    "build_validate_milestone",
    "carry_forward_section",
    "compute_budgets",
    "gate_child",
    "inlined_context",
    "language_directive",
    "reviewer_prompt",
    "scout_dimension_prompt",
    "slice_execution_excerpt",
    "template",
    "truncate_at_section_boundary",
    "workflow_dispatch",
    "workflow_excerpt",
]
