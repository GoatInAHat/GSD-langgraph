"""Plans: the plan document, the phase scan, the dependency graph and the plan index.

Port of upstream ``plan-document``, ``plan-scan``, ``plan-dependency-graph``,
``file-overlap-partitioner``, the pairing rules of ``core-utils`` and ``phase.cmdPhasePlanIndex``.
:func:`index_phase` returns what ``gsd-tools phase-plan-index`` prints: the plans with their waves
(from ``depends_on``), ``blocked_by`` (halted upstream plans), ``ready`` (every resolved dependency
has a SUMMARY), ``files_modified`` and ``agent_hint``; :func:`partition_by_file_overlap` is the
overlap rule that makes a wave sequential.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

from pydantic import BaseModel, Field

from gsd_langgraph.planning.frontmatter import extract_frontmatter
from gsd_langgraph.planning.phase_id import PHASE_CONTINUATION_SEGMENT_SOURCE
from gsd_langgraph.planning.tree import PlanningTree

# -- the plan document --------------------------------------------------------------------------


class PlanTask(BaseModel):
    """One ``<task>`` of a plan."""

    index: int
    kind: str = "auto"
    type: str | None = None
    name: str | None = None
    planned_files: list[str] = Field(default_factory=list)
    acceptance_criteria: list[str] = Field(default_factory=list)
    done: str | None = None
    tracker_id: str | None = None
    tdd: str | None = None


class PlanDocument(BaseModel):
    """What a PLAN document says: scheduling frontmatter and tasks."""

    objective: str | None = None
    type: str | None = None
    declared_wave: int | None = None
    depends_on: list[str] = Field(default_factory=list)
    autonomous: bool = True
    agent_hint: str | None = None
    files_modified: list[str] = Field(default_factory=list)
    files_deleted: list[str] = Field(default_factory=list)
    gap_closure: bool = False
    tasks: list[PlanTask] = Field(default_factory=list)

    @property
    def task_count(self) -> int:
        """The number of tasks (``len(tasks)``)."""
        return len(self.tasks)


def _tag_attribute(open_tag: str, attr: str) -> str | None:
    m = re.search(rf"\b{attr}\s*=\s*\"([^\"]*)\"|\b{attr}\s*=\s*'([^']*)'", open_tag, re.I)
    if not m:
        return None
    value = (m.group(1) if m.group(1) is not None else m.group(2) or "").strip()
    return value or None


def _element_body(block: str, tag: str) -> str | None:
    m = re.search(rf"<{tag}\s*>([\s\S]*?)</{tag}\s*>", block, re.I)
    return m.group(1) if m else None


def _collapse(value: str | None) -> str | None:
    if value is None:
        return None
    out = re.sub(r"\s+", " ", value).strip()
    return out or None


def _split_files(body: str | None) -> list[str]:
    if body is None:
        return []
    return [p.strip() for p in re.split(r"[,\n]", body) if p.strip()]


def _split_criteria(body: str | None) -> list[str]:
    if body is None:
        return []
    lines = [ln.strip() for ln in re.split(r"\r?\n", body) if ln.strip()]
    return [c for c in (re.sub(r"^[-*]\s*", "", ln) for ln in lines) if c]


def _parse_xml_tasks(content: str) -> list[PlanTask]:
    openings = list(re.finditer(r"<task(?=[\s>])[^>]*>", content, re.I))
    tasks: list[PlanTask] = []
    for i, match in enumerate(openings):
        start = match.start()
        next_start = openings[i + 1].start() if i + 1 < len(openings) else len(content)
        window = content[start:next_start]
        close = re.search(r"</task\s*>", window, re.I)
        block = window if close is None else window[: close.start()]
        type_ = _tag_attribute(match.group(0), "type")
        if type_ is not None and type_.lower().startswith("checkpoint"):
            tasks.append(PlanTask(index=i + 1, kind="checkpoint", type=type_))
            continue
        tasks.append(
            PlanTask(
                index=i + 1,
                kind="auto",
                type=type_,
                name=_collapse(_element_body(block, "name")),
                planned_files=_split_files(_element_body(block, "files")),
                acceptance_criteria=_split_criteria(_element_body(block, "acceptance_criteria")),
                done=_collapse(_element_body(block, "done")),
                tracker_id=_tag_attribute(match.group(0), "tracker-id"),
                tdd=_tag_attribute(match.group(0), "tdd"),
            )
        )
    return tasks


def _parse_markdown_tasks(content: str) -> list[PlanTask]:
    return [
        PlanTask(index=i + 1, name=_collapse(re.sub(r"^##\s*", "", m.group(0))))
        for i, m in enumerate(re.finditer(r"##\s*Task\s*\d+[^\n]*", content, re.I))
    ]


def _as_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str) and value.strip():
        return [value]
    return []


def parse_plan_document(content: str) -> PlanDocument:
    """Parse one ``*-PLAN.md`` (upstream ``parsePlanDocument``).

    ``tasks`` come from ``<task>`` blocks, or, when there are none, from ``## Task N`` headings.
    ``autonomous`` defaults to true; ``gap_closure`` is true only for the exact value ``true``.
    """
    xml = _parse_xml_tasks(content)
    tasks = xml if xml else _parse_markdown_tasks(content)
    fm = extract_frontmatter(content)
    wave: int | None
    try:
        wave = int(str(fm.get("wave")).strip())
    except (ValueError, TypeError):
        wave = None
    files = fm.get("files_modified") or fm.get("files-modified")
    deleted = fm.get("files_deleted") or fm.get("files-deleted")
    hint = str(fm["agent_hint"]).strip() if "agent_hint" in fm else ""
    obj_match = re.search(r"<objective>\s*\n?\s*(.+)", content)
    objective = (
        obj_match.group(1).strip() if obj_match else (str(fm["objective"]) if fm.get("objective") else None)
    )
    return PlanDocument(
        objective=objective,
        type=str(fm["type"]) if "type" in fm and isinstance(fm["type"], str) else None,
        declared_wave=wave,
        depends_on=_as_list(fm.get("depends_on")),
        autonomous=str(fm["autonomous"]) == "true" if "autonomous" in fm else True,
        agent_hint=hint or None,
        files_modified=_as_list(files),
        files_deleted=_as_list(deleted),
        gap_closure=fm.get("gap_closure") == "true",
        tasks=tasks,
    )


# -- file naming and pairing ------------------------------------------------------------------

_OUTLINE = re.compile(r"-OUTLINE\.md$", re.I)
_PRE_BOUNCE = re.compile(r"\.pre-bounce\.md$", re.I)
_PLAN_REVIEW = re.compile(r"-PLAN-REVIEW\.md$", re.I)


def is_root_summary_file(name: str) -> bool:
    """``NN-MM-SUMMARY.md`` or ``SUMMARY.md``."""
    return name.endswith("-SUMMARY.md") or name == "SUMMARY.md"


def is_nested_summary_file(name: str) -> bool:
    """``SUMMARY-01.md`` (a file under ``plans/``)."""
    return bool(re.match(r"^SUMMARY-\d+.*\.md$", name, re.I) or re.search(r"-SUMMARY-\d+.*\.md$", name, re.I))


def is_root_plan_file(name: str) -> bool:
    """A plan file at the root of a phase directory (the loose ``PLAN`` fallback of upstream included)."""
    if _OUTLINE.search(name) or _PRE_BOUNCE.search(name) or _PLAN_REVIEW.search(name):
        return False
    if name.endswith("-PLAN.md") or name == "PLAN.md":
        return True
    if is_root_summary_file(name):
        return False
    return bool(re.search(r"(^|-)PLAN(-\d+.*)?\.md$", name, re.I))


def is_nested_plan_file(name: str) -> bool:
    """``PLAN-01.md`` under ``plans/``."""
    if _OUTLINE.search(name) or _PRE_BOUNCE.search(name):
        return False
    return bool(re.match(r"^PLAN-\d+.*\.md$", name, re.I) or re.search(r"-PLAN-\d+.*\.md$", name, re.I))


def is_canonical_plan_file(entry: str) -> bool:
    """The strict plan-file predicate: ``*-PLAN.md``, ``PLAN.md`` or a ``plans/PLAN-NN.md``."""
    if entry.startswith("plans/"):
        return is_nested_plan_file(entry[len("plans/") :])
    return entry.endswith("-PLAN.md") or entry == "PLAN.md"


def extract_canonical_plan_id(filename: str) -> str:
    """``02-01-scaffold-PLAN.md`` -> ``02-01``; a name without a phase-plan pair keeps its stem."""
    base = re.sub(
        r"\.md$",
        "",
        re.sub(r"-SUMMARY\.md$", "", re.sub(r"-PLAN\.md$", "", filename, flags=re.I), flags=re.I),
        flags=re.I,
    )
    parts = [p for p in base.split("-") if p]
    token = re.compile(r"^(?:\d{2,}[A-Z]?|\d[A-Z])(?:\.\d+)*$", re.I)
    plan_token = re.compile(rf"^(?:{PHASE_CONTINUATION_SEGMENT_SOURCE}[A-Z]?|\d[A-Z])(?:\.\d+)*$", re.I)
    for i, p in enumerate(parts):
        if token.match(p):
            if i + 1 < len(parts) and plan_token.match(parts[i + 1]):
                return f"{parts[i]}-{parts[i + 1]}"
            break
    return base


def summary_candidates(plan: str) -> list[str]:
    """The SUMMARY file names a plan's completion record may take (marker swap, ``-SUMMARY``, extended, canonical id)."""
    slash = plan.rfind("/")
    directory = plan[: slash + 1] if slash >= 0 else ""
    base = re.sub(r"\.md$", "", plan[len(directory) :], flags=re.I)
    candidates = [
        directory + re.sub("PLAN", "SUMMARY", base, count=1, flags=re.I) + ".md",
        directory + base + "-SUMMARY.md",
    ]
    extended = re.match(r"^(\d+)-PLAN-(\d+)", base, re.I)
    if extended:
        candidates.append(f"{directory}{extended.group(1)}-{extended.group(2)}-SUMMARY.md")
    plan_stem = re.sub(r"-PLAN$", "", base, flags=re.I)
    canonical = extract_canonical_plan_id(base + ".md")
    if canonical != plan_stem:
        candidates.append(f"{directory}{canonical}-SUMMARY.md")
    return candidates


def count_matched_summaries(plan_files: Sequence[str], summary_files: Sequence[str]) -> int:
    """How many plans have a matching SUMMARY (#1988: stray summaries are not counted)."""
    summaries = set(summary_files)
    return sum(1 for plan in plan_files if any(c in summaries for c in summary_candidates(plan)))


def find_unsummarized_plans(plan_files: Sequence[str], summary_files: Sequence[str]) -> list[str]:
    """The plans with no completion record, by the same rule as :func:`count_matched_summaries`."""
    summaries = set(summary_files)
    return [p for p in plan_files if not any(c in summaries for c in summary_candidates(p))]


def find_orphan_summaries(plan_files: Sequence[str], summary_files: Sequence[str]) -> list[str]:
    """The summaries that pair with no plan."""
    claimed = {c for p in plan_files for c in summary_candidates(p)}
    return [s for s in summary_files if s not in claimed]


def summary_pairs_with_any_plan(plan_files: Sequence[str], summary_file: str) -> bool:
    """Whether ``summary_file`` pairs with one of ``plan_files`` (#5542)."""
    return any(count_matched_summaries([p], [summary_file]) > 0 for p in plan_files)


_PLAN_ID_ROW_BOUNDARY = r"(?=\.md|(?!\w|[.-]\d))"


def plan_row_pattern(plan_id: str, *, anchored: bool = False, any_state: bool = False) -> re.Pattern[str]:
    """The checkbox-row regex of one plan id in a ROADMAP ``Plans:`` list (``$1x$2`` ticks it)."""
    box = "[x ]" if any_state else " "
    lead = r"^(\s*-\s*\[)" if anchored else r"(-\s*\[)"
    return re.compile(
        rf"{lead}{box}(\]\s*(?:\*\*)?{re.escape(plan_id)}{_PLAN_ID_ROW_BOUNDARY}(?:\*\*)?)", re.I | re.M
    )


def tick_plan_row(text: str, plan_id: str) -> str:
    """Tick the first unchecked row of ``plan_id`` (line-anchored, never inside a fence)."""
    from gsd_langgraph.planning.markdown import mask_fenced_lines

    pattern = plan_row_pattern(plan_id, anchored=True)
    lines = text.split("\n")
    flags = mask_fenced_lines(text)
    for i, line in enumerate(lines):
        if not flags[i] and pattern.match(line):
            lines[i] = pattern.sub(lambda m: f"{m.group(1)}x{m.group(2)}", line, count=1)
            break
    return "\n".join(lines)


# -- status values of a summary -----------------------------------------------------------------


def _status_word(status: object) -> str:
    if not isinstance(status, str):
        return ""
    return re.sub(r"\s+#.*$", "", status).strip().lower()


def is_halted_status(status: object) -> bool:
    """``status: halted`` (a trailing YAML comment is ignored)."""
    return _status_word(status) == "halted"


def is_blocked_status(status: object) -> bool:
    """``status: blocked`` (a failure record, not a completion record)."""
    return _status_word(status) == "blocked"


def summary_status(content: str | None) -> str:
    """The lower-case frontmatter ``status`` of a SUMMARY (empty when there is none)."""
    if not content:
        return ""
    return _status_word(extract_frontmatter(content).get("status"))


def is_plan_superseded(content: str | None) -> bool:
    """``status: superseded`` in a plan's frontmatter (#2349)."""
    if not content:
        return False
    status = extract_frontmatter(content).get("status")
    return isinstance(status, str) and status.strip().lower() == "superseded"


# -- the scan ---------------------------------------------------------------------------------


class PhaseScan(BaseModel):
    """What a phase directory holds (upstream ``scanPhasePlans``)."""

    plan_count: int = 0
    summary_count: int = 0
    completed: bool = False
    has_nested_plans: bool = False
    plan_files: list[str] = Field(default_factory=list)
    all_plan_files: list[str] = Field(default_factory=list)
    summary_files: list[str] = Field(default_factory=list)
    readable: bool = True


async def scan_phase_plans(tree: PlanningTree, phase_dir: str) -> PhaseScan:
    """Scan ``phase_dir`` (a workspace-relative path) for plans and summaries.

    Plans with ``status: superseded`` are excluded; a SUMMARY with ``status: blocked`` is not a
    completion record.  A directory with no files reads as ``readable=False``.
    """
    all_files = await tree.files(phase_dir, recursive=True)
    if not all_files:
        return PhaseScan(readable=False)
    root_files = [f for f in all_files if "/" not in f]
    nested = [f for f in all_files if f.startswith("plans/") and f.count("/") == 1]
    root_plans = [f for f in root_files if is_root_plan_file(f)]
    root_summaries = [f for f in root_files if is_root_summary_file(f)]
    nested_plans = [f for f in nested if is_nested_plan_file(f[len("plans/") :])]
    nested_summaries = [f for f in nested if is_nested_summary_file(f[len("plans/") :])]
    all_plans = root_plans + nested_plans
    superseded = []
    for f in all_plans:
        text = await tree.read(f"{phase_dir}/{f}")
        if is_plan_superseded(text):
            superseded.append(f)
    plans = [f for f in all_plans if f not in superseded]
    summaries = root_summaries + nested_summaries
    countable = []
    for f in summaries:
        text = await tree.read(f"{phase_dir}/{f}")
        if summary_status(text) != "blocked":
            countable.append(f)
    summary_count = count_matched_summaries(plans, countable)
    return PhaseScan(
        plan_count=len(plans),
        summary_count=summary_count,
        completed=len(all_plans) > 0 and summary_count >= len(plans),
        has_nested_plans=bool(nested_plans),
        plan_files=plans,
        all_plan_files=all_plans,
        summary_files=summaries,
    )


# -- the dependency graph ----------------------------------------------------------------------


def _norm_token(token: object) -> str:
    return str(token).lower()


def _resolve_dependency(
    dep: str, plan_map: dict[str, str], canonical_to_id: dict[str, str], short_form: dict[str, str]
) -> str | None:
    lower = _norm_token(dep)
    if lower in plan_map:
        return plan_map[lower]
    if lower in canonical_to_id:
        return canonical_to_id[lower]
    return short_form.get(lower)


def _build_short_form(plan_ids: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for pid in plan_ids:
        canonical = extract_canonical_plan_id(pid)
        last = canonical.rfind("-")
        if 0 < last < len(canonical) - 1:
            short = _norm_token(canonical[last + 1 :])
            if re.fullmatch(r"\d+", short) and short not in out:
                out[short] = pid
    return out


class HaltNode(BaseModel):
    """A plan for halt propagation: its id, its resolved dependencies and whether its SUMMARY says halted."""

    id: str
    resolved_depends_on: list[str] = Field(default_factory=list)
    halted: bool = False


def compute_halt_propagation(
    nodes: Sequence[HaltNode], precomputed_order: Sequence[str] | None = None
) -> tuple[list[str], dict[str, list[str]]]:
    """Kahn's order and, per plan, the halted plans that transitively block it (#2830).

    A plan on a dependency cycle never reaches indegree zero; it is given a non-empty ``blocked_by``
    so that no consumer can re-admit it as runnable.
    """
    by_id = {n.id: n for n in nodes}
    if precomputed_order is not None:
        order = list(precomputed_order)
    else:
        in_deg = {n.id: 0 for n in nodes}
        adj: dict[str, list[str]] = {n.id: [] for n in nodes}
        for n in nodes:
            for dep in n.resolved_depends_on:
                if dep not in by_id:
                    continue
                adj[dep].append(n.id)
                in_deg[n.id] += 1
        queue = [n.id for n in nodes if in_deg[n.id] == 0]
        head = 0
        while head < len(queue):
            cur = queue[head]
            head += 1
            for nxt in adj[cur]:
                in_deg[nxt] -= 1
                if in_deg[nxt] == 0:
                    queue.append(nxt)
        order = queue
    blocked: dict[str, list[str]] = {}
    for pid in order:
        node = by_id.get(pid)
        if node is None:
            continue
        causes: dict[str, None] = {}
        for dep in node.resolved_depends_on:
            dep_node = by_id.get(dep)
            if dep_node is None:
                continue
            if dep_node.halted:
                causes[dep] = None
            for c in blocked.get(dep, []):
                causes[c] = None
        if causes:
            blocked[pid] = list(causes)
    if len(order) < len(nodes):
        seen = set(order)
        for n in nodes:
            if n.id in seen or n.halted:
                continue
            sorted_causes = sorted({d for d in n.resolved_depends_on if d in by_id})
            blocked[n.id] = sorted_causes or [n.id]
    return order, blocked


def partition_by_file_overlap(items: Sequence[tuple[str, Sequence[str]]]) -> list[list[str]]:
    """First-fit staging of ``(id, files)`` so that no two plans of a stage share a file.

    Port of ``partitionByFileOverlap``.  A wave whose plans land in more than one stage has an
    overlap: the graph runs that wave one plan at a time.
    """
    stages: list[tuple[list[str], set[str]]] = []
    for item_id, files in items:
        file_set = set(files)
        for ids, used in stages:
            if not (file_set & used):
                ids.append(item_id)
                used |= file_set
                break
        else:
            stages.append(([item_id], set(file_set)))
    return [ids for ids, _ in stages]


def wave_has_overlap(plans: Sequence[PlanRecord], wave: Iterable[str]) -> bool:
    """True when two plans of ``wave`` declare a common file in ``files_modified``."""
    members = set(wave)
    items = [(p.id, p.files_modified) for p in plans if p.id in members]
    return len(partition_by_file_overlap(items)) > 1


# -- the index -----------------------------------------------------------------------------------


class PlanRecord(BaseModel):
    """One plan of the index (the fields of ``phase-plan-index``)."""

    id: str
    file: str
    wave: int
    depends_on: list[str] = Field(default_factory=list)
    autonomous: bool = True
    gap_closure: bool = False
    objective: str | None = None
    files_modified: list[str] = Field(default_factory=list)
    files_deleted: list[str] = Field(default_factory=list)
    agent_hint: str | None = None
    task_count: int = 0
    has_summary: bool = False
    halted: bool = False
    blocked_by: list[str] = Field(default_factory=list)
    ready: bool | None = None
    unresolved_dependencies: list[str] = Field(default_factory=list)


class PlanIndex(BaseModel):
    """The plans of a phase, their waves and which can run now."""

    phase: str
    plans: list[PlanRecord] = Field(default_factory=list)
    waves: dict[str, list[str]] = Field(default_factory=dict)
    incomplete: list[str] = Field(default_factory=list)
    runnable: list[str] = Field(default_factory=list)
    ready_plans: list[str] = Field(default_factory=list)
    has_checkpoints: bool = False
    warning: str | None = None
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None

    def plan(self, plan_id: str) -> PlanRecord:
        """The record of ``plan_id``."""
        for p in self.plans:
            if p.id == plan_id:
                return p
        raise KeyError(plan_id)

    def wave_numbers(self) -> list[int]:
        """The wave numbers, ascending."""
        return sorted(int(k) for k in self.waves)


def plan_id_from_file(plan_file: str) -> str:
    """The id of a plan file as the index reports it (``02-01-PLAN.md`` -> ``02-01``)."""
    return plan_file.replace("-PLAN.md", "", 1).replace("PLAN.md", "", 1)


def describe_non_canonical_plans(dir_files: Sequence[str], matched: Sequence[str]) -> str | None:
    """A warning naming plan-shaped files that the canonical grammar does not read (#2893)."""
    matched_set = set(matched)
    near = [
        f
        for f in dir_files
        if re.search(r"PLAN", f, re.I)
        and f.endswith(".md")
        and f not in matched_set
        and not is_root_summary_file(f)
        and not _OUTLINE.search(f)
        and not _PRE_BOUNCE.search(f)
        and not _PLAN_REVIEW.search(f)
    ]
    if not near:
        return None
    return (
        f"{len(near)} file(s) look like plans but do not follow the {{phase}}-{{plan}}-PLAN.md naming convention and are not indexed: "
        + ", ".join(near)
    )


async def index_phase(tree: PlanningTree, phase_dir: str, phase: str) -> PlanIndex:
    """The plan index of one phase (``gsd-tools phase-plan-index``).

    ``phase_dir`` is the workspace-relative phase directory.  Dependencies are resolved in three
    tiers (exact id, canonical id, bare plan number); an unresolved token is named in ``warnings``
    and its plan is never ready.  A dependency cycle is an ``error``.  Waves are the longest path of
    the DAG, counted from 1 (from 0 when any plan declares ``wave: 0``).
    """
    scan = await scan_phase_plans(tree, phase_dir)
    plan_files = sorted(f for f in scan.plan_files if is_canonical_plan_file(f))
    phase_files = await tree.files(phase_dir)
    warning = describe_non_canonical_plans(
        phase_files, [f for f in scan.all_plan_files if is_canonical_plan_file(f)]
    )
    countable = []
    for f in scan.summary_files:
        if summary_status(await tree.read(f"{phase_dir}/{f}")) != "blocked":
            countable.append(f)
    unsummarized = set(find_unsummarized_plans(plan_files, countable))
    summary_by_id: dict[str, str] = {}
    for s in scan.summary_files:
        exact = s.replace("-SUMMARY.md", "").replace("SUMMARY.md", "")
        canonical = extract_canonical_plan_id(s)
        summary_by_id[exact] = s
        if canonical != exact:
            summary_by_id[canonical] = s

    raw: list[tuple[str, str, PlanDocument, bool, bool]] = []
    for plan_file in plan_files:
        pid = plan_id_from_file(plan_file)
        text = await tree.read(f"{phase_dir}/{plan_file}") or ""
        doc = parse_plan_document(text)
        has_summary = plan_file not in unsummarized
        halted = False
        if has_summary:
            summary_file = summary_by_id.get(pid) or summary_by_id.get(extract_canonical_plan_id(plan_file))
            if summary_file is not None:
                halted = is_halted_status(
                    extract_frontmatter(await tree.read(f"{phase_dir}/{summary_file}") or "").get("status")
                )
        raw.append((pid, plan_file, doc, has_summary, halted))

    result = PlanIndex(phase=phase, warning=warning)
    seen: dict[str, str] = {}
    for pid, *_ in raw:
        lower = _norm_token(pid)
        if lower in seen:
            result.error = (
                f"depends_on index collision in phase {phase}: plan IDs '{seen[lower]}' and '{pid}' are identical when "
                "case-folded. Rename one file to avoid ambiguous dependency resolution."
            )
            return result
        seen[lower] = pid

    ids = [r[0] for r in raw]
    plan_map = {_norm_token(i): i for i in ids}
    canonical_to_id = {_norm_token(extract_canonical_plan_id(i)): i for i in ids}
    short_form = _build_short_form(ids)

    in_deg = {i: 0 for i in ids}
    adj: dict[str, list[str]] = {i: [] for i in ids}
    unresolved: list[tuple[str, str]] = []
    resolved_deps: dict[str, list[str]] = {}
    for pid, _file, doc, _hs, _h in raw:
        resolved_deps[pid] = []
        for dep in doc.depends_on:
            target = _resolve_dependency(dep, plan_map, canonical_to_id, short_form)
            if target is None:
                unresolved.append((pid, str(dep)))
                continue
            adj[target].append(pid)
            in_deg[pid] += 1
            resolved_deps[pid].append(target)
    level: dict[str, int] = {}
    queue = [i for i in ids if in_deg[i] == 0]
    for i in queue:
        level[i] = 0
    head = 0
    while head < len(queue):
        cur = queue[head]
        head += 1
        for nxt in adj[cur]:
            level[nxt] = max(level.get(nxt, -1), level[cur] + 1)
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                queue.append(nxt)
    if len(queue) < len(ids):
        cycle = [i for i in ids if i not in level]
        result.error = f"depends_on cycle detected in phase {phase} — cycle involves: {', '.join(cycle)}"
        return result

    nodes = [
        HaltNode(id=pid, resolved_depends_on=resolved_deps[pid], halted=halted)
        for pid, _f, _d, _s, halted in raw
    ]
    _order, blocked_by = compute_halt_propagation(nodes, queue)

    offset = 0 if any(r[2].declared_wave == 0 for r in raw) else 1
    by_plan = {pid: (doc, has_summary) for pid, _f, doc, has_summary, _h in raw}
    unresolved_by_plan: dict[str, list[str]] = {}
    for plan, token in unresolved:
        unresolved_by_plan.setdefault(plan, []).append(token)
        result.warnings.append(
            f"Plan {plan}: depends_on token {token!r} does not resolve to any plan in this phase — edge dropped, wave placement for this plan may be unreliable"
        )

    for pid, plan_file, doc, has_summary, halted in raw:
        if not doc.autonomous:
            result.has_checkpoints = True
        blocked = blocked_by.get(pid, [])
        missing = [dep for dep in resolved_deps[pid] if not by_plan[dep][1]]
        missing += unresolved_by_plan.get(pid, [])
        is_ready = not blocked and not missing
        if not has_summary:
            result.incomplete.append(pid)
            if not blocked:
                result.runnable.append(pid)
            if is_ready:
                result.ready_plans.append(pid)
        computed = level.get(pid, 0) + offset
        if doc.declared_wave is not None and doc.declared_wave != computed and pid not in unresolved_by_plan:
            result.warnings.append(
                f"Plan {pid}: declared wave: {doc.declared_wave} but depends_on DAG places it in wave {computed}"
            )
        record = PlanRecord(
            id=pid,
            file=plan_file,
            wave=computed,
            depends_on=[
                by_plan_id if (by_plan_id := plan_map.get(_norm_token(d))) else d for d in doc.depends_on
            ],
            autonomous=doc.autonomous,
            gap_closure=doc.gap_closure,
            objective=doc.objective,
            files_modified=doc.files_modified,
            files_deleted=doc.files_deleted,
            agent_hint=doc.agent_hint,
            task_count=doc.task_count,
            has_summary=has_summary,
            halted=halted,
            blocked_by=blocked,
        )
        if not has_summary:
            record.ready = is_ready
            record.unresolved_dependencies = missing
        result.plans.append(record)
        result.waves.setdefault(str(computed), []).append(pid)
    return result


# -- discovery: which plans of a phase to dispatch ----------------------------------------------


class WaveSelection(BaseModel):
    """The plans an execute run may dispatch, and why the others were left out.

    ``plans`` are the incomplete, unblocked, ready plans (of one wave when ``wave`` was given, and only
    gap-closure plans with ``gaps_only``).  ``skipped_blocked`` are plans transitively blocked by a
    halted plan; ``skipped_not_ready`` pairs each plan that has direct dependencies without a SUMMARY
    with those predecessors, named as the ready-wave gate reports them (#4628).  ``waiting`` is true when
    nothing is dispatchable only because predecessors are incomplete: the phase is *waiting*, not
    finished, and no completion state follows from it.
    """

    plans: list[PlanRecord] = Field(default_factory=list)
    skipped_blocked: list[PlanRecord] = Field(default_factory=list)
    skipped_not_ready: list[tuple[str, list[str]]] = Field(default_factory=list)
    waiting: bool = False
    all_summarized: bool = False
    messages: list[str] = Field(default_factory=list)

    @property
    def waves(self) -> list[list[str]]:
        """The selected plan ids grouped by wave, ascending."""
        grouped: dict[int, list[str]] = {}
        for p in self.plans:
            grouped.setdefault(p.wave, []).append(p.id)
        return [grouped[w] for w in sorted(grouped)]


def select_plans_to_execute(
    index: PlanIndex, *, gaps_only: bool = False, wave: int | None = None
) -> WaveSelection:
    """Apply upstream's discovery filters to a plan index.

    Incomplete plans only (``has_summary`` false); ``gaps_only`` keeps ``gap_closure`` plans; ``wave``
    keeps one wave.  A plan blocked by a halted plan is skipped, and a plan that is not ``ready`` is skipped
    by name and never dispatched in this run, even when a later wave is ready (readiness is transitive).
    """
    sel = WaveSelection()
    candidates = [p for p in index.plans if not p.has_summary]
    if gaps_only:
        candidates = [p for p in candidates if p.gap_closure]
    if wave is not None:
        candidates = [p for p in candidates if p.wave == wave]
    sel.all_summarized = not candidates
    for p in candidates:
        if p.blocked_by:
            sel.skipped_blocked.append(p)
            sel.messages.append(f"Skipping {p.id}: blocked by halted plan {', '.join(p.blocked_by)}")
        elif p.ready is False:
            sel.skipped_not_ready.append((p.id, list(p.unresolved_dependencies)))
            sel.messages.append(
                f"Skipping {p.id}: incomplete predecessor {', '.join(p.unresolved_dependencies)}"
            )
        else:
            sel.plans.append(p)
    if not sel.plans and sel.skipped_not_ready and not sel.skipped_blocked and wave is None and not gaps_only:
        waiting = ", ".join(sorted({d for _, deps in sel.skipped_not_ready for d in deps}))
        ids = ", ".join(i for i, _ in sel.skipped_not_ready)
        sel.waiting = True
        sel.messages.append(
            f"Phase waiting: {ids} await incomplete predecessors {waiting} — dispatch the ready wave, then re-run."
        )
    return sel


def incomplete_after_wave(index: PlanIndex, *, gaps_only: bool = False) -> list[str]:
    """After a selected wave ran: the plans still incomplete anywhere in the phase (partial-wave rule: if any remain, stop, skip verification and completion)."""
    return [p.id for p in index.plans if not p.has_summary and (p.gap_closure or not gaps_only)]
