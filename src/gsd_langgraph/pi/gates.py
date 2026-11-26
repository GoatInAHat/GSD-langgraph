"""Quality gates: the registry of ``gate-registry.ts`` and how ``auto-prompts.ts`` renders them.

Each gate is owned by one workflow turn: Q3 and Q4 by ``gate-evaluate``, Q5-Q7 by
``execute-task``, Q8 by ``complete-slice``, MV01-MV04 by ``validate-milestone``.  The owner unit's
prompt lists the gates still pending for it, and the post-unit step does not pass the unit while
one of its pending gates has no verdict.  The questions, guidance lines and section headers are
upstream's, carried as X1 data in ``prompts/data/pi/gates.toml``; ids, scopes and owners are code
(``gate-registry.ts:45-168``).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from gsd_langgraph.pi.state import Gate, PiRows, RowOp, gate_key, put
from gsd_langgraph.prompts.registry import PromptRegistry

OwnerTurn = Literal["gate-evaluate", "execute-task", "complete-slice", "validate-milestone"]

# gate-registry.ts:45-168: id -> (scope, owner turn), in declaration order.
_REGISTRY: tuple[tuple[str, str, OwnerTurn], ...] = (
    ("Q3", "slice", "gate-evaluate"),
    ("Q4", "slice", "gate-evaluate"),
    ("Q5", "task", "execute-task"),
    ("Q6", "task", "execute-task"),
    ("Q7", "task", "execute-task"),
    ("Q8", "slice", "complete-slice"),
    ("MV01", "milestone", "validate-milestone"),
    ("MV02", "milestone", "validate-milestone"),
    ("MV03", "milestone", "validate-milestone"),
    ("MV04", "milestone", "validate-milestone"),
)
OWNER_UNITS: frozenset[str] = frozenset(owner for _, _, owner in _REGISTRY)


@dataclass(frozen=True)
class GateDefinition:
    """One gate: id, scope, owner turn, question, guidance (newline-joined lines) and section header."""

    id: str
    scope: str
    owner_turn: OwnerTurn
    question: str
    guidance: str
    prompt_section: str


def registry(prompts: PromptRegistry) -> tuple[GateDefinition, ...]:
    """Every gate definition, texts from ``pi/gates.toml``."""
    data = prompts.data("pi/gates.toml")
    out: list[GateDefinition] = []
    for gid, scope, owner in _REGISTRY:
        lines = []
        n = 1
        while f"{gid}.guidance.{n}" in data:
            lines.append(data[f"{gid}.guidance.{n}"]["text"])
            n += 1
        out.append(
            GateDefinition(
                id=gid,
                scope=scope,
                owner_turn=owner,
                question=data[f"{gid}.question"]["text"],
                guidance="\n".join(lines),
                prompt_section=data[f"{gid}.section"]["text"],
            )
        )
    return tuple(out)


def gates_for_turn(prompts: PromptRegistry, turn: str) -> list[GateDefinition]:
    """The gates a turn owns, in declaration order (``getGatesForTurn``)."""
    return [g for g in registry(prompts) if g.owner_turn == turn]


def owner_of(gate_id: str) -> str | None:
    """The owner turn of a gate id."""
    for gid, _, owner in _REGISTRY:
        if gid == gate_id:
            return owner
    return None


def pending_gates(
    rows: PiRows, mid: str, sid: str | None, turn: str, task_id: str | None = None
) -> list[Gate]:
    """Pending gate rows of a scope that ``turn`` owns (``getPendingGatesForTurn``)."""
    out: list[Gate] = []
    for gate in rows.gates.values():
        if gate.milestone_id != mid or gate.status != "pending" or owner_of(gate.gate_id) != turn:
            continue
        if sid is not None and gate.slice_id != sid:
            continue
        if task_id is not None and gate.task_id != task_id:
            continue
        out.append(gate)
    order = {gid: i for i, (gid, _, _) in enumerate(_REGISTRY)}
    return sorted(out, key=lambda g: (g.task_id, order.get(g.gate_id, 99)))


def seed_slice_gates(
    rows: PiRows, mid: str, sid: str, task_ids: Iterable[str], config: dict[str, object]
) -> list[RowOp]:
    """Row operations that seed the gates ``gsd_plan_slice`` inserts (``plan-slice.ts:714-723``).

    Q3/Q4 (or ``gate_evaluation.slice_gates``) per slice, Q5-Q7 per task unless
    ``gate_evaluation.task_gates`` is false, and the slice's Q8 companion gate.  A row that exists
    keeps its state (upstream inserts with ``INSERT OR IGNORE``).
    """
    ops: list[RowOp] = []
    slice_gates = [gid for gid, _, owner in _REGISTRY if owner == "gate-evaluate"]
    configured = config.get("slice_gates")
    if isinstance(configured, list) and configured:
        slice_gates = [g for g in configured if g in slice_gates]
    for gid in [*slice_gates, "Q8"]:
        key = gate_key(mid, sid, gid)
        if key not in rows.gates:
            ops.append(put("gates", key, Gate(milestone_id=mid, slice_id=sid, gate_id=gid, scope="slice")))
    if config.get("task_gates") is not False:
        for tid in task_ids:
            ops.extend(seed_task_gates(rows, mid, sid, tid))
    return ops


def seed_task_gates(rows: PiRows, mid: str, sid: str, tid: str) -> list[RowOp]:
    """Q5-Q7 rows of a task (``plan-task.ts:372-374``)."""
    ops: list[RowOp] = []
    for gid, _, owner in _REGISTRY:
        if owner != "execute-task":
            continue
        key = gate_key(mid, sid, gid, tid)
        if key not in rows.gates:
            ops.append(
                put(
                    "gates", key, Gate(milestone_id=mid, slice_id=sid, gate_id=gid, scope="task", task_id=tid)
                )
            )
    return ops


def section_mode_guidance(guidance: str) -> str:
    """``sectionModeGuidance`` (``auto-prompts.ts:4336``): verdict wording rephrased as section outcomes."""

    def repl(match: re.Match[str]) -> str:
        verdict = match.group(1)
        return "Leave the section empty" if verdict == "omitted" else f"Record a `{verdict}`"

    return re.sub(r"Return verdict '([^']+)'", repl, guidance)


# auto-prompts.ts:4353-4386 (renderGatesToCloseBlock), upstream code strings.
_GATES_TO_CLOSE_INTRO = (
    "These quality gates are still pending for this unit. You MUST address every one before calling the "
    "closing tool — the handler closes the DB row based on whether the corresponding artifact section is present."
)
_GATES_TO_CLOSE_NO_TOOL = (
    "**Do NOT call `gsd_save_gate_result` (or any gate-result tool) for these gates** — that tool belongs to "
    "a different phase and the call will be blocked. You close each gate purely by writing its named section: "
    "a populated section records `pass`, an empty section records `omitted`, and the completion handler persists "
    'the verdict for you. Treat any "return verdict" wording in the guidance below as describing that section '
    "outcome, not as an instruction to call a tool."
)


def render_gates_to_close(
    definitions: Sequence[GateDefinition], pending: set[str], *, allow_omit: bool
) -> str:
    """The ``## Gates to Close`` block of an owner unit, or ``""`` when nothing is pending."""
    applicable = [g for g in definitions if g.id in pending]
    if not applicable:
        return ""
    lines = ["## Gates to Close", "", _GATES_TO_CLOSE_INTRO, "", _GATES_TO_CLOSE_NO_TOOL, ""]
    for gate in applicable:
        lines += [f"### {gate.id} — {gate.prompt_section}", "", f"**Question:** {gate.question}", ""]
        lines.append(section_mode_guidance(gate.guidance))
        if allow_omit:
            lines += [
                "",
                f"If this gate genuinely does not apply to this unit, leave the **{gate.prompt_section}** section "
                "empty and the handler will record it as `omitted`. Otherwise, fill the section with concrete evidence.",
            ]
        lines.append("")
    return "\n".join(lines).rstrip()


def gate_child_prompt(
    gate: GateDefinition, mid: str, sid: str, slice_title: str, base: str, plan: str
) -> str:
    """The prompt of one gate's ``tester`` child (``buildGateEvaluatePrompt``, ``auto-prompts.ts:4461-4489``)."""
    return "\n".join(
        [
            f"You are evaluating quality gate **{gate.id}** for slice {sid} ({slice_title}).",
            "",
            f"**Working directory:** `{base}`. All file reads, writes, and shell commands MUST operate relative "
            "to this directory. Do NOT `cd` to any other directory.",
            "",
            f"## Question: {gate.question}",
            "",
            gate.guidance,
            "",
            "## Slice Plan",
            "",
            plan,
            "",
            "## Instructions",
            "",
            "Analyze the slice plan above and answer the gate question.",
            "Call the `gsd_save_gate_result` tool with:",
            f'- `milestoneId`: "{mid}"',
            f'- `sliceId`: "{sid}"',
            f'- `gateId`: "{gate.id}"',
            '- `verdict`: "pass" (no concerns), "flag" (concerns found), or "omitted" (not applicable)',
            "- `rationale`: one-sentence justification",
            "- `findings`: detailed markdown findings (or empty if omitted)",
        ]
    )


# quality-gate-closure.ts GATE_SECTION_HEADINGS: the sections whose presence closes an owner's gate.
GATE_SECTION_HEADINGS: dict[str, tuple[str, ...]] = {
    "Q3": ("Threat Surface", "Abuse Surface"),
    "Q4": ("Requirement Impact", "Broken Promises"),
    "Q5": ("Failure Modes",),
    "Q6": ("Load Profile",),
    "Q7": ("Negative Tests",),
    "Q8": ("Operational Readiness",),
}

# The closing tool's field that carries each section-closed gate (the handler's evidence source).
GATE_FIELDS: dict[str, str] = {
    "Q5": "failureModes",
    "Q6": "loadProfile",
    "Q7": "negativeTests",
    "Q8": "operationalReadiness",
    "MV01": "successCriteriaChecklist",
    "MV02": "sliceDeliveryAudit",
    "MV03": "crossSliceIntegration",
    "MV04": "requirementCoverage",
}


def close_gates_from_fields(
    rows: PiRows, gates: Sequence[Gate], fields: dict[str, object], *, closer: str
) -> list[RowOp]:
    """Close owner gates from the closing tool's sections: populated → ``pass``, empty → ``omitted``."""
    ops: list[RowOp] = []
    for gate in gates:
        field = GATE_FIELDS.get(gate.gate_id)
        value = fields.get(field, "") if field else ""
        text = value.strip() if isinstance(value, str) else ""
        verdict = "pass" if text else "omitted"
        key = gate_key(gate.milestone_id, gate.slice_id, gate.gate_id, gate.task_id)
        ops.append(
            put(
                "gates",
                key,
                gate.model_copy(
                    update={
                        "status": "complete",
                        "verdict": verdict,
                        "rationale": f"closed by {closer}" if text else f"section empty in {closer}",
                        "findings": text,
                    }
                ),
            )
        )
    return ops


__all__ = [
    "GATE_FIELDS",
    "GATE_SECTION_HEADINGS",
    "OWNER_UNITS",
    "GateDefinition",
    "close_gates_from_fields",
    "gate_child_prompt",
    "gates_for_turn",
    "owner_of",
    "pending_gates",
    "registry",
    "render_gates_to_close",
    "section_mode_guidance",
    "seed_slice_gates",
    "seed_task_gates",
]
