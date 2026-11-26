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


def section_mode_guidance(guidance: str, prompts: PromptRegistry | None = None) -> str:
    """``sectionModeGuidance`` (``auto-prompts.ts:4336``): verdict wording rephrased as section outcomes."""
    from gsd_langgraph.pi.literals import lit

    registry = prompts or PromptRegistry.default()

    def repl(match: re.Match[str]) -> str:
        verdict = match.group(1)
        if verdict == "omitted":
            return lit(registry, "gates.section_empty")
        return lit(registry, "gates.section_record", verdict)

    return re.sub(r"Return verdict '([^']+)'", repl, guidance)


def render_gates_to_close(
    definitions: Sequence[GateDefinition],
    pending: set[str],
    *,
    allow_omit: bool,
    prompts: PromptRegistry | None = None,
) -> str:
    """The ``## Gates to Close`` block of an owner unit (``renderGatesToCloseBlock``), or ``""`` when nothing is pending."""
    from gsd_langgraph.pi.literals import lit

    registry = prompts or PromptRegistry.default()
    applicable = [g for g in definitions if g.id in pending]
    if not applicable:
        return ""
    lines = [
        lit(registry, "gates.heading"),
        "",
        lit(registry, "gates.intro"),
        "",
        lit(registry, "gates.no_tool"),
        "",
    ]
    for gate in applicable:
        lines += [
            lit(registry, "gates.gate", gate.id, gate.prompt_section),
            "",
            lit(registry, "gates.question", gate.question),
            "",
        ]
        lines.append(section_mode_guidance(gate.guidance, registry))
        if allow_omit:
            lines += ["", lit(registry, "gates.omit", gate.prompt_section)]
        lines.append("")
    return "\n".join(lines).rstrip()


def gate_child_prompt(
    gate: GateDefinition,
    mid: str,
    sid: str,
    slice_title: str,
    base: str,
    plan: str,
    prompts: PromptRegistry | None = None,
) -> str:
    """The prompt of one gate's ``tester`` child (``buildGateEvaluatePrompt``, ``auto-prompts.ts:4461-4486``).

    Upstream's first line, the nested Context Mode line, is empty unless Context Mode is enabled, which
    the port does not carry (docs/ADAPTATIONS.md); the blank line that follows it is kept.
    """
    from gsd_langgraph.pi.literals import lit

    registry = prompts or PromptRegistry.default()
    return "\n".join(
        [
            "",
            "",
            lit(registry, "gate_child.evaluating", gate.id, sid, slice_title),
            "",
            lit(registry, "gate_child.working_directory", base.replace("\\", "/")),
            "",
            lit(registry, "gate_child.question", gate.question),
            "",
            gate.guidance,
            "",
            lit(registry, "gate_child.plan_heading"),
            "",
            plan,
            "",
            lit(registry, "gate_child.instructions_heading"),
            "",
            lit(registry, "gate_child.analyze"),
            lit(registry, "gate_child.call"),
            lit(registry, "gate_child.milestone", mid),
            lit(registry, "gate_child.slice", sid),
            lit(registry, "gate_child.gate", gate.id),
            lit(registry, "gate_child.verdict"),
            lit(registry, "gate_child.rationale"),
            lit(registry, "gate_child.findings"),
        ]
    ).lstrip("\n")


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
