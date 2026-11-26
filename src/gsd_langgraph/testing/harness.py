"""Drive a graph to its end, answering every interrupt by question id."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from langgraph.types import Command

from gsd_langgraph.context import GSDContext

AnswerSource = Mapping[str, Any] | Callable[[Mapping[str, Any]], Any]


class UnansweredQuestion(AssertionError):
    """An interrupt asked a question that the harness has no answer for (and no proposed answer)."""


@dataclass
class HarnessRun:
    """The result of :func:`run_until_interrupt`: the final output and every interrupt payload seen."""

    output: Any
    interrupts: list[Mapping[str, Any]] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)

    @property
    def question_ids(self) -> list[str]:
        """The ids of every question asked, in order."""
        ids: list[str] = []
        for payload in self.interrupts:
            for q in payload.get("questions", [payload]):
                ids.append(str(q.get("id")))
        return ids


def _answer_one(question: Mapping[str, Any], answers: AnswerSource) -> Any:
    qid = str(question.get("id"))
    if callable(answers):
        value = answers(question)
        if value is not None:
            return value
    elif qid in answers:
        value = answers[qid]
        return value(question) if callable(value) else value
    proposed = question.get("proposed")
    if proposed is not None:
        return proposed
    raise UnansweredQuestion(f"no answer for question {qid!r}: {question.get('text', '')[:200]}")


def resume_value(payload: Mapping[str, Any], answers: AnswerSource) -> Any:
    """The resume value for one interrupt payload (one question, or ``{"questions": [...]}``)."""
    if "questions" in payload and isinstance(payload["questions"], list):
        return {str(q["id"]): _answer_one(q, answers) for q in payload["questions"]}
    return _answer_one(payload, answers)


async def run_until_interrupt(
    graph: Any,
    input: Any,
    ctx: GSDContext,
    answers: AnswerSource | None = None,
    *,
    config: Mapping[str, Any] | None = None,
    thread_id: str | None = None,
    max_rounds: int = 100,
    durability: str = "sync",
    stop_after: int | None = None,
) -> HarnessRun:
    """Run ``graph`` and resume it until it ends, answering every pending interrupt by its id.

    ``answers`` maps question ids to resume values (or callables of the question payload), or is a
    callable of the payload; a question without an answer takes its ``proposed`` answer, else
    :class:`UnansweredQuestion` is raised.  Several pending interrupts are resumed together with
    ``Command(resume={interrupt.id: value})``.  ``stop_after`` returns after that many interrupt rounds
    without answering the last one (to test a resume from outside).
    """
    cfg: dict[str, Any] = dict(config or {})
    cfg.setdefault("configurable", {})
    cfg["configurable"] = {
        **cfg["configurable"],
        "thread_id": thread_id or cfg["configurable"].get("thread_id") or uuid.uuid4().hex,
    }
    cfg.setdefault("recursion_limit", 10_000)
    answers = answers if answers is not None else {}
    run = HarnessRun(output=None, config=cfg)
    out = await graph.ainvoke(input, cfg, context=ctx, durability=durability)
    rounds = 0
    while isinstance(out, Mapping) and out.get("__interrupt__"):
        pending = out["__interrupt__"]
        run.interrupts.extend(i.value for i in pending)
        rounds += 1
        if stop_after is not None and rounds > stop_after:
            break
        if rounds > max_rounds:
            raise AssertionError(f"still interrupting after {max_rounds} rounds")
        resume = {i.id: resume_value(i.value, answers) for i in pending}
        out = await graph.ainvoke(Command(resume=resume), cfg, context=ctx, durability=durability)
    run.output = out
    return run
