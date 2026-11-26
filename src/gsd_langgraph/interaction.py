"""Questions to the person, interrupts, and the policies that may answer in the person's place.

Where upstream asks the person, the port asks through :func:`ask` or :func:`ask_many`, in this
order:

1. upstream's own mode rules (``rules``: auto mode skips the research question, approves a
   human-verify checkpoint, takes ``auto_select``, ...), recorded with ``by="rule"``;
2. the caller's :class:`AnswerPolicy` (``GSDContext.policy``), awaited for every question the
   rules left, recorded with ``by="policy"``;
3. if any question is still unanswered, **one** ``interrupt`` whose payload lists every question
   of the call, with the answers the rules and the policy gave included as ``proposed``.

The resume value must answer every question (a harness copies the proposed ones) and is
validated into :class:`Answer` objects.  On replay after a resume the node or tool re-executes
and ``interrupt`` returns the resume value, which is authoritative.  The policy is not consulted
twice for one interrupt: before interrupting, the answers it gave are kept in the run's store
(``runtime.store``, namespace ``("gsd_langgraph", "policy_answers", <thread id>)``, keyed by the
task's checkpoint namespace and the question ids), read back on the replay in place of a second
call, and deleted once the resume value is read.  Without a store the policy is consulted again on
the replay (its answers are then discarded for the resume value), so a policy used without a store
must be cheap and give the same answers.

The ids of the questions a stage asks are upstream's (``prompts/data/*/questions/*.toml`` lists
them with their sources; :meth:`gsd_langgraph.prompts.PromptRegistry.questions` returns them); a
question an agent asks through its ask tool has the id ``"<role>.tool.<hash>"`` and a conversational
turn ``"<role>.conversation"``.

Interrupt payload: a single question is sent as its own payload (``Question.payload()`` plus
``proposed``); several are sent as ``{"questions": [payload, ...]}``.  Resume with an answer
(``{"choice": label}``, ``{"text": words}``, a label or words as a plain string, a list of labels
for a multi-select) or, for several questions, a mapping ``{question_id: answer}``.  Several
interrupts pending at once (parallel branches) are resumed together with
``Command(resume={interrupt.id: value, ...})``.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from gsd_langgraph.workspace.protocol import Workspace

AnsweredBy = Literal["person", "policy", "rule"]


@dataclass(frozen=True)
class Option:
    """One choice of a question, with upstream's label and description."""

    label: str
    description: str = ""
    recommended: bool = False


@dataclass(frozen=True)
class Question:
    """A question to the person, carrying upstream's wording.

    ``id`` is stable (``"core.plan.research_decision"``, ``"<role>.tool.<hash>"`` for a question an
    agent asks, ``"<role>.conversation"`` for a conversational turn) so that a policy can address it.
    ``data`` carries what the asker shows with the question (issues, a plan table, findings).
    """

    id: str
    text: str
    header: str = ""
    options: tuple[Option, ...] = ()
    multi_select: bool = False
    free_text: bool = True
    stage: str = ""
    phase: str | None = None
    source: str = ""
    data: Mapping[str, Any] = field(default_factory=dict)

    @property
    def recommended(self) -> str | None:
        """The label of the option upstream marks recommended, if any."""
        return next((o.label for o in self.options if o.recommended), None)

    def payload(self) -> dict[str, Any]:
        """The JSON-safe form sent in an interrupt."""
        return {
            "id": self.id,
            "text": self.text,
            "header": self.header,
            "options": [
                {"label": o.label, "description": o.description, "recommended": o.recommended}
                for o in self.options
            ],
            "multi_select": self.multi_select,
            "free_text": self.free_text,
            "stage": self.stage,
            "phase": self.phase,
            "source": self.source,
            "data": dict(self.data),
        }


@dataclass(frozen=True)
class Answer:
    """An answer: a chosen label (or labels, for a multi-select), words, or both."""

    choice: str | tuple[str, ...] | None = None
    text: str | None = None
    by: AnsweredBy = "person"

    def to_dict(self) -> dict[str, Any]:
        """The JSON-safe form (used as ``proposed`` and accepted back as a resume value)."""
        choice: Any = list(self.choice) if isinstance(self.choice, tuple) else self.choice
        return {"choice": choice, "text": self.text, "by": self.by}

    @property
    def value(self) -> str:
        """The answer as one string: the chosen label(s), else the words."""
        if isinstance(self.choice, tuple):
            return ", ".join(self.choice)
        if self.choice is not None:
            return self.choice
        return self.text or ""

    def chose(self, label: str) -> bool:
        """True when ``label`` was chosen (case-insensitive)."""
        wanted = label.strip().lower()
        chosen = self.choice if isinstance(self.choice, tuple) else (self.choice,) if self.choice else ()
        return any(c.strip().lower() == wanted for c in chosen)


class AnsweredQuestion(BaseModel):
    """A question and its answer, as kept in the ``answers`` state channel."""

    model_config = ConfigDict(frozen=True)

    id: str
    text: str
    choice: str | list[str] | None = None
    answer_text: str | None = None
    by: AnsweredBy = "person"
    stage: str = ""
    phase: str | None = None
    source: str = ""

    @classmethod
    def of(cls, question: Question, answer: Answer) -> AnsweredQuestion:
        """Record ``answer`` to ``question``."""
        choice: str | list[str] | None = (
            list(answer.choice) if isinstance(answer.choice, tuple) else answer.choice
        )
        return cls(
            id=question.id,
            text=question.text,
            choice=choice,
            answer_text=answer.text,
            by=answer.by,
            stage=question.stage,
            phase=question.phase,
            source=question.source,
        )


class InvalidAnswer(ValueError):
    """A resume value that does not answer the question(s) it resumes."""


@runtime_checkable
class AnswerPolicy(Protocol):
    """Answers questions in the person's place; ``None`` leaves a question to the person."""

    async def answer(
        self, question: Question, *, state: Mapping[str, Any], workspace: Workspace
    ) -> Answer | None: ...


Rule = Callable[[Question, Mapping[str, Any]], "Answer | Awaitable[Answer | None] | None"]
"""An upstream mode rule: answers a question deterministically (or returns ``None``)."""


def _coerce(value: Any) -> Answer:
    if isinstance(value, Answer):
        return value
    if isinstance(value, str):
        return Answer(text=value)
    if isinstance(value, list | tuple):
        return Answer(choice=tuple(str(v) for v in value))
    if isinstance(value, Mapping):
        choice = value.get("choice")
        if isinstance(choice, list | tuple):
            choice = tuple(str(c) for c in choice)
        elif choice is not None:
            choice = str(choice)
        text = value.get("text")
        by = value.get("by", "person")
        if by not in ("person", "policy", "rule"):
            by = "person"
        return Answer(choice=choice, text=None if text is None else str(text), by=by)
    raise InvalidAnswer(f"cannot read an answer from {value!r}")


def validate_answer(question: Question, value: Any) -> Answer:
    """Turn a resume value into an :class:`Answer` for ``question``, checking it against the options.

    A plain string that equals an option's label (ignoring case) is that choice; otherwise it is
    words.  A chosen label that is not an option is accepted as words when the question allows
    free text, else refused.
    """
    answer = _coerce(value)
    labels = {o.label.strip().lower(): o.label for o in question.options}
    if answer.choice is None and answer.text is not None and labels:
        canonical = labels.get(answer.text.strip().lower())
        if canonical is not None:
            answer = replace(answer, choice=canonical, text=None)
    if answer.choice is not None:
        chosen = answer.choice if isinstance(answer.choice, tuple) else (answer.choice,)
        if isinstance(answer.choice, tuple) and not question.multi_select and len(chosen) > 1:
            raise InvalidAnswer(f"{question.id}: only one option may be chosen")
        resolved: list[str] = []
        unknown: list[str] = []
        for c in chosen:
            label = labels.get(c.strip().lower())
            (resolved.append(label) if label is not None else unknown.append(c))
        if unknown:
            if not labels and question.free_text:
                answer = Answer(text=", ".join(chosen) if answer.text is None else answer.text, by=answer.by)
            elif question.free_text:
                words = ", ".join(unknown)
                text = words if answer.text is None else f"{words}\n{answer.text}"
                new_choice: str | tuple[str, ...] | None
                if not resolved:
                    new_choice = None
                elif isinstance(answer.choice, tuple):
                    new_choice = tuple(resolved)
                else:
                    new_choice = resolved[0]
                answer = replace(answer, choice=new_choice, text=text)
            else:
                raise InvalidAnswer(f"{question.id}: {unknown!r} is not one of {sorted(labels.values())!r}")
        else:
            answer = replace(
                answer, choice=tuple(resolved) if isinstance(answer.choice, tuple) else resolved[0]
            )
    if answer.choice is None and not (answer.text and answer.text.strip()):
        if question.options and not question.free_text:
            raise InvalidAnswer(f"{question.id}: choose one of {[o.label for o in question.options]!r}")
        if answer.text is None:
            raise InvalidAnswer(f"{question.id}: the answer is empty")
    if answer.choice is None and not question.free_text:
        raise InvalidAnswer(f"{question.id}: free text is not accepted; choose an option")
    return answer


def interrupt_payload(questions: Sequence[Question], proposed: Sequence[Answer | None]) -> dict[str, Any]:
    """The value sent with the interrupt of :func:`ask_many` (module docstring)."""
    items = [
        {**q.payload(), "proposed": a.to_dict() if a else None}
        for q, a in zip(questions, proposed, strict=True)
    ]
    if len(items) == 1:
        return items[0]
    return {"questions": items}


def read_resume(questions: Sequence[Question], value: Any) -> list[Answer]:
    """Validate a resume value for ``questions`` (module docstring); every question must be answered."""
    if len(questions) == 1:
        q = questions[0]
        if isinstance(value, Mapping) and q.id in value and not {"choice", "text"} & set(value):
            value = value[q.id]
        return [validate_answer(q, value)]
    if isinstance(value, Mapping) and "questions" not in value:
        missing = [q.id for q in questions if q.id not in value]
        if missing:
            raise InvalidAnswer(f"the resume value does not answer {missing!r}")
        return [validate_answer(q, value[q.id]) for q in questions]
    if isinstance(value, list | tuple) and len(value) == len(questions):
        return [validate_answer(q, v) for q, v in zip(questions, value, strict=True)]
    raise InvalidAnswer(
        f"the resume value must answer every question ({[q.id for q in questions]!r}) by id or in order"
    )


async def ask_many(
    questions: Sequence[Question],
    runtime: Any,
    state: Mapping[str, Any] | None = None,
    *,
    rules: Sequence[Rule] = (),
) -> list[Answer]:
    """Ask several questions in one step: rules, then the policy, then at most one interrupt.

    A policy answer that does not fit its question (an empty answer, a label that is not an option of a
    question without free text) counts as no answer: the question goes on to the interrupt.
    """
    if not questions:
        return []
    state = state or {}
    context = runtime.context
    answers: list[Answer | None] = [None] * len(questions)
    for i, q in enumerate(questions):
        for rule in rules:
            found = rule(q, state)
            if inspect.isawaitable(found):
                found = await found
            if found is not None:
                answers[i] = replace(found, by="rule")
                break
    policy: AnswerPolicy | None = getattr(context, "policy", None)
    store, slot = _policy_slot(runtime, questions)
    cached = await _read_slot(store, slot) if policy is not None else None
    if cached is not None:
        answers = [a if a is not None else c for a, c in zip(answers, cached, strict=True)]
    elif policy is not None:
        for i, q in enumerate(questions):
            if answers[i] is None:
                found = await policy.answer(q, state=state, workspace=context.workspace)
                if found is not None:
                    try:
                        answers[i] = validate_answer(
                            q, replace(found, by="policy" if found.by == "person" else found.by)
                        )
                    except InvalidAnswer:
                        answers[i] = None
    if all(a is not None for a in answers):
        return [a for a in answers if a is not None]
    if policy is not None and cached is None:
        await _write_slot(store, slot, answers)
    value = interrupt(interrupt_payload(questions, answers))
    if policy is not None:
        await _delete_slot(store, slot)
    return read_resume(questions, value)


_POLICY_NAMESPACE = ("gsd_langgraph", "policy_answers")


def _policy_slot(
    runtime: Any, questions: Sequence[Question]
) -> tuple[Any, tuple[tuple[str, ...], str] | None]:
    """The run's store and the key under which the policy's answers for this interrupt are kept."""
    import hashlib

    store = getattr(runtime, "store", None)
    if store is None:
        return None, None
    try:
        from langgraph.config import get_config

        configurable = get_config().get("configurable", {})
    except RuntimeError:
        return None, None
    thread = configurable.get("thread_id")
    if thread is None:
        return None, None
    task = str(configurable.get("checkpoint_ns", ""))
    key = hashlib.sha256("\0".join([task, *(q.id for q in questions)]).encode()).hexdigest()
    return store, ((*_POLICY_NAMESPACE, str(thread)), key)


async def _read_slot(store: Any, slot: tuple[tuple[str, ...], str] | None) -> list[Answer | None] | None:
    if store is None or slot is None:
        return None
    item = await store.aget(*slot)
    if item is None:
        return None
    return [None if a is None else _coerce(a) for a in item.value.get("answers", [])]


async def _write_slot(
    store: Any, slot: tuple[tuple[str, ...], str] | None, answers: Sequence[Answer | None]
) -> None:
    if store is not None and slot is not None:
        await store.aput(*slot, {"answers": [None if a is None else a.to_dict() for a in answers]})


async def _delete_slot(store: Any, slot: tuple[tuple[str, ...], str] | None) -> None:
    if store is not None and slot is not None:
        await store.adelete(*slot)


async def ask(
    question: Question,
    runtime: Any,
    state: Mapping[str, Any] | None = None,
    *,
    rules: Sequence[Rule] = (),
) -> Answer:
    """Ask one question (``ask_many`` of one)."""
    return (await ask_many([question], runtime, state, rules=rules))[0]


def record(questions: Sequence[Question], answers: Sequence[Answer]) -> list[AnsweredQuestion]:
    """Records for the ``answers`` state channel."""
    return [AnsweredQuestion.of(q, a) for q, a in zip(questions, answers, strict=True)]


# -- policies ---------------------------------------------------------------------------------
def _as_answer(value: Answer | str | Mapping[str, Any]) -> Answer:
    return _coerce(value)


class StaticPolicy:
    """Answers questions by id from a fixed mapping; other questions are left to the person."""

    def __init__(self, answers: Mapping[str, Answer | str | Mapping[str, Any]]) -> None:
        self.answers = {k: _as_answer(v) for k, v in answers.items()}

    async def answer(
        self, question: Question, *, state: Mapping[str, Any], workspace: Workspace
    ) -> Answer | None:
        """The mapped answer for ``question.id``, or ``None``."""
        found = self.answers.get(question.id)
        return replace(found, by="policy") if found is not None else None


class RecommendedPolicy:
    """Takes the option upstream marks recommended, as upstream's ``--auto`` does; else leaves the question."""

    async def answer(
        self, question: Question, *, state: Mapping[str, Any], workspace: Workspace
    ) -> Answer | None:
        """The recommended option of ``question``, or ``None``."""
        label = question.recommended
        if label is None:
            return None
        choice: str | tuple[str, ...] = (label,) if question.multi_select else label
        return Answer(choice=choice, by="policy")


class CallablePolicy:
    """Wraps a function ``(question, state=..., workspace=...) -> Answer | None`` (sync or async)."""

    def __init__(self, fn: Callable[..., Any]) -> None:
        self.fn = fn

    async def answer(
        self, question: Question, *, state: Mapping[str, Any], workspace: Workspace
    ) -> Answer | None:
        """Call the function and coerce what it returns."""
        result = self.fn(question, state=state, workspace=workspace)
        if inspect.isawaitable(result):
            result = await result
        if result is None:
            return None
        answer = _as_answer(result)
        return answer if answer.by != "person" else replace(answer, by="policy")


class ChainPolicy:
    """Asks each policy in turn; the first answer that is not ``None`` wins."""

    def __init__(self, policies: Sequence[AnswerPolicy]) -> None:
        self.policies = tuple(policies)

    async def answer(
        self, question: Question, *, state: Mapping[str, Any], workspace: Workspace
    ) -> Answer | None:
        """The first non-``None`` answer of the chained policies."""
        for policy in self.policies:
            found = await policy.answer(question, state=state, workspace=workspace)
            if found is not None:
                return found
        return None
