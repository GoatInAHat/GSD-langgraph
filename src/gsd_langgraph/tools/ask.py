"""The ask tools: ``AskUserQuestion`` (gsd-core, Claude Code's schema) and ``ask_user_questions`` (gsd-pi).

Both call :func:`gsd_langgraph.interaction.ask_many` with one :class:`~gsd_langgraph.interaction.Question`
per entry, so rules, the caller's policy and the interrupt apply as everywhere else.  The id of
each question is stable across runs, ``"<role>.tool.<sha256(header + question)[:12]>"``, so that a
``StaticPolicy`` can address a question an agent asks.  An option whose label ends in
"(Recommended)" is marked recommended, as both harnesses ask agents to label it.

The tools may share a model turn with other tool calls: ``create_agent`` dispatches each tool call
of a turn as its own task, and completed sibling calls are kept as pending writes and are not
re-run when the interrupted call resumes.  Upstream's rule "use ``ask_user_questions`` exactly once
per turn" stays in the prompts that state it and is not enforced here.

Answers return in each harness's form: Claude Code's sentence for ``AskUserQuestion``; gsd-pi's
``formatForLLM`` JSON (``{"answers": {id: {"answers": [...]}}}``, free words as ``user_note:``) for
``ask_user_questions``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.tools import BaseTool, ToolException

from gsd_langgraph.interaction import Answer, Option, Question, ask_many
from gsd_langgraph.tools.env import ToolEnv, make_tool

OTHER_OPTION_LABEL = "None of the above"
"""gsd-pi's free-form option (``shared/question-routing.ts``)."""


def tool_question_id(role: str, header: str, question: str) -> str:
    """The stable id of a question an agent asks: ``<role>.tool.<sha256(header + question)[:12]>``."""
    digest = hashlib.sha256((header + question).encode("utf-8")).hexdigest()[:12]
    return f"{role}.tool.{digest}"


def _options(raw: Sequence[Mapping[str, Any]]) -> tuple[Option, ...]:
    return tuple(
        Option(
            label=str(o.get("label", "")),
            description=str(o.get("description", "")),
            recommended=str(o.get("label", "")).strip().lower().endswith("(recommended)"),
        )
        for o in raw
    )


def _claude_answer_text(question: Question, answer: Answer) -> str:
    parts: list[str] = []
    if answer.choice is not None:
        parts.append(answer.value)
    if answer.text:
        parts.append(answer.text)
    return ", ".join(parts)


def _ask_user_question_tool(env: ToolEnv) -> BaseTool:
    async def ask_user_question(questions: list[Mapping[str, Any]], **_: Any) -> str:
        if not questions:
            raise ToolException("questions must contain at least one question")
        built = [
            Question(
                id=tool_question_id(env.role_name, str(q.get("header", "")), str(q.get("question", ""))),
                text=str(q.get("question", "")),
                header=str(q.get("header", "")),
                options=_options(q.get("options") or []),
                multi_select=bool(q.get("multiSelect", False)),
                free_text=True,
                stage=env.role_name,
                source=f"{env.role_name}.tool",
            )
            for q in questions
        ]
        answers = await ask_many(built, env.runtime, env.state)
        pairs = ", ".join(
            f'"{q.text}"="{_claude_answer_text(q, a)}"' for q, a in zip(built, answers, strict=True)
        )
        return f"User has answered your questions: {pairs}. You can now continue with the user's answers in mind."

    schema = {
        "type": "object",
        "properties": {
            "questions": {
                "type": "array",
                "description": "Questions to ask the user (1-4 questions)",
                "minItems": 1,
                "maxItems": 4,
                "items": {
                    "type": "object",
                    "properties": {
                        "question": {
                            "type": "string",
                            "description": "The complete question to ask the user",
                        },
                        "header": {
                            "type": "string",
                            "description": "Very short label displayed as a chip/tag",
                        },
                        "options": {
                            "type": "array",
                            "description": 'The available choices (2-4 options); an "Other" free-text answer is always possible',
                            "items": {
                                "type": "object",
                                "properties": {
                                    "label": {
                                        "type": "string",
                                        "description": "The display text of the option",
                                    },
                                    "description": {
                                        "type": "string",
                                        "description": "What this option means",
                                    },
                                },
                                "required": ["label", "description"],
                            },
                        },
                        "multiSelect": {
                            "type": "boolean",
                            "description": "Allow several options to be selected",
                        },
                    },
                    "required": ["question", "header", "options", "multiSelect"],
                },
            }
        },
        "required": ["questions"],
    }
    description = (
        "Asks the user multiple-choice questions to gather information, clarify ambiguity, understand "
        "preferences, make decisions or offer them choices. Users can always answer in their own words."
    )
    return make_tool("AskUserQuestion", description, schema, ask_user_question)


def format_for_llm(questions: Sequence[Question], pi_ids: Sequence[str], answers: Sequence[Answer]) -> str:
    """gsd-pi's ``formatForLLM``: ``{"answers": {id: {"answers": [selected..., "user_note: ..."]}}}``."""
    out: dict[str, dict[str, list[str]]] = {}
    for question, pid, answer in zip(questions, pi_ids, answers, strict=True):
        selected: list[str] = []
        if isinstance(answer.choice, tuple):
            selected.extend(answer.choice)
        elif answer.choice is not None:
            selected.append(answer.choice)
        elif not question.multi_select:
            selected.append(OTHER_OPTION_LABEL)
        if answer.text:
            selected.append(f"user_note: {answer.text}")
        out[pid] = {"answers": selected}
    return json.dumps({"answers": out})


def _ask_user_questions_tool(env: ToolEnv) -> BaseTool:
    async def ask_user_questions(questions: list[Mapping[str, Any]], **_: Any) -> str:
        if not questions:
            raise ToolException("questions must contain at least one question")
        built: list[Question] = []
        pi_ids: list[str] = []
        for q in questions:
            multi = bool(q.get("allowMultiple", False))
            built.append(
                Question(
                    id=tool_question_id(env.role_name, str(q.get("header", "")), str(q.get("question", ""))),
                    text=str(q.get("question", "")),
                    header=str(q.get("header", "")),
                    options=_options(q.get("options") or []),
                    multi_select=multi,
                    free_text=not multi,
                    stage=env.role_name,
                    source=f"{env.role_name}.tool",
                    data={"question_id": str(q.get("id", ""))},
                )
            )
            pi_ids.append(str(q.get("id", "")) or built[-1].id)
        answers = await ask_many(built, env.runtime, env.state)
        return format_for_llm(built, pi_ids, answers)

    option_schema = {
        "type": "object",
        "properties": {
            "label": {"type": "string", "description": "User-facing label (1-5 words)"},
            "description": {
                "type": "string",
                "description": "One short sentence explaining impact/tradeoff if selected",
            },
            "preview": {
                "type": "string",
                "description": (
                    "Optional markdown content shown in a side-by-side preview panel when this option is "
                    "highlighted. Use for showing code samples, config snippets, or detailed explanations. Keep "
                    "under ~20 lines — longer content is truncated."
                ),
            },
        },
        "required": ["label", "description"],
    }
    question_schema = {
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "Stable identifier for mapping answers (snake_case)"},
            "header": {
                "type": "string",
                "description": "Short header label shown in the UI (12 or fewer chars)",
            },
            "question": {"type": "string", "description": "Single-sentence prompt shown to the user"},
            "options": {
                "type": "array",
                "items": option_schema,
                "description": (
                    "Provide 2-3 mutually exclusive choices for single-select, or any number for multi-select. "
                    'Put the recommended option first and suffix its label with "(Recommended)". Each option can '
                    'include an optional "preview" field with markdown content shown in a side panel. Do not '
                    'include an "Other" option for single-select; the client adds a free-form "None of the above" '
                    "option automatically."
                ),
            },
            "allowMultiple": {
                "type": "boolean",
                "description": (
                    "If true, the user can select multiple options using SPACE to toggle and ENTER to confirm. No "
                    "'None of the above' option is added. Default: false."
                ),
            },
        },
        "required": ["id", "header", "question", "options"],
    }
    schema = {
        "type": "object",
        "properties": {
            "questions": {
                "type": "array",
                "items": question_schema,
                "description": "Questions to show the user. Prefer 1 and do not exceed 3.",
            }
        },
        "required": ["questions"],
    }
    description = (
        "Request user input for one to three short questions and wait for the response. Single-select questions "
        "have 2-3 mutually exclusive options with a free-form 'None of the above' added automatically. "
        "Multi-select questions (allowMultiple: true) let the user toggle multiple options with SPACE and confirm "
        "with ENTER. Options can include an optional 'preview' field with markdown content shown in a "
        "side-by-side panel when highlighted."
    )
    return make_tool("ask_user_questions", description, schema, ask_user_questions)


ASK_TOOLS = {"AskUserQuestion": _ask_user_question_tool, "ask_user_questions": _ask_user_questions_tool}
