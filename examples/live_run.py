"""Run a whole project from an idea document to a completed milestone against a served chat model.

Either edition: ``GSD_EDITION=core`` runs :func:`gsd_langgraph.core.build_project_graph` (document-driven,
upstream's ``--auto``), ``GSD_EDITION=pi`` runs :func:`gsd_langgraph.pi.build_auto_graph` (headless, the
document as its spec).  Questions are answered by upstream's recommended options first, then by a small
model-backed policy that reads the idea document; nothing waits for a person.  State goes to a Postgres
checkpointer with ``durability="sync"``: run the script again with the same ``GSD_THREAD`` after a crash
and it resumes where it stopped.

Everything comes from the environment:

``GSD_EDITION``            ``core`` or ``pi``
``GSD_MODEL``              the served model's name
``GSD_BASE_URL``           an OpenAI-compatible endpoint
``GSD_API_KEY_FILE``       a file holding the key (or set ``OPENAI_API_KEY``)
``GSD_CONTEXT_WINDOW``     the model's context window in tokens (default 128000)
``GSD_MAX_OUTPUT``         the output limit per call (default 16000)
``GSD_AGENT_MODEL_CALLS``  model calls per agent run (default 80)
``GSD_MAX_CONCURRENCY``    concurrent graph tasks, so concurrent model streams (default 2)
``GSD_POSTGRES_URL``       the checkpointer's database
``GSD_PROJECT``            the project directory (created; the idea document is copied into it)
``GSD_IDEA``               the idea document
``GSD_THREAD``             the thread id
``GSD_LOG_DIR``            where the event log, the call log and the stats go
``GSD_OWNER_REVALIDATE``   gsd-pi only: on a thread whose loop stopped, withdraw the milestone's recorded
                           validation verdict and continue (the owner's ``/gsd validate-milestone``)
``LANGFUSE_*``             optional: traces through Langfuse's LangChain handler, session ``gsd-live-<thread>``

The key, the database URL and the Langfuse keys are removed from the environment once the clients hold
them, so that a command an agent runs does not inherit them; pass them so that they are not in the
process's initial environment either (for example through a launcher that reads them from a pipe).

Run it with ``uv run python examples/live_run.py``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import LLMResult
from langgraph.types import Command
from pydantic import BaseModel, Field

from gsd_langgraph import (
    Answer,
    CallablePolicy,
    ChainPolicy,
    GitWorktreeFactory,
    GSDContext,
    Limits,
    LocalWorkspace,
    ModelRegistry,
    Question,
    RecommendedPolicy,
    SharedWorkspaceFactory,
)
from gsd_langgraph.serde import serializer

SECRETS = ("OPENAI_API_KEY", "GSD_POSTGRES_URL", "LANGFUSE_SECRET_KEY", "LANGFUSE_PUBLIC_KEY")
"""Read once at the start, then removed from the environment that the agents' commands inherit."""


def env(name: str, default: str | None = None) -> str:
    value = os.environ.get(name, default)
    if value is None:
        raise SystemExit(f"{name} is not set")
    return value


class Log:
    """Appends JSON lines to the run's logs and keeps the running totals."""

    def __init__(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.events = directory / "events.jsonl"
        self.calls = directory / "calls.jsonl"
        self.stats_path = directory / "stats.json"
        self.stats: dict[str, Any] = (
            json.loads(self.stats_path.read_text()) if self.stats_path.exists() else {"processes": 0}
        )
        self.stats["processes"] = int(self.stats.get("processes", 0)) + 1
        self.stats.setdefault("roles", {})

    def event(self, kind: str, **data: Any) -> None:
        with self.events.open("a") as f:
            f.write(json.dumps({"t": time.time(), "kind": kind, **data}, default=str) + "\n")

    def call(self, record: dict[str, Any]) -> None:
        with self.calls.open("a") as f:
            f.write(json.dumps(record, default=str) + "\n")
        role = self.stats["roles"].setdefault(
            record["role"], {"calls": 0, "input": 0, "output": 0, "seconds": 0.0}
        )
        role["calls"] += 1
        role["input"] += record.get("input_tokens") or 0
        role["output"] += record.get("output_tokens") or 0
        role["seconds"] = round(role["seconds"] + record.get("seconds", 0.0), 1)
        for key, field in (("calls", None), ("input", "input_tokens"), ("output", "output_tokens")):
            self.stats[key] = self.stats.get(key, 0) + (1 if field is None else record.get(field) or 0)
        self.stats_path.write_text(json.dumps(self.stats, indent=1))


def _role(tags: list[str] | None, metadata: dict[str, Any] | None) -> str:
    metadata = metadata or {}
    return str(metadata.get("gsd_role") or next((t for t in tags or [] if t not in ("gsd",)), "") or "?")


class CallLog(AsyncCallbackHandler):
    """One line per model call: who called, what it was given, what it returned and what it cost."""

    def __init__(self, log: Log) -> None:
        self.log = log
        self.open: dict[UUID, dict[str, Any]] = {}
        self.tools: dict[UUID, str] = {}

    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        batch = messages[0] if messages else []
        system = next((str(m.content) for m in batch if isinstance(m, SystemMessage)), "")
        metadata = metadata or {}
        self.open[run_id] = {
            "start": time.time(),
            "role": _role(tags, metadata),
            "node": metadata.get("langgraph_node"),
            "ns": metadata.get("langgraph_checkpoint_ns"),
            "messages": len(batch),
            "system_sha1": hashlib.sha1(system.encode()).hexdigest()[:12],
            "system_head": system[:300],
            "last_input": str(batch[-1].content)[:400] if batch else "",
        }

    async def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        record = self.open.pop(run_id, {"start": time.time(), "role": "?"})
        message: Any = getattr(response.generations[0][0], "message", None) if response.generations else None
        usage = getattr(message, "usage_metadata", None) or {}
        calls = getattr(message, "tool_calls", None) or []
        meta = getattr(message, "response_metadata", None) or {}
        record.update(
            seconds=round(time.time() - record.pop("start"), 1),
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            cached_tokens=(usage.get("input_token_details") or {}).get("cache_read"),
            finish=meta.get("finish_reason"),
            tools=[c.get("name") for c in calls],
            tool_args=[json.dumps(c.get("args"))[:300] for c in calls],
            content=str(getattr(message, "content", ""))[:600],
        )
        self.log.call(record)

    async def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        record = self.open.pop(run_id, {"start": time.time(), "role": "?"})
        record.update(seconds=round(time.time() - record.pop("start"), 1), error=repr(error)[:500])
        self.log.call(record)

    async def on_tool_start(
        self, serialized: dict[str, Any], input_str: str, *, run_id: UUID, **kwargs: Any
    ) -> None:
        self.tools[run_id] = str((serialized or {}).get("name") or kwargs.get("name") or "?")

    async def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self.log.event("tool", name=self.tools.pop(run_id, "?"), output=str(output)[:300])

    async def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self.log.event("tool_error", error=repr(error)[:300])


class Decision(BaseModel):
    """The answer to one question about the project."""

    choice: str | None = Field(
        None,
        description="The exact label of the chosen option (several labels separated by ';' when more than one "
        "may be chosen), or null for a free answer",
    )
    text: str | None = Field(None, description="Words: the free answer, or what the chosen option needs said")
    blocking: bool | None = Field(
        None,
        description="Only for a question about blockers: false when the listed items are concerns the work can "
        "go on with, true when the work truly cannot go on until a person acts",
    )


def match_label(said: str | None, labels: list[str]) -> str | None:
    """The option a model meant: the exact label, or one written with quotes, emphasis or its description."""
    if not said:
        return None
    text = said.strip().strip("\"'`*").strip()
    lowered = {label.lower(): label for label in labels}
    if text.lower() in lowered:
        return lowered[text.lower()]
    for label in sorted(labels, key=len, reverse=True):
        if text.lower().startswith(label.lower()):
            return label
    return None


STATE = ".planning/STATE.md"


async def resolve_state_concerns(workspace: Any, items: list[str], log: Log) -> bool:
    """Take the owner's part of "Fix and retry" for STATE.md entries that do not block: remove them."""
    try:
        text = await workspace.read_text(STATE)
    except FileNotFoundError:
        return False
    kept = [line for line in text.splitlines() if not any(item and item in line for item in items)]
    if len(kept) == len(text.splitlines()):
        return False
    await workspace.write_text(STATE, "\n".join(kept) + "\n")
    log.event("policy_fix", file=STATE, removed=items)
    return True


def model_policy(model: Any, idea: str, log: Log) -> CallablePolicy:
    """Answers what upstream's rules and recommended options leave, from the idea document."""
    decide = model.with_structured_output(Decision, method="function_calling")

    async def answer(question: Question, *, state: Any, workspace: Any) -> Answer | None:
        options = (
            "\n".join(f"- {o.label}: {o.description}" for o in question.options) or "(none: answer in words)"
        )
        data = json.dumps(dict(question.data), default=str)[:6000]
        prompt = (
            "You stand in for the owner of a software project during an unattended build. Answer the question "
            "the way the owner would, from the idea document below. Prefer the smallest choice that keeps the "
            "work going and stays inside the document's scope. When an option fits, return its exact label; "
            "otherwise answer in a few plain sentences.\n\n"
            f'<idea>\n{idea}\n</idea>\n\n<question id="{question.id}">\n{question.text}\n</question>\n'
            f"<options>\n{options}\n</options>\n<data>\n{data}\n</data>"
        )
        result: Decision = await decide.ainvoke(
            [HumanMessage(prompt)], config={"tags": ["policy"], "metadata": {"gsd_role": "policy"}}
        )
        labels = [o.label for o in question.options]
        if question.multi_select:
            picked = [m for m in (match_label(p, labels) for p in (result.choice or "").split(";")) if m]
            found = Answer(choice=tuple(dict.fromkeys(picked)), text=result.text or None)
            log.event("policy", id=question.id, text=question.text[:300], answer=found.to_dict())
            return found
        choice = match_label(result.choice, labels)
        if (
            question.id == "core.flow.blocker"
            and question.data.get("step") == "state"
            and result.blocking is False
        ):
            items = [i.strip() for i in str(question.data.get("description", "")).split("; ") if i.strip()]
            if await resolve_state_concerns(workspace, items, log):
                choice = match_label("Fix and retry", labels) or choice
        if question.options and choice is None and not question.free_text:
            choice = question.recommended or question.options[0].label
        if choice is None and not (result.text or "").strip():
            log.event("policy", id=question.id, text=question.text[:300], answer=None)
            return None
        found = Answer(choice=choice, text=result.text if (result.text or not choice) else None)
        log.event("policy", id=question.id, text=question.text[:300], answer=found.to_dict())
        return found

    return CallablePolicy(answer)


def chat_model() -> Any:
    from langchain_openai import ChatOpenAI

    key_file = os.environ.get("GSD_API_KEY_FILE")
    key = Path(key_file).read_text().strip() if key_file else env("OPENAI_API_KEY")
    return ChatOpenAI(
        model=env("GSD_MODEL"),
        base_url=env("GSD_BASE_URL"),
        api_key=key,  # type: ignore[arg-type]
        max_tokens=int(env("GSD_MAX_OUTPUT", "16000")),  # type: ignore[call-arg]
        timeout=1800,
        max_retries=3,
        stream_usage=True,
    )


def callbacks(log: Log, thread: str) -> tuple[list[Any], dict[str, Any]]:
    handlers: list[Any] = [CallLog(log)]
    metadata: dict[str, Any] = {}
    if os.environ.get("LANGFUSE_SECRET_KEY") and os.environ.get("LANGFUSE_PUBLIC_KEY"):
        from langfuse.langchain import CallbackHandler

        handlers.append(CallbackHandler())
        metadata = {"langfuse_session_id": f"gsd-live-{thread}", "langfuse_tags": ["gsd-live"]}
    return handlers, metadata


def prepare(project: Path, idea_path: Path) -> None:
    project.mkdir(parents=True, exist_ok=True)
    if not (project / ".git").exists():
        subprocess.run(["git", "init", "-q", "-b", "main"], cwd=project, check=True)
        shutil.copy(idea_path, project / "IDEA.md")
        subprocess.run(["git", "add", "IDEA.md"], cwd=project, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "docs: add the idea document"], cwd=project, check=True)


async def main() -> int:
    edition = env("GSD_EDITION")
    thread = env("GSD_THREAD")
    project = Path(env("GSD_PROJECT"))
    idea_path = Path(env("GSD_IDEA"))
    log = Log(Path(env("GSD_LOG_DIR")))
    idea = idea_path.read_text()
    prepare(project, idea_path)

    model = chat_model()
    policy = ChainPolicy([RecommendedPolicy(), model_policy(model, idea, log)])
    ctx = GSDContext(
        models=ModelRegistry(default=model),
        workspace=LocalWorkspace(project),
        workspaces=GitWorktreeFactory() if edition == "core" else SharedWorkspaceFactory(),
        policy=policy,
        limits=Limits(
            context_window=int(env("GSD_CONTEXT_WINDOW", "128000")),
            max_output_tokens=int(env("GSD_MAX_OUTPUT", "16000")),
            agent_model_calls=int(env("GSD_AGENT_MODEL_CALLS", "80")),
        ),
    )

    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    handlers, metadata = callbacks(log, thread)
    config: dict[str, Any] = {
        "configurable": {"thread_id": thread},
        "callbacks": handlers,
        "metadata": metadata,
        "max_concurrency": int(env("GSD_MAX_CONCURRENCY", "2")),
        "recursion_limit": 10_000,
    }
    started = time.time()
    async with AsyncPostgresSaver.from_conn_string(env("GSD_POSTGRES_URL")) as saver:
        await saver.setup()
        saver.serde = serializer()
        for secret in SECRETS:
            os.environ.pop(secret, None)
        if edition == "core":
            from gsd_langgraph.core import build_project_graph

            graph: Any = build_project_graph(checkpointer=saver)
            first: Any = {"documents": ["IDEA.md"], "auto": True}
        else:
            from gsd_langgraph.pi import build_auto_graph

            graph = build_auto_graph(checkpointer=saver)
            first = {"spec": idea}

        snapshot = await graph.aget_state(config)
        payload: Any = None if snapshot.next or snapshot.interrupts else first
        position = (snapshot.values or {}).get("position")
        if edition == "pi" and payload is first and os.environ.get("GSD_OWNER_REVALIDATE") and position:
            # The owner's step that gsd-pi asks for when validation blocks the loop ("After fixing the
            # issue, run /gsd validate-milestone"): the recorded verdict is withdrawn and the loop goes on.
            from gsd_langgraph.pi.state import patch

            payload = {"rows": [patch("milestones", position.milestone, validation=None)]}
            log.event("owner", action="revalidate", milestone=position.milestone)
        log.event("start", edition=edition, resume=payload is None, pending=list(snapshot.next))
        print(f"RUN START edition={edition} resume={payload is None}", flush=True)
        rounds = 0
        while True:
            async for mode, chunk in graph.astream(
                payload,
                config,
                context=ctx,
                durability="sync",
                stream_mode=["custom", "updates"],
                subgraphs=False,
            ):
                if mode == "custom":
                    log.event("progress", data=chunk)
                else:
                    log.event("update", nodes=list(chunk) if isinstance(chunk, dict) else str(chunk)[:200])
            snapshot = await graph.aget_state(config)
            if not snapshot.interrupts:
                break
            rounds += 1
            if rounds > 200:
                print("RUN FAILED too many unanswered interrupts", flush=True)
                return 1
            resume: dict[str, Any] = {}
            for pending in snapshot.interrupts:
                questions = pending.value.get("questions") if isinstance(pending.value, dict) else None
                log.event("interrupt", id=pending.id, value=pending.value)
                if questions:
                    resume[pending.id] = {
                        q["id"]: q.get("proposed")
                        or {"choice": (q["options"] or [{"label": None}])[0]["label"]}
                        for q in questions
                    }
                else:
                    q = pending.value
                    label = next((o["label"] for o in q.get("options", []) if o.get("recommended")), None)
                    label = label or (q["options"][0]["label"] if q.get("options") else None)
                    resume[pending.id] = (
                        {"choice": label} if label else {"text": "Proceed as the idea document says."}
                    )
            payload = Command(resume=resume)

        values = snapshot.values
        summary = {
            key: values.get(key)
            for key in (
                "status",
                "completed",
                "skipped",
                "deferred",
                "milestone",
                "message",
                "phase",
                "stopped_reason",
            )
            if key in values
        }
        log.stats["wall_seconds"] = round(log.stats.get("wall_seconds", 0) + time.time() - started, 1)
        log.stats["summary"] = summary
        log.stats_path.write_text(json.dumps(log.stats, indent=1, default=str))
        log.event("end", summary=summary)
        print("RUN DONE " + json.dumps(summary, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
