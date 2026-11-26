"""Run one stage of the method against a scripted model, answer its question, and resume by interrupt id.

This is the README's quick start without a model server: the discuss stage of a one-phase project.  The
discussion role (the carried upstream prompt) talks to the person in plain text, so the graph interrupts
with a question; the run is resumed with ``Command(resume={interrupt_id: answer})``.  With a real chat
model the only change is the ``ModelRegistry``::

    from langchain_openai import ChatOpenAI
    models = ModelRegistry(default=ChatOpenAI(model="..."))

Run it with ``uv run python examples/quickstart.py``.
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from gsd_langgraph import GSDContext, GuardSet, HookRegistry, LocalWorkspace
from gsd_langgraph.core import build_discuss_graph
from gsd_langgraph.core.discuss import result_models
from gsd_langgraph.testing import returns, says, scripted_models, write_file

ROADMAP = """# Roadmap: Demo

## Phases

- [ ] **Phase 1: Auth**

### Phase 1: Auth

**Goal:** Users can sign in
**Requirements**: AUTH-01
"""

CONTEXT = """# Phase 1: Auth - Context

<domain>
## Phase Boundary

Users can sign in.
</domain>

<decisions>
- **D-01:** Sessions are cookies.
</decisions>
"""


def seed_project(root: Path) -> LocalWorkspace:
    """A project directory with a roadmap and a state file."""
    for name, text in {
        ".planning/PROJECT.md": "# Demo\n",
        ".planning/ROADMAP.md": ROADMAP,
        ".planning/STATE.md": "# State\n\n**Last session:** none\n",
    }.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return LocalWorkspace(root)


async def main(workdir: Path | None = None) -> dict[str, Any]:
    """Discuss phase 1: the model asks one question, the person answers, CONTEXT.md is written."""
    root = workdir or Path(tempfile.mkdtemp(prefix="gsd-quickstart-"))
    workspace = seed_project(root)

    # One scripted model per role.  A real run passes a chat model here instead.
    models = scripted_models(
        {
            "discuss-phase": [
                says("How should sessions be kept: cookies or tokens?"),
                write_file(".planning/phases/01-auth/01-CONTEXT.md", CONTEXT),
                returns(result_models().discuss(outcome="written")),
            ]
        }
    )
    ctx = GSDContext(models=models, workspace=workspace, hooks=HookRegistry.empty(), guards=GuardSet.none())

    graph = build_discuss_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "quickstart"}}
    out = await graph.ainvoke({"phase": "1"}, config, context=ctx, durability="sync")
    questions: list[str] = []
    while out.get("__interrupt__"):
        # Several interrupts can be pending at once (parallel branches): answer each by its id.
        resume = {}
        for interrupt in out["__interrupt__"]:
            questions.append(interrupt.value["text"])
            resume[interrupt.id] = "Cookies."
        out = await graph.ainvoke(Command(resume=resume), config, context=ctx, durability="sync")
    return {
        "status": out["status"],
        "questions": questions,
        "context": (root / ".planning/phases/01-auth/01-CONTEXT.md").read_text(encoding="utf-8"),
    }


if __name__ == "__main__":
    result = asyncio.run(main())
    print(f"status: {result['status']}")
    print(f"asked:  {result['questions']}")
    print(result["context"])
