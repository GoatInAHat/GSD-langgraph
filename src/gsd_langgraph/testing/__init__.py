"""Test helpers: a scripted chat model, a run-until-interrupt harness, workspace fixtures.

:mod:`gsd_langgraph.testing.contract` holds the contract tests of the workspace protocols (it needs pytest).
"""

from gsd_langgraph.testing.fixtures import TOY_ROLE, git_init, make_context, seed, upstream_root
from gsd_langgraph.testing.harness import HarnessRun, UnansweredQuestion, resume_value, run_until_interrupt
from gsd_langgraph.testing.scripted import (
    InjectedCrash,
    ScriptedChatModel,
    ScriptExhausted,
    Turn,
    UnboundToolCall,
    crash,
    crash_after,
    returns,
    says,
    scripted_models,
    tool_call,
    tool_calls,
    write_file,
)

__all__ = [
    "TOY_ROLE",
    "HarnessRun",
    "InjectedCrash",
    "ScriptExhausted",
    "ScriptedChatModel",
    "Turn",
    "UnansweredQuestion",
    "UnboundToolCall",
    "crash",
    "crash_after",
    "git_init",
    "make_context",
    "resume_value",
    "returns",
    "run_until_interrupt",
    "says",
    "scripted_models",
    "seed",
    "tool_call",
    "tool_calls",
    "upstream_root",
    "write_file",
]
