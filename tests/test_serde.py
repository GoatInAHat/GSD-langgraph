"""Structured results survive a checkpoint restored in another process under strict msgpack."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys

from gsd_langgraph.results import OUTCOME_MODELS, DiscussionDone, PrBodyDone, describe_strategy
from gsd_langgraph.serde import allowed_msgpack_modules, serializer

RESTORE = """
import base64, json, sys
from gsd_langgraph.serde import serializer
kind, data = json.loads(sys.stdin.read())
value = serializer().loads_typed((kind, base64.b64decode(data)))
print(type(value).__module__, type(value).__qualname__, value.model_dump_json())
"""


def test_outcome_models_are_allow_listed() -> None:
    allowed = set(allowed_msgpack_modules())
    for model in OUTCOME_MODELS.values():
        assert (model.__module__, model.__qualname__) in allowed


def test_a_result_restored_in_another_process_is_the_model() -> None:
    kind, data = serializer().dumps_typed(PrBodyDone(outcome="written", body="# PR"))
    env = {**os.environ, "LANGGRAPH_STRICT_MSGPACK": "true"}
    out = subprocess.run(
        [sys.executable, "-c", RESTORE],
        input=json.dumps([kind, base64.b64encode(data).decode()]),
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    module, name, payload = out.stdout.strip().split(" ", 2)
    assert (module, name) == ("gsd_langgraph.results", "PrBodyDone")
    assert json.loads(payload) == {"outcome": "written", "body": "# PR"}
    assert "Blocked deserialization" not in out.stderr


def test_the_tool_descriptions_come_from_the_runs_registry() -> None:
    import tomli_w
    from langchain.agents.structured_output import ToolStrategy

    from gsd_langgraph.prompts import PromptRegistry

    default = PromptRegistry.default()
    glue = default.data("glue/discuss")
    changed = {**glue, "result_discuss": {**glue["result_discuss"], "text": "MY DESCRIPTION"}}
    mine = default.with_override("glue/discuss.toml", tomli_w.dumps(changed))
    spec = describe_strategy(ToolStrategy(DiscussionDone), mine).schema_specs[0]
    assert spec.description == "MY DESCRIPTION"
    assert spec.json_schema["properties"]["outcome"]["description"] == glue["outcome_description"]["text"]
    again = describe_strategy(ToolStrategy(DiscussionDone), default).schema_specs[0]
    assert again.description == glue["result_discuss"]["text"]
