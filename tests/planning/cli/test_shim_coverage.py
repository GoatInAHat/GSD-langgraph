"""The shim-coverage test of design 3.14: every verb a carried text calls is decided, and answered.

``VERBS.toml`` decides every verb of ``upstream/VERBS.tsv``.  The generated prompt data that is present
may call only implemented verbs and verbs of the external-tool-absent class; an unknown or unimplemented
verb is never answered with exit 69.
"""

from __future__ import annotations

import csv
import importlib.util
import re
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
DECISIONS = tomllib.loads((ROOT / "src/gsd_langgraph/planning/cli/VERBS.toml").read_text(encoding="utf-8"))[
    "verb"
]
STATUSES = {"implemented", "orchestration-only", "external-tool-absent"}


def _tsv_verbs() -> set[str]:
    with (ROOT / "upstream/VERBS.tsv").open(encoding="utf-8") as fh:
        return {row["verb"] for row in csv.DictReader(fh, delimiter="\t")}


def _argv(key: str) -> list[str]:
    return [p for p in re.split(r"[.\s]", key, maxsplit=1) if p]


def test_every_inventoried_verb_is_decided_with_a_reason() -> None:
    missing = sorted(_tsv_verbs() - set(DECISIONS))
    assert not missing, f"verbs of upstream/VERBS.tsv without a decision: {missing}"
    for key, entry in DECISIONS.items():
        assert entry["status"] in STATUSES, key
        assert entry["reason"].strip(), key
    assert set(DECISIONS) <= _tsv_verbs()


@pytest.mark.parametrize(
    "key", sorted(k for k, v in DECISIONS.items() if v["status"] != "orchestration-only")
)
async def test_decided_verbs_are_dispatched(key: str, project, gsd) -> None:
    out = await gsd(project, *_argv(key))
    assert out.exit_code != 69, key
    assert "Unknown command" not in out.stderr, key
    assert "performed by the graph" not in out.stderr, key


@pytest.mark.parametrize(
    "key", sorted(k for k, v in DECISIONS.items() if v["status"] == "orchestration-only")
)
async def test_orchestration_only_verbs_refuse_plainly(key: str, project, gsd) -> None:
    out = await gsd(project, *_argv(key))
    assert out.exit_code == 1 and out.stdout == "", key


def test_generated_data_calls_only_implemented_or_absent_tool_verbs() -> None:
    spec = importlib.util.spec_from_file_location("verb_inventory", ROOT / "tools" / "verb_inventory.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["verb_inventory"] = module
    spec.loader.exec_module(module)
    bad: dict[str, str] = {}
    for call in module.scan_generated():
        entry = DECISIONS.get(call.verb)
        if entry is None or entry["status"] == "orchestration-only":
            bad[call.verb] = f"{call.file}:{call.line}"
    assert not bad, f"generated data calls verbs the shim does not serve: {bad}"


async def test_a_verb_nobody_decided_is_exit_1_never_69(project, gsd) -> None:
    out = await gsd(project, "no-such-verb", "x")
    assert out.exit_code == 1 and out.exit_code != 69
