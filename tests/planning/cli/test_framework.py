"""Global flags, argument parsing, exit codes and dispatch of the gsd-tools CLI (ports of upstream's cli-surface tests)."""

from __future__ import annotations

import json

import pytest

from gsd_langgraph.planning.cli.args import ArgSpec, InvalidArgs, parse_named, positional_words
from gsd_langgraph.planning.cli.dispatch import extract_field
from gsd_langgraph.planning.cli.surface import CLI_SURFACE, spec_for

from .conftest import parsed


def test_unknown_flag_and_stray_positional_are_refused() -> None:
    spec = ArgSpec(positionals=2, value_flags=("phase",))
    with pytest.raises(InvalidArgs, match="unknown flag"):
        parse_named(["verb", "x", "--nope"], spec)
    with pytest.raises(InvalidArgs, match="unexpected positional"):
        parse_named(["verb", "x", "extra"], spec)
    assert parse_named(["verb", "x", "--phase", "3"], spec)["phase"] == "3"


def test_list_flags_stop_at_the_next_list_flag() -> None:
    data = parse_named(["commit", "msg", "--files", "a", "b", "--files-removed", "c"], spec_for("commit"))
    assert data["files"] == ["a", "b"]
    assert data["files-removed"] == ["c"]


def test_required_flag_and_missing_value() -> None:
    with pytest.raises(InvalidArgs, match="missing required flag --range"):
        parse_named(["select-revert-commits"], spec_for("select-revert-commits"))
    with pytest.raises(InvalidArgs, match="Missing value for --attempt"):
        parse_named(["resolve-execution", "x", "--attempt"], spec_for("resolve-execution"))


def test_free_positionals_skip_flag_values() -> None:
    spec = spec_for("resolve-granularity")
    assert positional_words(["resolve-granularity", "--granularity", "fine", "planning"], spec) == [
        "planning"
    ]


def test_every_declared_surface_has_a_positional_count() -> None:
    assert len(CLI_SURFACE) >= 90
    assert all(s.positionals is None or s.positionals >= 1 for s in CLI_SURFACE.values())


def test_extract_field_dot_and_bracket_notation() -> None:
    obj = {"a": {"b": [1, 2, 3]}, "z": None}
    assert extract_field(obj, "a.b[-1]") == (True, 3)
    assert extract_field(obj, "a.b[5]") == (False, None)
    assert extract_field(obj, "z") == (True, None)
    assert extract_field(obj, "q") == (False, None)


async def test_raw_pick_default_and_query_prefix(project, gsd) -> None:
    out = await gsd(project, "generate-slug", "Hello World", "--raw")
    assert (out.exit_code, out.stdout) == (0, "hello-world")
    assert (
        await gsd(project, "query", "generate-slug", "Hello World", "--pick", "slug")
    ).stdout == "hello-world"
    got = await gsd(project, "config-get", "no.such.key", "--default", "7")
    assert got.stdout == "7" and got.exit_code == 0


async def test_dotted_verb_form_is_the_spaced_form(project, gsd) -> None:
    dotted = await gsd(project, "state.get", "Status")
    spaced = await gsd(project, "state", "get", "Status")
    assert dotted.stdout == spaced.stdout
    assert parsed(dotted) == {"Status": "Ready to execute"}


async def test_pick_failures_exit_non_zero(project, gsd) -> None:
    absent = await gsd(project, "generate-slug", "x", "--pick", "nope")
    assert absent.exit_code == 1 and "field not found" in absent.stderr
    not_json = await gsd(project, "generate-slug", "x", "--raw", "--pick", "slug")
    assert not_json.exit_code == 1 and "not JSON" in not_json.stderr


async def test_unknown_command_is_exit_1_with_a_hint(project, gsd) -> None:
    out = await gsd(project, "no.such")
    assert out.exit_code == 1
    assert 'did you mean: "no such"' in out.stderr


async def test_version_flags_are_rejected_and_help_is_not_an_error(project, gsd) -> None:
    assert (await gsd(project, "state", "load", "--version")).exit_code == 1
    help_ = await gsd(project, "state", "--help")
    assert help_.exit_code == 0 and help_.stdout.startswith("Usage: gsd-tools")


async def test_exit_contract_v2_projects_reasons_to_codes(project, gsd) -> None:
    out = await gsd(project, "config-get", "no.key", "--exit-contract=v2")
    assert out.exit_code == 66
    bad = await gsd(project, "bogus", "--exit-contract=v2")
    assert bad.exit_code == 64
    v1 = await gsd(project, "bogus")
    assert v1.exit_code == 1


async def test_json_errors_mode(project, gsd) -> None:
    out = await gsd(project, "config-get", "no.key", "--json-errors")
    err = json.loads(out.stderr)
    assert err["ok"] is False and err["reason"] == "config_key_not_found"


async def test_run_with_timeout_exit_codes(project, gsd) -> None:
    assert (await gsd(project, "run-with-timeout", "5", "--", "true")).exit_code == 0
    assert (await gsd(project, "run-with-timeout", "5", "--", "false")).exit_code == 1
    assert (await gsd(project, "run-with-timeout", "")).exit_code == 2
    assert (await gsd(project, "run-with-timeout", "-1", "true")).exit_code == 2
    assert (await gsd(project, "run-with-timeout", "0.2", "--", "sleep", "5")).exit_code == 124


async def test_workstream_flag_redirects_the_planning_directory(project, gsd) -> None:
    await gsd(project, "workstream", "create", "alpha")
    listed = parsed(await gsd(project, "workstream", "list"))
    assert listed["workstreams"] == ["alpha"]
    out = await gsd(project, "state", "get", "Status", "--ws", "alpha")
    assert parsed(out) == {"Status": "Ready to plan"}


def test_console_script_entry(tmp_path, monkeypatch, capsys) -> None:
    from gsd_langgraph.planning.cli import main

    monkeypatch.chdir(tmp_path)
    assert main(["generate-slug", "A B", "--raw"]) == 0
    assert capsys.readouterr().out == "a-b"
    assert main(["bogus"]) == 1
