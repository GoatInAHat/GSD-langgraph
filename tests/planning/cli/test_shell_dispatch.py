"""The Bash tool serves gsd-tools calls in process; with shell operators the console script serves them."""

from __future__ import annotations

from gsd_langgraph.tools.shell import cli_argv, run_command


def test_cli_argv_recognises_plain_calls_only() -> None:
    assert cli_argv("gsd-tools state load --raw") == ["state", "load", "--raw"]
    assert cli_argv('gsd_run query roadmap.get-phase "3"') == ["query", "roadmap.get-phase", "3"]
    assert cli_argv("gsd_run state load | head") is None
    assert cli_argv("echo hi") is None


async def test_in_process_call_through_the_shell_tool(project) -> None:
    out = await run_command(project, "gsd_run query roadmap.analyze --pick phase_count")
    assert (out.exit_code, out.stdout) == (0, "2")
    refused = await run_command(project, "gsd-tools no-such-verb")
    assert refused.exit_code == 1 and "Unknown command" in refused.stderr


async def test_console_script_serves_piped_calls(project) -> None:
    out = await run_command(project, 'gsd-tools generate-slug "A B" --raw | tr a-z A-Z')
    assert out.stdout.strip() == "A-B", out
    out = await run_command(project, "gsd_run state load --raw | head -1")
    assert out.stdout.startswith("model_profile="), out
