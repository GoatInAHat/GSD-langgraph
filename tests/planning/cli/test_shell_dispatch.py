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


class _NoCliWorkspace:
    """A workspace whose shell has no ``gsd-tools`` (a container or a remote sandbox without the package)."""

    def __init__(self, inner: object) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> object:
        return getattr(self._inner, name)

    async def run(self, command: str, *, timeout: float | None = None, env: dict[str, str] | None = None):
        return await self._inner.run(f"PATH=/usr/bin:/bin; {command}", timeout=timeout, env=env)


async def test_calls_with_operators_run_in_process_in_a_workspace_without_the_script(project) -> None:
    ws = _NoCliWorkspace(project)
    out = await run_command(
        ws,
        'COUNT=$(gsd_run query roadmap.analyze --pick phase_count 2>/dev/null || echo "0"); echo "[$COUNT]"',
    )
    assert out.stdout.strip() == "[2]", out
    fallback = await run_command(ws, 'V=$(gsd_run no-such-verb 2>/dev/null || echo "fallback"); echo "$V"')
    assert fallback.stdout.strip() == "fallback", fallback
    quoted = await run_command(ws, "echo 'gsd_run query x is text'")
    assert quoted.stdout.strip() == "gsd_run query x is text"


async def test_a_call_the_shell_must_expand_reports_the_missing_script(project) -> None:
    ws = _NoCliWorkspace(project)
    out = await run_command(ws, 'P=2; gsd_run query roadmap.get-phase "$P"')
    assert out.exit_code == 127 and "gsd-tools is not available in this workspace" in out.stderr


async def test_a_call_whose_input_is_redirected_runs_in_the_shell(project) -> None:
    out = await run_command(
        project,
        "gsd_run query research-plan --input /dev/stdin <<'EOF'\n"
        '{"ecosystem": "pypi", "questions": [{"text": "Packaging?"}]}\n'
        "EOF",
    )
    assert out.exit_code == 0, out
    assert "path escapes" not in out.stderr


async def test_an_in_process_call_that_the_workspace_refuses_fails_like_the_cli(project) -> None:
    out = await run_command(project, "gsd_run query research-plan --input /etc/hostname")
    assert out.exit_code == 1
    assert out.stderr.startswith("Error: ")


async def test_a_word_in_argument_position_is_not_a_call(project) -> None:
    from gsd_langgraph.tools.shell import expand_calls

    for command in ("which gsd_run gsd-tools 2>&1; echo after", "echo gsd-tools state load", "type gsd_run"):
        assert await expand_calls(command, project) == command
    out = await run_command(project, "which gsd_run gsd-tools 2>&1; echo after")
    assert out.stdout.rstrip().endswith("after"), out
    called = await expand_calls("X=1 gsd_run query roadmap.analyze --pick phase_count; echo done", project)
    assert called.startswith("X=1  (printf %s 2;"), called
    after_and = await expand_calls("true && gsd_run query roadmap.analyze --pick phase_count", project)
    assert "printf %s 2" in after_and
