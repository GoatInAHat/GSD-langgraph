"""Build and test command resolution and the post-merge and regression gates.

Port of ``execute-phase/steps/post-merge-gate.md`` and ``regression-gate(-run).md`` with upstream's
``normalize-test-command`` and ``resolve-package-manager``.  The command is resolved by the order
*project config, Xcode (a ``.xcodeproj``), Makefile target, Justfile, language manifest*, normalised
to a one-shot form (a watch-mode runner would hang the gate, #1857) and run with a timeout (build 300 s,
test ``workflow.test_gate_timeout`` 600 s).  Timeouts (exit 124) are never silently ignored: the
watch/dev-mode cause is named; a timed-out build or test gate is non-blocking, a failure is not.

Not ported: the Xcode simulator discovery (``xcrun simctl``); an Xcode project without a configured
``workflow.build_command`` / ``workflow.test_command`` is reported and skipped.
"""

from __future__ import annotations

import json
import re
import shlex
from typing import Any

from pydantic import BaseModel, Field

from gsd_langgraph.planning.tree import PlanningTree
from gsd_langgraph.workspace.protocol import Workspace

MAX_COMMAND_LENGTH = 4096
_ONE_SHOT = [
    re.compile(p)
    for p in (
        r"(?:^|\s)vitest\s+run\b",
        r"(?:^|\s)--run\b",
        r"(?:^|\s)--no-watch\b",
        r"(?:^|\s)--watchAll=false\b",
        r"(?:^|\s)--watch=false\b",
        r"(?:^|\s)--ci\b",
        r"^\s*CI=",
    )
]
_VITEST = re.compile(r"(?:^|\s)vitest(?=\s|$)")
_JEST = re.compile(r"(?:^|\s)jest(?=\s|$)")
PACKAGE_MANAGERS = ("npm", "pnpm", "yarn", "bun")
_LOCKFILES = (("pnpm-lock.yaml", "pnpm"), ("yarn.lock", "yarn"), ("bun.lock", "bun"), ("bun.lockb", "bun"))
_SCRIPT_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9:_-]{0,63}$")


def is_already_one_shot(cmd: str) -> bool:
    """True when the command already runs once (``vitest run``, ``--ci``, ``CI=...``)."""
    return any(p.search(cmd) for p in _ONE_SHOT)


def _is_script_invocation(cmd: str) -> bool:
    for seg in re.split(r"&&|\|\||;", cmd):
        s = seg.strip()
        if re.match(r"^(?:npm|pnpm|yarn|bun)\b", s) and re.search(r"\btest\b", s):
            return True
    return False


def _strip_watch_flags(cmd: str) -> str:
    return re.sub(r"\s{2,}", " ", re.sub(r"(?:^|\s)--watch(?:All)?(?:=true)?(?=\s|$)", " ", cmd)).strip()


async def normalize_test_command(raw: str, workspace: Workspace | None = None) -> str:
    """A one-shot form of a test command (upstream ``normalizeTestCommand``).

    ``vitest`` becomes ``vitest run``; ``jest --watch`` gets ``--watchAll=false``; an ``npm test`` whose
    ``package.json`` test script is vitest or a watching jest is prefixed ``CI=true``.  Anything else is
    returned unchanged.
    """
    cmd = (raw or "").strip()
    if not cmd or cmd == "true" or len(cmd) > MAX_COMMAND_LENGTH or is_already_one_shot(cmd):
        return raw
    script = _is_script_invocation(cmd)
    if _VITEST.search(cmd) and not script:
        return re.sub(r"(^|\s)vitest(?=\s|$)", r"\1vitest run", _strip_watch_flags(cmd), count=1)
    if _JEST.search(cmd) and not script:
        return (
            f"{_strip_watch_flags(cmd)} --watchAll=false"
            if re.search(r"(?:^|\s)--watch(?:All)?\b", cmd)
            else raw
        )
    if script and workspace is not None:
        m = re.search(r"(?:--dir|--prefix|-C)[=\s]+(\S+)", cmd)
        base = m.group(1).strip("'\"") if m else ""
        try:
            pkg = json.loads(await workspace.read_text(f"{base}/package.json" if base else "package.json"))
        except Exception:
            return raw
        test_script = (pkg.get("scripts") or {}).get("test", "") if isinstance(pkg, dict) else ""
        if _VITEST.search(test_script) and not is_already_one_shot(test_script):
            return f"CI=true {cmd}"
        if (
            _JEST.search(test_script)
            and re.search(r"(?:^|\s)--watch(?:All)?\b", test_script)
            and not re.search(r"--watch(?:All)?=false\b", test_script)
        ):
            return f"CI=true {cmd}"
    return raw


async def detect_package_manager(workspace: Workspace) -> str:
    """``packageManager`` of package.json, else the lockfile, else ``npm``."""
    try:
        pkg = json.loads(await workspace.read_text("package.json"))
        field = pkg.get("packageManager") if isinstance(pkg, dict) else None
        if isinstance(field, str) and field.split("@")[0] in PACKAGE_MANAGERS:
            return field.split("@")[0]
    except Exception:
        pass
    for lock, manager in _LOCKFILES:
        if await workspace.exists(lock):
            return manager
    return "npm"


async def resolve_package_manager_command(script: str, workspace: Workspace) -> str:
    """``pnpm run build`` / ``yarn test`` for the project's own package manager."""
    if not isinstance(script, str) or not _SCRIPT_NAME.match(script):
        return ""
    manager = await detect_package_manager(workspace)
    return f"{manager} test" if script == "test" and manager != "bun" else f"{manager} run {script}"


async def _has_make_target(workspace: Workspace, target: str) -> bool:
    try:
        return re.search(rf"^{re.escape(target)}:", await workspace.read_text("Makefile"), re.M) is not None
    except Exception:
        return False


async def resolve_build_command(workspace: Workspace, *, configured: str | None = None) -> str | None:
    """The build command: ``workflow.build_command``, else a Makefile ``build:``, Justfile, Cargo, Go, Python or ``package.json`` build script; ``None`` skips the gate."""
    if configured:
        return configured
    if await _has_make_target(workspace, "build"):
        return "make build"
    if await workspace.exists("Justfile") or await workspace.exists("justfile"):
        return "just build"
    if await workspace.exists("Cargo.toml"):
        return "cargo build"
    if await workspace.exists("go.mod"):
        return "go build ./..."
    if await workspace.exists("pyproject.toml") or await workspace.exists("requirements.txt"):
        files = [
            f for f in await workspace.glob("**/*.py") if not f.startswith((".planning/", "node_modules/"))
        ][:20]
        return ("python -m py_compile " + " ".join(shlex.quote(f) for f in files)) if files else None
    try:
        pkg = json.loads(await workspace.read_text("package.json"))
        if isinstance(pkg, dict) and "build" in (pkg.get("scripts") or {}):
            return await resolve_package_manager_command("build", workspace) or "npm run build"
    except Exception:
        pass
    return None


async def resolve_test_command(
    workspace: Workspace,
    *,
    configured: str | None = None,
    regression_files: list[str] | None = None,
    scoped: bool = False,
) -> str:
    """The test command: ``workflow.test_command``, else Makefile ``test:``, Justfile, ``package.json``, Cargo, Go, Python; ``true`` when none.

    With ``scoped`` (the regression gate), a Python project runs only ``regression_files`` and skips the
    run (``true``) when none were collected, rather than falling back to the full suite.
    """
    if configured:
        return configured
    if await _has_make_target(workspace, "test"):
        return "make test"
    if await workspace.exists("Justfile") or await workspace.exists("justfile"):
        return "just test"
    if await workspace.exists("package.json"):
        return await resolve_package_manager_command("test", workspace) or "npm test"
    if await workspace.exists("Cargo.toml"):
        return "cargo test"
    if await workspace.exists("go.mod"):
        return "go test ./..."
    if await workspace.exists("requirements.txt") or await workspace.exists("pyproject.toml"):
        if scoped:
            if regression_files:
                return "python -m pytest -q --tb=short -- " + " ".join(
                    shlex.quote(f) for f in regression_files
                )
            return "true"
        return "python -m pytest -x -q --tb=short 2>&1 || uv run python -m pytest -x -q --tb=short"
    return "true"


class GateRun(BaseModel):
    """One command run of a gate."""

    name: str
    command: str | None
    exit_code: int | None = None
    timed_out: bool = False
    skipped: bool = False
    output: str = ""
    message: str = ""

    @property
    def failed(self) -> bool:
        """A non-zero exit that is not a timeout (a timeout is reported, not blocking)."""
        return not self.skipped and not self.timed_out and self.exit_code not in (0, None)


async def _run(workspace: Workspace, name: str, command: str | None, timeout: float) -> GateRun:
    if not command or command == "true":
        return GateRun(
            name=name,
            command=command,
            skipped=True,
            message=f"No {name} command detected — skipping the {name} gate",
        )
    result = await workspace.run(command, timeout=timeout)
    code = 124 if result.timed_out else result.exit_code
    out = (result.stdout + result.stderr)[-4000:]
    if result.timed_out:
        message = (
            f"POST-MERGE {name.upper()} GATE TIMED OUT after {int(timeout)}s — the runner did not exit, likely stuck in watch/dev mode "
            "(e.g. vitest without 'run'). Verify tests with a one-shot command (e.g. 'vitest run') or raise workflow.test_gate_timeout."
            if name == "test"
            else f"Post-merge build gate timed out after {int(timeout // 60)} minutes"
        )
    elif result.exit_code == 0:
        message = f"✓ Post-merge {name} gate passed"
    else:
        message = f"✗ Post-merge {name} gate failed (exit code {result.exit_code})"
    return GateRun(
        name=name, command=command, exit_code=code, timed_out=result.timed_out, output=out, message=message
    )


class PostMergeResult(BaseModel):
    """The build gate and the test gate after a wave's merge."""

    build: GateRun
    test: GateRun
    failures: int = 0
    runs: list[GateRun] = Field(default_factory=list)

    @property
    def failed(self) -> bool:
        """True when the build or the test gate failed (a timeout is not a failure)."""
        return self.build.failed or self.test.failed


async def post_merge_gate(
    workspace: Workspace, config: Any, *, build_timeout: float = 300.0
) -> PostMergeResult:
    """Run the post-merge build gate, then the test gate (``config`` is a :class:`GSDConfig`).

    Commands come from ``workflow.build_command`` / ``workflow.test_command`` or are detected; the test
    command is normalised to one-shot form; the test timeout is ``workflow.test_gate_timeout`` (600).
    """
    build_cmd = await resolve_build_command(workspace, configured=config.get("workflow.build_command"))
    build = await _run(workspace, "build", build_cmd, build_timeout)
    test_cmd = await resolve_test_command(workspace, configured=config.get("workflow.test_command"))
    test_cmd = await normalize_test_command(test_cmd, workspace)
    timeout = float(config.get("workflow.test_gate_timeout", 600) or 600)
    test = await _run(workspace, "test", test_cmd, timeout)
    return PostMergeResult(
        build=build, test=test, failures=int(build.failed) + int(test.failed), runs=[build, test]
    )


# -- regression gate ---------------------------------------------------------------------------

_TEST_PATH = re.compile(
    r"(?:^|[\s`'\"(])([\w./@-]+(?:\.(?:test|spec)\.[\w]+|/__tests__/[\w./-]+|(?:^|/)test_[\w]+\.py|[\w]+_test\.(?:py|go)))"
)


async def collect_regression_files(tree: PlanningTree, current_phase_dir: str) -> list[str]:
    """Test files named by the VERIFICATION and SUMMARY files of the *other* phases (lines with ``test``, ``spec`` or ``__tests__`` paths)."""
    found: list[str] = []
    for name in await tree.subdirs(tree.phases):
        directory = f"{tree.phases}/{name}"
        if directory == current_phase_dir.rstrip("/"):
            continue
        for f in await tree.files(directory):
            if not (f.endswith("VERIFICATION.md") or f.endswith("SUMMARY.md")):
                continue
            text = await tree.read(f"{directory}/{f}") or ""
            for line in text.split("\n"):
                if not re.search(r"test|spec|__tests__", line, re.I):
                    continue
                for m in _TEST_PATH.finditer(line):
                    path = m.group(1).strip("`'\"(")
                    if ("/" in path or re.search(r"\.(test|spec)\.", path)) and path not in found:
                        found.append(path)
    return sorted(found)


class RegressionResult(BaseModel):
    """Outcome of the regression gate."""

    skipped: bool = False
    skip_reason: str = ""
    files: list[str] = Field(default_factory=list)
    run: GateRun | None = None
    aborted: bool = False
    passed: bool = False


async def regression_gate(tree: PlanningTree, current_phase_dir: str, config: Any) -> RegressionResult:
    """Run prior phases' tests before verification.

    Skipped when no other phase has a VERIFICATION.md.  An exit of 124 (the runner did not exit,
    likely watch mode) is ``aborted``: the flow must halt, never silently continue.
    """
    prior = [
        n for n in await tree.subdirs(tree.phases) if f"{tree.phases}/{n}" != current_phase_dir.rstrip("/")
    ]
    has_verification = False
    for n in prior:
        if any(f.endswith("VERIFICATION.md") for f in await tree.files(f"{tree.phases}/{n}")):
            has_verification = True
            break
    if not has_verification:
        return RegressionResult(skipped=True, skip_reason="no prior phase has a VERIFICATION.md", passed=True)
    files = await collect_regression_files(tree, current_phase_dir)
    command = await resolve_test_command(
        tree.workspace, configured=config.get("workflow.test_command"), regression_files=files, scoped=True
    )
    command = await normalize_test_command(command, tree.workspace)
    timeout = float(config.get("workflow.test_gate_timeout", 600) or 600)
    run = await _run(tree.workspace, "regression", command, timeout)
    if run.timed_out:
        run.message = (
            f"✗ REGRESSION GATE ABORTED — test runner did not exit within {int(timeout)}s, likely stuck in watch/dev mode (e.g. vitest without 'run'). "
            "Run tests one-shot (e.g. 'vitest run'), set workflow.test_command, or raise workflow.test_gate_timeout."
        )
    return RegressionResult(
        files=files, run=run, aborted=run.timed_out, passed=not run.failed and not run.timed_out
    )
