"""Git verbs: ``commit``, ``check-commit``, ``commit-to-subrepo``, ``pr-subrepo``, ``select-revert-commits``, ``git base-branch``.

``commit`` and ``commit-to-subrepo`` commit through :meth:`GitWorkspace.commit`, so that a workspace
implementation (a git worktree, a container, a remote sandbox) sees every commit the agents make.
A workspace that is not a :class:`GitWorkspace` gets the same operations through its shell.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Sequence
from typing import Any

from gsd_langgraph.planning.cli import core
from gsd_langgraph.planning.cli.args import positional_words
from gsd_langgraph.planning.cli.cfg import flat_config
from gsd_langgraph.planning.cli.core import Ctx
from gsd_langgraph.planning.cli.dispatch import family, parse, parse_spec, verb
from gsd_langgraph.planning.cli.subrepo import sub_workspace
from gsd_langgraph.planning.cli.surface import spec_for
from gsd_langgraph.planning.phase_id import extract_phase_token, normalize_phase_name
from gsd_langgraph.workspace.protocol import GitWorkspace, Workspace, WorkspaceError

_PHASE_TOKEN_SHAPE = re.compile(r"^\d+[A-Z]?(?:\.\d+)*$", re.I)


def sanitize_for_prompt(text: str) -> str:
    """Upstream's ``sanitizeForPrompt``: invisible characters removed, role markers defanged."""
    text = re.sub("[​-‏ - ﻿­]", "", text)
    text = re.sub(
        r"<(/?)\s*(?:system|assistant|human|user)\s*>",
        lambda m: f"＜{m.group(1) or ''}system-text＞",
        text,
        flags=re.I,
    )
    text = re.sub(
        r"\[(/?)(SYSTEM|INST)\]", lambda m: f"[{m.group(1)}{m.group(2).upper()}-TEXT]", text, flags=re.I
    )
    return re.sub(r"<<\s*/?\s*SYS\s*>>", "«SYS-TEXT»", text, flags=re.I)


def detect_phase_number_from_files(files: Sequence[str] | None) -> str | None:
    """The phase token of the first file that lives in a phase directory (``…/phases/<dir>/…``)."""
    for file in files or []:
        norm = file.replace("\\", "/")
        norm = norm[2:] if norm.startswith("./") else norm
        segments = norm.split("/")
        for i in range(len(segments) - 1):
            if segments[i] == "phases" or segments[i].endswith("-phases"):
                phase_dir = segments[i + 1]
                if not phase_dir:
                    continue
                token = extract_phase_token(phase_dir)
                if _PHASE_TOKEN_SHAPE.match(normalize_phase_name(token)):
                    return token
    return None


def resolve_commit_docs(config: dict[str, Any], phase: str | None, ignored: bool) -> tuple[bool, str]:
    """The four-tier ``commit_docs`` precedence: phase override, explicit setting, ``.gitignore``, default."""
    overrides = config.get("phase_commit_docs")
    if phase and isinstance(overrides, dict):
        target = normalize_phase_name(phase)
        for key, value in overrides.items():
            if normalize_phase_name(key) == target and isinstance(value, bool):
                return value, "phase"
    if not config.get("commit_docs"):
        return False, "config"
    if ignored:
        return False, "gitignore"
    return True, "default"


_SKIP_REASON = {
    "phase": "skipped_commit_docs_phase_false",
    "config": "skipped_commit_docs_false",
    "gitignore": "skipped_gitignored",
}


async def _is_git_ignored(ctx: Ctx, target: str) -> bool:
    result = await ctx.git("check-ignore", "-q", "--no-index", "--", target.rstrip("/"))
    return result.exit_code == 0


async def _in_repo(ctx: Ctx) -> bool:
    result = await ctx.git("rev-parse", "--is-inside-work-tree")
    return result.exit_code == 0 and result.stdout.strip() == "true"


async def _commit_via(
    ws: Workspace, ctx: Ctx, message: str, paths: Sequence[str], cwd: str | None
) -> str | None:
    """Commit ``paths`` through the workspace's git support; the short hash, ``None`` when nothing was committed."""
    if isinstance(ws, GitWorkspace):
        await ws.commit(message, list(paths))
        return None
    raise WorkspaceError("not a git workspace")


async def _branch_for_commit(ctx: Ctx, config: dict[str, Any], files: Sequence[str] | None) -> None:
    """Switch to (creating) the branch the branching strategy names, as upstream's ``commit`` does before committing."""
    strategy = config.get("branching_strategy")
    if not strategy or strategy == "none":
        return
    branch: str | None = None
    if strategy == "phase":
        phase = detect_phase_number_from_files(files)
        if phase:
            from gsd_langgraph.planning.cli.util import find_phase

            info = await find_phase(ctx, phase)
            if info.get("found"):
                branch = (
                    str(config.get("phase_branch_template") or "gsd/phase-{phase}-{slug}")
                    .replace("{phase}", str(info.get("phase_number")))
                    .replace("{slug}", str(info.get("phase_name") or "phase"))
                )
    if not branch:
        return
    current = await ctx.git("rev-parse", "--abbrev-ref", "HEAD")
    if current.exit_code != 0 or current.stdout.strip() == branch:
        return
    verify = await ctx.git("rev-parse", "--verify", f"refs/heads/{branch}")
    now = current.stdout.strip()
    if verify.exit_code == 0:
        ctx.warn(
            f'Warning: resolved {strategy} branch "{branch}" already exists; committing on the current branch '
            f'"{now}" instead of switching.\n'
        )
        return
    create = await ctx.git("checkout", "-b", branch)
    if create.exit_code == 0:
        ctx.warn(f'{strategy} branch "{branch}" created; switched to it for this commit.\n')
    else:
        ctx.warn(
            f'Warning: could not create {strategy} branch "{branch}" ({create.stderr.strip()}); committing on '
            f'the current branch "{now}".\n'
        )


@verb("commit")
async def commit(ctx: Ctx, args: list[str]) -> None:
    """``commit <message> [--files f...] [--files-removed f...] [--amend] [--no-verify]``: commit planning documents."""
    spec = spec_for("commit")
    parsed = parse_spec(ctx, args, spec)
    list_tokens = {f"--{f}" for f in spec.list_flags}
    first_list = next((i for i, a in enumerate(args) if i > 0 and a in list_tokens), -1)
    head = args[:first_list] if first_list != -1 else args
    message = " ".join(positional_words(head, spec)) or None
    amend, no_verify = bool(parsed["amend"]), bool(parsed["no-verify"])
    files: list[str] = parsed["files"]
    removed: list[str] = parsed["files-removed"]
    if not message and not amend:
        ctx.error("commit message required")
    if message:
        message = sanitize_for_prompt(message)
    config = flat_config(await ctx.config_json() or {})
    phase = detect_phase_number_from_files(files)
    ignored = await _is_git_ignored(ctx, ".planning") if config.get("commit_docs") else False
    resolved, source = resolve_commit_docs(config, phase, ignored)
    if not resolved:
        ctx.output(
            {"committed": False, "skipped": True, "hash": None, "reason": _SKIP_REASON[source]}, "skipped"
        )
        return
    if not await _in_repo(ctx):
        ctx.error(
            f"commit refused: {ctx.workspace.id} is not inside a git repository",
            core.COMMIT_NOT_GIT_REPO,
            committed=False,
            hash=None,
        )
    await _branch_for_commit(ctx, config, files)

    explicit = bool(files) or bool(removed)
    to_stage = files if explicit else [".planning/"]
    stage: list[str] = []
    skipped: list[str] = []
    for path in to_stage:
        rel = ctx.rel(path)
        if not await ctx.exists(rel) and explicit:
            skipped.append(path)
            continue
        stage.append(rel)
    for path in removed:
        listed = await ctx.git("ls-files", "--", path)
        for tracked in listed.stdout.splitlines():
            if tracked and not await ctx.exists(tracked):
                stage.append(tracked)
    skip_extra = {"skipped_files": skipped} if skipped else {}

    if amend:
        if stage:
            await ctx.git("add", "--", *stage)
        command = "git commit --amend --no-edit" + (" --no-verify" if no_verify else "")
        result = await ctx.run(command, timeout=30.0)
        if result.exit_code != 0:
            ctx.output(
                {
                    "committed": False,
                    "hash": None,
                    "reason": "commit_failed",
                    "error": result.stderr or result.stdout,
                },
                "failed",
            )
            return
        ctx.output(
            {"committed": True, "hash": await ctx.git_short_head(), "reason": "committed", **skip_extra},
            await ctx.git_short_head() or "committed",
        )
        return

    git_ws = ctx.git_workspace
    try:
        if git_ws is not None and not no_verify:
            head_id = await git_ws.commit(message or "", stage)
            committed = head_id is not None
        else:
            if stage:
                await ctx.git("add", "-A", "--", *stage)
            args_ = ["commit", "-m", message or ""] + (["--no-verify"] if no_verify else [])
            if explicit and stage:
                args_ += ["--", *stage]
            staged = await ctx.git("diff", "--cached", "--quiet")
            if staged.exit_code == 0:
                committed = False
            else:
                result = await ctx.git(*args_, timeout=30.0)
                if result.exit_code != 0:
                    ctx.output(
                        {
                            "committed": False,
                            "hash": None,
                            "reason": "commit_failed",
                            "error": result.stderr or result.stdout,
                        },
                        "failed",
                    )
                    return
                committed = True
    except WorkspaceError as exc:
        text = str(exc)
        ctx.output({"committed": False, "hash": None, "reason": "commit_failed", "error": text}, "failed")
        return
    if not committed:
        ctx.output({"committed": False, "hash": None, "reason": "nothing_to_commit", **skip_extra}, "nothing")
        return
    short = await ctx.git_short_head()
    ctx.output({"committed": True, "hash": short, "reason": "committed", **skip_extra}, short or "committed")


@verb("check-commit")
async def check_commit(ctx: Ctx, args: list[str]) -> None:
    """``check-commit``: refuse (exit 1) when ``commit_docs`` is false and ``.planning/`` files are staged."""
    parse(ctx, args, "check-commit")
    config = flat_config(await ctx.config_json() or {})
    staged = await ctx.git("diff", "--cached", "--name-only", "-z")
    if staged.exit_code == 0:
        files = [f for f in staged.stdout.split("\0") if f]
        planning = [f for f in files if f.startswith(".planning/")]
        if planning:
            ignored = await _is_git_ignored(ctx, ".planning") if config.get("commit_docs") else False
            resolved, source = resolve_commit_docs(config, detect_phase_number_from_files(planning), ignored)
            if not resolved:
                listing = "\n".join(f"  {f}" for f in planning)
                ctx.error(
                    f"commit_docs is false but {len(planning)} .planning/ file(s) are staged:\n{listing}"
                    f"\n\nTo unstage: git reset HEAD {' '.join(planning)}"
                )
            ctx.output(
                {
                    "allowed": True,
                    "reason": "phase_commit_docs_true" if source == "phase" else "commit_docs_enabled",
                },
                "allowed",
            )
            return
    ctx.output({"allowed": True, "reason": "no_planning_files_staged"}, "allowed")


_GUARD_MARKER = "# gsd-core:commit-docs-guard"


async def _hooks_dir(ctx: Ctx) -> str | None:
    result = await ctx.git("rev-parse", "--git-path", "hooks")
    return result.stdout.strip() if result.exit_code == 0 and result.stdout.strip() else None


async def _guard_enable(ctx: Ctx, args: list[str]) -> None:
    parse(ctx, args, "commit-docs-guard.enable")
    hooks = await _hooks_dir(ctx)
    if hooks is None:
        ctx.error("not a git repository (or any of the parent directories)", core.UNKNOWN)
    configured = await ctx.git("config", "--get", "core.hooksPath")
    if configured.exit_code == 0 and configured.stdout.strip():
        ctx.error(
            f'core.hooksPath is set to "{configured.stdout.strip()}"; a hook written to {hooks}/pre-commit '
            f'would never run. Wire commit-docs-guard into "{configured.stdout.strip()}" manually, or unset '
            "core.hooksPath first."
        )
    hook = f"{hooks}/pre-commit"
    existing = await ctx.read(hook)
    if existing is not None:
        if _GUARD_MARKER not in existing:
            ctx.error(
                f"refusing to overwrite an existing pre-commit hook at {hook} that GSD did not write. "
                "Remove or rename it, or wire commit-docs-guard into it by hand."
            )
        await ctx.run(f"chmod 755 {shlex.quote(hook)}")
        ctx.output({"enabled": True, "action": "already_enabled", "path": hook}, "already_enabled")
        return
    script = (
        "#!/usr/bin/env bash\n"
        f"{_GUARD_MARKER}\n"
        "# Refuses a commit that stages .planning/ files when `commit_docs` resolves\n"
        "# false (honoring any per-phase override). Installed by\n"
        "# `gsd-tools commit-docs-guard enable`; remove with\n"
        "# `gsd-tools commit-docs-guard disable`.\n"
        "set -euo pipefail\n\n"
        "gsd-tools check-commit --raw\n"
    )
    await ctx.write(hook, script)
    await ctx.run(f"chmod 755 {shlex.quote(hook)}")
    ctx.output({"enabled": True, "action": "written", "path": hook}, "enabled")


async def _guard_disable(ctx: Ctx, args: list[str]) -> None:
    parse(ctx, args, "commit-docs-guard.disable")
    hooks = await _hooks_dir(ctx)
    if hooks is None:
        ctx.error("not a git repository (or any of the parent directories)")
    hook = f"{hooks}/pre-commit"
    existing = await ctx.read(hook)
    if existing is None:
        ctx.output({"disabled": True, "action": "noop", "path": hook}, "noop")
        return
    if _GUARD_MARKER not in existing:
        ctx.error(
            f"refusing to remove the pre-commit hook at {hook}: it does not carry the {_GUARD_MARKER} marker, "
            "so GSD did not write it."
        )
    await ctx.workspace.remove(ctx.rel(hook))
    ctx.output({"disabled": True, "action": "removed", "path": hook}, "disabled")


family(
    "commit-docs-guard",
    {"enable": _guard_enable, "disable": _guard_disable},
    unknown=lambda sub, available: "Unknown commit-docs-guard subcommand. Available: enable, disable",
)


def group_files_by_subrepo(
    files: Sequence[str], sub_repos: Sequence[str]
) -> tuple[dict[str, list[str]], list[str]]:
    """Group ``files`` under the longest sub-repo prefix that contains them; the rest are unmatched."""
    grouped: dict[str, list[str]] = {}
    unmatched: list[str] = []
    for file in files:
        best = None
        for repo in sub_repos:
            if file.startswith(repo + "/") and (best is None or len(repo) > len(best)):
                best = repo
        if best is None:
            unmatched.append(file)
        else:
            grouped.setdefault(best, []).append(file)
    return grouped, unmatched


@verb("commit-to-subrepo")
async def commit_to_subrepo(ctx: Ctx, args: list[str]) -> None:
    """``commit-to-subrepo <message> --files f...``: commit each file in the sub-repository that holds it."""
    parsed = parse(ctx, args, "commit-to-subrepo")
    message = args[1] if len(args) > 1 else None
    if not message:
        ctx.error("commit message required")
    config = flat_config(await ctx.config_json() or {})
    sub_repos = config.get("sub_repos")
    if not sub_repos:
        ctx.error("no sub_repos configured in .planning/config.json")
    files: list[str] = parsed["files"]
    if not files:
        ctx.error("--files required for commit-to-subrepo")
    grouped, unmatched = group_files_by_subrepo(files, sub_repos)
    if unmatched:
        ctx.warn(
            f"Warning: {len(unmatched)} file(s) did not match any sub-repo prefix: {', '.join(unmatched)}\n"
        )
    repos: dict[str, dict[str, Any]] = {}
    for repo, repo_files in grouped.items():
        ws = sub_workspace(ctx.workspace, repo)
        rel_paths = [f[len(repo) + 1 :] for f in repo_files]
        try:
            if isinstance(ws, GitWorkspace):
                head = await ws.commit(message, rel_paths)
            else:  # pragma: no cover - every sub_workspace is a GitWorkspace
                head = None
        except WorkspaceError as exc:
            repos[repo] = {
                "committed": False,
                "hash": None,
                "files": repo_files,
                "reason": "error",
                "error": str(exc),
            }
            continue
        if head is None:
            repos[repo] = {
                "committed": False,
                "hash": None,
                "files": repo_files,
                "reason": "nothing_to_commit",
            }
            continue
        short = await ctx.git_short_head(cwd=repo)
        repos[repo] = {"committed": True, "hash": short, "files": repo_files}
    result: dict[str, Any] = {"committed": any(r["committed"] for r in repos.values()), "repos": repos}
    if unmatched:
        result["unmatched"] = unmatched
    ctx.output(result, " ".join(f"{r}:{v['hash'] or 'skip'}" for r, v in repos.items()))


@verb("pr-subrepo")
async def pr_subrepo(ctx: Ctx, args: list[str]) -> None:
    """``pr-subrepo <message> --repo <dir> --branch <name>``: commit a sub-repo's changes on a new branch and push it."""
    spec = spec_for("pr-subrepo")
    parsed = parse_spec(ctx, args, spec)
    words = positional_words(args, spec)
    has_message = len(args) > 1 and not args[1].startswith("--")
    if len(words) > (1 if has_message else 0):
        from gsd_langgraph.planning.cli.args import diagnostic_token

        ctx.error(
            f"unexpected positional argument {diagnostic_token(words[1 if has_message else 0])}", core.USAGE
        )
    repo, branch = parsed.get("repo"), parsed.get("branch")
    message = args[1] if has_message else None
    if not repo:
        ctx.error("--repo required")
    if not branch:
        ctx.error("--branch required")
    if not message or message.startswith("--"):
        ctx.error("commit message required")
    if branch.startswith("-"):
        ctx.error(f"Branch name must not start with '-': {branch}")
    if repo.startswith("/") or ".." in repo.split("/"):
        ctx.error("Sub-repo path is unsafe: resolves outside the workspace root")
    if not await ctx.is_dir(repo):
        ctx.error(f"Sub-repo not found: {repo}")
    status = await ctx.git(
        "-c", "core.quotePath=false", "status", "--porcelain", "--ignore-submodules=dirty", cwd=repo
    )
    if status.exit_code != 0:
        ctx.error(f"git status failed in {repo}: {status.stderr}")
    changed: list[str] = []
    to_stage: list[str] = []
    for line in [ln for ln in status.stdout.split("\n") if ln and not ln.startswith("??")]:
        file = line.lstrip()[2:].strip()
        if " -> " in file:
            old, new = (p.strip() for p in file.split(" -> ", 1))
            changed.extend([old, new])
            to_stage.append(new)
        else:
            changed.append(file)
            to_stage.append(file)
    if not changed:
        ctx.output(
            {
                "ok": True,
                "repo": repo,
                "branch": branch,
                "committed": False,
                "reason": "nothing_to_commit",
                "files": [],
            },
            "nothing_to_commit",
        )
        return
    if (await ctx.git("rev-parse", "--verify", branch, cwd=repo)).exit_code == 0:
        ctx.error(f"Branch already exists in {repo}: {branch}. Delete it first or choose a unique name.")
    prev = await ctx.git("rev-parse", "--abbrev-ref", "HEAD", cwd=repo)
    prev_name = prev.stdout.strip() if prev.exit_code == 0 else None
    checkout = await ctx.git("checkout", "-b", branch, cwd=repo)
    if checkout.exit_code != 0:
        ctx.error(f"Failed to create branch {branch} in {repo}: {checkout.stderr}")

    async def rollback() -> None:
        if prev_name:
            await ctx.git("checkout", prev_name, cwd=repo)
        await ctx.git("branch", "-D", branch, cwd=repo)

    for file in to_stage:
        added = await ctx.git("add", "--", file, cwd=repo)
        if added.exit_code != 0:
            await rollback()
            ctx.error(f"Failed to stage {file} in {repo}: {added.stderr}")
    commit_result = await ctx.git("commit", "-m", message, "--", *changed, cwd=repo, timeout=30.0)
    if commit_result.exit_code != 0:
        await rollback()
        ctx.error(f"Failed to commit in {repo}: {commit_result.stderr}")
    commit_hash = await ctx.git_short_head(cwd=repo)
    remote = await ctx.git("remote", "get-url", "origin", cwd=repo)
    remote_url = remote.stdout.strip() if remote.exit_code == 0 else None
    slug = None
    if remote_url:
        m = re.search(r"github\.com[:/](.+?)(?:\.git)?$", remote_url)
        slug = m.group(1) if m else None
    push = await ctx.git("push", "--set-upstream", "origin", branch, cwd=repo, timeout=60.0)
    if push.exit_code != 0:
        ctx.error(
            f"Failed to push {branch} in {repo}: {push.stderr}\nBranch {branch} was created locally — retry with: "
            f"git -C {repo} push --set-upstream origin {branch}"
        )
    ctx.output(
        {
            "ok": True,
            "repo": repo,
            "branch": branch,
            "committed": True,
            "files": changed,
            "commit_hash": commit_hash,
            "remote_url": remote_url,
            "remote_slug": slug,
        },
        f"{repo}@{commit_hash or 'unknown'}",
    )


_HEADER_RE = re.compile(r"^(\w+)(\([^)]*\))?(!)?: (.+)$")


def _declared_scope(subject: str) -> str | None:
    """The scope a conventional-commit subject declares (``fix(03-01): x`` -> ``03-01``); ``fixup!`` and ``Revert "…"`` unwrapped."""
    for prefix in ("fixup! ", "squash! "):
        if subject.startswith(prefix):
            subject = subject[len(prefix) :]
    reverted = re.match(r'^Revert "(.*)"$', subject)
    if reverted:
        subject = reverted.group(1)
    match = _HEADER_RE.match(subject)
    if not match or not match.group(2):
        return None
    return match.group(2)[1:-1]


def select_commits_by_declared_scope(
    commits: Sequence[dict[str, str]], target: str, mode: str = "plan"
) -> dict[str, Any]:
    """Upstream's ``selectCommitsByDeclaredScope``: exact scope match; phase mode also accepts ``<phase>-<plan>`` scopes."""
    prefix = f"{target}-"
    classified = []
    for item in commits:
        scope = _declared_scope(item["subject"])
        matched = False
        if scope is not None:
            matched = scope == target or scope.startswith(prefix) if mode == "phase" else scope == target
        classified.append({**item, "parsedScope": scope, "matched": matched})
    return {
        "selected": [{"sha": c["sha"], "subject": c["subject"]} for c in classified if c["matched"]],
        "classified": classified,
    }


@verb("select-revert-commits")
async def select_revert_commits(ctx: Ctx, args: list[str]) -> None:
    """``select-revert-commits (--phase P | --plan NN-MM) --range R``: commits whose declared scope names P or NN-MM."""
    parsed = parse(ctx, args, "select-revert-commits")
    phase, plan, rng = parsed.get("phase"), parsed.get("plan"), parsed.get("range")
    if (phase and plan) or (not phase and not plan):
        ctx.error("select-revert-commits requires exactly one of --phase <id> or --plan <id>", core.USAGE)
    if not isinstance(rng, str) or rng.startswith("-"):
        ctx.error(f"Invalid --range: {rng!r}", core.USAGE)

    def pad(value: str) -> str:
        return normalize_phase_name(value) if re.match(r"^\d", value) else value

    if phase:
        mode = "phase"
        assert phase is not None
        if not re.match(r"^(?:\d+[A-Z]?(?:\.\d+)*|[A-Z][A-Z0-9_]*-\d+[A-Z]?(?:\.\d+)*)$", phase, re.I):
            ctx.error(f"Invalid --phase: invalid phase number {phase!r}", core.USAGE)
        normalized = pad(phase)
    else:
        mode = "plan"
        assert plan is not None
        if "-" not in plan:
            ctx.error(f'Invalid --plan: "{plan}" (expected NN-MM)', core.USAGE)
        phase_part, plan_part = plan.split("-", 1)
        for label, part in (("phase", phase_part), ("plan", plan_part)):
            if not re.match(r"^\d+[A-Z]?(?:\.\d+)*$", part, re.I):
                ctx.error(
                    f'Invalid --plan: "{plan}" ({label} segment: invalid phase number {part!r})', core.USAGE
                )
        normalized = f"{pad(phase_part)}-{pad(plan_part)}"
    log = await ctx.git(
        "log", "--format=%H%x00%s", "--no-merges", "--no-decorate", "--end-of-options", rng, timeout=15.0
    )
    if log.exit_code != 0:
        ctx.error(
            f'select-revert-commits: git log failed: {log.stderr or "(no stderr)"} for range "{rng}"',
            core.USAGE,
        )
    commits = []
    for line in log.stdout.split("\n"):
        if "\0" in line:
            sha, subject = line.split("\0", 1)
            commits.append({"sha": sha, "subject": subject})
    result = select_commits_by_declared_scope(commits, normalized, mode)
    ctx.output(result, "\n".join(f"{c['sha']} {c['subject']}" for c in result["selected"]))


async def _resolve_base_branch(ctx: Ctx) -> tuple[str, bool]:
    config = flat_config(await ctx.config_json() or {})
    configured = config.get("base_branch")
    if isinstance(configured, str) and configured.strip():
        return configured.strip(), True
    sym = await ctx.git("symbolic-ref", "--quiet", "--short", "refs/remotes/origin/HEAD", timeout=5.0)
    if sym.exit_code == 0 and sym.stdout.strip():
        return re.sub(r"^origin/", "", sym.stdout.strip()) or "main", True
    show = await ctx.git("remote", "show", "origin", timeout=15.0)
    if show.exit_code == 0:
        m = re.search(r"^\s*HEAD branch:\s*(\S+)\s*$", show.stdout, re.M)
        if m and m.group(1) != "(unknown)":
            return m.group(1), True
    local = await ctx.git("branch", "--list", "main", "master", timeout=5.0)
    if local.exit_code == 0 and local.stdout:
        names = [ln.strip().lstrip("* ").strip() for ln in local.stdout.split("\n")]
        if "master" in names and "main" not in names:
            return "master", True
        if "main" in names:
            return "main", True
    return "main", not any(r.timed_out for r in (sym, show, local))


async def _git_base_branch(ctx: Ctx, args: list[str]) -> None:
    rest = args[2:]
    if rest and rest[0] == "--is-protected":
        if len(rest) > 2:
            ctx.error("Usage: git base-branch --is-protected [<branch>]", core.USAGE)
        if len(rest) < 2:
            ctx.warn(
                "⚠ git-base-branch: --is-protected was called without a branch argument; treating it as an empty "
                'branch name. Pass the branch to test, e.g. --is-protected "$CURRENT_BRANCH".\n'
            )
        current = rest[1] if len(rest) > 1 else ""
        config = flat_config(await ctx.config_json() or {})
        base, verified = await _resolve_base_branch(ctx)
        protected = [] if config.get("allow_default_branch_commits") is True else [base]
        listed = config.get("protected_branches")
        rejected: list[str] = []
        if isinstance(listed, list):
            for entry in listed:
                if isinstance(entry, str) and entry.strip():
                    protected.append(entry.strip())
                else:
                    rejected.append(repr(entry))
        if rejected:
            ctx.warn(
                f"⚠ git-base-branch: ignoring {len(rejected)} unusable git.protected_branches "
                f"entr{'y' if len(rejected) == 1 else 'ies'} ({', '.join(rejected)}) — each must be a non-empty "
                "branch name. The remaining names are still enforced. See #3552.\n"
            )
        rendered = "true" if (not verified or current in protected) else "false"
        if not verified:
            ctx.warn(
                "⚠ git-base-branch: --is-protected could not verify repository branch metadata; defaulting to "
                "protected (fail-closed). See #3057.\n"
            )
        ctx.write_stdout(rendered + "\n")
        return
    if rest:
        ctx.error(f"Unknown flag for git.base-branch: {rest[0]}", core.USAGE)
    branch, verified = await _resolve_base_branch(ctx)
    if not verified:
        ctx.warn(
            "⚠ git-base-branch: defaulted to 'main' WITHOUT verifying against this repository — a git query "
            "timed out or could not run. See #3057.\n"
        )
    ctx.write_stdout(branch + "\n")


family(
    "git",
    {"base-branch": _git_base_branch},
    unknown=lambda sub, available: f"Unknown git subcommand: {sub or '(none)'}. Available: base-branch",
)
