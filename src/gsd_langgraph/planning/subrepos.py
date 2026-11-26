"""Sub-repository detection (``planning.sub_repos``).

Port of upstream ``detectSubRepos``: a workspace that holds separate git repositories (a directory
with a ``.git`` entry, not hidden and not ``node_modules``) is a multi-repo workspace.  With
``planning.sub_repos`` set, ``planning.commit_docs`` is forced false and ``.planning/`` is added to
``.gitignore`` (``new-project`` step 5.1); :func:`apply_sub_repos` returns the config values and the
``.gitignore`` text that follow.
"""

from __future__ import annotations

from gsd_langgraph.workspace.protocol import Workspace


async def detect_sub_repos(workspace: Workspace) -> list[str]:
    """Names of the top-level directories that are git repositories, sorted.

    Found through ``Workspace.glob("*/.git/HEAD")`` and ``*/.git`` files (a worktree or submodule
    checkout has a ``.git`` file).  ``Workspace.glob`` skips ``.git`` directories, so a
    ``.git`` directory is recognised by the presence of the ``.git`` path itself.
    """
    found: set[str] = set()
    # a directory's .git may be a directory (skipped by glob) or a file; ask exists() per candidate
    candidates = {p.split("/", 1)[0] for p in await workspace.glob("*/**/*") if "/" in p}
    candidates.update(p.split("/", 1)[0] for p in await workspace.glob("*/*") if "/" in p)
    for name in sorted(candidates):
        if name.startswith(".") or name == "node_modules":
            continue
        if await workspace.exists(f"{name}/.git"):
            found.add(name)
    # a repository whose only content is its .git directory still counts
    return sorted(found)


def apply_sub_repos(sub_repos: list[str], gitignore: str | None) -> tuple[dict[str, object], str]:
    """The config effects of detecting sub-repos: ``{"planning.sub_repos": [...], "planning.commit_docs": False}`` and the new ``.gitignore``."""
    ignore = gitignore or ""
    lines = ignore.splitlines()
    if not any(line.strip().rstrip("/") in (".planning", "/.planning") for line in lines):
        ignore = ignore + ("" if not ignore or ignore.endswith("\n") else "\n") + ".planning/\n"
    return {"planning.sub_repos": list(sub_repos), "planning.commit_docs": False}, ignore
