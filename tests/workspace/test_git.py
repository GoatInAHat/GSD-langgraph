"""GitWorktreeFactory: idempotent isolate, ordered and idempotent integrate, conflicts, discard."""

from __future__ import annotations

from pathlib import Path

from gsd_langgraph.testing import git_init
from gsd_langgraph.workspace import GitWorktreeFactory, LocalWorkspace


async def test_isolate_is_idempotent_and_keeps_commits(tmp_path: Path) -> None:
    base = git_init(tmp_path / "repo")
    factory = GitWorktreeFactory()
    assert factory.parallel is True
    first = await factory.isolate(base, "01-01")
    assert isinstance(first, LocalWorkspace) and first.root != base.root
    await first.write_text("feature.py", "x = 1\n")
    sha = await first.commit("feat: one", ["feature.py"])
    again = await factory.isolate(base, "01-01")
    assert again.root == first.root
    assert await again.head() == sha
    branches = (await base.run("git branch --list 'gsd/*' --format='%(refname:short)'")).stdout.split()
    assert branches == ["gsd/01-01"]


async def test_integrate_in_order_and_idempotently(tmp_path: Path) -> None:
    base = git_init(tmp_path / "repo")
    factory = GitWorktreeFactory()
    for key, name in (("01-01", "a.py"), ("01-02", "b.py")):
        ws = await factory.isolate(base, key)
        await ws.write_text(name, f"{name}\n")
        await ws.commit(f"feat: {name}", [name])
    report = await factory.integrate(base, ["01-01", "01-02", "never-isolated"])
    assert report.ok and report.merged == ("01-01", "01-02") and report.skipped == ("never-isolated",)
    assert await base.exists("a.py") and await base.exists("b.py")
    log = (await base.run("git log --format=%s")).stdout.splitlines()
    assert log.index("Merge gsd/01-02") < log.index("Merge gsd/01-01")
    assert not factory.path(base, "01-01").exists()
    again = await factory.integrate(base, ["01-01", "01-02"])
    assert again.merged == () and again.already_merged == ("01-01", "01-02")


async def test_conflicts_are_reported_not_resolved(tmp_path: Path) -> None:
    base = git_init(tmp_path / "repo", files={"shared.txt": "base\n"})
    factory = GitWorktreeFactory()
    for key in ("p1", "p2", "p3"):
        ws = await factory.isolate(base, key)
        await ws.write_text("shared.txt", f"{key}\n")
        await ws.commit(f"edit {key}", ["shared.txt"])
    report = await factory.integrate(base, ["p1", "p2", "p3"])
    assert report.merged == ("p1",)
    assert list(report.conflicts) == ["p2"] and "shared.txt" in report.conflicts["p2"]
    assert report.pending == ("p3",)
    status = (await base.run("git status --porcelain")).stdout
    assert status.strip() == ""
    assert (await base.read_text("shared.txt")) == "p1\n"


async def test_discard_is_idempotent(tmp_path: Path) -> None:
    base = git_init(tmp_path / "repo")
    factory = GitWorktreeFactory()
    ws = await factory.isolate(base, "x")
    await ws.write_text("tmp.txt", "t")
    await factory.discard(base, "x")
    await factory.discard(base, "x")
    assert not factory.path(base, "x").exists()
    assert (await base.run("git branch --list gsd/x")).stdout.strip() == ""
    report = await factory.integrate(base, ["x"])
    assert report.skipped == ("x",)
