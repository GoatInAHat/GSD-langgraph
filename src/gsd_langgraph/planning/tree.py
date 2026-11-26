"""The planning tree: asynchronous access to ``.planning/`` through a :class:`Workspace`.

Every reader and writer of this package takes a :class:`PlanningTree`.  It needs only the six core
methods of the workspace protocol.  Because ``Workspace.glob`` lists files, a directory is known by
the files under it: an empty directory does not exist for the tree.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from gsd_langgraph.workspace.protocol import Workspace

PLANNING_DIR = ".planning"


@dataclass(frozen=True)
class PlanningTree:
    """A workspace and the name of its planning directory (``.planning`` unless a caller moved it)."""

    workspace: Workspace
    planning: str = PLANNING_DIR

    # -- paths ----------------------------------------------------------------------------------
    def path(self, *parts: str) -> str:
        """A workspace-relative path under the planning directory."""
        return "/".join([self.planning, *[p.strip("/") for p in parts if p]])

    @property
    def phases(self) -> str:
        """``.planning/phases``"""
        return self.path("phases")

    # -- files ----------------------------------------------------------------------------------
    async def read(self, rel: str) -> str | None:
        """The text of ``rel`` (workspace-relative), or ``None`` when there is no such file."""
        try:
            return await self.workspace.read_text(rel)
        except (FileNotFoundError, IsADirectoryError):
            return None

    async def read_planning(self, *parts: str) -> str | None:
        """The text of a file under the planning directory."""
        return await self.read(self.path(*parts))

    async def write(self, rel: str, content: str) -> None:
        """Write ``content`` to ``rel``."""
        await self.workspace.write_text(rel, content)

    async def exists(self, rel: str) -> bool:
        """True when ``rel`` exists."""
        return await self.workspace.exists(rel)

    async def files(self, rel_dir: str, *, recursive: bool = False) -> list[str]:
        """Names of the files directly under ``rel_dir`` (or, recursively, their paths relative to it), sorted."""
        base = rel_dir.rstrip("/")
        found = await self.workspace.glob(f"{base}/**/*" if recursive else f"{base}/*")
        prefix = base + "/"
        out = [p[len(prefix) :] for p in found if p.startswith(prefix)]
        if not recursive:
            out = [p for p in out if "/" not in p]
        return sorted(out)

    async def subdirs(self, rel_dir: str) -> list[str]:
        """Names of the directories directly under ``rel_dir`` that hold at least one file, sorted."""
        base = rel_dir.rstrip("/")
        found = await self.workspace.glob(f"{base}/**/*")
        prefix = base + "/"
        names = {
            p[len(prefix) :].split("/", 1)[0]
            for p in found
            if p.startswith(prefix) and "/" in p[len(prefix) :]
        }
        return sorted(names)

    async def phase_dirs(self) -> list[str]:
        """Names of the phase directories, in phase order."""
        from gsd_langgraph.planning.phase_id import phase_sort_key

        names = await self.subdirs(self.phases)
        return sorted(names, key=lambda n: (phase_sort_key(extract_for_sort(n)), n))

    async def read_many(self, rels: Sequence[str]) -> dict[str, str]:
        """The texts of the files of ``rels`` that exist."""
        out: dict[str, str] = {}
        for rel in rels:
            text = await self.read(rel)
            if text is not None:
                out[rel] = text
        return out


def extract_for_sort(dir_name: str) -> str:
    """The phase token of a directory name, for ordering."""
    from gsd_langgraph.planning.phase_id import extract_phase_token

    return extract_phase_token(dir_name)
