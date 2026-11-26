"""The default workspace factory: no isolation, one item at a time."""

from __future__ import annotations

from collections.abc import Sequence

from gsd_langgraph.workspace.protocol import IntegrationReport, Workspace


class SharedWorkspaceFactory:
    """Every key shares the base workspace; work of a wave runs sequentially (``parallel`` False).

    This is upstream's isolation "none": executors work on the main working tree one after
    another, so there is nothing to integrate or discard.
    """

    parallel: bool = False

    async def isolate(self, base: Workspace, key: str) -> Workspace:
        """Return ``base`` itself."""
        return base

    async def integrate(self, base: Workspace, keys: Sequence[str]) -> IntegrationReport:
        """Nothing to merge: the work of every key is already in ``base``."""
        return IntegrationReport(already_merged=tuple(keys))

    async def discard(self, base: Workspace, key: str) -> None:
        """Nothing to discard."""
        return None

    def __repr__(self) -> str:
        return "SharedWorkspaceFactory()"

    def __eq__(self, other: object) -> bool:
        return type(other) is SharedWorkspaceFactory

    def __hash__(self) -> int:
        return hash(SharedWorkspaceFactory)
