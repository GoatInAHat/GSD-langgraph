"""The ``.gsd/`` layout of upstream's ``paths.ts``: where each artifact of a milestone, slice or task lives."""

from __future__ import annotations

GSD = ".gsd"
ROOT_FILES = (
    "PROJECT",
    "REQUIREMENTS",
    "DECISIONS",
    "KNOWLEDGE",
    "STATE",
    "RUNTIME",
    "CAPTURES",
    "OVERRIDES",
)


def root_file(kind: str) -> str:
    """``.gsd/<KIND>.md`` (PROJECT, REQUIREMENTS, DECISIONS, KNOWLEDGE, STATE, ...)."""
    return f"{GSD}/{kind}.md"


def milestone_dir(mid: str) -> str:
    """``.gsd/milestones/<MID>``."""
    return f"{GSD}/milestones/{mid}"


def milestone_file(mid: str, kind: str) -> str:
    """``.gsd/milestones/<MID>/<MID>-<KIND>.md``."""
    return f"{milestone_dir(mid)}/{mid}-{kind}.md"


def slice_dir(mid: str, sid: str) -> str:
    """``.gsd/milestones/<MID>/slices/<SID>``."""
    return f"{milestone_dir(mid)}/slices/{sid}"


def slice_file(mid: str, sid: str, kind: str) -> str:
    """``.gsd/milestones/<MID>/slices/<SID>/<SID>-<KIND>.md``."""
    return f"{slice_dir(mid, sid)}/{sid}-{kind}.md"


def task_file(mid: str, sid: str, tid: str, kind: str) -> str:
    """``.gsd/milestones/<MID>/slices/<SID>/tasks/<TID>-<KIND>.md`` (flat task layout)."""
    return f"{slice_dir(mid, sid)}/tasks/{tid}-{kind}.md"


def research_file(dimension: str) -> str:
    """``.gsd/research/<DIMENSION>.md`` of the project research stage."""
    return f"{GSD}/research/{dimension}.md"


def artifact_path(mid: str | None, sid: str | None, tid: str | None, kind: str) -> str:
    """The rendered path of an artifact of a scope (upstream's ``gsd_summary_save`` path rule)."""
    if tid and sid and mid:
        return task_file(mid, sid, tid, kind)
    if sid and mid:
        return slice_file(mid, sid, kind)
    if mid:
        return milestone_file(mid, kind)
    return root_file(kind)


TEMPLATES_VIRTUAL = "~/.gsd/agent/extensions/gsd/templates"
"""Where upstream's ``loadPrompt`` points ``{{planTemplatePath}}`` and friends; served by ``read``."""
