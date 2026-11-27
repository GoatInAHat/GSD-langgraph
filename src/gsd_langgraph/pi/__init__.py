"""The gsd-pi edition: the auto loop of GSD (milestones of slices of tasks), with its state in ``.gsd/``.

The public names are re-exported lazily from the modules that define them.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    "build_auto_graph": "auto",
    "build_unit_graph": "units",
    "PiUnit": "units",
    "derive_position": "derive",
    "milestone_complete": "derive",
    "milestone_order": "derive",
    "validation_verdict": "derive",
    "CALLER_RETRY_UNITS": "auto",
    "LIFECYCLE_ONLY_UNITS": "auto",
    "commit_unit_work": "auto",
    "unit_commit_message": "auto",
    "park_milestone": "actions",
    "unpark_milestone": "actions",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f"{__name__}.{module}"), name)


def __dir__() -> list[str]:
    return sorted([*globals(), *_EXPORTS])
