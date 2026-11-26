"""The gsd-core edition: the phase loop of GSD, with its state in ``.planning/``.

Every stage is a factory that returns a compiled graph, usable alone or mounted as a subgraph.
The factory names are re-exported lazily from the modules that define them, so importing this
package does not import every stage.
"""

from __future__ import annotations

import importlib
from typing import Any

_FACTORIES: dict[str, str] = {
    "build_project_graph": "flow",
    "build_phase_graph": "flow",
    "build_new_project_graph": "project",
    "build_onboard_graph": "project",
    "build_map_codebase_graph": "project",
    "build_new_milestone_graph": "project",
    "build_discuss_graph": "discuss",
    "build_spec_graph": "discuss",
    "build_mvp_graph": "discuss",
    "build_plan_graph": "plan",
    "build_plan_review_graph": "review_plans",
    "build_execute_graph": "execute",
    "build_execute_plan_graph": "execute",
    "build_verify_graph": "verify",
    "build_uat_graph": "uat",
    "build_diagnose_graph": "debug",
    "build_debug_graph": "debug",
    "build_code_review_graph": "review",
    "build_secure_graph": "capabilities.security",
    "build_validate_graph": "capabilities.nyquist",
    "build_add_tests_graph": "capabilities.nyquist",
    "build_ui_graph": "capabilities.ui",
    "build_ui_review_graph": "capabilities.ui",
    "build_ai_integration_graph": "capabilities.ai_integration",
    "build_eval_review_graph": "capabilities.ai_integration",
    "build_intel_update_graph": "capabilities.intel",
    "build_transition_graph": "milestone",
    "build_extract_learnings_graph": "milestone",
    "build_audit_milestone_graph": "milestone",
    "build_complete_milestone_graph": "milestone",
    "build_ship_graph": "ship",
    "build_quick_graph": "quick",
    "build_fast_graph": "quick",
    "build_quick_batch_graph": "quick",
}

__all__ = sorted(_FACTORIES)


def __getattr__(name: str) -> Any:
    module = _FACTORIES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f"{__name__}.{module}"), name)


def __dir__() -> list[str]:
    return sorted([*globals(), *_FACTORIES])
