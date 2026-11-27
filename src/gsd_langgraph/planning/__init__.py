"""The deterministic model of ``.planning/``: parsers, mutations and gates.

An asynchronous library over the :class:`~gsd_langgraph.workspace.protocol.Workspace` protocol.  A
:class:`PlanningTree` wraps a workspace; every reader and writer takes one.  Modules:

``frontmatter``  the fence, a YAML reader with upstream's contract, and the splice writer
``phase_id``     phase ids: padding, ordering, directory tokens, decimal insertion, bracket form
``plans``        the plan document, the phase scan, the dependency graph, waves and the plan index
``summary``      SUMMARY files, ``verify summary`` / ``artifacts`` / ``key-links``
``verification`` VERIFICATION reports: the closed status set and phase completion
``status``       the phase status ladder and its projections
``roadmap``      ROADMAP phases, checklists, the progress table, ``**Mode:**``, :func:`analyze_roadmap`
``state``        STATE.md fields, transitions, Deferred Verification and Needs Human sections
``requirements`` REQUIREMENTS traceability, completion and revert
``uat``          UAT files: merge, never reset
``phase``        find a phase, decimal insertion, the completion transaction
``milestone``    ``milestone complete``: archive, and whether a milestone is archived
``decisions``    CONTEXT.md decisions and coverage rules
``probes``       verify-command paths and failing directions
``edge_probe``, ``prohibition``   the edge and prohibition probes
``tdd``, ``report_parser``        RED evidence and applicability
``drift``, ``coverage``, ``commands``   drift, plan coverage, build/test gates
``gates``        every gate as a ``GateVerdict`` and ``QUERIES``
``predicates``   declarative gate predicates

The stable readers, for a caller's policy, hook or adapter, are exported here: :class:`PlanningTree`,
:func:`analyze_roadmap` (with :class:`RoadmapAnalysis` and :class:`AnalyzedPhase`), :func:`parse_roadmap`
(with :class:`Roadmap` and :class:`RoadmapPhase`), :func:`phase_key`, :func:`parse_deferred_verification`
and :func:`milestone_info`.  The modules' other names are the package's own and may change.
"""

from gsd_langgraph.planning.milestone import milestone_info
from gsd_langgraph.planning.phase_id import phase_key
from gsd_langgraph.planning.roadmap import (
    AnalyzedPhase,
    Roadmap,
    RoadmapAnalysis,
    RoadmapPhase,
    analyze_roadmap,
    parse_roadmap,
)
from gsd_langgraph.planning.state import parse_deferred_verification
from gsd_langgraph.planning.tree import PLANNING_DIR, PlanningTree

__all__ = [
    "PLANNING_DIR",
    "AnalyzedPhase",
    "PlanningTree",
    "Roadmap",
    "RoadmapAnalysis",
    "RoadmapPhase",
    "analyze_roadmap",
    "milestone_info",
    "parse_deferred_verification",
    "parse_roadmap",
    "phase_key",
]
