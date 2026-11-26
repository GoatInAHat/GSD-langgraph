"""The capability graphs of the gsd-core edition (design 3.11, graph 14).

Each module holds the graphs of one first-party capability, registered at its loop point from the
capability's own manifest (:mod:`gsd_langgraph.capabilities`):

``security``        ``build_secure_graph``: threat mitigation verification (``secure-phase``)
``nyquist``         ``build_validate_graph`` (``validate-phase``) and ``build_add_tests_graph`` (``add-tests``)
``ui``              ``build_ui_graph`` (``ui-phase``) and ``build_ui_review_graph`` (``ui-review``)
``ai_integration``  ``build_ai_integration_graph`` (``ai-integration-phase``) and ``build_eval_review_graph``
``intel``           ``build_intel_update_graph``: the codebase intelligence updater, started by a caller

Every factory returns a compiled graph, usable alone or mounted as a subgraph; the graphs take
their models, workspace, hooks and policy from the :class:`~gsd_langgraph.context.GSDContext`.
"""
