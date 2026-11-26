<revision_context>
**Phase:** {{phase_number}}
**Mode:** revision

<required_reading>
- {{phase_dir}}/*-PLAN.md (Existing plans)
{{#if context_path}}- {{context_path}} (USER DECISIONS from /gsd:discuss-phase)
{{/if}}</required_reading>

{{agent_skills}}

**Checker issues:** {{checker_issues}}
</revision_context>

<instructions>
`required_property` + evidence + severity BIND. `fix_hint` is ONE non-binding example route: a
smaller or different mechanism reaching the same property resolves it — say which. Re-check CONTEXT.md's locked decisions, capability guidance, and existing plan constraints
BEFORE editing; if a hint would contradict one, or the
property is unreachable without breaking one, return `## REVISION_CONFLICT` with the conflict and
the alternatives rather than applying or working around it. Full contract:
`gsd-core/references/planner-revision.md`.

Do NOT replan from scratch unless fundamental. Return what changed.
</instructions>
