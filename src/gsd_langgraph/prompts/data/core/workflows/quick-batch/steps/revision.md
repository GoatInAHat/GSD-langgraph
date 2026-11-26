<revision_context>
**Mode:** quick-batch-item (revision)

<required_reading>
- {{item_dir}}/{{quick_id}}-PLAN.md (Existing plan)
</required_reading>

{{agent_skills_planner}}

**Checker issues:** {{issues}}
</revision_context>

<instructions>
Make targeted updates to address checker issues.

`required_property` + evidence + severity BIND. `fix_hint` is ONE non-binding example route: a
smaller or different mechanism reaching the same property resolves it — say which. Re-check
capability guidance (CLAUDE.md, project skills) and the constraints this plan already encodes
BEFORE editing; if a hint would contradict one, or the property is unreachable without breaking
one, return `## REVISION_CONFLICT` with the conflict and the alternatives rather than applying or
working around it. Full contract: `gsd-core/references/planner-revision.md`.

Do NOT replan from scratch unless issues are fundamental. Keep `depends_on`/`files_modified`
frontmatter current with the revised plan. Return what changed.
</instructions>
