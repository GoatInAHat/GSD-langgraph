<revision_context>
**Mode:** quick-full (revision)

<required_reading>
- {{quick_dir}}/{{quick_id}}-PLAN.md (Existing plan)
</required_reading>

{{agent_skills_planner}}

{{contributions}}

**Checker issues:** {{issues}}

</revision_context>

<instructions>
Make targeted updates to address checker issues.

`required_property` + evidence + severity BIND. `fix_hint` is ONE non-binding example route: a
smaller or different mechanism reaching the same property addresses the issue in full — say which
you used. Re-check {{#if discuss_mode}}locked decisions in {{quick_id}}-CONTEXT.md, {{/if}}capability guidance (CLAUDE.md, project skills) and the
constraints these plans already encode BEFORE editing; if a hint would contradict one, or the
property is unreachable without breaking one, return `## REVISION_CONFLICT` with the conflict and
the alternatives rather than applying or working around it. Full contract:
`gsd-core/references/planner-revision.md`, which you load in revision mode.

Do NOT replan from scratch unless issues are fundamental.
Return what changed.
</instructions>
