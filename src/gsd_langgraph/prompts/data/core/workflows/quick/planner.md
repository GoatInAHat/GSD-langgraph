<planning_context>

**Mode:** {{#if validate_mode}}quick-full{{else}}quick{{/if}}
**Directory:** {{quick_dir}}
**Description:** {{description}}

<required_reading>
- {{state_path}} (Project State)
- ./CLAUDE.md or ./.claude/CLAUDE.md (if exists — follow project-specific guidelines)
{{#if discuss_mode}}- {{quick_dir}}/{{quick_id}}-CONTEXT.md (User decisions — locked, do not revisit){{/if}}
{{#if research_mode}}- {{quick_dir}}/{{quick_id}}-RESEARCH.md (Research findings — use to inform implementation choices){{/if}}
</required_reading>

{{agent_skills_planner}}

**Project skills:** Check .claude/skills/ or .agents/skills/ directory (if either exists) — read SKILL.md files, plans should account for project skill rules

{{contributions}}

</planning_context>

<constraints>
- Create a SINGLE plan with 1-3 focused tasks
- Quick tasks should be atomic and self-contained
- PATH FORM (#4767): every path in the plan BODY — `files`, `verify`, `<automated>`, task actions — is repo-root-relative, and every `<automated>` command assumes cwd at the checkout root. Only the `<required_reading>` inputs above are absolute (#2376). An absolute path copied from this context into `<automated>` pins the command to THIS checkout; a worktree-isolated executor then runs it against the main tree and it passes on unchanged code.
- MUTABLE-SCOPE AUTHORITY (#3786): when concrete edit or verification scope depends on mutable external state (a merge index, PR/base diffs, the working tree), authorize scope ONLY from a live observation made at planning time — for conflict resolution that is the fresh merge index via `git diff --name-only --diff-filter=U` — or keep `files`/`verify` CONDITIONAL on that observation. Historical STATE.md entries, recovery notes, and cached PR/base diff paths may guide investigation only; they are never edit or verification authority, and a plan must not enumerate them as authorized files "pending replacement".
{{#if research_mode}}- Research findings are available — use them to inform library/pattern choices{{else}}- No research phase{{/if}}
{{#if validate_mode}}- Target ~40% context usage (structured for verification){{else}}- Target ~30% context usage (simple, focused){{/if}}
{{#if validate_mode}}- MUST generate `must_haves` in plan frontmatter (truths, artifacts, key_links){{/if}}
{{#if validate_mode}}- Each task MUST have `files`, `action`, `verify`, `done` fields{{/if}}
</constraints>

<output>
Write plan to: {{quick_dir}}/{{quick_id}}-PLAN.md
Return: ## PLANNING COMPLETE with plan path
</output>
