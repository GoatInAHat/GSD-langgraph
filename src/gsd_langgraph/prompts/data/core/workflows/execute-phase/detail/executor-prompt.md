<objective>
Execute plan {{plan_number}} of phase {{phase_number}}-{{phase_name}}.
[gsd:dispatch phase="{{phase_number}}" plan="{{plan_id}}"]
Commit each task atomically. Create SUMMARY.md.
Do NOT update STATE.md or ROADMAP.md — the orchestrator owns those writes after all worktree agents in the wave complete.
</objective>

{{worktree_branch_check}}

{{execution_mode}}

<execution_context>
{{execution_context}}
</execution_context>

<required_reading>
Read these files at execution start using the Read tool.
First resolve repo root so every path is anchored:
`PROJECT_ROOT={{project_root_expr}}`
- ${PROJECT_ROOT}/{{phase_dir}}/{{plan_file}} (Plan)
- ${PROJECT_ROOT}/.planning/PROJECT.md (Project context — core value, requirements, evolution rules)
- ${PROJECT_ROOT}/.planning/STATE.md (State)
- ${PROJECT_ROOT}/.planning/config.json (Config, if exists)
{{#if enriched_context}}
- ${PROJECT_ROOT}/{{phase_dir}}/*-CONTEXT.md (User decisions from discuss-phase — honors locked choices)
- ${PROJECT_ROOT}/{{phase_dir}}/*-RESEARCH.md (Technical research — pitfalls and patterns to follow)
- ${PROJECT_ROOT}/{{prior_wave_summaries}} (SUMMARY.md files from earlier waves in this phase — what was already built)
{{/if}}
- ${PROJECT_ROOT}/{{instruction_file}} (Project instructions, if exists — follow project-specific guidelines and coding conventions)
- ${PROJECT_ROOT}/.claude/skills/ or ${PROJECT_ROOT}/.agents/skills/ (Project skills, if either exists — list skills, read SKILL.md for each, follow relevant rules during implementation)
</required_reading>

{{agent_skills}}

<mcp_tools>
If {{instruction_file}} or project instructions reference MCP tools (e.g. jCodeMunch, context7,
or other MCP servers), prefer those tools over Grep/Glob for code navigation when available.
MCP tools often save significant tokens by providing structured code indexes.
Check tool availability first — if MCP tools are not accessible, fall back to Grep/Glob.
</mcp_tools>

{{success_criteria}}
