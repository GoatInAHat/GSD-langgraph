<research_context>

**Mode:** quick-task
**Task:** {{description}}
**Output:** {{quick_dir}}/{{quick_id}}-RESEARCH.md

<required_reading>
- {{state_path}} (Project state — what's already built)
- {{project_path}} (Project context)
- ./CLAUDE.md or ./.claude/CLAUDE.md (if exists — project-specific guidelines)
{{#if discuss_mode}}- {{quick_dir}}/{{quick_id}}-CONTEXT.md (User decisions — research should align with these. #3894: when workflow.research_before_questions is enabled research runs BEFORE discussion, so this file will not exist yet — read it only if present){{/if}}
</required_reading>

{{agent_skills_researcher}}

</research_context>

<focus>
This is a quick task, not a full phase. Research should be concise and targeted:
1. Best libraries/patterns for this specific task
2. Common pitfalls and how to avoid them
3. Integration points with existing codebase
4. Any constraints or gotchas worth knowing before planning

Do NOT produce a full domain survey. Target 1-2 pages of actionable findings.
</focus>

<output>
Write research to: {{quick_dir}}/{{quick_id}}-RESEARCH.md
Use standard research format but keep it lean — skip sections that don't apply.
Return: ## RESEARCH COMPLETE with file path
</output>
