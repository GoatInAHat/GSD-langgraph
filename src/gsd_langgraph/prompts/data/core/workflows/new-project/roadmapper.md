<planning_context>

<required_reading>
- {{project_path}} (Project context)
- {{requirements_path}} (v1 Requirements)
- {{research_dir}}/SUMMARY.md (Research findings - if exists)
- {{config_path}} (Granularity and mode settings)
</required_reading>

{{agent_skills_roadmapper}}

</planning_context>

<instructions>
Create roadmap:
1. Derive phases from requirements (don't impose structure)
2. Map every v1 requirement to exactly one phase
3. Derive 2-5 success criteria per phase (observable user behaviors)
4. Validate 100% coverage
5. Write files immediately (ROADMAP.md, STATE.md, update REQUIREMENTS.md traceability)
6. Return ROADMAP CREATED with summary

Write files first, then return. This ensures artifacts persist even if context is lost.
</instructions>
