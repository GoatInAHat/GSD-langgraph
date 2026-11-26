<planning_context>
<required_reading>
- {{project_path}}
- {{requirements_path}}
- {{research_dir}}/SUMMARY.md (if exists)
- {{config_path}}
- {{milestones_path}}
</required_reading>

{{agent_skills_roadmapper}}

</planning_context>

<instructions>
Create roadmap for milestone {{milestone_version}}:
1. Respect the selected numbering mode:
   - `--reset-phase-numbers` → start at Phase 1
   - default behavior → continue from the previous milestone's last phase number
2. Derive phases from THIS MILESTONE's requirements only
3. Map every requirement to exactly one phase
4. Derive 2-5 success criteria per phase (observable user behaviors)
5. Validate 100% coverage
6. Write files immediately (ROADMAP.md, STATE.md, update REQUIREMENTS.md traceability)
7. Return ROADMAP CREATED with summary

Write files first, then return.
</instructions>
