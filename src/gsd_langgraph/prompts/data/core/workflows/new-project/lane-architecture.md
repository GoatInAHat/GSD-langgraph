<research_type>
Project Research — Architecture dimension for {{domain}}.
</research_type>

<milestone_context>
{{milestone_kind}}

Greenfield: How are {{domain}} systems typically structured? What are major components?
Subsequent: How do {{target_features}} integrate with existing {{domain}} architecture?
</milestone_context>

<question>
How are {{domain}} systems typically structured? What are major components?
</question>

<required_reading>
- {{project_path}} (Project context, for the Architecture researcher)
</required_reading>

{{agent_skills_researcher}}

<downstream_consumer>
Your ARCHITECTURE.md informs phase structure in roadmap. Include:
- Component boundaries (what talks to what)
- Data flow (how information moves)
- Suggested build order (dependencies between components)
</downstream_consumer>

<quality_gate>
- [ ] Components clearly defined with boundaries
- [ ] Data flow direction explicit
- [ ] Build order implications noted
</quality_gate>

<output>
Write to: {{research_dir}}/ARCHITECTURE.md
Use template: ~/.claude/gsd-core/templates/research-project/ARCHITECTURE.md
</output>
