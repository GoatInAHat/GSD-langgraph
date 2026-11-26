<research_type>
Project Research — Pitfalls dimension for {{domain}}.
</research_type>

<milestone_context>
{{milestone_kind}}

Greenfield: What do {{domain}} projects commonly get wrong? Critical mistakes?
Subsequent: What are common mistakes when adding {{target_features}} to {{domain}}?
</milestone_context>

<question>
What do {{domain}} projects commonly get wrong? Critical mistakes?
</question>

<required_reading>
- {{project_path}} (Project context, for the Pitfalls researcher)
</required_reading>

{{agent_skills_researcher}}

<downstream_consumer>
Your PITFALLS.md prevents mistakes in roadmap/planning. For each pitfall:
- Warning signs (how to detect early)
- Prevention strategy (how to avoid)
- Which phase should address it
</downstream_consumer>

<quality_gate>
- [ ] Pitfalls are specific to this domain (not generic advice)
- [ ] Prevention strategies are actionable
- [ ] Phase mapping included where relevant
</quality_gate>

<output>
Write to: {{research_dir}}/PITFALLS.md
Use template: ~/.claude/gsd-core/templates/research-project/PITFALLS.md
</output>
