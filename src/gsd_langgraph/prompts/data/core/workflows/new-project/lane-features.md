<research_type>
Project Research — Features dimension for {{domain}}.
</research_type>

<milestone_context>
{{milestone_kind}}

Greenfield: What features do {{domain}} products have? What's table stakes vs differentiating?
Subsequent: How do {{target_features}} typically work? What's expected behavior?
</milestone_context>

<question>
What features do {{domain}} products have? What's table stakes vs differentiating?
</question>

<required_reading>
- {{project_path}} (Project context, for the Features researcher)
</required_reading>

{{agent_skills_researcher}}

<downstream_consumer>
Your FEATURES.md feeds into requirements definition. Categorize clearly:
- Table stakes (must have or users leave)
- Differentiators (competitive advantage)
- Anti-features (things to deliberately NOT build)
</downstream_consumer>

<quality_gate>
- [ ] Categories are clear (table stakes vs differentiators vs anti-features)
- [ ] Complexity noted for each feature
- [ ] Dependencies between features identified
</quality_gate>

<output>
Write to: {{research_dir}}/FEATURES.md
Use template: ~/.claude/gsd-core/templates/research-project/FEATURES.md
</output>
