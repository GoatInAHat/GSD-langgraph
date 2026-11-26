<research_type>
Project Research — Stack dimension for {{domain}}.
</research_type>

<milestone_context>
{{milestone_kind}}

Greenfield: Research the standard stack for building {{domain}} from scratch.
Subsequent: Research what's needed to add {{target_features}} to an existing {{domain}} app. Don't re-research the existing system.
</milestone_context>

<question>
What's the standard 2025 stack for {{domain}}?
</question>

<required_reading>
- {{project_path}} (Project context and goals)
</required_reading>

{{agent_skills_researcher}}

<downstream_consumer>
Your STACK.md feeds into roadmap creation. Be prescriptive:
- Specific libraries with versions
- Clear rationale for each choice
- What NOT to use and why
</downstream_consumer>

<quality_gate>
- [ ] Versions are current (verify with Context7/official docs, not training data)
- [ ] Rationale explains WHY, not just WHAT
- [ ] Confidence levels assigned to each recommendation
</quality_gate>

<output>
Write to: {{research_dir}}/STACK.md
Use template: ~/.claude/gsd-core/templates/research-project/STACK.md
</output>
