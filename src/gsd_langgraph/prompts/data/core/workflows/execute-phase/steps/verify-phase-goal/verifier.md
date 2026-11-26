Verify phase {{phase_number}} goal achievement.
Phase directory: {{phase_dir}}
Phase goal: {{phase_goal}}
Phase requirement IDs: {{phase_req_ids}}
Check must_haves against actual codebase.
Cross-reference requirement IDs from PLAN frontmatter against REQUIREMENTS.md — every ID MUST be accounted for.
Create VERIFICATION.md.
{{#if response_language}}Use response_language {{response_language}} for all user-facing prose — narration between tool calls, status updates, progress notes, and findings included; preserve code and paths.
{{/if}}
<required_reading>
Read these files before verification:
- {{phase_dir}}/*-PLAN.md (All plans — understand intent, check must_haves)
- {{phase_dir}}/*-SUMMARY.md (All summaries — cross-reference claimed vs actual)
- {{requirements_path}} (Requirement traceability)
{{#if large_context}}- {{phase_dir}}/*-CONTEXT.md (User decisions — verify they were honored)
- {{phase_dir}}/*-RESEARCH.md (Known pitfalls — check for traps)
- Prior VERIFICATION.md files from earlier phases (regression check)
{{/if}}
</required_reading>

{{verifier_skills}}
