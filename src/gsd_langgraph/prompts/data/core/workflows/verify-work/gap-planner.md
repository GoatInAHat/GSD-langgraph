<planning_context>

**Phase:** {{phase_number}}
**Mode:** gap_closure

<required_reading>
- {{phase_dir}}/{{phase_num}}-UAT.md (UAT with diagnoses)
- {{state_path}} (Project State)
- {{roadmap_path}} (Roadmap)
</required_reading>

{{agent_skills_planner}}

</planning_context>

<downstream_consumer>
Output consumed by /gsd:execute-phase
Plans must be executable prompts.

**Gap linkage (#1921):** each created `*-PLAN.md` MUST list the UAT gap ids it addresses in its frontmatter:
```yaml
---
gap_closure: true
gap_ids: [G-{phase}-{N}, ...]   # the ## Gaps gap_id values this plan fixes
---
```
This lets `/gsd:verify-work` reconcile resolved gaps on resume (a gap whose plan has a matching `*-SUMMARY.md` is marked `status: resolved`, not re-diagnosed as a fresh blocker).
</downstream_consumer>
