<verification_context>
**Mode:** quick-full
**Task Description:** {{description}}

<required_reading>
- {{quick_dir}}/{{quick_id}}-PLAN.md (Plan to verify)
</required_reading>

{{agent_skills_checker}}

<verify_command_path_probe>
**Deterministic verify-command path probe (#2401)** — already run; do NOT re-derive these
verdicts by reading the filesystem yourself. Act on `severity` per the "Verify Command Path
Resolvability" dimension: `blocker` → BLOCKER, `warning` → WARNING, `none` → silent.
`status: pending_creation` is not a finding. A non-empty `readError` means the probe could not
look — a WARNING, not a pass. Report the failing target verbatim; never prescribe a
replacement path.

```json
{{verify_paths}}
```
</verify_command_path_probe>

**Scope:** This is a quick task, not a full phase. Skip checks that require a ROADMAP phase goal.
</verification_context>

<check_dimensions>
- Requirement coverage: Does the plan address the task description?
- Task completeness: Do tasks have files, action, verify, done fields?
- Key links: Are referenced files real?
- Verify-command path resolvability: act on the `<verify_command_path_probe>` verdicts above (#2401, #4767)
- Scope sanity: Is this appropriately sized for a quick task (1-3 tasks)?
- must_haves derivation: Are must_haves traceable to the task description?

Skip: cross-plan deps (single plan), ROADMAP alignment
{{#if discuss_mode}}- Context compliance: Does the plan honor locked decisions from CONTEXT.md?{{else}}- Skip: context compliance (no CONTEXT.md){{/if}}
</check_dimensions>

<expected_output>
- ## VERIFICATION PASSED — all checks pass
- ## ISSUES FOUND — structured issue list
</expected_output>
