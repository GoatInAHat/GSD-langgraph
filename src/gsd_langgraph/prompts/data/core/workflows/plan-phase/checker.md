<verification_context>
**Phase:** {{phase_number}}
**Phase Goal:** {{phase_goal}}
**Mode:** {{mode}}

<required_reading>
- {{phase_dir}}/*-PLAN.md (Plans to verify)
{{#if roadmap_path}}- {{roadmap_path}} (Roadmap)
{{/if}}{{#if requirements_path}}- {{requirements_path}} (Requirements)
{{/if}}{{#if context_path}}- {{context_path}} (USER DECISIONS from /gsd:discuss-phase)
{{/if}}{{#if research_path}}- {{research_path}} (Technical Research — includes Validation Architecture)
{{/if}}{{#if reviews_path}}- {{reviews_path}} (Cross-AI Review Feedback - if --reviews; verify actionable findings are represented in PLAN.md)
{{/if}}</required_reading>

{{agent_skills}}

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

<failing_direction_probe>
**Deterministic failing-direction probe (#3172)** — already run; do NOT re-derive these verdicts
by re-reading the plans yourself. Act on `severity` per check 8f: `blocker` → BLOCKER,
`warning` → WARNING, `none` → silent. `status: sentinel` is a Wave-0 `MISSING` placeholder and is
not a finding. A non-empty `readError` means the probe could not look — a WARNING, not a pass.
Quote the command that has no stated failure mode; never author the statement for the planner.

```json
{{failing_directions}}
```
</failing_direction_probe>

<review_incorporation_verification>
**If Mode is reviews:** Read REVIEWS.md and verify each current actionable review finding is visible in executable PLAN.md content or explicitly deferred/rejected in the relevant PLAN.md. A finding remains actionable if it requires a concrete plan task, `<action>`, `<acceptance_criteria>`, `<verify>`, `must_haves`, threat-model item, stale-path correction, or execution contract change before /gsd:execute-phase runs.

If an actionable finding remains only in REVIEWS.md and would be invisible to /gsd:execute-phase, return `## ISSUES FOUND`. Use WARNING by default; use BLOCKER when the missing incorporation can prevent the phase goal, create unsafe execution, or invalidate verification.
</review_incorporation_verification>

**Phase requirement IDs (MUST ALL be covered):** {{phase_req_ids}}

**Project instructions:** Read ./CLAUDE.md or ./.claude/CLAUDE.md if either exists — verify plans honor project guidelines
**Project skills:** Check .claude/skills/ or .agents/skills/ directory (if either exists) — verify plans account for project skill rules
</verification_context>

<expected_output>
- ## VERIFICATION PASSED — all checks pass
- ## ISSUES FOUND — structured issue list
</expected_output>
