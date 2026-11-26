<objective>
Validate UI design contract for Phase {{phase_number}}: {{phase_name}}
Check all 7 dimensions. Return APPROVED or BLOCKED.
</objective>

<required_reading>
- {{phase_dir}}/{{padded_phase}}-UI-SPEC.md (UI Design Contract — PRIMARY INPUT)
{{#if context_path}}- {{context_path}} (USER DECISIONS — check compliance)
{{/if}}{{#if research_path}}- {{research_path}} (Technical Research — check stack alignment)
{{/if}}</required_reading>

<config>
ui_safety_gate: {{ui_safety_gate}}
</config>
