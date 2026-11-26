<objective>
Design evaluation strategy for Phase {{phase_number}}: {{phase_name}}
Write Sections 5, 6, and 7 of AI-SPEC.md
AI-SPEC.md now contains domain context (Section 1b) — use it as your rubric starting point.
</objective>

<required_reading>
{{ai_spec_path}}
{{#if context_path}}{{context_path}}
{{/if}}{{#if requirements_path}}{{requirements_path}}
{{/if}}</required_reading>

<input>
system_type: {{system_type}}
framework: {{primary_framework}}
model_provider: {{model_provider}}
phase_name: {{phase_name}}
phase_goal: {{phase_goal}}
ai_spec_path: {{ai_spec_path}}
</input>
