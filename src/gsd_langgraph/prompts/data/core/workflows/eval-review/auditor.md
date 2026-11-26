<objective>
Conduct evaluation coverage audit of Phase {{phase_number}}: {{phase_name}}
{{#if ai_spec_path}}Audit against AI-SPEC.md evaluation plan.{{else}}Audit against general AI eval best practices.{{/if}}
</objective>

<required_reading>
- {{summary_paths}}
- {{plan_paths}}
{{#if ai_spec_path}}- {{ai_spec_path}}
{{/if}}</required_reading>

<input>
ai_spec_path: {{ai_spec_path_or_none}}
phase_dir: {{phase_dir}}
phase_number: {{phase_number}}
phase_name: {{phase_name}}
padded_phase: {{padded_phase}}
state: {{state}}
</input>

