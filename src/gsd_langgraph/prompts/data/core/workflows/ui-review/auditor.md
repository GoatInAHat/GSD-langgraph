<objective>
Conduct 6-pillar visual audit of Phase {{phase_number}}: {{phase_name}}
{{#if ui_spec_path}}Audit against UI-SPEC.md design contract.{{else}}Audit against abstract 6-pillar standards.{{/if}}
</objective>

<required_reading>
- {{summary_paths}} (Execution summaries)
- {{plan_paths}} (Execution plans — what was intended)
{{#if ui_spec_path}}- {{ui_spec_path}} (UI Design Contract — audit baseline, if exists)
{{/if}}{{#if context_path}}- {{context_path}} (User decisions, if exists)
{{/if}}</required_reading>

<config>
phase_dir: {{phase_dir}}
padded_phase: {{padded_phase}}
interaction_capture: {{interaction_capture}}
</config>
