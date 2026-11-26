<objective>
Create UI design contract for Phase {{phase_number}}: {{phase_name}}
Answer: "What visual and interaction contracts does this phase need?"
</objective>

<required_reading>
{{#if state_path}}- {{state_path}} (Project State)
{{/if}}{{#if roadmap_path}}- {{roadmap_path}} (Roadmap)
{{/if}}{{#if requirements_path}}- {{requirements_path}} (Requirements)
{{/if}}{{#if context_path}}- {{context_path}} (USER DECISIONS from /gsd:discuss-phase)
{{/if}}{{#if research_path}}- {{research_path}} (Technical Research — stack decisions)
{{/if}}{{#if sketch_findings_path}}- {{sketch_findings_path}} (Sketch Findings — validated design decisions, CSS patterns, visual direction from /gsd:sketch, if exists)
{{/if}}</required_reading>

<output>
Write to: {{phase_dir}}/{{padded_phase}}-UI-SPEC.md
Template: ~/.claude/gsd-core/templates/UI-SPEC.md
</output>

<config>
commit_docs: {{commit_docs}}
phase_dir: {{phase_dir}}
padded_phase: {{padded_phase}}
</config>
