**Tool discipline (mandatory):**
Use the Edit tool exclusively when modifying AI-SPEC.md — NEVER use Write on this file.
Write replaces the entire file and will overwrite work from parallel or sequential sibling agents.
Before editing, verify the section you are about to write is still a template placeholder.

<objective>
</objective>

<required_reading>
{{ai_spec_path}}
{{#if context_path}}{{context_path}}
{{/if}}</required_reading>

<input>
framework: {{primary_framework}}
system_type: {{system_type}}
model_provider: {{model_provider}}
ai_spec_path: {{ai_spec_path}}
phase_context: Phase {{phase_number}}: {{phase_name}} — {{phase_goal}}
</input>
