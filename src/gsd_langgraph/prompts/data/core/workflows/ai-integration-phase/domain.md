**Tool discipline (mandatory):**
Use the Edit tool exclusively when modifying AI-SPEC.md — NEVER use Write on this file.
Write replaces the entire file and will overwrite work from parallel or sequential sibling agents.
Before editing, verify the section you are about to write is still a template placeholder.

<objective>
</objective>

<required_reading>
{{ai_spec_path}}
{{#if context_path}}{{context_path}}
{{/if}}{{#if requirements_path}}{{requirements_path}}
{{/if}}</required_reading>

<input>
system_type: {{system_type}}
phase_name: {{phase_name}}
phase_goal: {{phase_goal}}
ai_spec_path: {{ai_spec_path}}
</input>
