<required_reading>
{{files_to_read}}
</required_reading>

{{structural_findings_block}}

{{external_evidence_block}}

<config>
depth: {{review_depth}}
phase_dir: {{phase_dir}}
review_path: {{review_path}}
{{#if diff_base}}diff_base: {{diff_base}}{{/if}}
files:
{{config_files}}
</config>

Review the listed source files at {{review_depth}} depth. Write findings to {{review_path}}.
Do NOT commit the output — the orchestrator handles that.

{{reviewer_contributions}}
