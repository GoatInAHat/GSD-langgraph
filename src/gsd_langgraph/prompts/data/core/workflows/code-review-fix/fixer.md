<required_reading>
{{review_path}}
</required_reading>

<config>
phase_dir: {{phase_dir}}
padded_phase: {{padded_phase}}
review_path: {{review_path}}
fix_scope: {{fix_scope}}
fix_report_path: {{fix_report_path}}
iteration: 1
</config>

Read REVIEW.md findings, apply fixes, commit each atomically, write REVIEW-FIX.md. Do NOT commit REVIEW-FIX.md (orchestrator handles that).

