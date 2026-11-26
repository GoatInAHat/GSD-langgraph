## 6. Write/Update SECURITY.md

**State B (create):**
1. Read template from `~/.claude/gsd-core/templates/SECURITY.md`
2. Fill: frontmatter, threat register, accepted risks, audit trail
3. Write to `{{phase_dir}}/{{padded_phase}}-SECURITY.md`

**State A (update):**
1. Update threat register statuses.
2. Append to the audit trail through the owning verb — it compares against the LAST `## Security Audit` block and skips the write entirely when nothing material changed (#5105 R3; #4887 Defect 2: an unchanged register no longer grows a new identical row on every re-run):

```bash
gsd_run query verification.append-audit "{{phase_dir}}/{{padded_phase}}-SECURITY.md" \
  --heading "Security Audit" \
  --rows "{\"Threats found\": {N}, \"Closed\": {M}, \"Open\": {K}}"
```
