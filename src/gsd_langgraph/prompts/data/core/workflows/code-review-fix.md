<purpose>
Auto-fix issues from REVIEW.md. Validates phase, checks config gate, verifies REVIEW.md exists and has fixable issues, spawns gsd-code-fixer agent, handles --auto iteration loop (capped at 3), commits REVIEW-FIX.md once at the end, and presents results.
</purpose>

<process>

<step name="initialize">
Parse arguments and load project state:


Parse from init JSON: `phase_found`, `phase_dir`, `phase_number`, `phase_name`, `padded_phase`, `commit_docs`.

**Input sanitization (defense-in-depth):**

**Phase validation (before config gate):**
If `phase_found` is false, report error and exit:

This runs BEFORE config gate check so user errors are surfaced immediately regardless of config state.

Parse optional flags from $ARGUMENTS:


Compute scope variable:


Compute review and fix report paths:

</step>

<step name="check_config_gate">
Check if code review is active via `workflow.code_review` (the capability's on/off toggle — independent of `workflow.code_review_point`, the loop-point selector; a manual invocation must work regardless of which automatic point is currently configured):


If `CODE_REVIEW_ENABLED` is not `"true"`:
Exit workflow.

Default is active (`workflow.code_review` schema default is `true`) — only skip when explicitly disabled. This check runs AFTER phase validation so invalid phase errors are shown first.

Note: This reuses the code-review capability activation rather than introducing a separate code-review-fix capability. Rationale: fixes are meaningless without review, so a single activation boundary makes sense. If independent control is needed later, a separate key can be added in v2.
</step>

<step name="check_review_exists">
Verify that REVIEW.md exists:


Do NOT auto-run code-review. Require explicit user action to ensure review intent is clear.
</step>

<step name="check_review_status">
Parse REVIEW.md frontmatter to check status and extract context for --auto loop:


If status is "clean" or "skipped":
Exit workflow.

If status is "unknown":

Extract review depth for --auto re-review:


Extract original review file list for --auto re-review scope persistence:


If REVIEW.md contains a `files_reviewed_list` frontmatter field, use that as the re-review scope. If not present, fall back to re-reviewing the full phase (same behavior as initial code-review).
</step>

<step name="spawn_fixer">
Spawn the gsd-code-fixer agent with config (runs in a subagent — no output until it returns, ~1–5 min; expected, not a freeze):


Use Agent() to spawn agent:



**Agent failure handling:**

If Agent() fails:

Check if FIX_REPORT_PATH exists:
- If yes: "Partial success — some fixes may have been committed."
- If no: "No fixes applied."

Either way:

Exit workflow (skip auto loop).
</step>

<step name="auto_iteration_loop">
Only runs if AUTO_MODE is true. If AUTO_MODE is false, skip this step entirely.


Key design decisions for --auto (addresses ALL review HIGH concerns):
1. **Re-review scope**: Uses REVIEW_FILES_ARRAY from original REVIEW.md frontmatter, falling back to full phase scope. Scope is NOT lost between iterations. Uses portable while-read loop (bash 3.2+ compatible, handles spaces in paths).
2. **Artifact semantics**: REVIEW.md is overwritten by each re-review (latest review state). REVIEW-FIX.md is overwritten by each fixer iteration (latest fix state with iteration count). There is ONE final version of each artifact, not per-iteration copies.
   Backup files (.iterN.md) preserve history for post-mortem analysis if iterations degrade. On successful convergence (#3190) the backups are spent scratch and removed; on degradation (hit MAX_ITERATIONS / fixer failure) they are retained for post-mortem. The removal happens in `cleanup_iteration_backups`, after `record_disposition` has read them — they are the only surviving record of what an earlier iteration fixed, since this artifact keeps one final version rather than per-iteration copies.
3. **Commit timing**: Fix commits happen per-finding inside the agent. REVIEW-FIX.md is NOT committed until step 7 (after ALL iterations complete). Only ONE docs commit, not one per iteration. In --auto that single commit also stages the converged REVIEW.md alongside REVIEW-FIX.md (#3190), so the two committed artifacts agree — the initial code-review commit held iteration-1 REVIEW.md content, and the --auto re-review loop overwrote it each iteration.
</step>

<step name="commit_fix_report">
After ALL iterations complete (or single pass in non-auto mode), validate and commit REVIEW-FIX.md:


This commit happens ONCE at the end of the workflow, after all iterations (if --auto) complete. Not per-iteration.
</step>

<step name="record_disposition">
**Reconcile the per-finding disposition ledger, now that REVIEW-FIX.md exists.** Read and execute
`gsd-core/workflows/execute-phase/steps/code-review-disposition.md`. It consumes `PHASE_DIR` and
`PHASE_NUMBER` and derives everything else, and it is advisory throughout: it never blocks.

This is the step's second and final call site, and without it REQ-REVIEW-10 is unreachable in every
shipped path. `execute-phase.md`'s `code_review_gate` runs the same step immediately after review,
where `<NN>-REVIEW-FIX.md` cannot yet exist — the gate invokes review with neither `--fix` nor
`--auto` — so every row it writes is `open` by construction. The reconciliation logic that turns
those rows into `fixed` / `skipped` is reachable only once a fix report is on disk, which is here.
Wired anywhere earlier and it reads a report that has not been written; wired into `code-review.md`
instead, it is unreachable — that workflow delegates through `code-review/steps/dispatch-fix.md`,
which exits the workflow after invoking this one, so there is no point in it that is after
REVIEW-FIX.md exists. Placing it here also covers a direct invocation of this workflow, which a
wiring in `code-review.md` would miss.

Placed AFTER `commit_fix_report` deliberately: the fix report must be on disk and committed before
the ledger claims anything about it, and the step's own reconciliation reads
`${PHASE_DIR}/${PADDED_PHASE}-REVIEW-FIX.md` directly.

Safe to run twice. The step is idempotent — a re-render that changes nothing reports `unchanged` and
rewrites no file — so a phase that reaches the gate and then a fix run ends with one ledger reflecting
both, not two competing ones.
</step>

<step name="cleanup_iteration_backups">
Only runs if AUTO_MODE is true. If AUTO_MODE is false, skip this step entirely.

**Removes the `.iterN.md` scratch — deliberately AFTER `record_disposition`, not at the end of the
loop.** #3190's rule is unchanged: on convergence the backups are spent scratch and go; on degradation
they are retained for post-mortem. What changed is the timing, and it was load-bearing. This workflow
keeps ONE final version of `REVIEW.md` and `REVIEW-FIX.md` rather than per-iteration copies, so the
backups are the only surviving record of what an earlier iteration fixed — and the re-review drops a
finding once it is fixed, so the final review does not carry it either. Deleting them inside the loop
meant the disposition ledger reached a converged `--auto` run with every early fix already erased, and
recorded those findings as `open (not in the current review)`: indistinguishable from never triaged,
which is the one distinction #3829 exists to make.

Convergence is re-derived here rather than carried. Shell state does not survive the loop's fence, so
a flag set there would be gone by this step — and once nothing in the loop consumed it, keeping it
would have left a variable set in one place and read in none. The loop breaks on exactly one
condition that counts as convergence, a re-review returning clean, and that leaves `REVIEW.md` at
`status: clean`: the final review's status IS the converged case. Its other stop, nothing left in
fix scope (#4100), leaves out-of-scope findings in a non-clean review, so the backups are kept. Hitting `MAX_ITERATIONS` leaves the last re-review non-clean,
and the backups are kept.

</step>

<step name="present_results">
Parse REVIEW-FIX.md frontmatter and present formatted summary to user.

First check if fix report exists:


Extract frontmatter fields:


Display formatted inline summary:


If status is "all_fixed":

If status is "partial" or "none_fixed":

</step>

</process>


<success_criteria>
- [ ] Phase validated before config gate check
- [ ] Capability gate checked (`workflow.code_review` config key)
- [ ] REVIEW.md existence verified (error if missing)
- [ ] REVIEW.md status checked (skip if clean/skipped)
- [ ] Agent spawned with correct config (review_path, fix_scope, fix_report_path)
- [ ] Agent failure handled with partial-success awareness (some fix commits may exist)
- [ ] --auto iteration loop respects 3-iteration cap
- [ ] --auto re-review uses persisted file scope (not lost between iterations)
- [ ] REVIEW-FIX.md committed ONCE after all iterations (not per-iteration)
- [ ] Missing fix report handled with explicit error message in present_results
- [ ] Results presented inline with next step suggestion
</success_criteria>
