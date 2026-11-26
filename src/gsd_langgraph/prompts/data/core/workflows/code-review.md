<purpose>
Review source files changed during a phase for bugs, security issues, and code quality problems. Computes file scope (--files override > SUMMARY.md > phase evaluation scope), checks config gate, spawns gsd-code-reviewer agent, commits REVIEW.md, and presents results to user. When --fix is passed, delegates to code-review-fix.md after review to auto-apply findings via gsd-code-fixer.
</purpose>

<process>

<step name="initialize">
Parse arguments and load project state:


Parse from init JSON: `phase_found`, `phase_dir`, `phase_number`, `phase_name`, `padded_phase`, `commit_docs`, `fallow_enabled`, `fallow_scope`, `fallow_profile`, `fallow_mcp`, `fallow_max_crap`.

**Input sanitization (defense-in-depth):**

**Phase validation (before config gate):**
If `phase_found` is false, report error and exit:

This runs BEFORE config gate check so user errors are surfaced immediately regardless of config state.

If FILES_OVERRIDE is set, split by comma into array:
</step>

<step name="check_config_gate">
Check if code review is active via `workflow.code_review` (the capability's on/off toggle — independent of `workflow.code_review_point`, the loop-point selector; a manual invocation must work regardless of which automatic point is currently configured):


If `CODE_REVIEW_ENABLED` is not `"true"`:
Exit workflow.

Default is active (`workflow.code_review` schema default is `true`) — only skip when explicitly disabled. This check runs AFTER phase validation so invalid phase errors are shown first.
</step>

<step name="compute_file_scope">
Three-tier scoping with explicit precedence:

Compute the phase's last review commit, if any. This narrows Tiers 2 and 3 below to what
changed since that review (wave-scoped reviews under `workflow.code_review_point=execute:wave:post`):


**Tier 1 — --files override (highest precedence per D-08):**

If FILES_OVERRIDE is set (from --files flag):

Skip SUMMARY/git scoping entirely when --files is provided.

**Tier 2 — SUMMARY.md extraction (primary per D-01):**

If --files NOT provided:

**Tier 3 — Phase evaluation scope (per D-02, #5164) and SUMMARY/scope cross-check (per #2666):**

If no SUMMARY.md files found OR no files extracted from them, fall back to the phase's evaluation scope.
Additionally, whenever the resolver returns a scope, cross-check the SUMMARY scope against it and warn
about (then add) any in-scope files the SUMMARY extractor did not surface — so a partial SUMMARY result
can no longer silently mask the rest of the phase.

The scope is computed by the ONE resolver, `check evaluation-scope` (ADR-5057 §4, #5164) — this step
derives no commit range of its own. The resolver returns the UNION of the phase's own commits' file
sets (the `## Task Commits` rows of the phase's SUMMARYs), restricted to commits reachable from `HEAD`
(a commit that lives only on another branch is named, never counted), with planning artifacts and
lockfiles excluded. A range (`base..HEAD`) is deliberately not used: it keeps every interleaved
non-phase commit in its window (#3926, #4563). The resolver also reports, by name rather than by
count, what the union dropped: `outsideUnion` (changed in the phase window by other commits) and
`unreachable` (task commits not on this branch). When the union is empty — a phase with no SUMMARY,
no task rows, or only planning paths — the resolver widens to the phase-directory range and says so
(`status: degraded`, `reason`); an unreadable phase or repository is `unresolvable`, never an empty
scope that reports success. Its `rangeBase` (the parent of the commit that first added the phase
directory, or `LAST_REVIEW_COMMIT` when a prior review exists — #3661) is `DIFF_BASE`, kept only for
the reviewer lanes that need an anchor sha.

**Post-processing (all tiers):**

1. **Expand tilde paths:** SUMMARY.md `key-files` entries may record a `~/...`-prefixed path. Bash only tilde-expands a literal `~` written in source text, never one arriving as the value of an already-expanded variable, so every later `[ -f "$file" ]` check must see a real, expanded path or it misclassifies the file as deleted.

2. **Apply exclusions (per D-03):** Remove paths matching planning artifacts

3. **Filter deleted files:** Remove paths that don't exist on disk, and name each one (#5164) — a count hides whether the dropped file held the phase's entire deliverable

4. **Deduplicate:** Remove duplicate paths (portable — bash 3.2+ compatible, handles spaces in paths)

5. **Sort:** Alphabetical sort for reproducible agent input (already sorted by sort -u above)

**Log final scope and warn if large:**
</step>

<step name="resolve_depth">
Determine review depth via the path-scoped depth resolver (`code-review-depth.cjs`). This step runs after `compute_file_scope` because rule matching needs the final `REVIEW_FILES` set.


The guard and the extraction it protects must run as one shell control-flow decision — a prose sentence between two fenced blocks is not a guard, since fenced blocks do not share shell state. Anything other than the literal string `true` (including an empty `DEPTH_OK`, which is what a crashed or missing resolver produces) is treated as failure, and the failure branch exits before any extraction can run:

This `if`/`else`/`fi` is the entire guard: unless `DEPTH_OK` is the literal string `true`, the `else` branch prints the errors and `exit 1`s out of the fenced block, so the `DEPTH_FIELDS`/`REVIEW_DEPTH` extraction is never reached and `REVIEW_DEPTH` is never set. Exit workflow. Do NOT spawn agent or create REVIEW.md.
</step>

<step name="check_empty_scope">
An empty `REVIEW_FILES` (#3661) means nothing new to re-review — NOT a phase with no standing findings. #4665: with `--fix` + an existing REVIEW.md, route to `dispatch-fix` (the flag covers "if REVIEW.md already exists"):


**`--fix` recovery:** proceed DIRECTLY to `dispatch-fix`, skipping `structural_pre_pass`, `dispatch_reviewer_lanes`, `spawn_reviewer`, `commit_review` — no fresh review, nothing to commit; `code-review-fix.md` resolves the existing REVIEW.md and owns the fix logic. The reviewer agent is not dispatched here.
</step>

<step name="structural_pre_pass">
Optional structural cross-module pass powered by fallow.

Parse `fallow_enabled`, `fallow_scope`, `fallow_profile`, `fallow_mcp`, `fallow_max_crap` from the init JSON as `FALLOW_ENABLED`, `FALLOW_SCOPE`, `FALLOW_PROFILE`, `FALLOW_MCP`, `FALLOW_MAX_CRAP`. These are resolved once by `init.code-review` at init time — consuming the pre-resolved values here avoids gating this section's own inclusion on a fact its own body would compute (see `state:fallow-enabled` in docs/reference/workflow-fragments.md).

Defaults are fail-closed and opt-in:
- `enabled=false` (skip entirely)
- `scope=phase`
- `profile=standard` (maps to `--max-crap 30`; minimal=50, standard=30, strict=15 — fallow has no native profile concept)
- `mcp=false`


When disabled, set:
</step>

<step name="dispatch_reviewer_lanes">
Optional external source-reviewer lanes (#4209, DISP-01..05). A canonical reviewer-lane flag
(e.g. `--codex`, `--agy`) requests that lane independently review the SAME already-resolved
scope alongside the internal `gsd-code-reviewer` agent below. **No canonical flag present is
the default and by far the common case:** this step is then inert — and the internal reviewer
dispatch in `spawn_reviewer` stays unchanged from before #4209 (COMP-01).


Resolve the point, the roster, then dispatch (repository root, canonical file paths, review depth,
and base SHA — SAFE-01; canonical file paths travel on stdin, never argv, per
`compute_file_scope`). This is ONE fence, not several: `CODE_REVIEW_POINT`,
`EXPLICIT_JOINED`/`EXPLICIT_REVIEWER_SLUGS` are bash-local state that does not survive a markdown
fence boundary (a prose sentence between two fences is not a guard — see the depth-resolution
guard's own rule earlier in this file), so every value this step computes and everything that
reads it must run as a single shell control-flow decision, start to finish:

Step complete when `EXTERNAL_EVIDENCE_BLOCK` is set — to the evidence block, or to the empty
string. Both are success; there is no other outcome.
</step>

<step name="spawn_reviewer">
Compute the review output path:

`DIFF_BASE` for agent context (in case the agent needs it) is already set by `compute_file_scope`
above — reuse it verbatim rather than re-deriving it here. #3191/#3995/#3661: this MUST be the
SAME value the Tier-3 file-scope step and (#4209) the external reviewer-lane dispatch both use —
the reviewer agent consumes `diff_base` exactly when `files:` is empty, i.e. the same fail-closed
scenario Tier 3 protects, so a second, divergent recomputation here would silently re-arm the
mis-scoping one tier down AND make the external lane review a different diff than the internal
reviewer (a previously-latent bug #4209 made observable — see B3 in `.wolf/buglog.json`).

Build required_reading block for agent:

Build config block for agent:

Build structural findings block for agent:

Gather the capability review rules addressed to this reviewer (#4790): active `contribution` hooks with `into: code-reviewer`,
read from the loop point the review step is registered at (`workflow.code_review_point`, default `execute:post`). This is
advisory by construction: any failure leaves the prompt without them and never blocks the review. The fragments are handed over once,
below, beside — never instead of — `${AGENT_SKILLS_REVIEWER}`:

Spawn the gsd-code-reviewer agent:

Print: `◆ Spawning code reviewer... (runs in a subagent — no output until it returns, ~1–5 min; expected, not a freeze)`


**Agent failure handling:**

If the Agent() call fails (agent error, timeout, or exception):

Do NOT proceed to commit_review step. Do NOT create a partial or empty REVIEW.md. Exit workflow.
</step>

<step name="commit_review">
After agent completes successfully, verify REVIEW.md was created and has valid structure:

</step>


<step name="present_results">
Read the REVIEW.md YAML frontmatter to extract finding counts.

Extract frontmatter between `---` delimiters first to avoid matching values in the review body:


Display inline summary to user:


If status is "clean":

If total findings > 0:

If critical > 0 or warning > 0, list top 3 issues inline:

**Note on tests:** Automated tests for this command and workflow are planned for Phase 4 (Pipeline Integration & Testing, requirement INFR-03). Phase 2 focuses on correct implementation; Phase 4 adds regression coverage across platforms.

---
</step>

</process>

<success_criteria>
- [ ] Phase validated before config gate check
- [ ] Capability gate checked (`workflow.code_review` config key)
- [ ] --fix/--all/--auto flags parsed via code-review-flags.cjs typed IR (not ad-hoc bash)
- [ ] Depth resolved with validation (quick|standard|deep)
- [ ] File scope computed with 3 tiers: --files > SUMMARY.md > phase evaluation scope
- [ ] Malformed/missing SUMMARY.md handled gracefully with fallback
- [ ] Deleted files filtered from scope
- [ ] Files deduplicated and sorted
- [ ] Empty scope results in skip (no agent spawn)
- [ ] Agent spawned with explicit file list, depth, review_path, diff_base
- [ ] Agent failure handled without partial commits
- [ ] REVIEW.md committed if created
- [ ] When --fix: dispatch_fix step delegates to code-review-fix.md with --all/--auto forwarded
- [ ] Results presented inline with next step suggestion (review-only path)
</success_criteria>
