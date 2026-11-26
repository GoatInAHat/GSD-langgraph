<step name="extract_tests">
{{mvp_uat_framing}}
When `MVP_MODE=false` (mode is null, absent, or the phase has no `**Mode:**` line in ROADMAP.md), fall back to the standard UAT generation path — no behavioral change.

**Coverage-aware deterministic classification (#1602).** Before deriving checkpoints from prose, classify each SUMMARY's structured `coverage:` block. For each `*-SUMMARY.md`:

Read the JSON result (`mode`, `total`, `all_auto_covered`, `auto_passed[]`, `present[]`, `errors[]`):

- **`mode: legacy`** (no `coverage:` block, OR a malformed block that could not be parsed) → **fall through** to the prose-based extraction below. Behavior is byte-identical to pre-#1602 for un-migrated SUMMARYs; do NOT auto-pass anything. If `errors[]` is non-empty (a `malformed_block`), note the broken coverage block to the user before proceeding so the SUMMARY can be fixed.
- **`mode: coverage`** →
  - Each `auto_passed[]` entry is recorded in UAT.md as `result: pass`, `source: automated` (see `create_uat_file`) — **do not present it as a checkpoint.** It is deterministically covered by the passing tests in its `verification` refs.
  - Each `present[]` entry becomes a human UAT checkpoint: use its `description` as the test and carry its `rationale` into the checkpoint context. The `reason` (`human_judgment` / `no_verification` / `verification_not_passing` / `validation_failed`) explains why a human is needed.
  - If `all_auto_covered` is `true` (every entry auto-passed, including the `coverage: []` case) → do NOT generate zero checkpoints; present a **single confirmation summary** listing the auto-covered deliverables with their covering tests and ask the user to confirm.
  - Surface any `errors[]` to the user (malformed coverage block) but still treat their entries as human checkpoints — **never drop a deliverable** (fail-safe).

The cold-start smoke test injection below still applies in `coverage` mode.

**Verify:pre produced-artefact seam (#3866).** If `VERIFY_PRE_PRODUCED` (recorded in
`verify_pre_hooks`) is empty or absent, skip this paragraph entirely — derivation is unchanged.
Otherwise, for each artefact name in it, locate the artefact the producing step wrote under
`$PHASE_DIR` and merge its checkpoints into the test list **additively**.

**The artefact contract.** A consumable artefact is a Markdown file holding a list of checkpoint
entries in the **same shape `extract_tests` already emits and `create_uat_file` already consumes** —
each entry a `name` (brief test name) and an `expected` (specific, user-observable outcome).
Nothing else is read: extra fields are ignored, not an error. There is no new schema and no new
parser — a producing step writes what a checkpoint already looks like. An artefact that yields zero
parseable entries is treated exactly like an absent one (see below).

Merge rules:

- ⚠ **Validate the artefact name in-context before resolving it** (third-party manifest input).
  An artefact name is a registry-declared name, **not** a path: check the value you read from
  `produces` against `^[A-Za-z0-9][A-Za-z0-9._-]*$` yourself — **never** by pasting it into a
  shell command to be tested there. A name carrying `/`, `..`, a leading `-`, a leading path
  separator, or any shell metacharacter is a malformed manifest: record a warning, skip that
  name, continue. Only a validated name is resolved, and only against what the step wrote inside
  `$PHASE_DIR` — never above it, and never through a symlink that leaves it.
- A name with no artefact on disk means that step was inactive, skipped, or failed. Note it to the
  user and derive normally — **never drop a deliverable and never block UAT over it.**
- Merged entries are added to, never subtracted from, what `coverage:` classification and the
  prose fallback produce. An `auto_passed[]` entry stays un-presented; a `present[]` entry stays a
  human checkpoint. This seam can deepen UAT, not suppress it.
- Deduplicate against already-derived checkpoints by `name`, keeping the earlier entry's
  `expected` text so a produced artefact cannot silently rewrite a criterion.

**Extract testable deliverables from SUMMARY.md (legacy fallback — used when `mode: legacy`):**

Parse for:
1. **Accomplishments** - Features/functionality added
2. **User-facing changes** - UI, workflows, interactions

Focus on USER-OBSERVABLE outcomes, not implementation details.

For each deliverable, create a test:
- name: Brief test name
- expected: What the user should see/experience (specific, observable)

**If `response_language` is set, write the `name` and `expected` text in `{response_language}`** — the examples below are illustrative templates only, not literal output to copy.

Examples:
- Accomplishment: "Added comment threading with infinite nesting"
  → Test: "Reply to a Comment"
  → Expected: "Clicking Reply opens inline composer below comment. Submitting shows reply nested under parent with visual indentation."

Skip internal/non-observable items (refactors, type changes, etc.).

**Cold-start smoke test injection:**

After extracting tests from SUMMARYs, scan the SUMMARY files for modified/created file paths. If ANY path matches these patterns:

`server.ts`, `server.js`, `app.ts`, `app.js`, `index.ts`, `index.js`, `main.ts`, `main.js`, `database/*`, `db/*`, `seed/*`, `seeds/*`, `migrations/*`, `startup*`, `docker-compose*`, `Dockerfile*`

Then **prepend** this test to the test list:

- name: "Cold Start Smoke Test"
- expected: "Kill any running server/service. Clear ephemeral state (temp DBs, caches, lock files). Start the application from scratch. Server boots without errors, any seed/migration completes, and a primary query (health check, homepage load, or basic API call) returns live data."

This catches bugs that only manifest on fresh start — race conditions in startup sequences, silent seed failures, missing environment setup — which pass against warm state but break in production.
</step>
