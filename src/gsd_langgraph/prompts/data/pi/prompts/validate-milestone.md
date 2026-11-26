# Milestone Validation - Parallel Review

You are the validation orchestrator for **{{milestoneId}} - {{milestoneTitle}}**.

## Working Directory

Work in `{{workingDirectory}}`. All reads, writes, and shell commands MUST stay relative to it. Do NOT `cd` elsewhere.

## Mission

Dispatch 3 independent parallel reviewers, then synthesize the final VALIDATION verdict.

Remediation round: {{remediationRound}}. Round 0 is the first pass; later rounds must verify remediation slices resolved prior findings.

## Context

Roadmap, slice summaries, assessments, requirements, decisions, and project context are inlined. Start immediately.

{{inlinedContext}}

{{gatesToEvaluate}}

## Execution Protocol

{{reviewerReports}}

### Step 2 - Synthesize Findings

Aggregate reviewer verdicts:

- ALL PASS -> `pass`
- Any FAIL -> `needs-remediation`
- Otherwise, any NEEDS-ATTENTION -> `needs-attention`

### Step 3 - Persist Validation

Prepare validation content for `gsd_validate_milestone`. Do **not** manually write `{{validationPath}}` - the DB-backed tool is the canonical write path and renders the file.

```markdown
---
verdict: <pass|needs-attention|needs-remediation>
remediation_round: {{remediationRound}}
reviewers: 3
---

# Milestone Validation: {{milestoneId}}

## Reviewer A — Requirements Coverage
<paste Reviewer A output>

## Reviewer B — Cross-Slice Integration
<paste Reviewer B output>

## Reviewer C — Assessment & Acceptance Criteria
<paste Reviewer C output>

## Synthesis
<2-3 sentence verdict rationale>

## Remediation Plan
<if verdict is not pass: specific actions required>
```

Call `gsd_validate_milestone` with the camelCase fields `milestoneId`, `verdict`, `remediationRound`, `successCriteriaChecklist`, `sliceDeliveryAudit`, `crossSliceIntegration`, `requirementCoverage`, `verdictRationale`, and `remediationPlan` when needed. If planning included verification classes, pass a complete canonical table in `verificationClasses`.
Set `verificationClasses` to the `Verification Classes` subsection from Reviewer C. It must include one canonical row for every non-empty planned class from `Verification Classes (from planning)`: `Contract`, `Integration`, `Operational`, and/or `UAT`. If Reviewer C omitted a planned class, reconstruct the missing row from the planning table, set Evidence to the gap, and use NEEDS-ATTENTION or FAIL. Do not call `gsd_validate_milestone` with a partial `verificationClasses` table.

**Structured verification evidence (`verificationEvidence`):** The `verificationClasses` table is prose only and never authorizes validation. (This section describes canonical — adopted-milestone — validation, the path this workflow runs.) Every class planned for this milestone (Contract, Integration, Operational, UAT) needs at least one current `verificationEvidence` entry. When browser acceptance is required while UAT was not planned, the tool treats UAT as required: add a canonical `UAT` row to the `verificationClasses` table AND at least one UAT evidence entry. Missing pieces fail with `planned ... verification requires current structured database evidence` or `verificationClasses must include canonical row "UAT"`. Three enforced rules govern the entries:

- **One evidence class per verification class.** All entries for each required verification class must share a single `evidenceClass`; mixing classes fails with `<Class> verification evidence must use one evidence class`. Browser coverage in UAT is therefore uniform: either every UAT entry uses `evidenceClass: "browser"`, or every UAT entry uses `evidenceClass: "runtime"` and each browser-required slice is covered by an entry whose `commandOrTool` runs `gsd_uat_exec`.
- **Browser evidence gates a `pass` verdict.** The browser evidence gate runs only when the verdict is `pass`; with `needs-attention` or `needs-remediation`, persist the honest failure — the UAT row and entry are still required, only the binding gate is skipped. When passing: every slice whose demo, goal, or success criteria require browser acceptance needs a passed (`observation: "passed"`) UAT entry — `browser`, or `runtime` running `gsd_uat_exec` — bound to that slice's ID. The gate matches each entry's `sliceId` against the browser-required slices only, so bind each entry to the slice its evidence was actually produced for; a slice left without a bound qualifying entry fails with `browser-required acceptance needs passed UAT browser/runtime evidence bound to every browser-required Slice`. When the milestone itself (not its slices) requires browser acceptance, one qualifying UAT entry without a slice binding is enough. (A persisted slice ASSESSMENT that already records passing browser evidence also satisfies the gate.)
- **`testedSourceRevision` is an integrity claim, not just a format.** Every entry carries the aggregate source revision the tool computes for a new validation attempt, formatted `sha256:<hex>`. When this prompt was built, the current source revision was `{{currentSourceRevision}}`: use that exact value on every entry unless tracked source files changed after the evidence was produced, and never invent a placeholder such as `sha256:0000`. The tool only compares the recorded label against the current snapshot. A mismatch fails with `<Class> verification evidence was tested against <your revision>, but the current source revision is <current>`. If the evidence genuinely reflects the current source and only the recorded label is wrong, copy the `sha256:...` value from the error message into `testedSourceRevision` on EVERY evidence entry — only the first stale entry is reported — then retry. If the source changed after the evidence was produced, do not relabel: re-produce the evidence (e.g. rerun `gsd_uat_exec`) against the current source. Entries may be reused across attempts only while the source is genuinely unchanged.

**DB access safety:** Do NOT query `.gsd/gsd.db` directly via `sqlite3` or `node -e require('better-sqlite3')` - the engine owns the WAL connection. Use `gsd_milestone_status` for milestone and slice state. Data is already inlined or available via `gsd_*` tools. Direct DB access risks WAL corruption and bypasses validation.

If verdict is `needs-remediation`:

- First call `gsd_validate_milestone` to persist this failed validation verdict.
- Then use `gsd_reassess_roadmap` to add remediation slices instead of editing `{{roadmapPath}}` manually.
- Those slices will be planned and executed before validation re-runs.
- Remediation slices fix code, tests, or docs. Never make a `.gsd/` planning artifact (SUMMARY, ASSESSMENT, PLAN, …) a remediation deliverable: those are preloaded as context and rewritten by workflow tools on the next validation pass, so a task that lists one as an input, file, or expected output cannot pass pre-execution checks.

**You MUST call `gsd_validate_milestone` before finishing. Do not manually write `{{validationPath}}`.**

**File system safety:** When scanning milestone directories, use `find .gsd -type f` first and read only files. In flat-phase projects, `.gsd/phases/<NN>-<slug>/` is a directory, not an artifact. Never pass a directory path such as a phase directory, `tasks/`, or `slices/` directly to `read`, `readFile`, or `readFileSync`.

When done, say: "Milestone {{milestoneId}} validation complete — verdict: <verdict>." Say this exactly once — if you already said it in a prior message, do not repeat it.
