Execute quick-batch item {{quick_id}}.

<required_reading>
- {{item_dir}}/{{quick_id}}-PLAN.md (Plan)
- {{state_path}} (Project state — READ ONLY, do not write it)
- ./CLAUDE.md or ./.claude/CLAUDE.md (if exists)
</required_reading>

{{agent_skills_executor}}

<submodule_commit_guard>
SUBMODULE_PATHS for this project: {{submodule_paths}}

If SUBMODULE_PATHS is non-empty, you MUST run this fail-loud guard immediately
before EVERY git commit you create during this quick task (after `git add`,
before `git commit`). Quick mode does not have a pre-declared files_modified
list, so the guard runs at commit time:

```bash
SUBMODULE_PATHS="{{submodule_paths}}"
if [ -n "$SUBMODULE_PATHS" ]; then
  STAGED=$(git diff --cached --name-only)
  for sm_raw in $SUBMODULE_PATHS; do
    sm="${sm_raw#./}"
    sm="${sm%/}"
    [ -z "$sm" ] && continue
    for f_raw in $STAGED; do
      f="${f_raw#./}"
      f="${f%/}"
      case "$f" in
        "$sm"|"$sm"/*)
          echo "ABORT: staged path $f_raw falls inside submodule $sm — worktree-isolated commits cannot safely span submodule boundaries. Re-run with workflow.use_worktrees=false." >&2
          exit 1 ;;
      esac
    done
  done
fi
```

If the guard aborts, do NOT attempt the commit, do NOT remove the staged files,
and do NOT continue subsequent tasks. Surface the abort message in your
SUMMARY.md and stop — the user must rerun with worktrees disabled.
</submodule_commit_guard>

<constraints>
- Execute all tasks in the plan; commit each task atomically
- Create summary at: {{item_dir}}/{{quick_id}}-SUMMARY.md with `status: complete` in frontmatter
- NEVER invoke /gsd:quick or any other GSD command — you are a leaf, not a coordinator
- NEVER write .planning/quick-batches/{{batch_id}}/BATCH.json
- Do NOT update STATE.md or ROADMAP.md — the orchestrator owns those writes after every item in this dispatch round completes (ADR-1239 single-writer invariant)
- Do NOT commit docs artifacts (SUMMARY.md, STATE.md, PLAN.md) — the orchestrator commits them at completion
</constraints>
