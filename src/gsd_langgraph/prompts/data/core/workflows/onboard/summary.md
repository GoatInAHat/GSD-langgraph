# Onboarding Summary

## Project State
- PROJECT.md: {{#if project_exists}}present{{else}}missing{{/if}}
- REQUIREMENTS.md: {{#if requirements_exists}}present{{else}}missing{{/if}}
- ROADMAP.md: {{#if roadmap_exists}}present{{else}}missing{{/if}}
- STATE.md: {{#if state_exists}}present{{else}}missing{{/if}}

## Codebase Context
- Brownfield repo: {{#if is_brownfield}}yes{{else}}no{{/if}}
- Map readiness: {{map_readiness}}
- Codebase map: {{codebase_map_summary_status}}
- Fast map available: {{#if has_fast_codebase_map}}yes{{else}}no{{/if}}

## Docs Context
- Existing ADR/PRD/SPEC/RFC candidates: {{doc_candidate_count}}

## Recommended Next Step
- {{manager_command}}
