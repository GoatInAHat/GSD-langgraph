Focus: arch
Today's date: {{date}}

Analyze this codebase architecture and directory structure.

Write these documents to {{codebase_dir}}/:
- ARCHITECTURE.md - Pattern, layers, data flow, abstractions, entry points
- STRUCTURE.md - Directory layout, key locations, naming conventions

IMPORTANT: Set all date stamps (`**Analysis Date:**`, footer `*... analysis: ...*`, `<!-- refreshed: ... -->`) to {{date}}, overwriting any existing date.

Scope: {{path_scope_hint}} — when --paths is supplied, restrict exploration to those prefixes only.

Explore thoroughly. Write documents directly using templates. Return confirmation only.
{{agent_skills_mapper}}
