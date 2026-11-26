⚡ Prior exploration detected:
{{#if spike_skill}}  ✓ Spike findings skill: {{spike_skill}} — validated patterns from experiments{{/if}}
{{#if sketch_skill}}  ✓ Sketch findings skill: {{sketch_skill}} — validated design decisions{{/if}}
{{#if raw_spikes}}  ◆ Raw spikes in .planning/spikes/ — consider `/gsd:spike --wrap-up` to package findings{{/if}}
{{#if raw_sketches}}  ◆ Raw sketches in .planning/sketches/ — consider `/gsd:sketch --wrap-up` to package findings{{/if}}

These findings will be incorporated into project context and available to planning agents.
