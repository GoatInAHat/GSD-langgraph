"""The ``.gsd/`` projection renders what gsd-pi's renderers render for the same rows (ported from gsd-pi's own tests)."""

from __future__ import annotations

import re
from typing import Any

from gsd_langgraph.pi.render import (
    render_captures,
    render_decisions,
    render_milestone_summary,
    render_overrides,
    render_requirements,
    render_roadmap,
    render_slice_plan,
    render_slice_summary,
    render_state,
    render_task_plan,
    render_task_summary,
    render_uat,
    render_validation,
)
from gsd_langgraph.pi.state import (
    Capture,
    Decision,
    Gate,
    Milestone,
    Override,
    PiRows,
    Position,
    Requirement,
    Slice,
    Task,
)


def extract_section(content: str, heading: str) -> str | None:
    lines = content.split("\n")
    try:
        start = lines.index(f"## {heading}")
    except ValueError:
        return None
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return "\n".join(lines[start + 1 : end])


def gate(gate_id: str, scope: str, verdict: str, findings: str, task_id: str = "") -> Gate:
    return Gate(
        milestone_id="M001",
        slice_id="S01",
        gate_id=gate_id,
        scope=scope,  # type: ignore[arg-type]
        task_id=task_id,
        status="complete",
        verdict=verdict,
        rationale="Concern recorded." if verdict == "flag" else "No concern.",
        findings=findings,
    )


def whitespace_plan(description_lines: list[str]) -> str:
    slice_ = Slice(milestone_id="M001", id="S01", title="Set up tooling", risk="low", demo="build runs")
    task = Task(
        milestone_id="M001",
        slice_id="S01",
        id="T01",
        title="Init repo",
        description="\n".join(description_lines),
    )
    return render_slice_plan(slice_, [task], [])


def decision(**fields: Any) -> Decision:
    base: dict[str, Any] = {
        "id": "D001",
        "when_context": "M001",
        "scope": "library",
        "decision": "SQLite library",
        "choice": "better-sqlite3",
        "rationale": "Sync API",
        "revisable": "No",
        "made_by": "collaborative",
    }
    return Decision(**{**base, **fields})


def decisions_rows(*items: Decision) -> PiRows:
    return PiRows(decisions={d.id: d for d in items})


SAMPLE_DECISIONS = [
    decision(),
    decision(
        id="D002",
        scope="arch",
        decision="DB location",
        choice=".gsd/gsd.db",
        rationale="Derived state",
        made_by="agent",
    ),
    decision(
        id="D003",
        when_context="M001/S01",
        scope="impl",
        decision="Provider strategy (amends D001)",
        choice="node:sqlite fallback",
        rationale="Zero deps",
        revisable="Yes",
        made_by="human",
    ),
]


def requirement(**fields: Any) -> Requirement:
    return Requirement(**fields)


SAMPLE_REQUIREMENTS = [
    requirement(
        id="R001",
        **{"class": "core-capability"},
        status="active",
        description="A SQLite database with typed wrappers",
        why="Foundation for storage",
        source="user",
        primary_owner="M001/S01",
        supporting_slices="none",
        validation="S01 verified",
        notes="WAL mode enabled",
    ),
    requirement(
        id="R002",
        **{"class": "failure-visibility"},
        status="validated",
        description="Falls back to markdown if SQLite unavailable",
        why="Must not break on exotic platforms",
        source="user",
        primary_owner="M001/S01",
        supporting_slices="M001/S03",
        validation="S03 validated",
        notes="Transparent fallback",
    ),
    requirement(
        id="R030",
        **{"class": "differentiator"},
        status="deferred",
        description="Vector search support",
        why="Semantic retrieval",
        source="user",
        primary_owner="none",
        supporting_slices="none",
        validation="unmapped",
        notes="Deferred to M002",
    ),
    requirement(
        id="R040",
        **{"class": "anti-feature"},
        status="out-of-scope",
        description="GUI dashboard",
        why="CLI-first design",
        source="user",
        primary_owner="none",
        supporting_slices="none",
        validation="",
        notes="",
    ),
]


def requirements_rows(items: list[Requirement]) -> PiRows:
    return PiRows(requirements={r.id: r for r in items})


def widget_task(**summary_overrides: Any) -> Task:
    summary: dict[str, Any] = {
        "oneLiner": "Implement widget parser",
        "narrative": "Added a recursive descent parser for widget DSL.",
        "verification": "All 42 unit tests pass; linter clean.",
        "deviations": "Switched from PEG to hand-rolled parser for perf.",
        "knownIssues": "No known issues.",
        "keyFiles": ["src/parser.ts", "src/lexer.ts"],
        "keyDecisions": ["Hand-rolled parser over PEG for 3x throughput"],
        "verificationEvidence": [
            {"command": "npm test", "exitCode": 0, "verdict": "42/42 passed ✅", "durationMs": 3200},
            {"command": "npm run lint", "exitCode": 0, "verdict": "No warnings ✅", "durationMs": 1100},
        ],
    }
    summary.update(summary_overrides)
    return Task(
        milestone_id="M001",
        slice_id="S01",
        id="T01",
        title="Implement widget parser",
        status="complete",
        summary=summary,
    )


def test_slice_plan_preserves_task_descriptions_without_leaking_nested_headings() -> None:
    """markdown-renderer.test.ts: 'markdown-renderer: slice plan preserves task descriptions without leaking nested headings'.

    The parsePlan description assertions are asserted on the indented description lines of the rendered plan.
    """
    slice_ = Slice(
        milestone_id="M001",
        id="S01",
        title="Working app",
        demo="The app works.",
        goal="Build a small app.",
        success_criteria="Not provided.",
        proof_level="Not provided.",
        integration_closure="N/A",
        observability_impact="None",
    )
    description = "\n".join(
        [
            "Create the static app files.",
            "",
            "## Steps",
            "",
            "- Create the HTML shell.",
            "- Wire browser storage.",
            "",
            "## Must-Haves",
            "",
            "- Adding an item updates the list.",
        ]
    )
    task = Task(
        milestone_id="M001",
        slice_id="S01",
        id="T01",
        title="Build app",
        description=description,
        estimate="30m",
        files=["index.html", "app.js", "style.css"],
        verify="open index.html",
        inputs=[".gitignore"],
        expected_output=["index.html", "app.js", "style.css"],
    )
    plan = render_slice_plan(slice_, [task], [])
    assert not re.search(r"Not provided", plan, re.IGNORECASE)
    assert not re.search(r"^## Steps$", plan, re.MULTILINE)
    assert len(re.findall(r"^## Must-Haves$", plan, re.MULTILINE)) == 1
    block = plan.split("<tasks>\n")[1].split("</tasks>")[0]
    for text in (
        "Create the static app files.",
        "Create the HTML shell.",
        "Wire browser storage.",
        "Adding an item updates the list.",
    ):
        assert text in block


def test_render_plan_from_db_creates_parse_compatible_slice_plan() -> None:
    """markdown-renderer.test.ts: 'markdown-renderer: renderPlanFromDb creates parse-compatible slice plan + task plan files' (skipped upstream).

    Only the slice plan content assertions are ported: goal, demo, two must-haves, two tasks, files and verify lines.
    """
    slice_ = Slice(
        milestone_id="M001",
        id="S02",
        title="DB-backed planning",
        demo="Rendered plans exist on disk.",
        goal="Render slice plans from DB state.",
        success_criteria="- Slice plan stays parse-compatible\n- Task plan files are regenerated",
        proof_level="integration",
        integration_closure="Wires DB planning rows to markdown artifacts.",
        observability_impact="- Run renderer contract tests\n- Inspect stale-render diagnostics on mismatch",
    )
    tasks = [
        Task(
            milestone_id="M001",
            slice_id="S02",
            id="T01",
            title="Render slice plan",
            description="Implement the DB-backed slice plan renderer.",
            estimate="45m",
            files=["src/resources/extensions/gsd/markdown-renderer.ts"],
            verify="node --test markdown-renderer.test.ts",
        ),
        Task(
            milestone_id="M001",
            slice_id="S02",
            id="T02",
            title="Render task plan",
            description="Emit the task plan file with conservative frontmatter.",
            estimate="30m",
            files=["src/resources/extensions/gsd/files.ts"],
            verify="node --test auto-recovery.test.ts",
        ),
    ]
    plan = render_slice_plan(slice_, tasks, [])
    assert plan.startswith("# S02: DB-backed planning\n")
    assert "**Goal:** Render slice plans from DB state.\n**Demo:** Rendered plans exist on disk.\n" in plan
    must_haves = extract_section(plan, "Must-Haves") or ""
    assert [ln for ln in must_haves.split("\n") if ln] == [
        "- Slice plan stays parse-compatible",
        "- Task plan files are regenerated",
    ]
    assert "- [ ] **T01**: Render slice plan _(45m)_" in plan
    assert "- [ ] **T02**: Render task plan _(30m)_" in plan
    assert "DB-backed slice plan renderer" in plan
    assert "  - Files: `src/resources/extensions/gsd/markdown-renderer.ts`" in plan
    assert "  - Verify: node --test markdown-renderer.test.ts" in plan
    assert "<tasks>" in plan and "</tasks>" in plan


def test_render_plan_from_db_marks_flagged_slice_gates() -> None:
    """markdown-renderer.test.ts: 'markdown-renderer: renderPlanFromDb marks flagged slice gates'."""
    slice_ = Slice(
        milestone_id="M001",
        id="S01",
        title="Risky slice",
        demo="Reviewers can see flagged gates.",
        goal="Persist gate concern state.",
        success_criteria="- Flagged gates stay visible",
    )
    task = Task(milestone_id="M001", slice_id="S01", id="T01", title="Render gate state")
    findings = "- Shared gate findings."
    gates = [gate("Q3", "slice", "flag", findings), gate("Q4", "slice", "pass", findings)]
    content = render_slice_plan(slice_, [task], gates)
    threat_surface = extract_section(content, "Threat Surface")
    requirement_impact = extract_section(content, "Requirement Impact")
    assert threat_surface is not None and requirement_impact is not None
    assert "> **Warning:** Verdict: flag - concerns recorded below" in threat_surface
    assert findings in threat_surface
    assert "Verdict: flag" not in requirement_impact
    assert findings in requirement_impact


def test_render_task_plan_from_db_marks_flagged_task_gates() -> None:
    """markdown-renderer.test.ts: 'markdown-renderer: renderTaskPlanFromDb marks flagged task gates'."""
    task = Task(
        milestone_id="M001",
        slice_id="S01",
        id="T01",
        title="Task gate render",
        description="Render task quality gates.",
    )
    findings = "- Same task findings."
    gates = [gate("Q5", "task", "flag", findings, "T01"), gate("Q6", "task", "pass", findings, "T01")]
    content = render_task_plan(task, gates)
    failure_modes = extract_section(content, "Failure Modes")
    load_profile = extract_section(content, "Load Profile")
    assert failure_modes is not None and load_profile is not None
    assert "> **Warning:** Verdict: flag - concerns recorded below" in failure_modes
    assert findings in failure_modes
    assert "Verdict: flag" not in load_profile
    assert findings in load_profile


def test_whitespace_plan_tasks_block_keeps_blank_description_lines_truly_empty() -> None:
    """markdown-renderer-whitespace.test.ts: 'markdown-renderer whitespace (#2128) plan <tasks> block keeps blank description lines truly empty'."""
    lines = whitespace_plan(["First paragraph of the task.", "", "Second paragraph of the task."]).split("\n")
    assert [ln for ln in lines if re.fullmatch(r"\s+", ln)] == []
    first = lines.index("  First paragraph of the task.")
    second = lines.index("  Second paragraph of the task.")
    assert second - first == 2
    assert lines[first + 1] == ""


def test_whitespace_only_and_crlf_blank_separators_render_truly_empty() -> None:
    """markdown-renderer-whitespace.test.ts: 'markdown-renderer whitespace (#2128) whitespace-only and CRLF blank separators render truly empty'."""
    lines = whitespace_plan(["Para A.", "   ", "\r", "Para B."]).split("\n")
    assert [ln for ln in lines if re.fullmatch(r"\s+", ln)] == []
    first = lines.index("  Para A.")
    second = lines.index("  Para B.")
    assert second - first == 3
    assert lines[first + 1 : second] == ["", ""]


def test_roadmap_render_sanitizes_title_and_normalizes_invalid_risk() -> None:
    """markdown-renderer.test.ts: 'markdown-renderer: roadmap render sanitizes title and normalizes invalid risk (#230)'."""
    slice_ = Slice(
        milestone_id="M001",
        id="S01",
        title="Title with `ticks` | pipes\nand newline",
        risk="this is invalid risk prose with | and `code`",
        demo="Works",
    )
    content = render_roadmap(Milestone(id="M001", title="Test"), [slice_])
    slice_line = next((ln for ln in content.split("\n") if "**S01:" in ln), None)
    assert slice_line is not None
    assert "\n" not in slice_line
    assert "|" not in slice_line
    assert "`ticks`" not in slice_line
    assert "`risk:medium`" in slice_line


def test_roadmap_render_is_the_pre_stamp_format() -> None:
    """markdown-renderer.test.ts: 'markdown-renderer: roadmap render is byte-identical to the pre-stamp format plus one stamp line'.

    Declared difference: the port has no state-version stamp, so the whole render equals the pre-stamp bytes.
    """
    slices = [
        Slice(milestone_id="M001", id="S01", title="Core", status="complete"),
        Slice(milestone_id="M001", id="S02", title="Render", status="pending"),
    ]
    expected = "\n".join(
        [
            "# M001: Test",
            "",
            "**Vision:**",
            "",
            "## Slices",
            "",
            "- [x] **S01: Core** `risk:medium` `depends:[]`",
            "  > After this:",
            "",
            "- [ ] **S02: Render** `risk:medium` `depends:[]`",
            "  > After this:",
            "",
        ]
    )
    assert render_roadmap(Milestone(id="M001", title="Test"), slices) == expected


def test_roadmap_from_db_renders_a_planned_milestone_without_trailing_whitespace() -> None:
    """markdown-renderer.test.ts: 'markdown-renderer: renderRoadmapFromDb renders a planned milestone (≥1 slice)'."""
    content = render_roadmap(
        Milestone(id="M016", title="Planned"), [Slice(milestone_id="M016", id="S01", title="First slice")]
    )
    assert "## Slices" in content
    assert "S01" in content
    assert "**Vision:**\n" in content
    assert "  > After this:\n" in content
    assert not re.search(r"[ \t]$", content, re.MULTILINE)


def test_roadmap_from_db_renders_milestone_with_vision_but_zero_slices() -> None:
    """markdown-renderer.test.ts: 'markdown-renderer: renderRoadmapFromDb renders milestone with vision but zero slices'."""
    content = render_roadmap(Milestone(id="M017", title="Visionary", vision="A slice-less milestone"), [])
    assert "A slice-less milestone" in content


def test_roadmap_render_does_not_grow_the_milestone_title_prefix() -> None:
    """markdown-renderer.test.ts: 'markdown-renderer: ROADMAP render-import round-trip does not grow M### title prefix (#1592)'.

    Only the renderer half is ported (the importer half is about the database).
    """
    slices = [Slice(milestone_id="M001", id="S01", title="First Slice", status="complete")]
    prefixed = render_roadmap(Milestone(id="M001", title="M001: M001: Clean Title"), slices)
    assert prefixed.split("\n")[0] == "# M001: Clean Title"
    for _ in range(3):
        assert (
            render_roadmap(Milestone(id="M001", title="Clean Title"), slices).split("\n")[0]
            == "# M001: Clean Title"
        )


def test_render_summary_content_empty_duration_and_completed_at_emit_bare_keys() -> None:
    """workflow-projections.test.ts: 'renderSummaryContent: empty duration and completed_at emit bare frontmatter keys with no trailing space'.

    Declared difference: the port's task summary always renders duration and completed_at empty, which is this test's case.
    """
    content = render_task_summary(widget_task())
    lines = content.split("\n")
    assert "duration:" in lines
    assert "completed_at:" in lines
    assert "duration: \n" not in content
    assert "completed_at: \n" not in content


def test_render_state_content_names_the_active_milestone_from_the_rows() -> None:
    """workflow-projections.test.ts: 'workflow-projections: renderStateProjection writes active milestone from DB when manifest matches'.

    The state is derived from rows and a position instead of from the database through deriveState.
    """
    rows = PiRows(milestones={"M001": Milestone(id="M001", title="DB Milestone", status="active")})
    position = Position(phase="pre-planning", milestone="M001", milestone_title="DB Milestone")
    content = render_state(rows, position)
    assert "**Active Milestone:** M001: DB Milestone" in content
    assert "**M001:** DB Milestone" in content


def test_summary_render_parity_sections_and_frontmatter() -> None:
    """summary-render-parity.test.ts: the ## Verification, ## Files Created/Modified, bold one-liner, YAML key_files and key_decisions, and unquoted frontmatter assertions (#2720)."""
    output = render_task_summary(widget_task())
    assert "## Verification" in output
    assert "## Files Created/Modified" in output
    assert "`src/parser.ts`" in output
    assert "**Implement widget parser**" in output
    assert "key_files:\n  - src/parser.ts\n  - src/lexer.ts" in output
    assert "key_decisions:\n  - Hand-rolled parser over PEG for 3x throughput" in output
    assert 'verification_result: "' not in output
    assert 'duration: "' not in output


def test_summary_render_parity_verification_evidence_table() -> None:
    """summary-render-parity.test.ts: the ## Verification Evidence assertions with evidence given and with an empty evidence array (#2720)."""
    output = render_task_summary(widget_task())
    assert "## Verification Evidence" in output
    assert "npm test" in output
    assert "| Exit Code |" in output or "exit_code" in output or "Exit Code" in output
    empty = render_task_summary(widget_task(verificationEvidence=[]))
    assert "No verification commands discovered" in empty


def test_summary_render_parity_empty_fields_and_dropped_slice_keys() -> None:
    """summary-render-parity.test.ts: Deviations 'None.', Known Issues section, '(none)' key_files, and the absent slice-only frontmatter keys (#2720)."""
    bare = render_task_summary(widget_task(deviations="", knownIssues="", keyFiles=[]))
    assert "## Deviations" in bare
    assert "None." in bare
    assert "## Known Issues" in bare
    assert "key_files:\n  - (none)" in bare
    output = render_task_summary(widget_task())
    for key in (
        "provides:",
        "requires:",
        "affects:",
        "patterns_established:",
        "drill_down_paths:",
        "observability_surfaces:",
    ):
        assert key not in output


def test_generate_decisions_md_format() -> None:
    """db-writer.test.ts: 'db-writer generateDecisionsMd format'."""
    md = render_decisions(decisions_rows(*SAMPLE_DECISIONS))
    assert md.startswith("# Decisions Register\n")
    assert "<!-- Append-only" in md
    assert "| # | When | Scope" in md
    assert "| --- | --- |" in md
    assert "|---|" not in md
    assert "| Made By |" in md


def test_generate_decisions_md_round_trips_the_cells_of_every_row() -> None:
    """db-writer.test.ts: 'db-writer generateDecisionsMd round-trip'.

    parseDecisionsTable is not ported: each row is split on its structural separators and compared with the decision.
    """
    md = render_decisions(decisions_rows(*SAMPLE_DECISIONS))
    rows = [ln for ln in md.split("\n") if re.match(r"\| D\d+ \|", ln)]
    assert len(rows) == len(SAMPLE_DECISIONS)
    for line, d in zip(rows, SAMPLE_DECISIONS, strict=True):
        cells = [c.strip() for c in line.strip("|").split(" | ")]
        assert cells == [
            d.id,
            d.when_context,
            d.scope,
            d.decision,
            d.choice,
            d.rationale,
            d.revisable,
            d.made_by,
        ]


def test_generate_decisions_md_empty_input() -> None:
    """db-writer.test.ts: 'db-writer generateDecisionsMd empty input'."""
    md = render_decisions(PiRows())
    assert "| # | When | Scope" in md
    assert [ln for ln in md.split("\n") if re.match(r"\| D\d+ \|", ln)] == []


def test_generate_decisions_md_pipe_escaping() -> None:
    """db-writer.test.ts: 'db-writer generateDecisionsMd pipe escaping'."""
    md = render_decisions(decisions_rows(decision(scope="arch", decision="Choice A | Choice B comparison")))
    row = next(ln for ln in md.split("\n") if ln.startswith("| D001 |"))
    assert "Choice A \\| Choice B comparison" in row


def test_generate_decisions_md_keeps_multi_line_rationale_inside_one_table_row() -> None:
    """db-writer.test.ts: 'db-writer generateDecisionsMd keeps multi-line rationale inside one table row (#2422)'."""
    md = render_decisions(
        decisions_rows(
            decision(scope="arch", rationale="\n".join(["para one.", "", "para two | with pipe."]))
        )
    )
    rows = [ln for ln in md.split("\n") if ln.startswith("| D001 |")]
    assert len(rows) == 1
    structural = len(re.findall(r"\|", rows[0].replace("\\|", "")))
    assert structural == 9
    assert "para one.<br><br>para two \\| with pipe." in rows[0]


def test_generate_decisions_md_keeps_the_table_contiguous_for_multi_line_fields() -> None:
    """db-writer.test.ts: 'db-writer generateDecisionsMd keeps the table contiguous when an earlier decision has a multi-line field (#2422)'."""
    first = decision(rationale="para one.\n\npara two.")
    second = SAMPLE_DECISIONS[1]
    lines = render_decisions(decisions_rows(first, second)).split("\n")
    separator = next(i for i, ln in enumerate(lines) if ln.startswith("| --- |"))
    after = lines[separator + 1 : -1]
    assert len(after) == 2
    assert all(ln.startswith("| ") for ln in after)


def test_generate_decisions_md_converts_crlf_to_a_single_br() -> None:
    """db-writer.test.ts: 'db-writer generateDecisionsMd converts CRLF to a single <br> with no stray carriage returns (#2422)'."""
    md = render_decisions(decisions_rows(decision(rationale="para one.\r\npara two")))
    assert "para one.<br>para two" in md
    assert "\r" not in md


def test_generate_decisions_md_escapes_pipes_before_converting_newlines() -> None:
    """db-writer.test.ts: 'db-writer generateDecisionsMd escapes pipes before converting newlines (#2422)'."""
    md = render_decisions(decisions_rows(decision(rationale="a | b<br>c")))
    row = next(ln for ln in md.split("\n") if ln.startswith("| D001 |"))
    assert "a \\| b<br>c" in row
    assert "<br><br>" not in row


def test_generate_decisions_md_names_the_amended_decision_of_a_stored_supersede() -> None:
    """db-writer.ts decisionsWithAmendsTargets and decisionCellText, rendered through generateDecisionsMd.

    Not an upstream test: a decision whose id is another's superseded_by shows '(amends <id>)' unless its text names it.
    """
    old = decision(id="D001", superseded_by="D002")
    new = decision(id="D002", decision="Provider strategy")
    md = render_decisions(decisions_rows(old, new))
    assert "| Provider strategy (amends D001) |" in md
    named = decision(id="D003", decision="Other (amends D001)")
    named_md = render_decisions(decisions_rows(decision(id="D001", superseded_by="D003"), named))
    assert "| Other (amends D001) |" in named_md
    assert "(amends D001) (amends D001)" not in named_md


def test_generate_requirements_md_sections() -> None:
    """db-writer.test.ts: 'db-writer generateRequirementsMd sections'."""
    md = render_requirements(requirements_rows(SAMPLE_REQUIREMENTS))
    for heading in (
        "## Active",
        "## Validated",
        "## Deferred",
        "## Out of Scope",
        "## Traceability",
        "## Coverage Summary",
    ):
        assert heading in md


def test_generate_requirements_md_emits_empty_required_sections() -> None:
    """db-writer.test.ts: 'db-writer generateRequirementsMd emits empty required sections'."""
    md = render_requirements(requirements_rows([r for r in SAMPLE_REQUIREMENTS if r.status == "active"]))
    for heading in ("## Active", "## Validated", "## Deferred", "## Out of Scope"):
        assert heading in md


def test_generate_requirements_md_empty_input() -> None:
    """db-writer.test.ts: 'db-writer generateRequirementsMd empty input'."""
    md = render_requirements(PiRows())
    assert "### R" not in md
    for heading in ("## Active", "## Validated", "## Deferred", "## Out of Scope"):
        assert heading in md


def test_generate_requirements_md_round_trips_the_fields_of_every_requirement() -> None:
    """db-writer.test.ts: 'db-writer generateRequirementsMd round-trip'.

    parseRequirementsSections is not ported: each requirement's section is read back by its bullet lines, each under its status heading.
    """
    md = render_requirements(requirements_rows(SAMPLE_REQUIREMENTS))
    sections = {"active": "R001", "validated": "R002", "deferred": "R030", "out-of-scope": "R040"}
    headings = {
        "active": "Active",
        "validated": "Validated",
        "deferred": "Deferred",
        "out-of-scope": "Out of Scope",
    }
    for status, rid in sections.items():
        section = extract_section(md, headings[status]) or ""
        assert f"### {rid} — " in section
    for r in SAMPLE_REQUIREMENTS:
        start = md.index(f"### {r.id} — ")
        block = md[start : md.index("\n\n", start)]
        assert f"- Class: {r.cls}" in block
        assert f"- Description: {r.description}" in block
        assert f"- Why it matters: {r.why}" in block
        assert f"- Source: {r.source}" in block
        assert f"- Primary owning slice: {r.primary_owner}" in block
        assert f"- Supporting slices: {r.supporting_slices}" in block
        if r.notes:
            assert f"- Notes: {r.notes}" in block
    coverage = md.split("## Coverage Summary\n\n")[1]
    assert coverage == (
        "- Active requirements: 1\n- Mapped to slices: 1\n- Validated: 1 (R002)\n- Unmapped active requirements: 0\n"
    )


def test_captures_projection_creates_the_file_with_heading_entry_text_and_status() -> None:
    """captures.test.ts: 'captures: appendCapture creates CAPTURES.md on first call'.

    Declared difference: the render is that of a project with no existing CAPTURES.md.
    """
    rows = PiRows(
        captures={"CAP-1": Capture(id="CAP-1", text="first thought", captured_at="2026-01-01T00:00:00.000Z")}
    )
    content = render_captures(rows)
    assert "# Captures" in content
    assert "### CAP-1" in content
    assert "**Text:** first thought" in content
    assert "**Status:** pending" in content


def test_captures_projection_appends_each_capture_as_its_own_entry() -> None:
    """captures.test.ts: 'captures: appendCapture appends to existing file'.

    Declared difference: both captures are rendered together as with no existing file.
    """
    rows = PiRows(
        captures={
            "CAP-1": Capture(id="CAP-1", text="thought one"),
            "CAP-2": Capture(id="CAP-2", text="thought two"),
        }
    )
    content = render_captures(rows)
    assert "### CAP-1" in content and "### CAP-2" in content
    assert "**Text:** thought one" in content
    assert "**Text:** thought two" in content


def test_captures_projection_writes_a_value_with_a_line_break_as_one_field_line() -> None:
    """captures.test.ts: 'captures: a value with a line break is one field line, so a second render does not repeat it'.

    Declared difference: the second render is not ported; the first section is compared as a prefix of a render with two captures.
    """
    first = Capture(id="CAP-1", text="line one\nline two")
    one = render_captures(PiRows(captures={"CAP-1": first}))
    two = render_captures(
        PiRows(captures={"CAP-1": first, "CAP-2": Capture(id="CAP-2", text="another thought")})
    )
    assert re.search(r"^\*\*Text:\*\* line one line two$", one, re.MULTILINE)
    assert two.startswith(one)


def test_captures_projection_whole_file_of_two_captures() -> None:
    """captures.test.ts: 'captures: the render keeps every CAPTURES.md byte the database does not own'.

    Declared difference: no hand-written bytes exist to keep, so the expectation is the fresh file of the two captures that test creates.
    """
    rows = PiRows(
        captures={
            "CAP-1": Capture(
                id="CAP-1",
                text="first thought",
                captured_at="T1",
                status="resolved",
                classification="note",
                resolution="acknowledged",
                rationale="informational",
                resolved_at="T3",
            ),
            "CAP-2": Capture(id="CAP-2", text="second thought", captured_at="T2"),
        }
    )
    assert render_captures(rows) == "\n".join(
        [
            "# Captures",
            "",
            "Rendered from the GSD database; edits to the captures below are not read.",
            "",
            "### CAP-1",
            "**Text:** first thought",
            "**Captured:** T1",
            "**Status:** resolved",
            "**Classification:** note",
            "**Resolution:** acknowledged",
            "**Rationale:** informational",
            "**Resolved:** T3",
            "",
            "### CAP-2",
            "**Text:** second thought",
            "**Captured:** T2",
            "**Status:** pending",
            "",
        ]
    )


def test_overrides_projection_renders_change_scope_and_applied_at_from_the_rows() -> None:
    """overrides.test.ts: 'steer overrides in the database the projection worker renders OVERRIDES.md from the database'.

    Declared difference: the render is that of a project with no existing OVERRIDES.md; the whole file is compared, with the block shapes of the file the older release wrote (LEGACY_OVERRIDES). Rewrite-attempts has no row field in the port and is not asserted.
    """
    rows = PiRows(
        overrides={
            "O1": Override(
                id="O1",
                content="Prefer server components",
                issued_at="2026-03-13T09:00:00.000Z",
                resolved=True,
                applied_at="M001/S01/T01",
            ),
            "O2": Override(
                id="O2",
                content="Legacy active override",
                issued_at="2026-03-14T10:00:00.000Z",
                applied_at="M001/S01/T02",
            ),
        }
    )
    content = render_overrides(rows)
    assert re.search(r"\*\*Change:\*\* Prefer server components", content)
    assert content == "\n".join(
        [
            "# GSD Overrides",
            "",
            "User-issued overrides that supersede plan document content.",
            "Rendered from the GSD database; edits to the overrides below are not read.",
            "",
            "---",
            "",
            "## Override: 2026-03-13T09:00:00.000Z",
            "",
            "**Change:** Prefer server components",
            "**Scope:** resolved",
            "**Applied-at:** M001/S01/T01",
            "",
            "---",
            "",
            "## Override: 2026-03-14T10:00:00.000Z",
            "",
            "**Change:** Legacy active override",
            "**Scope:** active",
            "**Applied-at:** M001/S01/T02",
            "",
            "---",
            "",
        ]
    )


def test_task_summary_whole_document_from_the_template_literal() -> None:
    """Whole-document check of renderSummaryContent (workflow-projections.ts:228), expanded by hand from its template literal.

    Declared difference: duration and completed_at are empty.
    """
    task = Task(
        milestone_id="M001",
        slice_id="S01",
        id="T01",
        title="Add parser",
        status="complete",
        summary={
            "oneLiner": "Parser added",
            "narrative": "Wrote it.",
            "verification": "tests pass",
            "keyFiles": ["src/a.py", "src/b.py"],
            "keyDecisions": ["use PEG"],
            "verificationEvidence": [
                {"command": "pytest", "exitCode": 0, "verdict": "2 passed ✅", "durationMs": 1200}
            ],
        },
    )
    expected = "\n".join(
        [
            "---",
            "id: T01",
            "parent: S01",
            "milestone: M001",
            "key_files:",
            "  - src/a.py",
            "  - src/b.py",
            "key_decisions:",
            "  - use PEG",
            "duration:",
            "verification_result: passed",
            "completed_at:",
            "blocker_discovered: false",
            "---",
            "",
            "# T01: Parser added",
            "",
            "**Parser added**",
            "",
            "## What Happened",
            "",
            "Wrote it.",
            "",
            "## Verification",
            "",
            "tests pass",
            "",
            "## Verification Evidence",
            "",
            "| # | Command | Exit Code | Verdict | Duration |",
            "|---|---------|-----------|---------|----------|",
            "| 1 | `pytest` | 0 | 2 passed ✅ | 1200ms |",
            "",
            "## Deviations",
            "",
            "None.",
            "",
            "## Known Issues",
            "",
            "None.",
            "",
            "## Files Created/Modified",
            "",
            "- `src/a.py`",
            "- `src/b.py`",
            "",
        ]
    )
    assert render_task_summary(task) == expected


def test_slice_summary_and_uat_whole_documents_from_the_template_literals() -> None:
    """Whole-document check of renderSliceSummaryMarkdown and renderUatMarkdown (tools/complete-slice.ts:74, :222), expanded by hand from their template literals."""
    slice_ = Slice(
        milestone_id="M001",
        id="S01",
        title="Core",
        completed_at="2026-01-02T03:04:05Z",
        summary={
            "sliceId": "S01",
            "milestoneId": "M001",
            "sliceTitle": "Core",
            "oneLiner": "Core done",
            "narrative": "Built core.",
            "verification": "pytest ok",
            "provides": ["parser"],
            "requires": [{"slice": "S00", "provides": "schema"}],
            "keyFiles": ["a.py"],
            "patternsEstablished": ["pure renderers"],
            "requirementsAdvanced": [{"id": "R001", "how": "parsing works"}],
            "requirementsSurfaced": ["R009"],
            "operationalReadiness": "  ready  ",
            "knownLimitations": "Slow.",
            "filesModified": [{"path": "a.py", "description": "parser"}],
            "uatContent": "## Checks\n\n- ok",
        },
    )
    summary = "\n".join(
        [
            "---",
            "id: S01",
            "parent: M001",
            "milestone: M001",
            "provides:",
            "  - parser",
            "requires:",
            "  - slice: S00",
            "    provides: schema",
            "affects:",
            "  []",
            "key_files:",
            "  - a.py",
            "key_decisions: []",
            "patterns_established:",
            "  - pure renderers",
            "observability_surfaces:",
            "  - none",
            "drill_down_paths:",
            "  []",
            'duration: ""',
            "verification_result: passed",
            "completed_at: 2026-01-02T03:04:05Z",
            "blocker_discovered: false",
            "---",
            "",
            "# S01: Core",
            "",
            "**Core done**",
            "",
            "## What Happened",
            "",
            "Built core.",
            "",
            "## Verification",
            "",
            "pytest ok",
            "",
            "## Requirements Advanced",
            "",
            "- R001 — parsing works",
            "",
            "## Requirements Validated",
            "",
            "None.",
            "",
            "## New Requirements Surfaced",
            "",
            "- R009",
            "",
            "## Requirements Invalidated or Re-scoped",
            "",
            "None.",
            "",
            "## Operational Readiness",
            "",
            "ready",
            "",
            "## Deviations",
            "",
            "None.",
            "",
            "## Known Limitations",
            "",
            "Slow.",
            "",
            "## Follow-ups",
            "",
            "None.",
            "",
            "## Files Created/Modified",
            "",
            "- `a.py` — parser",
            "",
        ]
    )
    uat = "\n".join(
        [
            "# S01: Core — UAT",
            "",
            "**Milestone:** M001",
            "**Written:** 2026-01-02T03:04:05Z",
            "",
            "## Checks",
            "",
            "- ok",
            "",
        ]
    )
    assert render_slice_summary(slice_) == summary
    assert render_uat(slice_) == uat


def test_milestone_summary_whole_document_from_the_template_literal() -> None:
    """Whole-document check of renderMilestoneSummaryMarkdown (milestone-summary-projection.ts:87), expanded by hand from its template literal."""
    milestone = Milestone(
        id="M001",
        title="Shipping",
        completed_at="2026-02-03T04:05:06Z",
        summary={
            "title": "M001: M001: Shipping",
            "oneLiner": "Shipped",
            "narrative": "It shipped.",
            "keyDecisions": ["d1", "d2"],
            "keyFiles": [],
            "lessonsLearned": [],
            "successCriteriaResults": "all met",
            "definitionOfDoneResults": "",
            "requirementOutcomes": "",
            "deviations": "",
            "followUps": "next",
        },
    )
    expected = "\n".join(
        [
            "---",
            "id: M001",
            'title: "Shipping"',
            "status: complete",
            "completed_at: 2026-02-03T04:05:06Z",
            "key_decisions:",
            "  - d1",
            "  - d2",
            "key_files: []",
            "lessons_learned:",
            "  - (none)",
            "---",
            "",
            "# M001: Shipping",
            "",
            "**Shipped**",
            "",
            "## What Happened",
            "",
            "It shipped.",
            "",
            "## Success Criteria Results",
            "",
            "all met",
            "",
            "## Definition of Done Results",
            "",
            "Not provided.",
            "",
            "## Requirement Outcomes",
            "",
            "Not provided.",
            "",
            "## Deviations",
            "",
            "None.",
            "",
            "## Follow-ups",
            "",
            "next",
            "",
        ]
    )
    assert render_milestone_summary(milestone) == expected


def test_state_whole_document_from_the_template_literal() -> None:
    """Whole-document check of renderStateContent (workflow-projections.ts:281) with recentDecisions as state/derive/from-db.ts:140 formats them.

    Not an upstream test: the last five of seven decisions are listed.
    """
    rows = PiRows(
        milestones={
            "M001": Milestone(id="M001", title="Alpha", closed=True),
            "M002": Milestone(id="M002", title="Beta"),
        },
        requirements={
            "R001": Requirement(id="R001", status="active"),
            "R002": Requirement(id="R002", status="validated"),
        },
        decisions={
            f"D00{i}": Decision(id=f"D00{i}", when_context="M001", decision=f"x{i}", choice=f"y{i}")
            for i in range(1, 8)
        },
    )
    position = Position(
        phase="executing",
        milestone="M002",
        milestone_title="Beta",
        slice="S01",
        slice_title="Core",
        next_action="Execute T01",
    )
    expected = "\n".join(
        [
            "# GSD State",
            "",
            "**Active Milestone:** M002: Beta",
            "**Active Slice:** S01: Core",
            "**Phase:** executing",
            "**Requirements Status:** 1 active · 1 validated · 0 deferred · 0 out of scope",
            "",
            "## Milestone Registry",
            "- ✅ **M001:** Alpha",
            "- 🔄 **M002:** Beta",
            "",
            "## Recent Decisions",
            "- D003 (M001): x3 -> y3",
            "- D004 (M001): x4 -> y4",
            "- D005 (M001): x5 -> y5",
            "- D006 (M001): x6 -> y6",
            "- D007 (M001): x7 -> y7",
            "",
            "## Blockers",
            "- None",
            "",
            "## Next Action",
            "Execute T01",
            "",
        ]
    )
    assert render_state(rows, position) == expected


def test_validation_whole_document_from_the_template_literal() -> None:
    """``renderValidationMarkdown`` (tools/validate-milestone.ts:151): the class section only when given, the plan only for needs-remediation."""
    validation = {
        "milestoneId": "M001",
        "verdict": "needs-remediation",
        "remediationRound": 1,
        "successCriteriaChecklist": "- [x] a",
        "sliceDeliveryAudit": "S01 ok",
        "crossSliceIntegration": "fine",
        "requirementCoverage": "R001 covered",
        "verificationClasses": "contract: pass",
        "verdictRationale": "one gap",
        "remediationPlan": "add S02",
    }
    milestone = Milestone(id="M001", validation=validation)
    assert render_validation(milestone) == (
        "---\nverdict: needs-remediation\nremediation_round: 1\n---\n\n# Milestone Validation: M001\n\n"
        "## Success Criteria Checklist\n- [x] a\n\n## Slice Delivery Audit\nS01 ok\n\n"
        "## Cross-Slice Integration\nfine\n\n## Requirement Coverage\nR001 covered\n\n"
        "## Verification Class Compliance\ncontract: pass\n\n\n## Verdict Rationale\none gap\n"
        "\n## Remediation Plan\nadd S02\n"
    )
    passing = Milestone(id="M001", validation={**validation, "verdict": "pass", "verificationClasses": ""})
    text = render_validation(passing)
    assert "## Verification Class Compliance" not in text and "## Remediation Plan" not in text
    assert "## Requirement Coverage\nR001 covered\n\n\n## Verdict Rationale\none gap\n" in text
