"""milestone, windows, workstreams, research, agent-skills, generate-claude-md and the absent tools."""

from __future__ import annotations

import json

from .conftest import SUMMARY, VERIFICATION, parsed


async def test_milestone_complete_needs_confirm_and_archives(project, gsd) -> None:
    refused = await gsd(project, "milestone", "complete", "v1.0")
    assert refused.exit_code == 1 and "--confirm" in refused.stderr
    dry = parsed(await gsd(project, "milestone", "complete", "v1.0", "--dry-run", "--force"))
    assert dry["dry_run"] is True and dry["phases"] == 1
    for name, text in (("01-01-SUMMARY.md", SUMMARY), ("01-VERIFICATION.md", VERIFICATION)):
        project.resolve(f".planning/phases/01-foundation/{name}").write_text(text)
    done = parsed(
        await gsd(project, "milestone", "complete", "v1.0", "--confirm", "--force", "--name", "Demo")
    )
    assert done["milestones_updated"] is True
    assert project.resolve(".planning/milestones/v1.0-ROADMAP.md").exists()
    assert project.resolve(".planning/MILESTONES.md").exists()


async def test_windows_ledger_round_trip(project, gsd) -> None:
    empty = json.loads((await gsd(project, "windows", "status")).stdout)
    assert empty["ledger"]["open_count"] == 0
    added = json.loads(
        (
            await gsd(
                project,
                "windows",
                "append",
                "--kind",
                "todo",
                "--phase",
                "1",
                "--description",
                "wire it",
                "--file",
                "src/a.py",
                "--line",
                "3",
            )
        ).stdout
    )
    assert added["entry"]["id"] == 1 and added["ledger"]["open_count"] == 1
    assert (await gsd(project, "windows", "waive", "1", "")).exit_code == 1
    waived = json.loads((await gsd(project, "windows", "waive", "1", "accepted debt")).stdout)
    assert waived["ledger"]["waived_count"] == 1
    again = await gsd(project, "windows", "fixed", "1")
    assert again.exit_code == 1 and "already waived" in again.stderr
    assert (
        await gsd(project, "windows", "append", "--kind", "nope", "--phase", "1", "--description", "x")
    ).exit_code == 1


async def test_agent_skills_block_and_warnings(project, gsd) -> None:
    project.resolve(".agents/skills/mine").mkdir(parents=True)
    project.resolve(".agents/skills/mine/SKILL.md").write_text("---\nname: mine\ndescription: d\n---\n")
    project.resolve(".planning/config.json").write_text(
        json.dumps({"agent_skills": {"gsd-executor": [".agents/skills/mine", ".agents/skills/gone"]}})
    )
    out = await gsd(project, "agent-skills", "gsd-executor")
    assert (
        out.stdout
        == "<agent_skills>\nRead these user-configured skills:\n- @.agents/skills/mine/SKILL.md\n</agent_skills>"
    )
    assert 'Skill not found at ".agents/skills/gone/SKILL.md"' in out.stderr
    info = parsed(await gsd(project, "agent-skills", "gsd-executor", "--json"))
    assert info["reason"] == "resolved" and info["skills_count"] == 2
    assert parsed(await gsd(project, "agent-skills", "gsd-verifier", "--json"))["reason"] == "not_configured"
    assert (await gsd(project, "agent-skills")).stdout == '""'


async def test_generate_claude_md_writes_the_configured_instruction_file(project, gsd) -> None:
    out = parsed(await gsd(project, "generate-claude-md"))
    assert out["claude_md_path"] == "AGENTS.md" and out["action"] == "created"
    text = project.resolve("AGENTS.md").read_text()
    assert "<!-- GSD:project-start" in text and "**Demo**" in text and "A demo project." in text
    assert "## GSD Workflow Enforcement" in text and "`/gsd:quick`" in text and "formatGsdSlash" not in text
    again = parsed(await gsd(project, "generate-claude-md"))
    assert again["action"] == "updated"
    project.resolve("AGENTS.md").write_text("hand written\n")
    skipped = parsed(await gsd(project, "generate-claude-md"))
    assert skipped["action"] == "skipped"
    project.resolve(".planning/config.json").write_text(json.dumps({"instruction_file": "docs/RULES.md"}))
    assert parsed(await gsd(project, "generate-claude-md"))["claude_md_path"] == "docs/RULES.md"
    assert (await gsd(project, "project-instruction-file")).stdout == "docs/RULES.md\n"


async def test_research_plan_store_and_confidence(project, gsd) -> None:
    project.resolve("in.json").write_text(
        json.dumps({"ecosystem": "npm", "questions": [{"text": "How does X work?", "kind": "docs"}]})
    )
    plan = parsed(await gsd(project, "research-plan", "--input", "in.json"))
    item = plan["items"][0]
    assert item["fetch"]["provider"] == "context7" and len(item["key"]) == 64
    put = parsed(
        await gsd(
            project,
            "research-store",
            "put",
            item["key"],
            "--content",
            "answer",
            "--source",
            "web",
            "--provider",
            "context7",
            "--confidence",
            "HIGH",
            "--kind",
            "docs",
        )
    )
    assert put["provider"] == "context7"
    hit = parsed(await gsd(project, "research-store", "get", item["key"]))
    assert hit["hit"] is True and hit["stale"] is False
    again = parsed(await gsd(project, "research-plan", "--input", "in.json"))
    assert again["items"][0]["cache"] == {"hit": True, "stale": False}
    assert (await gsd(project, "research-store", "get", "short")).exit_code == 1
    assert (
        parsed(await gsd(project, "classify-confidence", "--provider", "context7"))["confidence"] == "MEDIUM"
    )
    assert (
        parsed(await gsd(project, "classify-confidence", "--provider", "brave", "--verified"))["confidence"]
        == "MEDIUM"
    )
    assert parsed(await gsd(project, "classify-confidence", "--provider", "brave"))["confidence"] == "LOW"


async def test_absent_tools_answer_as_upstream_does_when_they_are_off(project, gsd) -> None:
    assert parsed(await gsd(project, "graphify", "status"))["exists"] is False
    assert (await gsd(project, "graphify", "status", "--pick", "exists")).stdout == "false"
    assert parsed(await gsd(project, "intel", "status"))["disabled"] is True
    assert parsed(await gsd(project, "intel", "validate"))["disabled"] is True
    assert parsed(await gsd(project, "refactor", "accept"))["disabled"] is True
    assert parsed(await gsd(project, "websearch", "q"))["available"] is False
    pkgs = parsed(await gsd(project, "package-legitimacy", "check", "--ecosystem", "npm", "left-pad"))
    assert pkgs[0]["package"] == "left-pad"
    project.resolve("m.json").write_text('{"a": 1}')
    patched = parsed(await gsd(project, "intel", "patch-meta", "m.json"))
    assert patched["patched"] is True and "_meta" in json.loads(project.resolve("m.json").read_text())


async def test_loop_render_hooks_lists_active_hooks(project, gsd) -> None:
    out = parsed(await gsd(project, "loop", "render-hooks", "plan:pre"))
    assert out["point"] == "plan:pre" and isinstance(out["activeHooks"], list) and out["rendered"] == ""
    assert (await gsd(project, "loop", "render-hooks", "nope:point")).exit_code == 1


async def test_assumption_delta_scan_and_quick_tasks(project, gsd) -> None:
    out = parsed(await gsd(project, "assumption-delta", "scan", "1", "--json", "--terms", "base"))
    assert out["detected"] is True and out["signals"][0]["term"] == "base"
    assert parsed(await gsd(project, "assumption-delta", "scan", "99"))["skipped"] is True
    project.resolve(".planning/STATE.md").write_text(
        project.resolve(".planning/STATE.md").read_text()
        + "\n## Quick Tasks Completed\n\n| # | Description | Date | Commit | Directory |\n|---|-------------|------|--------|-----------|\n"
    )
    row = parsed(await gsd(project, "quick-tasks-append", "--task", "fix | typo"))
    assert row["ok"] is True and "fix \\| typo" in row["row"]


async def test_todos_seeds_and_uat(project, gsd) -> None:
    project.resolve(".planning/todos/pending/a.md").parent.mkdir(parents=True, exist_ok=True)
    project.resolve(".planning/todos/pending/a.md").write_text(
        "---\ntitle: Do a\narea: ui\ncreated: 2026-01-01\n---\n"
    )
    assert parsed(await gsd(project, "list-todos", "ui"))["count"] == 1
    assert parsed(await gsd(project, "list-todos", "api"))["count"] == 0
    project.resolve(".planning/seeds").mkdir(parents=True, exist_ok=True)
    project.resolve(".planning/seeds/SEED-001-idea.md").write_text(
        "---\nstatus: dormant\ntitle: An idea\n---\n"
    )
    assert parsed(await gsd(project, "list-seeds"))["seeds"][0]["slug"] == "idea"
    done = parsed(await gsd(project, "todo", "complete", "a.md"))
    assert done["completed"] is True and not project.resolve(".planning/todos/pending/a.md").exists()
    assert parsed(await gsd(project, "audit-open"))["count"] == 1  # the dormant seed
