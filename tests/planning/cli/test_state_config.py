"""state, config, and the small reader verbs (arguments, shapes, exit codes)."""

from __future__ import annotations

import json

from .conftest import parsed


async def test_state_load_reports_files_and_flat_config(project, gsd) -> None:
    out = parsed(await gsd(project, "state", "load"))
    assert out["state_exists"] and out["roadmap_exists"] and out["config_exists"]
    assert out["config"]["commit_docs"] is True
    assert out["config"]["branching_strategy"] == "none"
    raw = await gsd(project, "state", "load", "--raw")
    assert "model_profile=balanced" in raw.stdout and "state_exists=true" in raw.stdout


async def test_state_update_patch_and_get(project, gsd) -> None:
    assert parsed(await gsd(project, "state", "update", "Status", "Executing"))["updated"] is True
    assert parsed(await gsd(project, "state", "get", "Status"))["Status"].lower() == "executing"
    out = parsed(await gsd(project, "state", "patch", json.dumps({"Status": "Done", "Nope": "x"})))
    assert out == {"updated": ["Status"], "failed": ["Nope"]}
    missing = parsed(await gsd(project, "state", "update", "Nope", "x"))
    assert missing["updated"] is False and "not found" in missing["reason"]
    assert (await gsd(project, "state", "update", "Status", "a\nb")).exit_code == 1


async def test_state_advance_plan_last_plan_declines_then_advances(project, gsd) -> None:
    out = parsed(await gsd(project, "state", "advance-plan"))
    assert out["advanced"] is False and out["reason"] == "last_plan"
    await gsd(project, "state", "update", "Plan", "1 of 3")
    out = parsed(await gsd(project, "state", "advance-plan"))
    assert out["advanced"] is True and out["current_plan"] == 2 and out["total_plans"] == 3


async def test_state_decision_blocker_metric_session(project, gsd) -> None:
    assert (
        parsed(
            await gsd(
                project, "state", "add-decision", "--phase", "1", "--summary", "Use X", "--rationale", "fast"
            )
        )["decision"]
        == "- [Phase 1]: Use X — fast"
    )
    assert parsed(await gsd(project, "state", "add-blocker", "--text", "Waiting on key"))["added"] is True
    assert (
        parsed(await gsd(project, "state", "resolve-blocker", "--text", "waiting on key"))["resolved"] is True
    )
    assert (
        parsed(
            await gsd(
                project,
                "state",
                "record-metric",
                "--phase",
                "1",
                "--plan",
                "01",
                "--duration",
                "5min",
                "--tasks",
                "2",
            )
        )["recorded"]
        is True
    )
    state = (project.resolve(".planning/STATE.md")).read_text()
    assert "| Phase 1 P01 | 5min | 2 tasks | - files |" in state and "Use X" in state
    out = parsed(
        await gsd(
            project, "state", "record-session", "--stopped-at", "task 2", "--resume-file", ".planning/x.md"
        )
    )
    assert "Stopped At" in out["updated"] and "Resume File" in out["updated"]
    assert (await gsd(project, "state", "add-decision", "--summary", " ")).exit_code == 1


async def test_state_snapshot_and_json(project, gsd) -> None:
    snap = parsed(await gsd(project, "state-snapshot"))
    assert snap["current_phase"] == "1" and snap["status"] == "Ready to execute"
    built = parsed(await gsd(project, "state", "json"))
    assert built["status"] and "last_updated" in built


async def test_state_begin_phase_and_unknown_subcommand(project, gsd) -> None:
    out = parsed(
        await gsd(project, "state", "begin-phase", "--phase", "2", "--name", "Features", "--plans", "2")
    )
    assert out["phase"] == "2" and out["plan_count"] == 2
    bad = await gsd(project, "state", "nope")
    assert bad.exit_code == 1 and "Unknown state subcommand" in bad.stderr


async def test_config_set_get_and_validation(project, gsd) -> None:
    await gsd(project, "config-set", "workflow.research", "true")
    assert parsed(await gsd(project, "config-set", "workflow.research", "false"))["previousValue"] is True
    assert (await gsd(project, "config-get", "workflow.research")).stdout == "false"
    assert (await gsd(project, "config-set", "workflow.nope", "1")).exit_code == 1
    assert (await gsd(project, "config-set", "mode", "wild")).exit_code == 1
    dry = parsed(await gsd(project, "config-set", "mode", "yolo", "--dry-run"))
    assert (
        dry["dry_run"]
        and (await gsd(project, "config-get", "mode", "--default", "interactive", "--raw")).stdout
        == "interactive"
    )
    unset = parsed(await gsd(project, "config-set", "workflow.research", "null"))
    assert unset["unset"] is True


async def test_config_new_project_and_ensure_section(tmp_path, gsd) -> None:
    from gsd_langgraph import LocalWorkspace

    ws = LocalWorkspace(tmp_path / "fresh")
    made = parsed(await gsd(ws, "config-new-project", json.dumps({"workflow": {"research": False}})))
    assert made["created"] is True
    cfg = json.loads(ws.resolve(".planning/config.json").read_text())
    assert (
        cfg["workflow"]["research"] is False
        and cfg["workflow"]["plan_check"] is True
        and cfg["instruction_file"] == "CLAUDE.md"
    )
    assert parsed(await gsd(ws, "config-new-project"))["created"] is False
    assert (await gsd(tmp_path and ws, "config-new-project", "{bad")).exit_code == 1
    assert parsed(await gsd(ws, "config-ensure-section"))["reason"] == "already_exists"


async def test_resolvers_and_small_readers(project, gsd) -> None:
    model = parsed(await gsd(project, "resolve-model", "gsd-planner"))
    assert model["model"] == "inherit" and model["tier"] == "heavy" and "unknown_agent" not in model
    assert parsed(await gsd(project, "resolve-model", "gsd-nope"))["unknown_agent"] is True
    assert parsed(await gsd(project, "resolve-granularity", "planning"))["granularity"] == "standard"
    assert (await gsd(project, "verify-path-exists", "src/a.py", "--pick", "type")).stdout == "file"
    assert parsed(await gsd(project, "verify-path-exists", "nope"))["exists"] is False
    assert (await gsd(project, "project-instruction-file")).stdout == "CLAUDE.md\n"


async def test_state_milestone_switch_rewrites_the_frontmatter_and_the_current_position(project, gsd) -> None:
    out = parsed(await gsd(project, "state", "milestone-switch", "--milestone", "v1.1", "--name", "Albums"))
    assert out == {"switched": True, "version": "v1.1", "name": "Albums", "status": "planning"}
    assert parsed(await gsd(project, "state", "get", "milestone"))["milestone"] == "v1.1"
    text = await project.read_text(".planning/STATE.md")
    assert "milestone_name: Albums" in text and "status: planning" in text
    assert "Phase: Not started (defining requirements)" in text and "Status: Defining requirements" in text
    assert "completed_phases: 0" in text
