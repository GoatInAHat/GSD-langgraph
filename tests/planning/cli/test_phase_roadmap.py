"""phase, roadmap, requirements, progress and plan verbs against a small project."""

from __future__ import annotations

from .conftest import SUMMARY, VERIFICATION, parsed


async def test_find_phase_and_plan_index(project, gsd) -> None:
    found = parsed(await gsd(project, "find-phase", "1"))
    assert found["found"] is True and found["directory"].endswith("01-foundation")
    assert found["plans"] == ["01-01-PLAN.md"] and found["plan_count"] == 1
    assert (await gsd(project, "find-phase", "1", "--raw")).stdout == ".planning/phases/01-foundation"
    assert parsed(await gsd(project, "find-phase", "9"))["found"] is False
    index = parsed(await gsd(project, "phase-plan-index", "1"))
    assert index["waves"] == {"1": ["01-01"]} and index["plans"][0]["has_summary"] is False


async def test_roadmap_get_phase_and_analyze(project, gsd) -> None:
    got = parsed(await gsd(project, "roadmap", "get-phase", "1"))
    assert got["found"] and got["goal"] == "Build the base" and got["phase_name"] == "Foundation"
    assert parsed(await gsd(project, "roadmap", "get-phase", "9"))["found"] is False
    analysis = parsed(await gsd(project, "roadmap.analyze"))
    assert analysis["phase_count"] == 2 and analysis["phases"][0]["disk_status"] in {
        "planned",
        "no_directory",
        "researched",
        "empty",
    }
    assert (await gsd(project, "roadmap", "analyze", "--pick", "phase_count")).stdout == "2"


async def test_phase_add_insert_and_next_decimal(project, gsd) -> None:
    added = parsed(await gsd(project, "phase", "add", "Polish"))
    assert added["phase_number"] == 3 and added["directory"].endswith("03-polish")
    assert "Phase 3: Polish" in project.resolve(".planning/ROADMAP.md").read_text()
    dec = parsed(await gsd(project, "phase", "next-decimal", "1"))
    assert dec["next"] == "01.1" and dec["found"] is True
    ins = parsed(await gsd(project, "phase", "insert", "1", "Hotfix"))
    assert (
        ins["phase_number"] == "01.1" and "(INSERTED)" in project.resolve(".planning/ROADMAP.md").read_text()
    )
    assert (await gsd(project, "phase", "add", "--bogus")).exit_code == 1
    assert (await gsd(project, "phase", "nope")).exit_code == 1


async def test_phase_complete_refuses_without_summary_then_completes(project, gsd) -> None:
    refused = await gsd(project, "phase", "complete", "1")
    assert refused.exit_code == 1 and "no completion record" in refused.stderr
    project.resolve(".planning/phases/01-foundation/01-01-SUMMARY.md").write_text(SUMMARY)
    again = await gsd(project, "phase", "complete", "1")
    assert again.exit_code == 1 and "verification is incomplete" in again.stderr
    project.resolve(".planning/phases/01-foundation/01-VERIFICATION.md").write_text(VERIFICATION)
    done = parsed(await gsd(project, "phase", "complete", "1"))
    assert done["completed_phase"] == "1" and done["next_phase"] == "2" and done["roadmap_updated"] is True
    assert "[x]" in project.resolve(".planning/ROADMAP.md").read_text()


async def test_requirements_verbs(project, gsd) -> None:
    out = parsed(await gsd(project, "requirements", "mark-complete", "REQ-01,REQ-09"))
    assert out["marked_complete"] == ["REQ-01"] and out["not_found"] == ["REQ-09"]
    assert (
        await gsd(project, "requirements.mark-complete", "REQ-01", "--raw")
    ).stdout == "0/1 requirements marked complete"
    ready = parsed(
        await gsd(
            project, "requirements", "ready-ids", ".planning/phases/01-foundation/01-01-PLAN.md", "REQ-01"
        )
    )
    assert ready == {"ready": ["REQ-01"], "blocked": [], "total": 1}
    reverted = parsed(await gsd(project, "requirements", "revert-phase", "REQ-01"))
    assert reverted["reverted"] == ["REQ-01"]
    assert (await gsd(project, "requirements", "mark-complete")).exit_code == 1


async def test_roadmap_update_plan_progress_and_progress_bar(project, gsd) -> None:
    project.resolve(".planning/phases/01-foundation/01-01-SUMMARY.md").write_text(SUMMARY)
    out = parsed(await gsd(project, "roadmap", "update-plan-progress", "1"))
    assert out["updated"] is True and out["summary_count"] == 1
    bar = parsed(await gsd(project, "progress", "bar"))
    assert bar["total"] == 1 and bar["completed"] == 1 and bar["percent"] == 100
    assert "1/1" in parsed(await gsd(project, "progress", "table"))["rendered"]


async def test_phase_list_plans_artifacts_mvp_tdd(project, gsd) -> None:
    plans = parsed(await gsd(project, "phase", "list-plans", "1"))
    assert plans["plan_count"] == 1 and plans["has_plans"] is True
    arts = parsed(await gsd(project, "phase.list-artifacts", "1", "--type", "plan"))
    assert arts["count"] == 1
    assert parsed(await gsd(project, "phase", "mvp-mode", "1"))["active"] is False
    tdd = parsed(
        await gsd(project, "phase", "tdd-applicable", ".planning/phases/01-foundation/01-01-PLAN.md")
    )
    assert tdd["applicable"] is False and tdd["plan_type"] == "execute"
    struct = parsed(await gsd(project, "plan.task-structure", ".planning/phases/01-foundation/01-01-PLAN.md"))
    assert struct["task_count"] == 1


async def test_init_bundles(project, gsd) -> None:
    ex = parsed(await gsd(project, "init", "execute-phase", "1"))
    assert (
        ex["phase_found"]
        and ex["plan_count"] == 1
        and ex["incomplete_count"] == 1
        and ex["phase_req_ids"] == ["REQ-01"]
    )
    pp = parsed(await gsd(project, "init.plan-phase", "1"))
    assert pp["phase_number"] == "01" and pp["research_enabled"] is True and pp["has_plans"] is True
    op = parsed(await gsd(project, "init.phase-op", "2"))
    assert op["phase_found"] is False and op["phase_name"] == "Features"
    assert parsed(await gsd(project, "init", "map-codebase"))["has_maps"] is False
    graph = await gsd(project, "init", "new-project")
    assert graph.exit_code == 1 and "performed by the graph" in graph.stderr
