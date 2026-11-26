"""verify, verification, frontmatter and the gates (check)."""

from __future__ import annotations

import json

from .conftest import SUMMARY, VERIFICATION, parsed

PLAN = ".planning/phases/01-foundation/01-01-PLAN.md"


async def test_frontmatter_get_set_merge_validate(project, gsd) -> None:
    assert parsed(await gsd(project, "frontmatter", "get", PLAN, "--field", "wave")) == {"wave": "1"}
    assert parsed(await gsd(project, "frontmatter.get", PLAN, "wave")) == {"wave": "1"}
    assert (
        parsed(await gsd(project, "frontmatter", "get", PLAN, "--field", "nope"))["error"]
        == "Field not found"
    )
    assert parsed(await gsd(project, "frontmatter", "get", "missing.md"))["error"] == "File not found"
    assert (
        parsed(await gsd(project, "frontmatter", "set", PLAN, "--field", "wave", "--value", "2"))["updated"]
        is True
    )
    assert parsed(await gsd(project, "frontmatter", "get", PLAN, "--field", "wave")) == {"wave": "2"}
    merged = parsed(
        await gsd(project, "frontmatter", "merge", PLAN, "--data", json.dumps({"agent_hint": "gsd-executor"}))
    )
    assert merged["merged"] is True
    ok = parsed(await gsd(project, "frontmatter.validate", PLAN, "--schema", "plan"))
    assert ok["valid"] is True and ok["schema"] == "plan"
    bad = await gsd(project, "frontmatter", "validate", PLAN, "--schema", "nope")
    assert bad.exit_code == 1


async def test_verify_plan_structure_summary_artifacts_key_links(project, gsd) -> None:
    structure = parsed(await gsd(project, "verify.plan-structure", PLAN))
    assert structure["valid"] is True and structure["task_count"] == 1
    summary = ".planning/phases/01-foundation/01-01-SUMMARY.md"
    project.resolve(summary).write_text(SUMMARY)
    out = parsed(await gsd(project, "verify-summary", summary))
    assert out["passed"] is True and out["checks"]["summary_exists"] is True
    comp = parsed(await gsd(project, "verify", "phase-completeness", "1"))
    assert comp["complete"] is True and comp["summary_count"] == 1
    assert parsed(await gsd(project, "verify", "artifacts", PLAN))["total"] >= 0
    assert "No must_haves.key_links" in parsed(await gsd(project, "verify", "key-links", PLAN))["error"]
    assert (await gsd(project, "verify", "commits")).exit_code == 1


async def test_verification_status_resolve_and_fingerprint(project, gsd) -> None:
    directory = ".planning/phases/01-foundation"
    missing = parsed(await gsd(project, "verification", "status", directory))
    assert missing["status"] is None or missing["status"] == "missing"
    project.resolve(f"{directory}/01-VERIFICATION.md").write_text(VERIFICATION)
    assert parsed(await gsd(project, "verification.status", directory))["status"] == "passed"
    assert parsed(await gsd(project, "verification", "resolve-file", directory))[
        "verification_file"
    ].endswith("01-VERIFICATION.md")
    fp = parsed(await gsd(project, "verification.fingerprint", directory, "src/a.py"))
    assert len(fp["covered_digest"]) == 64 and fp["covered_files"] == ["src/a.py"]
    assert (await gsd(project, "verification", "fingerprint", directory, "nope.py")).exit_code == 1


async def test_gates_check_family(project, gsd) -> None:
    paths = parsed(await gsd(project, "check", "verify-command-paths", "1"))
    assert isinstance(paths, dict)
    dirs = await gsd(project, "check", "verify-failure-directions", "1")
    assert dirs.exit_code in (0, 69) and dirs.stdout.startswith("{")
    auto = parsed(
        await gsd(project, "query", "check", "auto-mode", "--pick", "active")
        if False
        else await gsd(project, "check", "auto-mode")
    )
    assert auto["active"] is False
    assert (await gsd(project, "check", "auto-mode", "--pick", "active")).stdout == "false"
    record = {
        "command": "pytest tests/test_x.py",
        "exitCode": 1,
        "output": "FAILED tests/test_x.py::test_a - AssertionError",
        "targetTest": "tests/test_x.py::test_a",
    }
    project.resolve("record.json").write_text(json.dumps(record))
    red = await gsd(project, "check", "tdd-red-evidence", "record.json")
    assert red.stdout.startswith("{") and "verdict" in json.loads(red.stdout)
    assert (await gsd(project, "check", "nope")).exit_code == 1
    scope = parsed(await gsd(project, "check", "evaluation-scope", "--phase", "1"))
    assert isinstance(scope, dict)


async def test_user_story_task_and_eval_helpers(project, gsd) -> None:
    story = "As a user, I want to log in, so that I can see my data."
    ok = parsed(await gsd(project, "user-story", "validate", "--story", story))
    assert ok["valid"] and ok["slots"]["role"] == "user"
    assert (await gsd(project, "user-story.validate", "--story", story, "--pick", "valid")).stdout == "true"
    bad = parsed(await gsd(project, "user-story", "validate", "--story", "nope"))
    assert bad["valid"] is False and bad["errors"]
    xml = '<task type="auto" tdd="true"><files>src/a.py</files><behavior>returns 1</behavior></task>'
    adding = parsed(await gsd(project, "task", "is-behavior-adding", "--task-content", xml))
    assert adding["is_behavior_adding"] is True
    assert (
        parsed(await gsd(project, "task.is-behavior-adding", "--task-content", "<task/>"))[
            "is_behavior_adding"
        ]
        is False
    )
    assert (
        parsed(await gsd(project, "eval", "score", "--covered", "3", "--total", "4", "--infra", "a,b,c"))[
            "coverage_score"
        ]
        == 75
    )


async def test_summary_extract_history_and_learnings(project, gsd) -> None:
    summary = ".planning/phases/01-foundation/01-01-SUMMARY.md"
    project.resolve(summary).write_text(SUMMARY)
    out = parsed(await gsd(project, "summary-extract", summary))
    assert out["one_liner"] == "Base built" and out["decisions"] == [
        {"summary": "Use A", "rationale": "because it is simple"}
    ]
    assert parsed(await gsd(project, "summary-extract", summary, "--fields", "one_liner")) == {
        "path": summary,
        "one_liner": "Base built",
    }
    digest = parsed(await gsd(project, "history-digest"))
    assert digest["decisions"][0]["decision"].startswith("Use A")
    project.resolve(".planning/phases/01-foundation/01-LEARNINGS.md").write_text(
        "## Testing\n\nAlways run the suite.\n"
    )
    copied = parsed(await gsd(project, "learnings", "copy"))
    assert copied["created"] == 1
    assert parsed(await gsd(project, "learnings", "copy"))["skipped"] == 1
    assert parsed(await gsd(project, "learnings.query", "--tag", "testing"))["count"] == 1
