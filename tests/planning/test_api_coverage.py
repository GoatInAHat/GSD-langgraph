"""The API-coverage detector, the matrix validator and the ``api-coverage.verify-pre`` gate (upstream's cases)."""

from __future__ import annotations

from pathlib import Path

from gsd_langgraph import LocalWorkspace
from gsd_langgraph.planning import PlanningTree
from gsd_langgraph.planning.api_coverage import (
    check_api_coverage,
    detect_api_integration,
    validate_coverage_matrix,
)


def test_a_verb_and_an_api_noun_in_one_clause_fire_and_single_words_do_not() -> None:
    assert detect_api_integration("Integrate the Stripe payments API for checkout.").detected
    assert not detect_api_integration("Expose the public API of UserController.").detected
    assert not detect_api_integration("We integrate the parser, then document the API.").detected


def test_negation_code_and_paths_are_not_prose() -> None:
    assert not detect_api_integration("This phase does not integrate any external API.").detected
    assert not detect_api_integration("```\nintegrate api\n```\nRename files.").detected
    assert not detect_api_integration("Wire the handler at src/app/api/users.ts.").detected


def test_a_named_service_surface_fires_and_an_internal_one_does_not() -> None:
    assert detect_api_integration("Use the Twilio SDK to send messages.").detected
    assert not detect_api_integration("Call the internal Payments API.").detected


def test_the_matrix_and_the_declaration() -> None:
    ok = "| capability | decision | reason |\n|---|---|---|\n| charges | INTEGRATE | |\n| refunds | OPT-OUT | later |\n"
    assert validate_coverage_matrix(ok).valid
    missing = "| capability | decision | reason |\n|---|---|---|\n| refunds | OPT-OUT | |\n"
    assert validate_coverage_matrix(missing).errors == ("row[0]: OPT-OUT missing reason",)
    declared = validate_coverage_matrix("No external API integration: renames local files only\n")
    assert declared.valid and declared.none_declared


async def test_the_gate_blocks_an_integration_without_a_matrix_and_passes_a_plain_phase(
    tmp_path: Path,
) -> None:
    phase = tmp_path / ".planning" / "phases" / "01-pay"
    phase.mkdir(parents=True)
    (phase / "01-01-PLAN.md").write_text("---\nphase: 01\n---\n\nIntegrate the Stripe API for payments.\n")
    tree = PlanningTree(LocalWorkspace(tmp_path))
    verdict = await check_api_coverage(tree, "1", ".planning/phases/01-pay")
    assert verdict.outcome == "block" and verdict.data["detected"] is True
    (phase / "COVERAGE.md").write_text(
        "| capability | decision | reason |\n|---|---|---|\n| charges | INTEGRATE | |\n"
    )
    assert (await check_api_coverage(tree, "1", ".planning/phases/01-pay")).outcome == "pass"
    (phase / "COVERAGE.md").unlink()
    (phase / "01-01-PLAN.md").write_text("---\nphase: 01\n---\n\nRename photos by date.\n")
    assert (await check_api_coverage(tree, "1", ".planning/phases/01-pay")).outcome == "pass"
    assert (await check_api_coverage(tree, "9", None)).outcome == "block"
