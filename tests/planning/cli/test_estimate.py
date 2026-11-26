"""``estimate-calibrate``: samples paired from PLAN estimates and SUMMARY actuals, the clamped median factor."""

from __future__ import annotations

import json
from pathlib import Path

from gsd_langgraph import LocalWorkspace
from gsd_langgraph.planning import estimation
from gsd_langgraph.planning.cli import run_in_process


def _plan(tokens: int, raw: int | None = None) -> str:
    raw_line = f"  raw_tokens: {raw}\n" if raw else ""
    return f"---\nphase: 01\nestimate:\n  tokens: {tokens}\n{raw_line}  tasks: 2\n  confidence: med\n---\n\nbody\n"


def _summary(tokens: int) -> str:
    return (
        f"---\nphase: 01\nactuals:\n  tokens: {tokens}  # measured\n  tasks: 2\n  commits: 3\n---\n\nbody\n"
    )


async def test_calibrate_writes_the_document_and_reports_the_median(tmp_path: Path) -> None:
    phase = tmp_path / ".planning" / "phases" / "01-a"
    phase.mkdir(parents=True)
    pairs = [(1000, 2000), (1000, 1500), (2000, 2000), (500, None)]
    for i, (est, act) in enumerate(pairs, start=1):
        (phase / f"01-0{i}-PLAN.md").write_text(_plan(est, raw=est if i == 1 else None))
        if act is not None:
            (phase / f"01-0{i}-SUMMARY.md").write_text(_summary(act))
    result = await run_in_process(["estimate-calibrate"], LocalWorkspace(tmp_path))
    assert result.exit_code == 0, result.stderr
    out = json.loads(result.stdout)
    assert out["sample_count"] == 3 and out["applied"] is True
    assert out["factor"] == 1.5 and out["confidence"] == "med" and out["written"] is True
    doc = json.loads((tmp_path / ".planning" / estimation.CALIBRATION_FILENAME).read_text())
    assert doc["schema_version"] == 1 and len(doc["samples"]) == 3


def test_too_few_samples_and_clamping() -> None:
    few = estimation.compute_calibration([estimation.CalibrationSample(100, 900)])
    assert few.applied is False and few.factor == 1
    many = estimation.compute_calibration([estimation.CalibrationSample(100, 900)] * 6)
    assert many.factor == estimation.CALIBRATION_FACTOR_MAX and many.clamped and many.confidence == "high"
