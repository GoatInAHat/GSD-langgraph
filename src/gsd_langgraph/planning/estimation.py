"""Phase-effort estimation calibration: the port of upstream ``phase-estimation.cts`` used by ``estimate-calibrate``.

A plan may carry an ``estimate`` block in its frontmatter and its SUMMARY an ``actuals`` block. The
calibration document ``.planning/estimation-calibration.json`` pairs them; its correction factor is the
median of actual over estimated tokens, clamped to [0.5, 3.0], and applied only from three samples on.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

Confidence = Literal["low", "med", "high"]

CONFIDENCE_VALUES: tuple[Confidence, ...] = ("low", "med", "high")
MIN_CALIBRATION_SAMPLES = 3
CONFIDENCE_MED_MIN_SAMPLES = 3
CONFIDENCE_HIGH_MIN_SAMPLES = 6
CALIBRATION_FACTOR_MIN = 0.5
CALIBRATION_FACTOR_MAX = 3.0
CALIBRATION_SCHEMA_VERSION = 1
CALIBRATION_FILENAME = "estimation-calibration.json"

_MAX_SAFE_INTEGER = 2**53 - 1


@dataclass(frozen=True)
class CalibrationSample:
    """One completed plan: the raw estimate it was planned with and the tokens it actually took."""

    estimate_tokens: float
    actual_tokens: float


@dataclass(frozen=True)
class CalibrationResult:
    """Upstream's ``CalibrationResult``."""

    factor: float
    sample_count: int
    applied: bool
    confidence: Confidence
    clamped: bool


def _is_positive_int(value: Any) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and float(value).is_integer()
        and 0 < value <= _MAX_SAFE_INTEGER
    )


def _is_positive_finite(value: Any) -> bool:
    return (
        isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value) and value > 0
    )


def derive_confidence(sample_count: Any) -> Confidence:
    """Confidence of a calibration from the number of samples behind it."""
    if not isinstance(sample_count, int | float) or not math.isfinite(sample_count) or sample_count < 0:
        return "low"
    if sample_count >= CONFIDENCE_HIGH_MIN_SAMPLES:
        return "high"
    if sample_count >= CONFIDENCE_MED_MIN_SAMPLES:
        return "med"
    return "low"


def _median(values: Sequence[float]) -> float:
    mid = len(values) // 2
    if len(values) % 2 == 1:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2


def compute_calibration(samples: Sequence[CalibrationSample]) -> CalibrationResult:
    """The correction factor of a sample set (upstream ``computeCalibration``)."""
    usable = [
        s for s in samples if _is_positive_finite(s.estimate_tokens) and _is_positive_finite(s.actual_tokens)
    ]
    count = len(usable)
    confidence = derive_confidence(count)
    if count < MIN_CALIBRATION_SAMPLES:
        return CalibrationResult(
            factor=1, sample_count=count, applied=False, confidence=confidence, clamped=False
        )
    raw = _median(sorted(s.actual_tokens / s.estimate_tokens for s in usable))
    factor = min(CALIBRATION_FACTOR_MAX, max(CALIBRATION_FACTOR_MIN, raw))
    return CalibrationResult(
        factor=factor, sample_count=count, applied=True, confidence=confidence, clamped=factor != raw
    )


def _frontmatter_body(text: str) -> str | None:
    lines = text.split("\n")
    if not lines or lines[0].rstrip("\r").lstrip("﻿") != "---":
        return None
    for i in range(1, len(lines)):
        if lines[i].rstrip("\r") == "---":
            return "\n".join(lines[1:i])
    return None


_BLOCK_LINE = re.compile(r"^\s+([A-Za-z_][\w-]*):\s*(.*)$")
_NUMBER = re.compile(r"^-?\d+(?:\.\d+)?$")


def extract_frontmatter_block(text: str, key: str) -> dict[str, Any] | None:
    """The indented mapping under ``key:`` in a document's frontmatter (upstream ``extractFrontmatterBlock``)."""
    body = _frontmatter_body(text)
    if body is None:
        return None
    lines = re.split(r"\r?\n", body)
    start = next((i for i, line in enumerate(lines) if line.startswith(f"{key}:")), None)
    if start is None:
        return None
    out: dict[str, Any] = {}
    for line in lines[start + 1 :]:
        if not re.match(r"^\s", line):
            break
        m = _BLOCK_LINE.match(line)
        if m is None:
            continue
        raw_value = re.sub(r"\s+#.*$", "", m.group(2)).strip()
        if raw_value == "":
            continue
        if _NUMBER.match(raw_value):
            number = float(raw_value)
            out[m.group(1)] = int(number) if number.is_integer() else number
        else:
            out[m.group(1)] = re.sub(r"^['\"]|['\"]$", "", raw_value)
    return out or None


def calibration_basis(block: dict[str, Any] | None) -> float | None:
    """The raw token figure of a valid ``estimate`` block (``raw_tokens`` when present), else ``None``."""
    if block is None:
        return None
    tokens, tasks, confidence = block.get("tokens"), block.get("tasks"), block.get("confidence")
    if not _is_positive_int(tokens) or not _is_positive_int(tasks) or confidence not in CONFIDENCE_VALUES:
        return None
    raw_tokens = block.get("raw_tokens")
    return float(raw_tokens if _is_positive_int(raw_tokens) else tokens)  # type: ignore[arg-type]


def actual_tokens(block: dict[str, Any] | None) -> float | None:
    """The tokens of a valid ``actuals`` block, else ``None``."""
    if block is None:
        return None
    tokens, tasks, commits = block.get("tokens"), block.get("tasks"), block.get("commits")
    if not _is_positive_int(tokens) or not _is_positive_int(tasks):
        return None
    if not isinstance(commits, int) or isinstance(commits, bool) or commits < 0:
        return None
    return float(tokens)  # type: ignore[arg-type]


def render_calibration_document(samples: Sequence[CalibrationSample]) -> str:
    """The calibration document as upstream writes it (two-space JSON, trailing newline)."""
    doc = {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "samples": [
            {"estimateTokens": _num(s.estimate_tokens), "actualTokens": _num(s.actual_tokens)}
            for s in samples
        ],
    }
    return json.dumps(doc, indent=2) + "\n"


def _num(value: float) -> int | float:
    return int(value) if float(value).is_integer() else value


_PLAN_OR_SUMMARY = re.compile(r"^(.*?)-(PLAN|SUMMARY)\.md$")


def collect_samples(files: dict[str, dict[str, str]]) -> list[CalibrationSample]:
    """Samples from ``{phase_dir: {file_name: text}}``: one per plan whose PLAN and SUMMARY carry valid blocks."""
    samples: list[CalibrationSample] = []
    for phase_dir in sorted(files):
        stems: dict[str, dict[str, str]] = {}
        for name in sorted(files[phase_dir]):
            m = _PLAN_OR_SUMMARY.match(name)
            if m is None:
                continue
            stems.setdefault(m.group(1), {})[m.group(2)] = files[phase_dir][name]
        for stem in sorted(stems):
            pair = stems[stem]
            if "PLAN" not in pair or "SUMMARY" not in pair:
                continue
            estimate = calibration_basis(extract_frontmatter_block(pair["PLAN"], "estimate"))
            actual = actual_tokens(extract_frontmatter_block(pair["SUMMARY"], "actuals"))
            if estimate is None or actual is None:
                continue
            samples.append(CalibrationSample(estimate_tokens=estimate, actual_tokens=actual))
    return samples
