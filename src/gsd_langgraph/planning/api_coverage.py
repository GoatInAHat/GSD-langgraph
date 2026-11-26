"""The API-coverage detector, the coverage matrix and the ``api-coverage.verify-pre`` gate.

Port of upstream ``api-coverage.cts`` (``detectApiIntegration``, ``parseCoverageMatrix``,
``validateCoverageMatrix``, ``renderCoverageMatrix``) and ``gate-api-coverage-verify-pre.cts``
(``readPhaseScope``, ``evaluateApiCoverageVerifyPre``): "Full API Coverage by Default — Opt Out,
Never Opt In". When a phase integrates an external API, SDK or service, its directory must hold a
``COVERAGE.md`` matrix (``| capability | decision | reason |``, decision ``INTEGRATE`` or ``OPT-OUT``
with a reason), or a reasoned ``No external API integration: <reason>`` declaration. The detector is
deterministic and fail-closed: it fires on an integration verb and an external-API noun in the same
clause, or on an explicit ``<Service> API|SDK|REST|GraphQL`` phrase; code, inline code and paths are
masked first; a verb negated just before it, or a ``no``/``zero``/``none`` between verb and noun,
suppresses the clause. Everything the gate cannot read blocks; nothing unread is certified.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from gsd_langgraph.hooks import GateVerdict
from gsd_langgraph.planning.markdown import strip_fenced_code
from gsd_langgraph.planning.plans import scan_phase_plans
from gsd_langgraph.planning.roadmap import get_roadmap_phase_section
from gsd_langgraph.planning.tree import PlanningTree

DEFAULT_VERBS: tuple[str, ...] = (
    "integrate", "integrates", "integrating", "integration", "wrap", "wraps", "wrapping", "connect",
    "connects", "connecting", "consume", "consumes", "consuming", "wire", "wires", "wiring", "onboard",
    "onboarding", "adopt", "adopts", "adopting",
)  # fmt: skip
DEFAULT_NOUNS: tuple[str, ...] = (
    "api", "apis", "sdk", "sdks", "rest", "graphql", "grpc", "endpoint", "endpoints", "oauth", "oauth2",
    "webhook", "webhooks", "mcp",
)  # fmt: skip

CAPABILITY_MAX_LEN = 80
REASON_MAX_LEN = 200
_MAX_TERMS_PER_KIND = 200
_MAX_TERM_LEN = 32

_SERVICE_SURFACE_RE = re.compile(r"\b([A-Z][A-Za-z0-9_-]{1,40})\s+(API|SDK|REST|GraphQL)\b")
_SERVICE_STOPWORDS = frozenset(
    "the an a our this these that those new add use your my no some any all each every both if when while "
    "with via using into its their we you they it".split()
)
_CLAUSE_BOUNDARY_CHARS = frozenset(",;:.!?|()—–")
_SURFACE_DESCRIPTORS = frozenset(
    "internal external public private local in-house first-party generic shared common legacy rest restful "
    "graphql grpc soap rpc http https json xml".split()
)
_INTERNAL_DESCRIPTORS = frozenset({"internal", "in-house", "local", "first-party", "private"})
_NEGATION_QUALIFIERS = frozenset(
    {
        "no",
        "not",
        "without",
        "zero",
        "neither",
        "nor",
        "none",
        "don't",
        "doesn't",
        "didn't",
        "won't",
        "can't",
        "cannot",
    }
)
_NEGATION_NOUN_TOKENS = frozenset({"no", "zero", "none"})
_COMPOUND_MODIFIER_RE = re.compile(r"^[A-Z][A-Za-z0-9]*-[a-z]")
_URL_TOKEN_RE = re.compile(r"^[(\[<\"'`]*[a-z][a-z0-9+.-]*://", re.I)
_LOCAL_URL_RE = re.compile(
    r"^[(\[<\"'`]*[a-z][a-z0-9+.-]*://(?:localhost|127(?:\.\d{1,3}){1,3}|0\.0\.0\.0|\[::1\])(?=[:/?#]|$)",
    re.I,
)
_DOMAIN_HEAD_RE = re.compile(r"^[(\[<\"'`]*(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}(?=[:/?#]|$)", re.I)
_QUALIFIER_LOOKBACK = 24


@dataclass(frozen=True)
class Signal:
    """One reason the detector fired: the verb (``(surface)`` for a ``<Service> API`` phrase) and the noun."""

    verb: str
    noun: str
    snippet: str = ""


@dataclass(frozen=True)
class Detection:
    """The detector's typed result."""

    detected: bool
    signals: tuple[Signal, ...] = ()


@dataclass(frozen=True)
class _Term:
    term: str
    start: int
    end: int


def _normalize_terms(terms: Sequence[Any]) -> list[str]:
    out: list[str] = []
    for raw in terms:
        if not isinstance(raw, str):
            continue
        t = raw.strip().lower()[:_MAX_TERM_LEN]
        if not t or not re.search(r"[a-z0-9]", t) or t in out:
            continue
        out.append(t)
        if len(out) >= _MAX_TERMS_PER_KIND:
            break
    return out


def _inline_code_spans(line: str) -> list[tuple[int, int, str]]:
    """``(start, end, content)`` of the inline code spans of one line (CommonMark backtick runs)."""
    if "`" not in line:
        return []
    runs: list[tuple[int, int]] = []
    i = 0
    while i < len(line):
        if line[i] == "`":
            n = 1
            while i + n < len(line) and line[i + n] == "`":
                n += 1
            runs.append((i, n))
            i += n
        else:
            i += 1
    spans: list[tuple[int, int, str]] = []
    k = 0
    while k < len(runs):
        open_pos, n = runs[k]
        close = next((j for j in range(k + 1, len(runs)) if runs[j][1] == n), None)
        if close is None:
            k += 1
            continue
        close_pos = runs[close][0]
        spans.append((open_pos, close_pos + n, line[open_pos + n : close_pos]))
        k = close + 1
    return spans


def _term_matches(pattern: re.Pattern[str], text: str) -> list[_Term]:
    out: list[_Term] = []
    for m in pattern.finditer(text):
        start = m.start() + len(m.group(1) or "")
        out.append(_Term(term=(m.group(2) or "").lower(), start=start, end=start + len(m.group(2) or "")))
    return out


def _scan_tokens(line: str, noun_re: re.Pattern[str] | None, nouns: set[str]) -> tuple[str, list[_Term]]:
    """Mask path-shaped tokens (routes, files, URLs) out of prose, keeping external URLs' nouns as evidence."""
    url_nouns: list[_Term] = []
    masked: list[str] = []
    last = 0
    for m in re.finditer(r"\S+", line):
        raw = m.group(0)
        masked.append(line[last : m.start()])
        last = m.end()
        trail_len = 0
        while trail_len < len(raw) and raw[len(raw) - 1 - trail_len] in _CLAUSE_BOUNDARY_CHARS:
            trail_len += 1
        trail = raw[len(raw) - trail_len :] if trail_len else ""
        tok = raw[: len(raw) - trail_len] if trail_len else raw
        if not re.search(r"\S[\\/]\S", tok):
            masked.append(raw)
            continue
        segments = [re.sub(r"[^A-Za-z0-9]", "", s) for s in re.split(r"[\\/]", tok)]
        if all(s and (s.lower() in nouns or re.fullmatch(r"v\d+", s, re.I)) for s in segments) and any(
            s.lower() in nouns for s in segments
        ):
            masked.append(raw)  # "API/SDK", "API/v2": noun shorthand, not a path
            continue
        is_scheme_url = bool(_URL_TOKEN_RE.match(tok)) and not _LOCAL_URL_RE.match(tok)
        is_domain_url = not _URL_TOKEN_RE.match(tok) and bool(_DOMAIN_HEAD_RE.match(tok))
        if noun_re is not None and (is_scheme_url or is_domain_url):
            for f in _term_matches(noun_re, tok):
                url_nouns.append(_Term(term=f.term, start=m.start(), end=m.start() + len(tok)))
        masked.append(" " * len(tok) + trail)
    masked.append(line[last:])
    return "".join(masked), url_nouns


def _split_clauses(masked: str) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    start = 0
    for i in range(len(masked) + 1):
        if i == len(masked) or masked[i] in _CLAUSE_BOUNDARY_CHARS:
            out.append((masked[start:i], start))
            start = i + 1
    return out


def _snippet(line: str, anchor: str) -> str:
    cleaned = re.sub(r"\s+", " ", line).strip()
    if len(cleaned) <= 120:
        return cleaned
    idx = cleaned.lower().find(anchor.lower())
    if idx < 0:
        return cleaned[:120]
    start, end = max(0, idx - 50), min(len(cleaned), idx + len(anchor) + 50)
    return ("…" if start > 0 else "") + cleaned[start:end] + ("…" if end < len(cleaned) else "")


def _internally_qualified(masked: str, offset: int) -> bool:
    start = offset - _QUALIFIER_LOOKBACK if offset > _QUALIFIER_LOOKBACK else 0
    window = masked[start:offset]
    m = re.search(r"([A-Za-z0-9'-]+)[\s*_~`]*$", window)
    if m is None:
        return False
    if start > 0 and m.start() == 0 and re.match(r"[A-Za-z0-9'-]", masked[start - 1]):
        return False
    return m.group(1).lower() in _INTERNAL_DESCRIPTORS


def detect_api_integration(
    text: str, *, verbs: Sequence[str] | None = None, nouns: Sequence[str] | None = None
) -> Detection:
    """Does ``text`` (a phase's plans, or its roadmap section) integrate an external API (``detectApiIntegration``)?"""
    verb_terms = _normalize_terms(verbs) if verbs is not None else list(DEFAULT_VERBS)
    noun_terms = _normalize_terms(nouns) if nouns is not None else list(DEFAULT_NOUNS)
    stripped, _ = strip_fenced_code(text.replace("\r\n", "\n"))
    if not stripped.strip():
        return Detection(False)
    compound = bool(verb_terms and noun_terms)
    verb_re = (
        re.compile(r"(^|[^a-zA-Z0-9])(" + "|".join(map(re.escape, verb_terms)) + r")(?=[^a-zA-Z0-9]|$)", re.I)
        if compound
        else None
    )
    noun_re = (
        re.compile(r"(^|[^a-zA-Z0-9])(" + "|".join(map(re.escape, noun_terms)) + r")(?=[^a-zA-Z0-9]|$)", re.I)
        if compound
        else None
    )
    noun_set = set(noun_terms)
    signals: list[Signal] = []
    seen: set[str] = set()

    def emit(verb: str, noun: str, line: str) -> None:
        key = f"{verb}+{noun}"
        if key not in seen:
            seen.add(key)
            signals.append(Signal(verb, noun, _snippet(line, noun)))

    for raw_line in stripped.split("\n"):
        line = raw_line
        span_nouns: list[_Term] = []
        for start, end, content in _inline_code_spans(raw_line):
            line = line[:start] + " " * (end - start) + line[end:]
            content = content.strip()
            if not content or re.search(r"\s", content):
                continue
            segs = [s for s in re.split(r"[^a-z0-9]+", content.lower()) if s]
            if len(segs) < 2:
                continue
            hit = next((s for s in segs if s in noun_set), None)
            if hit:
                span_nouns.append(_Term(hit, start, end))
        masked, url_nouns = _scan_tokens(line, noun_re, noun_set)
        clauses = _split_clauses(masked)
        extra = url_nouns + span_nouns
        if verb_re is not None and noun_re is not None:
            for clause, offset in clauses:
                found_verbs = _term_matches(verb_re, clause)
                if not found_verbs:
                    continue
                lower = clause.lower()
                negated_verb = any(
                    any(
                        re.sub(r"[^a-z']", "", w) in _NEGATION_QUALIFIERS
                        for w in lower[max(0, v.start - 20) : v.start].split()[-2:]
                    )
                    for v in found_verbs
                )
                found_nouns = _term_matches(noun_re, clause)
                noun_names = {t.term for t in found_nouns}
                noun_names.update(
                    u.term for u in extra if u.start >= offset and u.end <= offset + len(clause)
                )
                if not noun_names:
                    continue
                negated_noun = False
                if found_nouns:
                    min_verb_start = min(v.start for v in found_verbs)
                    max_noun_start = max(n.start for n in found_nouns)
                    if max_noun_start > min_verb_start:
                        min_end = min(v.start + len(v.term) for v in found_verbs if v.start < max_noun_start)
                        between = lower[min_end:max_noun_start].split()
                        negated_noun = any(
                            re.sub(r"[^a-z']", "", w) in _NEGATION_NOUN_TOKENS for w in between
                        )
                if negated_verb or negated_noun:
                    continue
                for verb in dict.fromkeys(v.term for v in found_verbs):
                    for noun in noun_names:
                        emit(verb, noun, raw_line)
        for clause, offset in clauses:
            for m in _SERVICE_SURFACE_RE.finditer(clause):
                service = m.group(1)
                lowered = service.lower()
                if lowered in _SERVICE_STOPWORDS or lowered in _SURFACE_DESCRIPTORS:
                    continue
                if _COMPOUND_MODIFIER_RE.match(service) or _internally_qualified(masked, offset + m.start()):
                    continue
                noun = m.group(2).lower()
                key = f"surface+{noun}"
                if key not in seen:
                    seen.add(key)
                    signals.append(Signal("(surface)", noun, _snippet(raw_line, service)))
    return Detection(bool(signals), tuple(signals))


# -- the coverage matrix ------------------------------------------------------------------------------
_DECLARATION_RE = re.compile(
    r"^\s*(?:\*\*)?no external api integration(?:\*\*)?\s*(?:[:—–-]|--)\s*(\S[^\n]*)$", re.I | re.M
)
_HTML_COMMENT_RE = re.compile(r"<!--[\s\S]*?-->")
_DECISIONS = frozenset({"INTEGRATE", "OPT-OUT"})


@dataclass(frozen=True)
class CoverageRow:
    """One capability of the API surface and what the phase does with it."""

    capability: str
    decision: str
    reason: str = ""


@dataclass
class CoverageParse:
    """``parseCoverageMatrix``'s result."""

    rows: list[CoverageRow] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    format: str = "none"
    declaration: str | None = None  # the reason of a "No external API integration" declaration


@dataclass(frozen=True)
class CoverageValidation:
    """``validateCoverageMatrix``'s result."""

    valid: bool
    errors: tuple[str, ...]
    counts: Mapping[str, int]
    none_declared: bool = False


def _fenced_block(text: str, info: str) -> str | None:
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        m = re.match(r"^\s{0,3}(`{3,}|~{3,})\s*([^`\s]*)", lines[i])
        if m is None:
            i += 1
            continue
        fence, name = m.group(1), m.group(2)
        close = next(
            (
                j
                for j in range(i + 1, len(lines))
                if lines[j].strip()
                and set(lines[j].strip()) == {fence[0]}
                and len(lines[j].strip()) >= len(fence)
            ),
            None,
        )
        if close is None:
            return None
        if name.strip().lower() == info:
            return "\n".join(lines[i + 1 : close])
        i = close + 1
    return None


def parse_coverage_matrix(text: str) -> CoverageParse:
    """A ``COVERAGE.md``: a fenced ```` ```coverage ```` JSON array, else ``| capability | decision | reason |`` tables."""
    out = CoverageParse()
    src = text.replace("\r\n", "\n")
    stripped, _ = strip_fenced_code(src)
    declared = _DECLARATION_RE.search(_HTML_COMMENT_RE.sub("", stripped))
    if declared:
        out.declaration = declared.group(1).strip()
    body = _fenced_block(src, "coverage")
    if body:
        out.format = "json"
        try:
            parsed = json.loads(body)
        except ValueError:
            out.errors.append("fenced ```coverage block is not valid JSON")
            return out
        if not isinstance(parsed, list):
            out.errors.append("fenced ```coverage block must be a JSON array")
            return out
        for i, item in enumerate(parsed):
            if not isinstance(item, dict):
                out.errors.append(f"row[{i}]: not an object")
                continue

            def cell(key: str, row: dict[str, Any] = item) -> str:
                value = row.get(key)
                return value.strip() if isinstance(value, str) else ""

            capability = cell("capability")
            if not capability:
                out.errors.append(f'row[{i}]: missing/empty "capability"')
                continue
            decision = cell("decision").upper()
            if decision not in _DECISIONS:
                out.errors.append(f'row[{i}]: decision "{decision}" not in {{INTEGRATE, OPT-OUT}}')
                continue
            reason = cell("reason")
            out.rows.append(CoverageRow(capability, decision, reason))
        return out
    in_matrix = False
    for line in src.split("\n"):
        trimmed = line.strip()
        if not trimmed.startswith("|"):
            in_matrix = False
            continue
        inner = trimmed[1:-1] if trimmed.endswith("|") else trimmed[1:]
        cells = [c.strip() for c in inner.split("|")]
        if len(cells) < 2:
            continue
        if all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
            continue
        decision = re.sub(r"[*_`]", "", cells[1] if len(cells) > 1 else "").strip().upper()
        if cells[0].lower() == "capability":
            in_matrix = True
            if out.format == "none":
                out.format = "table"
            continue
        if not in_matrix:
            continue
        if decision not in _DECISIONS:
            if len(cells) >= 3 and cells[0]:
                out.errors.append(f'row: decision "{decision}" not in {{INTEGRATE, OPT-OUT}}')
            continue
        if out.format == "none":
            out.format = "table"
        if len(cells) > 3:
            out.errors.append(f"row: {len(cells)} columns (expected 3 — unescaped pipe in a cell?)")
        out.rows.append(CoverageRow(cells[0], decision, (cells[2] if len(cells) > 2 else "").strip()))
    return out


def validate_coverage_matrix(text: str) -> CoverageValidation:
    """Is the matrix complete: every capability ``INTEGRATE`` or ``OPT-OUT`` with a reason, or a reasoned declaration."""
    parsed = parse_coverage_matrix(text)
    errors = list(parsed.errors)
    rows = parsed.rows
    empty = {"surface": 0, "integrate": 0, "optout": 0}
    if parsed.declaration is not None:
        if rows:
            errors.append(
                'declares "no external API integration" but also contains coverage rows — remove the declaration or the rows'
            )
        else:
            if len(parsed.declaration) > REASON_MAX_LEN:
                errors.append(f"declaration reason exceeds {REASON_MAX_LEN} chars")
            return CoverageValidation(not errors, tuple(errors), empty, none_declared=not errors)
    if not rows:
        if not errors:
            errors.append("matrix is empty — no capabilities enumerated")
        return CoverageValidation(False, tuple(errors), empty)
    seen: set[str] = set()
    for i, row in enumerate(rows):
        if not row.capability:
            errors.append(f"row[{i}]: empty capability name")
        else:
            if re.search(r"[|\n\r]", row.capability):
                errors.append(
                    f"row[{i}]: capability contains a pipe or newline (unsupported in a table cell)"
                )
            if len(row.capability) > CAPABILITY_MAX_LEN:
                errors.append(f"row[{i}]: capability exceeds {CAPABILITY_MAX_LEN} chars")
        if row.reason and re.search(r"[|\n\r]", row.reason):
            errors.append(f"row[{i}]: reason contains a pipe or newline (unsupported in a table cell)")
        if len(row.reason) > REASON_MAX_LEN:
            errors.append(f"row[{i}]: reason exceeds {REASON_MAX_LEN} chars")
        key = row.capability.lower()
        if key and key in seen:
            errors.append(f"row[{i}]: duplicate capability")
        if key:
            seen.add(key)
        if row.decision not in _DECISIONS:
            errors.append(f"row[{i}]: decision not in {{INTEGRATE, OPT-OUT}}")
        if row.decision == "OPT-OUT" and not row.reason:
            errors.append(f"row[{i}]: OPT-OUT missing reason")
    counts = {
        "surface": len(rows),
        "integrate": sum(r.decision == "INTEGRATE" for r in rows),
        "optout": sum(r.decision == "OPT-OUT" for r in rows),
    }
    return CoverageValidation(not errors, tuple(errors), counts)


def render_coverage_matrix(rows: Sequence[CoverageRow]) -> str:
    """The table form of a matrix (``renderCoverageMatrix``)."""
    body = "\n".join(f"| {r.capability} | {r.decision} | {r.reason} |" for r in rows)
    return f"| capability | decision | reason |\n|---|---|---|\n{body}"


# -- the gate -----------------------------------------------------------------------------------------
async def read_phase_scope(tree: PlanningTree, phase_dir: str | None, phase: str) -> tuple[str, str | None]:
    """``readPhaseScope``: the phase's plans, else its roadmap section; ``(text, read_error)``."""
    chunks: list[str] = []
    if phase_dir and await tree.files(phase_dir):
        scan = await scan_phase_plans(tree, phase_dir)
        if not scan.readable:
            return "", "could not read the phase directory"
        for name in sorted(scan.plan_files):
            text = await tree.read(f"{phase_dir}/{name}")
            if text is None:
                return "\n\n".join(chunks), f"could not read {name}: it disappeared since the scan"
            chunks.append(text)
    if "".join(chunks).strip():
        return "\n\n".join(chunks), None
    if phase:
        roadmap = await tree.read_planning("ROADMAP.md")
        section = get_roadmap_phase_section(roadmap, phase) if roadmap else None
        if section:
            return section, None
    return "", None


def _gate(outcome: str, message: str, **data: Any) -> GateVerdict:
    return GateVerdict(outcome, message, data)  # type: ignore[arg-type]


async def check_api_coverage(tree: PlanningTree, phase: str, phase_dir: str | None) -> GateVerdict:
    """``check api-coverage.verify-pre``: a phase that integrates an external API carries a complete matrix."""
    if not await tree.files(tree.phases, recursive=False) and not await tree.exists(tree.phases):
        return _gate(
            "pass",
            "api-coverage: no .planning/phases directory; gate skipped (not a GSD project layout)",
            block=False,
            passed=True,
            coverage_present=False,
            detected=False,
        )
    if not phase_dir:
        return _gate(
            "block",
            f'api-coverage: could not resolve phase "{phase}" under .planning/phases/. '
            "Resolve the phase directory (or produce COVERAGE.md) before sealing.",
            block=True,
            passed=False,
            coverage_present=False,
            detected=False,
            phase_lookup_failed=True,
        )
    files = await tree.files(phase_dir)
    coverage = next((f for f in files if re.fullmatch(r"COVERAGE\.md", f, re.I)), None)
    suffixed = sorted(f for f in files if re.search(r"-COVERAGE\.md$", f, re.I))
    if coverage is None and len(suffixed) == 1:
        coverage = suffixed[0]
    if coverage is not None:
        text = await tree.read(f"{phase_dir}/{coverage}")
        if text is None:
            return _gate(
                "unavailable",
                "api-coverage: COVERAGE.md exists but is unreadable — fix file permissions/encoding before sealing",
                block=True,
                passed=False,
                coverage_present=True,
            )
        v = validate_coverage_matrix(text)
        if v.valid and v.none_declared:
            scope, read_error = await read_phase_scope(tree, phase_dir, phase)
            detection = detect_api_integration(scope)
            base = (
                f"api-coverage: COVERAGE.md declares no external API integration, overriding {len(detection.signals)} "
                "detected signal(s) — confirm the declaration is accurate"
                if detection.detected
                else "api-coverage: COVERAGE.md declares no external API integration — matrix not required"
            )
            message = (
                f"{base} (note: phase scope was incompletely read — {read_error})" if read_error else base
            )
            return _gate(
                "pass",
                message,
                block=False,
                passed=True,
                coverage_present=True,
                matrix=coverage,
                counts=dict(v.counts),
                none_declared=True,
                detected=detection.detected,
                signals=[{"verb": s.verb, "noun": s.noun} for s in detection.signals],
            )
        if v.valid:
            return _gate(
                "pass",
                f"api-coverage: matrix present ({v.counts['surface']} capabilities, {v.counts['optout']} opt-out)",
                block=False,
                passed=True,
                coverage_present=True,
                matrix=coverage,
                counts=dict(v.counts),
            )
        return _gate(
            "block",
            f"api-coverage: COVERAGE.md has {len(v.errors)} problem(s) — fix the matrix (every capability INTEGRATE or "
            "OPT-OUT with a reason) before sealing",
            block=True,
            passed=False,
            coverage_present=True,
            matrix=coverage,
            error_count=len(v.errors),
            errors=list(v.errors),
        )
    if len(suffixed) > 1:
        return _gate(
            "block",
            f"api-coverage: multiple *-COVERAGE.md files found ({len(suffixed)}) — consolidate into one COVERAGE.md "
            "before sealing",
            block=True,
            passed=False,
            coverage_present=False,
        )
    scope, read_error = await read_phase_scope(tree, phase_dir, phase)
    if read_error:
        return _gate(
            "unavailable",
            f"api-coverage: could not read the phase scope ({read_error}); refusing to certify no external-API "
            "integration from incomplete scope. Fix the unreadable plan file, or add a COVERAGE.md declaration.",
            block=True,
            passed=False,
            coverage_present=False,
            detected=False,
        )
    if not scope.strip():
        return _gate(
            "block",
            "api-coverage: the phase scope is empty — no plan body and no roadmap section were found, so nothing "
            "was examined. Refusing to certify no external-API integration from an unestablished scope. Add the "
            "phase plan, or add a COVERAGE.md declaration.",
            block=True,
            passed=False,
            coverage_present=False,
            detected=False,
            scope_unavailable=True,
        )
    detection = detect_api_integration(scope)
    if detection.detected:
        return _gate(
            "block",
            "api-coverage: external-API integration detected without a coverage matrix. Produce COVERAGE.md "
            "enumerating the API surface (every capability INTEGRATE or OPT-OUT with a reason) before sealing. "
            "Full coverage is the default.",
            block=True,
            passed=False,
            coverage_present=False,
            detected=True,
            signals=[{"verb": s.verb, "noun": s.noun} for s in detection.signals],
        )
    return _gate(
        "pass",
        "api-coverage: no external-API integration detected; coverage matrix not required",
        block=False,
        passed=True,
        coverage_present=False,
        detected=False,
    )


__all__ = [
    "DEFAULT_NOUNS",
    "DEFAULT_VERBS",
    "CoverageParse",
    "CoverageRow",
    "CoverageValidation",
    "Detection",
    "Signal",
    "check_api_coverage",
    "detect_api_integration",
    "parse_coverage_matrix",
    "read_phase_scope",
    "render_coverage_matrix",
    "validate_coverage_matrix",
]
