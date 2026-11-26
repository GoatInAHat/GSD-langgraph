"""Phase ids: normalisation, ordering, directory names, decimal insertion.

Port of the parts of upstream ``phase-id`` and ``core-utils`` that the flow needs: the sequential
grammar (``1``, ``01``, ``12A``, ``2.1``, a project-code prefix such as ``CK-01``), the
milestone-prefixed grammar (``3-01``), sentinel phases (``0`` and ``999.x``), the bracket display
form of ``references/phase-id-convention.md`` (``[GSD.02] 05.03-01``) and phase-directory
matching (``matchPhaseDirs``).  Custom phase ids (``phase_naming: custom``) are not ported.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Iterable
from dataclasses import dataclass

SENTINEL_RANGES = (0, 999)

_PROJECT_CODE_STRIP = re.compile(r"^[A-Z][A-Z0-9_]*-(?=\d)")
_PROJECT_CODE_STRIP_I = re.compile(r"^[A-Z][A-Z0-9_]*-(?=\d)", re.I)
_PROJECT_CODE_CAPTURE_I = re.compile(r"^([A-Z][A-Z0-9_]*)-(\d.*)$", re.I | re.S)

PHASE_NUMBER_TOKEN_SOURCE = r"\d+[A-Z]?(?:\.\d+)*"
PHASE_NUMBER_TOKEN_SOURCE_MILESTONE_PREFIXED = r"\d+(?:-\d+)?[A-Z]?(?:\.\d+)*"
PHASE_CONTINUATION_SEGMENT_SOURCE = r"\d{2}(?!\d)"
_CONTINUATION_PREFIX = re.compile(rf"^{PHASE_CONTINUATION_SEGMENT_SOURCE}")
_LEADING_DIGIT_RUN = re.compile(r"^(\d+)(?:-|$)")
_LEADING_DIGIT_RUN_PREFIX = re.compile(r"^\d+")
_BARE_INTEGER = re.compile(r"^\d+$")
_MILESTONE_PREFIXED = re.compile(r"^(\d+)((?:-\d+)+)([A-Z]?(?:\.\d+)*)$", re.I)
_STANDARD = re.compile(r"^(\d+)([A-Z])?((?:\.\d+)*)", re.I)
_BRACKET_DIR_TOKEN = re.compile(r"^[A-Z][A-Z0-9_]*\.(?:[1-9]\d{2,}|\d{2})-(\d+(?:\.\d+)?)(?=-|$)", re.I)


def strip_project_code_prefix(value: object, case_insensitive: bool = True) -> str:
    """``CK-01`` -> ``01``: remove a project-code prefix that is followed by a digit."""
    return (_PROJECT_CODE_STRIP_I if case_insensitive else _PROJECT_CODE_STRIP).sub("", str(value), count=1)


def has_project_code_prefix(value: object) -> bool:
    """True when ``value`` starts with a project-code prefix."""
    return _PROJECT_CODE_STRIP_I.match(str(value)) is not None


def normalize_phase_name(phase: object) -> str:
    """The padded form of a phase id (``1`` -> ``01``, ``12.1`` -> ``12.1``, ``3-1`` -> ``03-01``)."""
    text = str(phase)
    stripped = strip_project_code_prefix(text, False)
    m = _MILESTONE_PREFIXED.match(stripped)
    if m:
        major = m.group(1).rjust(2, "0")
        subs = [s.rjust(2, "0") for s in m.group(2)[1:].split("-")]
        return f"{major}-{'-'.join(subs)}{m.group(3) or ''}"
    m = _STANDARD.match(stripped)
    if m:
        return m.group(1).rjust(2, "0") + (m.group(2) or "") + (m.group(3) or "")
    return text


def _compare_text(a: str, b: str) -> int:
    return -1 if a < b else (1 if a > b else 0)


def compare_phase_num(a: object, b: object) -> int:
    """Order two phase ids: integer, then letter suffix, then decimal parts (``2`` < ``2.1`` < ``2.2`` < ``3``)."""
    sa, sb = strip_project_code_prefix(a), strip_project_code_prefix(b)
    ma, mb = _MILESTONE_PREFIXED.match(sa), _MILESTONE_PREFIXED.match(sb)
    if ma and mb:
        segs_a = [int(ma.group(1)), *[int(s) for s in ma.group(2)[1:].split("-")]]
        segs_b = [int(mb.group(1)), *[int(s) for s in mb.group(2)[1:].split("-")]]
        for i in range(max(len(segs_a), len(segs_b))):
            av = segs_a[i] if i < len(segs_a) else 0
            bv = segs_b[i] if i < len(segs_b) else 0
            if av != bv:
                return av - bv
        suf_a, suf_b = ma.group(3) or "", mb.group(3) or ""
        return 0 if suf_a == suf_b else (-1 if suf_a < suf_b else 1)
    if ma or mb:
        return _compare_text(str(a), str(b))
    pa, pb = _STANDARD.match(sa), _STANDARD.match(sb)
    if not pa or not pb:
        return _compare_text(str(a), str(b))
    diff = int(pa.group(1)) - int(pb.group(1))
    if diff:
        return diff
    la, lb = (pa.group(2) or "").upper(), (pb.group(2) or "").upper()
    if la != lb:
        if not la:
            return -1
        if not lb:
            return 1
        return -1 if la < lb else 1
    da = [int(p) for p in pa.group(3)[1:].split(".")] if pa.group(3) else []
    db = [int(p) for p in pb.group(3)[1:].split(".")] if pb.group(3) else []
    if not da and db:
        return -1
    if not db and da:
        return 1
    for i in range(max(len(da), len(db))):
        av = da[i] if i < len(da) else 0
        bv = db[i] if i < len(db) else 0
        if av != bv:
            return av - bv
    return 0


phase_sort_key = functools.cmp_to_key(compare_phase_num)
"""``sorted(ids, key=phase_sort_key)`` orders phase ids as :func:`compare_phase_num` does."""


def is_sentinel_phase_id(phase_id: object) -> bool:
    """Phase ``0`` and ``999.x`` are sentinels (never on the active roadmap)."""
    m = re.match(r"^0*(\d+)", strip_project_code_prefix(str(phase_id)))
    return m is not None and int(m.group(1)) in SENTINEL_RANGES


def is_sentinel_phase_dir(dir_name: str) -> bool:
    """A sentinel phase directory (bracket form reads its milestone)."""
    m = re.match(r"^[A-Z][A-Z0-9_]*\.(\d+)-\d", dir_name)
    if m:
        return int(m.group(1)) in SENTINEL_RANGES
    return is_sentinel_phase_id(dir_name)


@dataclass(frozen=True)
class TokenSegments:
    prefix: str
    segments: list[str]
    first_letter_prefixed: bool


def derive_token_segments(dir_name: str) -> TokenSegments:
    prefix = ""
    rest = dir_name
    m = _PROJECT_CODE_CAPTURE_I.match(dir_name)
    if m:
        prefix = m.group(1) + "-"
        rest = m.group(2)
    segments: list[str] = []
    first_letter = False
    for i, seg in enumerate(rest.split("-")):
        if i == 0:
            if re.match(r"^\d", seg):
                segments.append(seg)
            elif re.match(r"^[A-Za-z]{1,3}\d", seg):
                segments.append(seg)
                first_letter = True
            else:
                break
        elif (first_letter and re.match(r"^\d", seg)) or (
            not first_letter and _CONTINUATION_PREFIX.match(seg)
        ):
            segments.append(seg)
        else:
            break
    return TokenSegments(prefix, segments, first_letter)


def extract_phase_token(dir_name: str, convention: str | None = None) -> str:
    """The phase token of a directory name (``02-auth`` -> ``02``, ``2.1-fix`` -> ``2.1``, ``CK-01-x`` -> ``CK-01``)."""
    if convention == "bracket":
        m = _BRACKET_DIR_TOKEN.match(dir_name)
        if m:
            return m.group(1)
    parts = derive_token_segments(dir_name)
    if not parts.segments:
        return dir_name
    segments = list(parts.segments)
    if (
        not parts.first_letter_prefixed
        and len(segments) > 1
        and re.fullmatch(r"\d{2}[a-z][a-z0-9]*", segments[-1])
    ):
        segments.pop()
    return parts.prefix + "-".join(segments)


def phase_token_matches(dir_name: str, normalized: str, convention: str | None = None) -> bool:
    """Whether the token of ``dir_name`` is ``normalized`` (case-insensitive, with or without the project code)."""
    if extract_phase_token(dir_name, convention).upper() == normalized.upper():
        return True
    if extract_phase_token(dir_name).upper() == normalized.upper():
        return True
    stripped = strip_project_code_prefix(dir_name)
    return stripped != dir_name and extract_phase_token(stripped).upper() == normalized.upper()


def _unpad(s: str) -> str:
    return re.sub(r"^0+(?=\d)", "", s)


@dataclass(frozen=True)
class DirMatch:
    """The directories that match a phase query and whether the bare-integer fallback chose them."""

    matches: list[str]
    used_bare_fallback: bool = False


def match_phase_dirs(dirs: Iterable[str], query: str, convention: str | None = None) -> DirMatch:
    """Directories for a phase query (upstream ``matchPhaseDirs``): token match, literal match, bare-integer fallback."""
    dirs = list(dirs)
    normalized = normalize_phase_name(query)
    primary = [d for d in dirs if phase_token_matches(d, normalized, convention)]
    if primary:
        return DirMatch(primary)
    if query != normalized and "-" in query:
        literal = [d for d in dirs if phase_token_matches(d, query, convention)]
        if literal:
            return DirMatch(literal)
    if not _BARE_INTEGER.match(normalized):
        return DirMatch(primary)
    want = _unpad(normalized)
    fallback = []
    for d in dirs:
        m = _LEADING_DIGIT_RUN.match(strip_project_code_prefix(d))
        if m and _unpad(m.group(1)) == want:
            fallback.append(d)
    return DirMatch(fallback, bool(fallback))


def phase_number_for_match(dir_name: str, used_bare_fallback: bool, convention: str | None = None) -> str:
    """The display phase number of a matched directory."""
    if not used_bare_fallback:
        return extract_phase_token(dir_name, convention)
    stripped = strip_project_code_prefix(dir_name)
    prefix = dir_name[: len(dir_name) - len(stripped)]
    m = _LEADING_DIGIT_RUN_PREFIX.match(stripped)
    return prefix + m.group(0) if m else extract_phase_token(dir_name)


def phase_markdown_regex_source(phase_num: object) -> str:
    """A regex source matching a phase number in ROADMAP/STATE prose whatever the zero padding."""
    stripped = strip_project_code_prefix(phase_num)
    m = re.match(r"^(\d+)((?:-\d+)*)([A-Z]?(?:\.\d+)*)$", stripped, re.I)
    if m and m.group(2):
        major = m.group(1).lstrip("0") or "0"
        subs = [("0*" + re.escape(s.lstrip("0") or "0")) for s in m.group(2)[1:].split("-")]
        return f"0*{re.escape(major)}-{'-'.join(subs)}{re.escape(m.group(3) or '')}"
    m = re.match(r"^0*(\d+)([A-Z])?((?:\.\d+)*)$", stripped, re.I)
    if not m:
        return re.escape(str(phase_num))
    integer = m.group(1).lstrip("0") or "0"
    return f"0*{re.escape(integer)}{re.escape(m.group(2) or '')}{re.escape(m.group(3) or '')}"


def phase_key(token: object) -> str:
    """A canonical key of a phase token: padding and case collapse (``5``, ``05``, ``005`` are one key)."""
    stripped = re.sub(r"(^|[-.])0+(?=\d)", r"\1", strip_project_code_prefix(token))
    return normalize_phase_name(stripped).upper()


def parent_phase_key(key: str) -> str | None:
    """``12.1`` -> ``12``; ``None`` for an integer phase."""
    dot = key.find(".")
    return None if dot == -1 else key[:dot]


# -- slugs ---------------------------------------------------------------------------------------

_CYRILLIC = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo", "ж": "zh", "з": "z",
    "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
    "с": "s", "т": "t", "у": "u", "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh",
    "щ": "shch", "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}  # fmt: skip


def generate_slug(text: str | None, max_len: int | None = 60) -> str | None:
    """A directory slug: lower case, Cyrillic transliterated, runs of other characters become ``-``."""
    if not text:
        return None
    lowered = "".join(_CYRILLIC.get(ch, ch) for ch in text.lower())
    collapsed = re.sub(r"[^a-z0-9]+", "-", lowered)
    if max_len is not None:
        collapsed = collapsed[:max_len]
    return collapsed.strip("-")


def phase_directory_name(phase_id: str, slug: str, project_code: str | None = None) -> str:
    """``NN[.M]-slug``, with a project code prefix when one is configured."""
    base = f"{normalize_phase_name(phase_id)}-{slug}" if slug else normalize_phase_name(phase_id)
    return f"{project_code}-{base}" if project_code else base


# -- decimal phases -----------------------------------------------------------------------------


def next_decimal(base_phase: object, existing_ids: Iterable[str]) -> dict[str, object]:
    """The next decimal phase after ``base_phase`` (upstream ``phase next-decimal``).

    ``existing_ids`` are the phase tokens found in the phases directory and in the roadmap.  The
    result carries ``base_phase``, ``next`` and ``existing`` as the CLI prints them: with
    ``06``, ``06.1`` and ``06.3`` present the next is ``06.4``.
    """
    base = normalize_phase_name(base_phase)
    nums: set[int] = set()
    pattern = re.compile(rf"^(?:[A-Z][A-Z0-9_]*-)?0*{re.escape(base.lstrip('0') or '0')}\.(\d+)$", re.I)
    for token in existing_ids:
        m = pattern.match(str(token))
        if m:
            nums.add(int(m.group(1)))
    nxt = (max(nums) + 1) if nums else 1
    return {
        "base_phase": base,
        "next": f"{base}.{nxt}",
        "existing": [f"{base}.{n}" for n in sorted(nums)],
    }


# -- prose ---------------------------------------------------------------------------------------

_PHASE_PROSE = re.compile(r"^\s*(?:Phase\s+)?(?:[A-Z][A-Z0-9_]*-)?(\d+[A-Z]?(?:\.\d+)*)\b", re.I)
_PHASE_PROSE_MILESTONE = re.compile(
    rf"^\s*(?:Phase\s+)?(?:[A-Z][A-Z0-9_]*-)?({PHASE_NUMBER_TOKEN_SOURCE_MILESTONE_PREFIXED})\b", re.I
)


def parse_phase_from_prose(value: str, convention: str | None = None) -> str | None:
    """The leading phase id of a STATE ``Phase:`` value; ``None`` when it does not begin with one (#2111)."""
    pattern = _PHASE_PROSE_MILESTONE if convention == "milestone-prefixed" else _PHASE_PROSE
    m = pattern.match(value)
    return m.group(1) if m else None


def strip_inserted_marker(name: str) -> str:
    """Drop a trailing ``(INSERTED)`` from a phase name (#5824)."""
    stripped = re.sub(r"\s*\(INSERTED\)\s*$", "", name, flags=re.I).strip()
    return stripped if stripped else name.strip()


# -- bracket convention ------------------------------------------------------------------------


@dataclass(frozen=True)
class BracketId:
    """A bracket identity: project code, milestone, phase, optional sub-phase and plan."""

    project: str
    milestone: int
    phase: int
    subphase: int | None = None
    plan: int | None = None

    def render(self) -> str:
        """``[GSD.02] 05.03-01``"""
        phase = f"{self.phase:02d}" + (f".{self.subphase:02d}" if self.subphase is not None else "")
        plan = f"-{self.plan:02d}" if self.plan is not None else ""
        return f"[{self.project}.{self.milestone:02d}] {phase}{plan}"

    def directory_prefix(self) -> str:
        """``GSD.02-05.03`` (the directory form carries the same identity without brackets)."""
        phase = f"{self.phase:02d}" + (f".{self.subphase:02d}" if self.subphase is not None else "")
        return f"{self.project}.{self.milestone:02d}-{phase}"


_BRACKET_DISPLAY = re.compile(r"^\[([A-Z][A-Z0-9_]*)\.(\d{2,})\]\s*(\d+)(?:\.(\d+))?(?:-(\d+))?$")


def parse_bracket_id(text: str) -> BracketId | None:
    """Parse ``[GSD.02] 05.03-01``; ``None`` when ``text`` is not that grammar."""
    m = _BRACKET_DISPLAY.match(text.strip())
    if not m:
        return None
    return BracketId(
        m.group(1),
        int(m.group(2)),
        int(m.group(3)),
        int(m.group(4)) if m.group(4) else None,
        int(m.group(5)) if m.group(5) else None,
    )
