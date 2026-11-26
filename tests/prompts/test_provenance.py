"""Provenance: every byte of a carried prompt is upstream's or a declared change.

* every inventoried upstream file is claimed (carried, extracted or omitted) by exactly one manifest;
* the verbatim copies under ``upstream/`` match their sha256 in ``upstream/INVENTORY.tsv``;
* regenerating the data reproduces the committed files byte for byte;
* every change has a code and a reason; every ``find`` occurs ``count`` times; every ``cut`` that
  names a node names one that exists in the package; every X1 extraction names its file and line.

Every inventoried file is claimed, so ``ALLOW_UNCLAIMED`` is false; it exists only to let a new manifest
land in two steps.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
ALLOW_UNCLAIMED = False
OMIT_CODES = {"C", "O-H", "O-P", "O-X", "O-D"}


def _load_tool(name: str) -> ModuleType:
    path = ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_gsd_tools_{name}", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


vendor = _load_tool("vendor_prompts")
fetch = _load_tool("fetch_upstream")


@pytest.fixture(scope="module")
def manifests() -> list[Any]:
    return vendor.load_manifests()


@pytest.fixture(scope="module")
def inventory() -> list[str]:
    return [f"{row['repo']}/{row['path']}" for row in fetch.read_inventory()]


def claims(manifests: list[Any]) -> dict[str, list[str]]:
    """Inventoried path -> the manifests that claim it."""
    out: dict[str, set[str]] = {}
    for manifest in manifests:
        for entry in manifest.files:
            out.setdefault(entry["source"], set()).add(manifest.path.name)
        for entry in manifest.x1:
            out.setdefault(entry["source"], set()).add(manifest.path.name)
        for entry in manifest.omits:
            out.setdefault(entry["path"], set()).add(manifest.path.name)
    return {k: sorted(v) for k, v in out.items()}


def test_upstream_copies_match_inventory() -> None:
    assert fetch.check() == 0


def test_inventory_has_both_licences(inventory: list[str]) -> None:
    assert "gsd-core/LICENSE" in inventory and "gsd-pi/LICENSE" in inventory


def test_every_claim_is_an_inventoried_file(manifests: list[Any], inventory: list[str]) -> None:
    known = set(inventory)
    unknown = sorted(p for p in claims(manifests) if p not in known)
    assert not unknown, f"claimed paths not in upstream/INVENTORY.tsv: {unknown[:20]}"


def test_every_file_is_claimed_by_exactly_one_manifest(manifests: list[Any], inventory: list[str]) -> None:
    owners = claims(manifests)
    twice = {p: o for p, o in owners.items() if len(o) > 1}
    assert not twice, f"claimed by more than one manifest: {dict(list(twice.items())[:20])}"
    unclaimed = [p for p in inventory if p not in owners]
    if unclaimed and not ALLOW_UNCLAIMED:
        pytest.fail(f"{len(unclaimed)} inventoried files are claimed by no manifest: {unclaimed[:20]}")
    if unclaimed:
        print(f"\nunclaimed upstream files (allowed until integration): {len(unclaimed)}")


def test_a_file_is_not_both_carried_and_omitted(manifests: list[Any]) -> None:
    carried = {e["source"] for m in manifests for e in m.files}
    omitted = Counter(e["path"] for m in manifests for e in m.omits)
    assert not carried & set(omitted), sorted(carried & set(omitted))[:20]
    assert all(n == 1 for n in omitted.values()), [p for p, n in omitted.items() if n > 1][:20]


def test_omissions_have_a_code_and_a_reason(manifests: list[Any]) -> None:
    for manifest in manifests:
        for entry in manifest.omits:
            assert entry.get("code") in OMIT_CODES, (manifest.path.name, entry)
            assert str(entry.get("reason", "")).strip(), (manifest.path.name, entry)


def test_changes_have_codes_and_reasons(manifests: list[Any]) -> None:
    for manifest in manifests:
        for entry in manifest.files:
            assert entry.get("codes"), (manifest.path.name, entry.get("source"))
            assert set(entry["codes"]) <= vendor.FILE_CODES, (manifest.path.name, entry.get("source"))
            for change in entry.get("change", []):
                assert change.get("code") in vendor.CHANGE_CODES, (
                    manifest.path.name,
                    entry["source"],
                    change,
                )
                assert str(change.get("reason", "")).strip(), (manifest.path.name, entry["source"], change)


def _resolve(node: str) -> Any:
    """Import ``module:attr``, ``gsd_langgraph.module.attr`` or the short ``core.plan.attr``."""
    name = node.strip()
    if ":" in name:
        module, _, attr = name.partition(":")
        obj: Any = importlib.import_module(module)
        for part in attr.split("."):
            obj = getattr(obj, part)
        return obj
    if not name.startswith("gsd_langgraph."):
        name = f"gsd_langgraph.{name}"
    parts = name.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:cut]))
        except ModuleNotFoundError:
            continue
        for part in parts[cut:]:
            obj = getattr(obj, part)
        return obj
    raise ModuleNotFoundError(node)


def test_cut_nodes_exist(manifests: list[Any]) -> None:
    missing = []
    for manifest in manifests:
        for entry in manifest.files:
            for change in entry.get("change", []):
                if "cut" in change and change.get("node"):
                    try:
                        _resolve(str(change["node"]))
                    except (ImportError, AttributeError):
                        missing.append((manifest.path.name, entry["source"], change["node"]))
    assert not missing, missing[:20]


def test_x1_extractions_name_their_file_and_line(manifests: list[Any]) -> None:
    for manifest in manifests:
        for entry in manifest.x1:
            assert entry.get("source") and int(entry.get("line", 0)) >= 1, (manifest.path.name, entry)
            assert str(entry.get("reason", "")).strip(), (manifest.path.name, entry)


def test_regeneration_reproduces_the_committed_data(manifests: list[Any]) -> None:
    generated = vendor.generate(manifests)
    assert vendor.check(generated) == []


def test_writing_refuses_files_no_manifest_produces(tmp_path: Path) -> None:
    (tmp_path / "core").mkdir()
    (tmp_path / "core" / "orphan.md").write_text("kept", encoding="utf-8")
    with pytest.raises(vendor.ManifestError, match=r"core/orphan\.md"):
        vendor.write({"core/new.md": "new"}, tmp_path)
    assert (tmp_path / "core" / "orphan.md").read_text(encoding="utf-8") == "kept"
    assert not (tmp_path / "core" / "new.md").exists()


def test_generator_applies_declared_changes(tmp_path: Path) -> None:
    """The mechanics of extract, cut and find, on a synthetic upstream file."""
    entry = {
        "source": "gsd-core/LICENSE",
        "target": "x.md",
        "codes": ["S2"],
        "extract": {"from_line": 1, "to_line": 5},
        "change": [
            {"code": "R1", "reason": "test", "cut": {"from_line": 2, "to_line": 2}},
            {"code": "T1", "reason": "test", "find": "MIT License", "replace": "{{licence}}", "count": 1},
        ],
    }
    text = vendor.apply_file(entry, where="test")
    upstream = (ROOT / "upstream" / "gsd-core" / "LICENSE").read_text().splitlines(keepends=True)
    expected = "".join([upstream[0], *upstream[2:5]]).replace("MIT License", "{{licence}}")
    assert text == expected
    bad = {
        **entry,
        "change": [{"code": "T1", "reason": "test", "find": "absent text", "replace": "", "count": 1}],
    }
    with pytest.raises(vendor.ManifestError):
        vendor.apply_file(bad, where="test")
    no_reason = {**entry, "change": [{"code": "T1", "find": "MIT", "replace": "x"}]}
    with pytest.raises(vendor.ManifestError):
        vendor.apply_file(no_reason, where="test")
    s1_without_node = {
        **entry,
        "change": [{"code": "S1", "reason": "r", "cut": {"from_line": 3, "to_line": 3}}],
    }
    with pytest.raises(vendor.ManifestError):
        vendor.apply_file(s1_without_node, where="test")


def test_x1_parts_must_occur_in_their_span() -> None:
    entry = {
        "target": "t.toml",
        "key": "k",
        "source": "gsd-core/LICENSE",
        "line": 1,
        "end_line": 3,
        "parts": ["MIT", "Copyright"],
        "reason": "test",
    }
    assert vendor.x1_text(entry, where="test") == "MITCopyright"
    with pytest.raises(vendor.ManifestError):
        vendor.x1_text({**entry, "parts": ["Copyright", "MIT"]}, where="test")


def test_verbs_inventory_exists() -> None:
    lines = (ROOT / "upstream" / "VERBS.tsv").read_text().splitlines()
    assert lines[0].split("\t")[:2] == ["verb", "form"]
    assert len(lines) > 100
