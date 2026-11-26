"""Skills: project skills found in the workspace, skills the caller supplies, and carried skills.

Upstream's agents are told to use skills (``gsd-core/references/project-skills-discovery.md``,
``agent-skills-bootstrap.md``; gsd-pi's ``system.md``).  A skill is a directory with a ``SKILL.md``
(YAML frontmatter ``name`` and ``description``) and optional further files.

* Project skills are discovered under the workspace directories upstream scans: gsd-core's
  ``.claude/skills/`` and ``.agents/skills/`` (:data:`CORE_SKILL_DIRS`), gsd-pi's
  ``.agents/skills/``, ``.claude/skills/`` and ``.gsd/skills/`` (:data:`PI_SKILL_DIRS`,
  ``skill-discovery.ts``), plus the directories named by the ``agent_skills`` config.  The first
  skill of a (normalised) name wins.
* Caller skills (:class:`SkillSource`, ``GSDContext.skills``) are served at the virtual location
  ``~/.claude/skills/<name>/`` by the ``Read`` tool.
* Carried skills (gsd-pi's, under ``prompts/data/pi/skills/``) are served at
  ``~/.gsd/agent/skills/<name>/``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from gsd_langgraph.config import GSDConfig, parse_frontmatter
from gsd_langgraph.prompts.registry import PromptRegistry
from gsd_langgraph.workspace.protocol import Workspace

CORE_SKILL_DIRS: tuple[str, ...] = (".claude/skills", ".agents/skills")
PI_SKILL_DIRS: tuple[str, ...] = (".agents/skills", ".claude/skills", ".gsd/skills")
CALLER_SKILL_ROOT = "~/.claude/skills/"
PACKAGE_SKILL_ROOT = "~/.gsd/agent/skills/"


def normalize_skill_name(name: str) -> str:
    """The comparison form of a skill name (trimmed, lower case)."""
    return name.strip().lower()


def skill_metadata(text: str, fallback_name: str) -> tuple[str, str]:
    """``(name, description)`` of a ``SKILL.md``, defaulting as ``skill-discovery.ts`` does."""
    meta, _ = parse_frontmatter(text)
    name = str(meta.get("name") or fallback_name).strip()
    description = str(meta.get("description") or f"Skill: {name}").strip()
    return name, description


@dataclass(frozen=True)
class SkillSource:
    """A skill supplied by the caller: its files by relative path (``SKILL.md`` required)."""

    name: str
    files: Mapping[str, str]
    description: str = ""

    def __post_init__(self) -> None:
        if "SKILL.md" not in self.files:
            raise ValueError(f"skill {self.name!r} has no SKILL.md")
        object.__setattr__(self, "files", MappingProxyType(dict(self.files)))
        if not self.description:
            _, desc = skill_metadata(self.files["SKILL.md"], self.name)
            object.__setattr__(self, "description", desc)

    @classmethod
    def from_directory(cls, path: str | os.PathLike[str], name: str | None = None) -> SkillSource:
        """Read a skill directory from the local disk."""
        root = Path(path)
        files = {
            p.relative_to(root).as_posix(): p.read_text(encoding="utf-8")
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }
        skill_name, desc = skill_metadata(files.get("SKILL.md", ""), name or root.name)
        return cls(name=name or skill_name, files=files, description=desc)


@dataclass(frozen=True)
class Skill:
    """A skill in the catalogue: where its ``SKILL.md`` can be read, and its other files."""

    name: str
    description: str
    location: str
    """Path of ``SKILL.md`` for the ``Read`` tool (workspace-relative, or a virtual installer path)."""
    origin: Literal["project", "caller", "package"]
    files: tuple[str, ...] = ()
    """Paths of the skill's files relative to its directory."""

    @property
    def directory(self) -> str:
        """The skill directory (the parent of ``SKILL.md``)."""
        return self.location.rsplit("/", 1)[0] if "/" in self.location else "."


@dataclass(frozen=True)
class SkillCatalog:
    """The skills an agent may use, first of a name wins."""

    skills: tuple[Skill, ...] = ()
    sources: Mapping[str, SkillSource] = field(default_factory=dict)

    def find(self, name: str) -> Skill | None:
        """The skill named ``name`` (normalised), or ``None``."""
        wanted = normalize_skill_name(name.removeprefix("/"))
        for skill in self.skills:
            if (
                normalize_skill_name(skill.name) == wanted
                or normalize_skill_name(skill.directory.rsplit("/", 1)[-1]) == wanted
            ):
                return skill
        return None

    def caller_file(self, path: str) -> str | None:
        """The text of a caller skill's file at its virtual location, or ``None``."""
        norm = path.lstrip("@")
        for prefix in (CALLER_SKILL_ROOT, "$HOME/.claude/skills/"):
            if norm.startswith(prefix):
                name, _, rel = norm[len(prefix) :].partition("/")
                source = self.sources.get(normalize_skill_name(name))
                if source is not None:
                    return source.files.get(rel or "SKILL.md")
        return None


async def _directory_skills(workspace: Workspace, directory: str) -> list[Skill]:
    out: list[Skill] = []
    for skill_md in await workspace.glob(f"{directory.rstrip('/')}/*/SKILL.md"):
        folder = skill_md.rsplit("/", 1)[0]
        try:
            text = await workspace.read_text(skill_md)
        except (OSError, UnicodeDecodeError):
            continue
        name, desc = skill_metadata(text, folder.rsplit("/", 1)[-1])
        files = tuple(p[len(folder) + 1 :] for p in await workspace.glob(f"{folder}/**/*"))
        out.append(Skill(name=name, description=desc, location=skill_md, origin="project", files=files))
    return out


async def _configured_skills(workspace: Workspace, config: GSDConfig, agent_type: str | None) -> list[Skill]:
    entries: list[str] = []
    for key, value in config.agent_skills.items():
        if agent_type is not None and key != agent_type:
            continue
        entries.extend([value] if isinstance(value, str) else list(value))
    out: list[Skill] = []
    for entry in entries:
        if entry.startswith("global:"):
            continue  # a skill of the runtime's global directory; a caller passes it as a SkillSource
        folder = entry.rstrip("/")
        if folder.endswith("SKILL.md"):
            folder = folder.rsplit("/", 1)[0]
        skill_md = f"{folder}/SKILL.md"
        if await workspace.exists(skill_md):
            out.extend(
                s
                for s in await _directory_skills(workspace, folder.rsplit("/", 1)[0] or ".")
                if s.location == skill_md
            )
    return out


def caller_skills(sources: Sequence[SkillSource]) -> list[Skill]:
    """Catalogue entries of the caller's skills, at their virtual location."""
    return [
        Skill(
            name=s.name,
            description=s.description,
            location=f"{CALLER_SKILL_ROOT}{s.name}/SKILL.md",
            origin="caller",
            files=tuple(sorted(s.files)),
        )
        for s in sources
    ]


def package_skills(prompts: PromptRegistry) -> list[Skill]:
    """Catalogue entries of the carried skills (``pi/skills/<name>/SKILL.md``)."""
    out: list[Skill] = []
    for key in prompts.keys():
        if key.startswith("pi/skills/") and key.endswith("/SKILL") and key.count("/") == 3:
            folder = key[len("pi/skills/") : -len("/SKILL")]
            name, desc = skill_metadata(prompts.text(key), folder)
            files = tuple(
                (k[len(f"pi/skills/{folder}/") :] + ("" if "." in k.rsplit("/", 1)[-1] else ".md"))
                for k in prompts.keys()
                if k.startswith(f"pi/skills/{folder}/")
            )
            out.append(
                Skill(
                    name=name,
                    description=desc,
                    location=f"{PACKAGE_SKILL_ROOT}{folder}/SKILL.md",
                    origin="package",
                    files=files,
                )
            )
    return out


async def build_catalog(
    workspace: Workspace,
    *,
    sources: Sequence[SkillSource] = (),
    prompts: PromptRegistry | None = None,
    config: GSDConfig | None = None,
    dirs: Sequence[str] = CORE_SKILL_DIRS,
    agent_type: str | None = None,
    include_package: bool = False,
) -> SkillCatalog:
    """The catalogue an agent sees: project skills, configured skills, caller skills, carried skills."""
    found: list[Skill] = []
    for directory in dirs:
        found.extend(await _directory_skills(workspace, directory))
    if config is not None:
        found.extend(await _configured_skills(workspace, config, agent_type))
    found.extend(caller_skills(sources))
    if include_package and prompts is not None:
        found.extend(package_skills(prompts))
    seen: set[str] = set()
    unique: list[Skill] = []
    for skill in found:
        key = normalize_skill_name(skill.name)
        if key not in seen:
            seen.add(key)
            unique.append(skill)
    return SkillCatalog(tuple(unique), MappingProxyType({normalize_skill_name(s.name): s for s in sources}))
