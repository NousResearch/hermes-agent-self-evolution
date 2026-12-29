"""Skill catalog snapshots: the descriptions that compete inside skills_list().

Parsing is self-contained (PyYAML only) so the routing oracle can be imported
without pulling in DSPy.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Mapping, Optional

import yaml


def _split_frontmatter(raw: str) -> tuple[str, str]:
    # Match the runtime loader: Windows editors can prefix UTF-8 skill files with a BOM.
    lines = raw.removeprefix("\ufeff").splitlines()
    start = 0
    while start < len(lines) and not lines[start].strip():
        start += 1
    if start >= len(lines) or lines[start].strip() != "---":
        return "", raw.strip()
    for end in range(start + 1, len(lines)):
        if lines[end].strip() == "---":
            return "\n".join(lines[start + 1:end]), "\n".join(lines[end + 1:]).strip()
    return "", raw.strip()


@dataclass(frozen=True)
class SkillEntry:
    name: str
    description: str
    category: str = ""
    path: str = ""
    body: str = ""  # NOT visible to the router in Hermes; used only for ablations

    def listing_line(self) -> str:
        return f"- {self.name}: {self.description}"


@dataclass(frozen=True)
class SkillCatalog:
    entries: tuple[SkillEntry, ...]

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for entry in self.entries:
            if not entry.name or entry.name in seen:
                raise ValueError(f"invalid or duplicate skill name: {entry.name!r}")
            seen.add(entry.name)

    @property
    def names(self) -> frozenset[str]:
        return frozenset(e.name for e in self.entries)

    def get(self, name: str) -> Optional[SkillEntry]:
        for entry in self.entries:
            if entry.name == name:
                return entry
        return None

    def listing(self) -> str:
        """The compact text a selector sees (mirrors skills_list())."""
        return "\n".join(e.listing_line() for e in self.entries)

    @property
    def token_cost(self) -> int:
        """Approximate tokens of the shared listing (chars/4, deterministic)."""
        return max(0, (len(self.listing()) + 3) // 4)

    def digest(self) -> str:
        payload = json.dumps([[e.name, e.description] for e in self.entries], ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def families(self) -> dict[str, tuple[str, ...]]:
        out: dict[str, list[str]] = {}
        for e in self.entries:
            out.setdefault(e.category or "uncategorized", []).append(e.name)
        return {k: tuple(v) for k, v in out.items()}

    def family_of(self, name: str) -> str:
        entry = self.get(name)
        return (entry.category or "uncategorized") if entry else ""

    def with_descriptions(self, descriptions: Mapping[str, str]) -> "SkillCatalog":
        unknown = set(descriptions) - set(self.names)
        if unknown:
            raise ValueError(f"candidate describes skills not in catalog: {sorted(unknown)}")
        return SkillCatalog(tuple(
            replace(e, description=descriptions.get(e.name, e.description)) for e in self.entries
        ))

    def restrict(self, names: Iterable[str]) -> "SkillCatalog":
        keep = set(names)
        return SkillCatalog(tuple(e for e in self.entries if e.name in keep))

    @classmethod
    def from_skills_dir(cls, skills_dir: Path) -> "SkillCatalog":
        skills_dir = Path(skills_dir)
        entries = []
        for path in sorted(skills_dir.rglob("SKILL.md")):
            if path.is_symlink():
                raise ValueError(f"refusing symlink: {path}")
            raw = path.read_text(encoding="utf-8")
            fm, body = _split_frontmatter(raw)
            try:
                meta = yaml.safe_load(fm) if fm else {}
            except yaml.YAMLError:
                meta = {}
            if not isinstance(meta, dict) or not meta.get("name"):
                continue
            rel = path.relative_to(skills_dir)
            category = rel.parts[0] if len(rel.parts) > 2 else ""
            entries.append(SkillEntry(
                name=str(meta["name"]).strip(),
                description=str(meta.get("description") or "").strip(),
                category=category,
                path=str(rel),
                body=body,
            ))
        return cls(tuple(entries))


def validate_candidate(baseline: SkillCatalog, candidate: SkillCatalog, max_desc_chars: int = 500) -> list[str]:
    """Description-only mutation contract for routing candidates."""
    problems = []
    if [e.name for e in baseline.entries] != [e.name for e in candidate.entries]:
        problems.append("candidate must keep the exact skill name set and order")
    elif baseline.with_descriptions({e.name: e.description for e in candidate.entries}) != candidate:
        problems.append("candidate may change descriptions only")
    for e in candidate.entries:
        if not e.description.strip():
            problems.append(f"{e.name}: empty description")
        if len(e.description) > max_desc_chars:
            problems.append(f"{e.name}: description {len(e.description)} chars > {max_desc_chars}")
    return problems