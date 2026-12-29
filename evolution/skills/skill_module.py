"""Wraps a SKILL.md file as a DSPy module for optimization.

The key abstraction: a skill's markdown body becomes the *instructions* of
the module's predictor signature. DSPy optimizers (GEPA, MIPROv2) only ever
mutate signature instructions, so this is the one place the skill text can
live if the optimizer is going to evolve it. ``SkillModule.skill_text`` reads
the instructions back out, so after ``optimizer.compile(...)`` it returns the
evolved body.
"""

import os
from pathlib import Path
from typing import Iterable, Optional

import dspy
import yaml

from evolution.core.models import TrackedChainOfThought

# Folders Hermes never loads skills from. Mirrors EXCLUDED_SKILL_DIRS in
# hermes-agent's agent/skill_utils.py; Hermes does load other hidden folders.
EXCLUDED_SKILL_DIRS = frozenset((
    ".git", ".github", ".hub", ".archive", ".curator_backups", ".locks", ".hermes-dist",
    ".venv", "venv", "node_modules", "site-packages", "__pycache__",
    ".tox", ".nox", ".pytest_cache", ".mypy_cache", ".ruff_cache",
))


def split_frontmatter(raw: str) -> tuple[str, str]:
    """Split a SKILL.md into (frontmatter, body).

    Only a ``---`` line at the very top opens frontmatter, and only a line that
    is exactly ``---`` closes it, so ``---`` horizontal rules or YAML values
    containing dashes inside the body/frontmatter don't split the file.
    """
    # Match the runtime loader: Windows editors can prefix UTF-8 skill files with a BOM.
    lines = raw.removeprefix("\ufeff").splitlines()
    # Skip leading blank lines before the opening fence.
    start = 0
    while start < len(lines) and not lines[start].strip():
        start += 1
    if start >= len(lines) or lines[start].strip() != "---":
        return "", raw.strip()
    for end in range(start + 1, len(lines)):
        if lines[end].strip() == "---":
            frontmatter = "\n".join(lines[start + 1:end]).strip()
            body = "\n".join(lines[end + 1:]).strip()
            return frontmatter, body
    # Unterminated frontmatter: treat the whole file as body.
    return "", raw.strip()


def parse_frontmatter(frontmatter: str) -> dict:
    """Parse YAML frontmatter, returning {} when it is missing or invalid."""
    if not frontmatter:
        return {}
    try:
        data = yaml.safe_load(frontmatter)
    except yaml.YAMLError:
        return {}
    return data if isinstance(data, dict) else {}


def load_skill(skill_path: Path) -> dict:
    """Load a skill file and parse its frontmatter + body.

    Accepts either the SKILL.md path or the skill directory containing it.

    Returns:
        {
            "path": Path,
            "raw": str (full file content),
            "frontmatter": str (YAML between --- markers),
            "body": str (markdown after frontmatter),
            "name": str,
            "description": str,
        }
    """
    skill_path = Path(skill_path)
    if skill_path.is_dir():
        skill_path = skill_path / "SKILL.md"
    raw = skill_path.read_text(encoding="utf-8")
    frontmatter, body = split_frontmatter(raw)
    meta = parse_frontmatter(frontmatter)

    return {
        "path": skill_path,
        "raw": raw,
        "frontmatter": frontmatter,
        "body": body,
        "name": str(meta.get("name") or ""),
        "description": " ".join(str(meta.get("description") or "").split()),
    }


def skill_search_dirs(hermes_agent_path: Optional[Path]) -> list[Path]:
    """Directories searched for skills, in priority order.

    1. ``<hermes-agent>/skills`` — bundled skills (what a PR would target)
    2. ``<hermes-agent>/optional-skills`` — optional bundled skills
    3. ``$HERMES_HOME/skills`` (default ``~/.hermes/skills``) — installed/user skills
    """
    dirs: list[Path] = []
    if hermes_agent_path is not None:
        dirs.append(Path(hermes_agent_path) / "skills")
        dirs.append(Path(hermes_agent_path) / "optional-skills")
    hermes_home = Path(os.getenv("HERMES_HOME", "") or Path.home() / ".hermes").expanduser()
    dirs.append(hermes_home / "skills")
    # De-duplicate while preserving order (hermes_agent_path may live in HERMES_HOME).
    seen: set[Path] = set()
    unique = []
    for d in dirs:
        key = d.resolve() if d.exists() else d
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique


def _skill_files(root: Path):
    """Follow installed links, not arbitrary links in a source checkout."""
    installed = Path(os.getenv("HERMES_HOME") or Path.home() / ".hermes").expanduser() / "skills"
    if root.absolute() != installed.absolute():
        yield from sorted(path for path in root.rglob("SKILL.md")
                          if EXCLUDED_SKILL_DIRS.isdisjoint(path.relative_to(root).parts))
        return
    # A link may mount a skill, not a filesystem tree. Never follow a
    # nested link to another directory or a linked SKILL.md file.
    for directory, dirs, files in os.walk(root, followlinks=False):
        path = Path(directory)
        dirs[:] = sorted(name for name in dirs if name not in EXCLUDED_SKILL_DIRS)
        if "SKILL.md" in files and not (path / "SKILL.md").is_symlink():
            yield path / "SKILL.md"
        for name in dirs:
            child = path / name
            if child.is_symlink():
                entry = child / "SKILL.md"
                if not entry.is_symlink() and entry.is_file():
                    yield entry


def find_skill(
    skill_name: str,
    hermes_agent_path: Optional[Path] = None,
    search_dirs: Optional[Iterable[Path]] = None,
) -> Optional[Path]:
    """Find a skill's SKILL.md by name, directory name, or explicit path.

    ``skill_name`` may be a path to a SKILL.md or skill directory, which is
    returned as-is. Otherwise each search dir is scanned for a skill whose
    directory name matches, then for one whose frontmatter ``name`` matches.
    The scan skips ``EXCLUDED_SKILL_DIRS``, such as ``.archive``.
    """
    candidate = Path(skill_name).expanduser()
    if candidate.is_file() and candidate.name == "SKILL.md":
        return candidate
    if candidate.is_dir() and (candidate / "SKILL.md").is_file():
        return candidate / "SKILL.md"

    dirs = [Path(d) for d in (search_dirs if search_dirs is not None else skill_search_dirs(hermes_agent_path))]
    dirs = [d for d in dirs if d.is_dir()]

    catalog = []
    for skills_dir in dirs:
        for skill_md in _skill_files(skills_dir):
            if skill_md.parent.name == skill_name:
                return skill_md
            catalog.append(skill_md)

    # Frontmatter-name match.
    for skill_md in catalog:
        try:
            frontmatter, _ = split_frontmatter(skill_md.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            continue
        if str(parse_frontmatter(frontmatter).get("name") or "") == skill_name:
            return skill_md
    return None


class TaskWithSkill(dspy.Signature):
    """Placeholder instructions — replaced with the skill body at construction."""

    task_input: str = dspy.InputField(
        desc="The task to complete. Follow the instructions above to complete it."
    )
    output: str = dspy.OutputField(desc="Your response following the instructions")


class SkillModule(dspy.Module):
    """A DSPy module whose optimizable parameter is the skill body.

    The skill body is installed as the predictor signature's instructions.
    GEPA/MIPROv2 rewrite those instructions, and ``skill_text`` reads them back.
    """

    def __init__(self, skill_text: str):
        super().__init__()
        self.predictor = TrackedChainOfThought(TaskWithSkill.with_instructions(skill_text))

    @property
    def skill_text(self) -> str:
        """The current (possibly evolved) skill body."""
        return self.predictor.predict.signature.instructions

    def forward(self, task_input: str) -> dspy.Prediction:
        result = self.predictor(task_input=task_input)
        return dspy.Prediction(output=result.output)


class CountedSkillModule(SkillModule):
    """A skill module that claims a GEPA task start (``TaskStarts``) before each run."""

    def __init__(self, skill_text: str, task_starts):
        super().__init__(skill_text)
        self.task_starts = task_starts

    def forward(self, task_input: str) -> dspy.Prediction:
        self.task_starts.claim()
        return super().forward(task_input)


def reassemble_skill(frontmatter: str, evolved_body: str) -> str:
    """Reassemble a skill file from frontmatter and evolved body.

    Preserves the original YAML frontmatter (name, description, metadata)
    and replaces only the body with the evolved version.
    """
    body = evolved_body.strip()
    if not frontmatter:
        return f"{body}\n"
    return f"---\n{frontmatter.strip()}\n---\n\n{body}\n"
