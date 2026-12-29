"""Constraint validators for evolved artifacts.

Every candidate variant must pass ALL constraints before it can be
considered valid. Failed constraints = immediate rejection.

For skills, validate the *full* SKILL.md (frontmatter + body) — the
artifact that would actually ship — not the bare body the optimizer edits.
"""

import os
import re
import tempfile
import subprocess
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

import yaml

from evolution.core.config import EvolutionConfig


@dataclass
class ConstraintResult:
    """Result of constraint validation."""
    passed: bool
    constraint_name: str
    message: str
    details: Optional[str] = None


_FENCED_CODE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE = re.compile(r"`([^`\n]+)`")


def _code_spans(text: str) -> set[str]:
    """Commands, paths and snippets written as code in a skill.

    These are the concrete, hard-won parts of a skill (exact CLI flags, file
    paths, API calls). Whitespace is normalized so re-indentation or
    re-wrapping doesn't count as a deletion.
    """
    spans = set()
    for block in _FENCED_CODE.findall(text):
        for line in block.strip("`").splitlines()[1:]:  # drop the ```lang line
            norm = " ".join(line.split())
            if len(norm) >= 3:
                spans.add(norm)
    for span in _INLINE_CODE.findall(_FENCED_CODE.sub("", text)):
        # Consume short spans before filtering: otherwise their closing
        # backtick opens a spurious span containing the intervening prose.
        norm = " ".join(span.split())
        if len(norm) >= 3:
            spans.add(norm)
    return spans


def code_span_retention(text: str, baseline: str) -> tuple[float, list[str]]:
    """Share of the baseline's code spans still present in ``text``.

    A span counts as kept if it is still a code span or still appears
    verbatim anywhere in ``text`` (e.g. it moved between a fence and inline
    code). Returns (retention in [0, 1], sorted lost spans). A baseline with
    no code spans has retention 1.0.
    """
    baseline_spans = _code_spans(baseline)
    if not baseline_spans:
        return 1.0, []
    kept_spans = _code_spans(text)
    flat = " ".join(text.split())
    lost = sorted(s for s in baseline_spans if s not in kept_spans and s not in flat)
    return 1.0 - len(lost) / len(baseline_spans), lost


_WARNING = re.compile(r"^[ >*#_!\-]*(?:warning|important|caution|incident|never)\b", re.I)
_BLOCK_MARK = re.compile(r"\s*(#{1,6}|[-*+]|\d+[.)])\s+")
_FENCE = re.compile(r"\s*(?:(?:>|[-*+]|\d+[.)])\s+)*(`{3,}(?!.*`)|~{3,})(.*)")
_SENTENCE_END = re.compile(r"[.!?][)\]\"'*_`]*(?=\s|$)")


def _rule_blocks(text: str, *, split_warnings: bool = True) -> list[tuple[str, list[str]]]:
    """Preserve structural warning anchors, not bullet glyphs or list ordinals."""
    blocks, fenced, joined = [], "", False
    for raw in text.splitlines():
        fence = _FENCE.match(raw)
        if fence and (not fenced or fence[1].startswith(fenced) and not fence[2].strip()):
            fenced, joined = "" if fenced else fence[1], False
            continue
        nested = blocks and blocks[-1][0] == "list" and _BLOCK_MARK.match(raw)
        code = bool(fenced) or (not joined and raw.startswith(("    ", "\t")) and not nested)
        quote = None if code else re.match(r"\s*(?:>\s?)+", raw)
        if quote and joined and re.match(r"\s+>=?\s*\d", raw) and blocks[-1][0] == "list":
            quote = None  # an indented numeric comparison continuing a list item
        depth = quote[0].count(">") if quote else 0
        line = raw[quote.end():] if quote else raw
        if not code and re.fullmatch(r"\s*([-*_])(?:\s*\1){2,}\s*", line):
            joined = False
            continue
        mark = None if code else _BLOCK_MARK.match(line)
        kind = "code" if code else "heading" if mark and mark[1].startswith("#") else "list" if mark else ""
        words = " ".join(line[mark.end() if mark else 0:].split())
        if not words:
            joined = False
            continue
        if (joined and not kind and not words.startswith("|") and depth == last_depth
                and (not split_warnings or not _WARNING.match(words))):
            blocks[-1][1].append(words)
        else:
            blocks.append((">" * depth + kind, [words]))
        last_depth = depth
        joined = kind not in ("heading", "code") and not raw.endswith(("  ", "\\"))
    return blocks


def _warnings(text: str):
    for kind, lines in _rule_blocks(text):
        rule = lines[0]
        if not _WARNING.match(rule):
            continue
        for following in lines[1:]:
            if re.search(_SENTENCE_END.pattern + r"$", rule):
                break
            end = _SENTENCE_END.search(following)
            rule += " " + (following[:end.end()] if end else following)
            if end:
                break
        yield kind, rule


def _keeps_warning(blocks, used, kind: str, rule: str) -> bool:
    closed = bool(re.search(_SENTENCE_END.pattern + r"$", rule))
    for index, (style, text) in enumerate(blocks):
        if kind != style and (kind or style.endswith("code")):
            continue
        pos = text.find(rule)
        while pos >= 0 and (not kind or pos == 0):
            before, after = text[:pos].rstrip(), text[pos + len(rule):]
            free = all(end <= pos or start >= pos + len(rule) for start, end in used.get(index, ()))
            if (free and (not before or re.search(_SENTENCE_END.pattern + r"$", before))
                    and (not after or (after.startswith(" ") if closed else _SENTENCE_END.match(after)))):
                used.setdefault(index, []).append((pos, pos + len(rule)))
                return True
            pos = text.find(rule, pos + 1)
    return False


def prose_retention_failure(body: str, original: str) -> Optional[ConstraintResult]:
    """Check skill bodies, without frontmatter, at proposal and final validation."""
    # This is a literal guard, not a semantic equivalence test.
    blocks = [(kind, " ".join(lines)) for kind, lines in _rule_blocks(body)]
    used = {}
    # Place marked and longer rules first so a looser match cannot take their spot.
    rules = sorted(_warnings(original), key=lambda rule: (not rule[0], -len(rule[1])))
    if not all(_keeps_warning(blocks, used, *rule) for rule in rules):
        # A soft wrap can put a marker word (e.g. “important”) first on a line.
        # Relax splitting only for identical text within identical structural blocks.
        def layout(text):
            return [(k, " ".join(lines)) for k, lines in _rule_blocks(text, split_warnings=False)]

        if layout(body) != layout(original):
            return ConstraintResult(False, "content_retention", "Removed or modified warning line")
    if len(body) * 2 < len(original):
        _, lost = code_span_retention(body, original)
        return ConstraintResult(False, "content_retention", "Removed over half of the original body",
                                "\n".join(lost[:20]))
    return None


def has_nested_frontmatter(body: str) -> bool:
    from evolution.skills.skill_module import parse_frontmatter, split_frontmatter

    nested, _ = split_frontmatter(body)
    return bool({"name", "description"} & parse_frontmatter(nested).keys())


class ConstraintValidator:
    """Validates evolved artifacts against hard constraints."""

    def __init__(self, config: EvolutionConfig):
        self.config = config

    def validate_all(
        self,
        artifact_text: str,
        artifact_type: str,
        baseline_text: Optional[str] = None,
    ) -> list[ConstraintResult]:
        """Run all applicable constraints. Returns list of results.

        For ``artifact_type == "skill"`` pass the full SKILL.md text
        (frontmatter + body) for both the artifact and the baseline.
        """
        results = []

        # 1. Size limits
        results.append(self._check_size(artifact_text, artifact_type))

        # 2. Growth limit + content retention (if baseline provided)
        if baseline_text:
            results.append(self._check_growth(artifact_text, baseline_text, artifact_type))
            if artifact_type == "skill":
                results.append(self._check_content_retention(artifact_text, baseline_text))

        # 3. Non-empty
        results.append(self._check_non_empty(artifact_text))

        # 4. Structural integrity
        if artifact_type == "skill":
            results.append(self._check_skill_structure(artifact_text))

        return results

    def test_candidate(self, repo: Path, source: Path, baseline: str, candidate: str) -> ConstraintResult:
        """Exercise a tracked skill in a disposable checkout, not the unchanged source tree."""
        try:
            repo = repo.resolve()
            relative = source.resolve().relative_to(repo)
            with tempfile.TemporaryDirectory() as tmp:
                # Resolve aliases in the temporary root only. The skill path
                # inside the checkout must still be free of symlinks.
                tree = Path(tmp).resolve() / "checkout"
                subprocess.run(["git", "clone", "--quiet", "--local", "--shared", "--", str(repo), str(tree)],
                               check=True, capture_output=True, timeout=90)
                target = tree / relative
                if (target.resolve() != target.absolute() or not target.is_file()
                        or target.read_text(encoding="utf-8") != baseline):
                    raise ValueError("Expected an unchanged, tracked skill at HEAD")
                target.write_text(candidate, encoding="utf-8")
                result = self.run_test_suite(tree, environment=repo)
                if target.read_text(encoding="utf-8") != candidate:
                    raise ValueError("Candidate changed during tests")
                return result
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            return ConstraintResult(False, "test_suite", f"Could not test candidate: {exc}")

    def run_test_suite(self, hermes_repo: Path, environment: Optional[Path] = None) -> ConstraintResult:
        """Run the full hermes-agent test suite. Must pass 100%."""
        hermes_repo = Path(hermes_repo)
        python = sys.executable
        for venv in ("venv", ".venv"):
            candidate = (environment or hermes_repo) / venv / "bin" / "python"
            if candidate.exists():
                python = str(candidate)
                break
        try:
            result = subprocess.run(
                [python, "-m", "pytest", "tests/", "-q", "--tb=no"],
                capture_output=True,
                text=True,
                timeout=self.config.test_timeout_seconds,
                cwd=str(hermes_repo),
                env={**os.environ, "PYTHONPATH": str(hermes_repo.resolve())},
            )

            if result.returncode == 0:
                return ConstraintResult(
                    passed=True,
                    constraint_name="test_suite",
                    message="All tests passed",
                    details=result.stdout.strip().split("\n")[-1] if result.stdout else "",
                )
            else:
                # Extract failure summary
                last_lines = result.stdout.strip().split("\n")[-5:] if result.stdout else []
                return ConstraintResult(
                    passed=False,
                    constraint_name="test_suite",
                    message="Test suite failed",
                    details="\n".join(last_lines),
                )
        except subprocess.TimeoutExpired:
            return ConstraintResult(
                passed=False,
                constraint_name="test_suite",
                message=f"Test suite timed out ({self.config.test_timeout_seconds}s)",
            )
        except Exception as e:
            return ConstraintResult(
                passed=False,
                constraint_name="test_suite",
                message=f"Failed to run tests: {e}",
            )

    def _check_size(self, text: str, artifact_type: str) -> ConstraintResult:
        size = len(text)
        if artifact_type == "skill":
            limit = self.config.max_skill_size
        elif artifact_type == "tool_description":
            limit = self.config.max_tool_desc_size
        elif artifact_type == "param_description":
            limit = self.config.max_param_desc_size
        else:
            limit = self.config.max_skill_size  # Default

        if size <= limit:
            return ConstraintResult(
                passed=True,
                constraint_name="size_limit",
                message=f"Size OK: {size}/{limit} chars",
            )
        else:
            return ConstraintResult(
                passed=False,
                constraint_name="size_limit",
                message=f"Size exceeded: {size}/{limit} chars ({size - limit} over)",
            )

    def _check_growth(self, text: str, baseline: str, artifact_type: str) -> ConstraintResult:
        growth = (len(text) - len(baseline)) / max(1, len(baseline))
        max_growth = self.config.max_prompt_growth

        if growth <= max_growth:
            return ConstraintResult(
                passed=True,
                constraint_name="growth_limit",
                message=f"Growth OK: {growth:+.1%} (max {max_growth:+.1%})",
            )
        else:
            return ConstraintResult(
                passed=False,
                constraint_name="growth_limit",
                message=f"Growth exceeded: {growth:+.1%} (max {max_growth:+.1%})",
            )

    def _check_content_retention(self, text: str, baseline: str) -> ConstraintResult:
        """Guard against the optimizer deleting concrete content.

        The growth limit only bounds additions, and an LLM judge can't see why
        a paragraph exists, so an optimizer can score *higher* by dropping
        hard-won specifics. Require that most of the baseline's code spans
        (commands, flags, paths) survive.
        """
        from evolution.skills.skill_module import split_frontmatter

        original = split_frontmatter(baseline)[1]
        body = split_frontmatter(text)[1]
        failure = prose_retention_failure(body, original)
        if failure:
            return failure
        if not _code_spans(original):
            return ConstraintResult(
                passed=True,
                constraint_name="content_retention",
                message="No code spans in baseline to retain",
            )
        retained, lost = code_span_retention(body, original)
        baseline_spans = _code_spans(original)
        minimum = self.config.min_content_retention
        message = f"Retained {retained:.0%} of {len(baseline_spans)} code spans (min {minimum:.0%})"
        return ConstraintResult(
            passed=retained >= minimum,
            constraint_name="content_retention",
            message=message,
            details="\n".join(f"- {s}" for s in lost[:20]) if lost else None,
        )

    def _check_non_empty(self, text: str) -> ConstraintResult:
        if text.strip():
            return ConstraintResult(
                passed=True,
                constraint_name="non_empty",
                message="Artifact is non-empty",
            )
        else:
            return ConstraintResult(
                passed=False,
                constraint_name="non_empty",
                message="Artifact is empty",
            )

    def _check_skill_structure(self, text: str) -> ConstraintResult:
        """Check that a skill file has valid YAML frontmatter and a markdown body."""
        # Imported lazily: skill_module imports dspy, which this module avoids.
        from evolution.skills.skill_module import split_frontmatter

        frontmatter, body = split_frontmatter(text)
        has_frontmatter = bool(frontmatter)
        meta = {}
        yaml_error = None
        if has_frontmatter:
            try:
                loaded = yaml.safe_load(frontmatter)
                meta = loaded if isinstance(loaded, dict) else {}
                if not isinstance(loaded, dict):
                    yaml_error = "frontmatter is not a YAML mapping"
            except yaml.YAMLError as e:
                yaml_error = f"invalid YAML: {e}"
        has_name = bool(str(meta.get("name") or "").strip())
        has_description = bool(str(meta.get("description") or "").strip())
        has_body = bool(body.strip())
        if has_nested_frontmatter(body):
            yaml_error = "nested skill frontmatter"

        if has_frontmatter and has_name and has_description and has_body and not yaml_error:
            return ConstraintResult(
                passed=True,
                constraint_name="skill_structure",
                message="Skill has valid frontmatter (name + description) and a body",
            )
        missing = []
        if not has_frontmatter:
            missing.append("YAML frontmatter (---)")
        if yaml_error:
            missing.append(yaml_error)
        if not has_name:
            missing.append("name field")
        if not has_description:
            missing.append("description field")
        if not has_body:
            missing.append("markdown body")
        return ConstraintResult(
            passed=False,
            constraint_name="skill_structure",
            message=f"Skill missing: {', '.join(missing)}",
        )