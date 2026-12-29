"""Tests for skill module loading and parsing."""

import pytest
from pathlib import Path
from evolution.skills.skill_module import load_skill, reassemble_skill


SAMPLE_SKILL = """---
name: test-skill
description: A skill for testing things
version: 1.0.0
metadata:
  hermes:
    tags: [testing]
---

# Test Skill — Testing Things

## When to Use
Use this when you need to test things.

## Procedure
1. First, do the thing
2. Then, verify it worked
3. Report results

## Pitfalls
- Don't forget to check edge cases
"""


class TestLoadSkill:
    def test_parses_frontmatter(self, tmp_path):
        skill_file = tmp_path / "SKILL.md"
        skill_file.write_text(SAMPLE_SKILL)
        skill = load_skill(skill_file)

        assert skill["name"] == "test-skill"
        assert skill["description"] == "A skill for testing things"
        assert "version: 1.0.0" in skill["frontmatter"]

    def test_parses_body(self, tmp_path):
        skill_file = tmp_path / "SKILL.md"
        skill_file.write_text(SAMPLE_SKILL)
        skill = load_skill(skill_file)

        assert "# Test Skill" in skill["body"]
        assert "## Procedure" in skill["body"]
        assert "Don't forget" in skill["body"]

    def test_raw_contains_everything(self, tmp_path):
        skill_file = tmp_path / "SKILL.md"
        skill_file.write_text(SAMPLE_SKILL)
        skill = load_skill(skill_file)

        assert skill["raw"] == SAMPLE_SKILL

    def test_path_is_stored(self, tmp_path):
        skill_file = tmp_path / "SKILL.md"
        skill_file.write_text(SAMPLE_SKILL)
        skill = load_skill(skill_file)

        assert skill["path"] == skill_file


class TestReassembleSkill:
    def test_roundtrip(self, tmp_path):
        skill_file = tmp_path / "SKILL.md"
        skill_file.write_text(SAMPLE_SKILL)
        skill = load_skill(skill_file)

        reassembled = reassemble_skill(skill["frontmatter"], skill["body"])
        assert "---" in reassembled
        assert "name: test-skill" in reassembled
        assert "# Test Skill" in reassembled

    def test_preserves_frontmatter(self):
        frontmatter = "name: my-skill\ndescription: Does stuff"
        body = "# My Skill\nDo the thing."
        result = reassemble_skill(frontmatter, body)

        assert result.startswith("---\n")
        assert "name: my-skill" in result
        assert "# My Skill" in result

    def test_evolved_body_replaces_original(self):
        frontmatter = "name: my-skill\ndescription: Does stuff"
        evolved_body = "# EVOLVED\nNew and improved procedure."
        result = reassemble_skill(frontmatter, evolved_body)

        assert "EVOLVED" in result
        assert "New and improved" in result


class TestSkillModuleIsOptimizable:
    """The skill body must live where DSPy optimizers write: signature instructions."""

    def test_body_is_predictor_instructions(self):
        from evolution.skills.skill_module import SkillModule

        module = SkillModule("# Body\nDo the thing.")
        (name, predictor), = module.named_predictors()
        assert predictor.signature.instructions == "# Body\nDo the thing."
        assert set(predictor.signature.input_fields) == {"task_input"}

    def test_optimizer_write_back_changes_skill_text(self):
        # GEPA/MIPROv2 install a candidate by replacing predictor signatures.
        from evolution.skills.skill_module import SkillModule

        module = SkillModule("old body")
        for _, predictor in module.named_predictors():
            predictor.signature = predictor.signature.with_instructions("evolved body")
        assert module.skill_text == "evolved body"

    def test_horizontal_rule_in_body_does_not_split(self, tmp_path):
        skill_file = tmp_path / "SKILL.md"
        skill_file.write_text("---\nname: x\ndescription: >-\n  folded\n  text\n---\n\nIntro\n\n---\n\nAfter rule\n")
        skill = load_skill(skill_file)
        assert skill["description"] == "folded text"
        assert skill["body"] == "Intro\n\n---\n\nAfter rule"


def test_load_skill_parses_utf8_bom_without_losing_raw_content(tmp_path):
    skill_file = tmp_path / 'SKILL.md'
    skill_file.write_text(SAMPLE_SKILL, encoding='utf-8-sig')
    skill = load_skill(skill_file)
    assert skill['name'] == 'test-skill'
    assert skill['description'] == 'A skill for testing things'
    assert skill['body'].startswith('# Test Skill')
    assert skill['raw'] == '\ufeff' + SAMPLE_SKILL
