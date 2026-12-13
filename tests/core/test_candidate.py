import subprocess

from evolution.core.config import EvolutionConfig
from evolution.core.constraints import ConstraintValidator


def test_reject_nested_header_and_removed_prose():
    validator = ConstraintValidator(EvolutionConfig())
    header = '---\nname: test\ndescription: useful\n---\n'
    original = header + 'Warning: verify the result before sending.\n' + 'More instructions. ' * 20
    for candidate in [header + original, header + 'More instructions. ' * 20, header + 'Short']:
        assert not all(r.passed for r in validator.validate_all(candidate, 'skill', original))


def test_pytest_observes_candidate_not_source(tmp_path):
    def git(*args):
        subprocess.run(['git', *args], cwd=tmp_path, check=True)

    git('init', '-q')
    source = tmp_path / 'SKILL.md'
    source.write_text('original')
    (tmp_path / 'tests').mkdir()
    (tmp_path / 'tests/test_candidate.py').write_text(
        "from pathlib import Path\ndef test_body():\n    assert Path('SKILL.md').read_text() == 'approved'\n")
    git('add', '.')
    git('-c', 'user.name=fixture', '-c', 'user.email=fixture@example.org', 'commit', '-qm', 'fixture')
    validator = ConstraintValidator(EvolutionConfig())
    for candidate in ['approved', 'broken']:
        result = validator.test_candidate(tmp_path, source, 'original', candidate)
        assert result.passed == (candidate == 'approved'), result
        assert source.read_text() == 'original'
