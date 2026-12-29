import subprocess
import tempfile

import pytest

from evolution.core.config import EvolutionConfig
from evolution.core.constraints import ConstraintValidator


def test_reject_nested_header_and_removed_prose():
    validator = ConstraintValidator(EvolutionConfig())
    header = '---\nname: test\ndescription: useful\n---\n'
    original = header + 'Warning: verify the result before sending.\n' + 'More instructions. ' * 20
    for candidate in [header + original, header + 'More instructions. ' * 20, header + 'Short']:
        assert not all(r.passed for r in validator.validate_all(candidate, 'skill', original))


@pytest.mark.parametrize("linked_temp", [False, True])
def test_pytest_observes_candidate_not_source(tmp_path, monkeypatch, linked_temp):
    if linked_temp:
        # macOS commonly uses /var/... while the real path is /private/var/...
        scratch = tmp_path / 'scratch'
        scratch.mkdir()
        alias = tmp_path / 'alias'
        try:
            alias.symlink_to(scratch, target_is_directory=True)
        except OSError:
            pytest.skip("directory symlinks unavailable")
        monkeypatch.setattr(tempfile, 'tempdir', str(alias))
    repo = tmp_path / 'repo'
    repo.mkdir()

    def git(*args):
        subprocess.run(['git', *args], cwd=repo, check=True)

    git('init', '-q')
    source = repo / 'SKILL.md'
    source.write_text('original')
    (repo / 'tests').mkdir()
    (repo / 'tests/test_candidate.py').write_text(
        "from pathlib import Path\ndef test_body():\n    assert Path('SKILL.md').read_text() == 'approved'\n")
    git('add', '.')
    git('-c', 'user.name=fixture', '-c', 'user.email=fixture@example.org', 'commit', '-qm', 'fixture')
    validator = ConstraintValidator(EvolutionConfig())
    for candidate in ['approved', 'broken']:
        result = validator.test_candidate(repo, source, 'original', candidate)
        assert result.passed == (candidate == 'approved'), result
        assert source.read_text() == 'original'
