import os
from pathlib import Path
import subprocess
import sys


def test_changed_first_keeps_all_and_prioritizes_parametrized_method(tmp_path):
    plugin = Path(__file__).resolve().parents[2] / 'evolution/verification'
    prior = '''import pytest
def test_old(): pass
class TestOne:
    def test_same(self): pass
class TestTwo:
    @pytest.mark.parametrize('n', [1, 2])
    def test_same(self, n): assert n > 0
'''
    (tmp_path / 'before.txt').write_text(prior)
    (tmp_path / 'test_now.py').write_text(prior.replace('n > 0', 'n > 1') + 'def test_new(): pass\n')
    def run(*extra):
        result = subprocess.run([sys.executable, '-m', 'pytest', '-p', 'changed_first',
                                 '--changed-first-from', 'before.txt', '-v', *extra, 'test_now.py'],
                                cwd=tmp_path, capture_output=True, text=True,
                                env=dict(os.environ, PYTHONPATH=str(plugin), PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'))
        assert result.returncode == 1, result.stderr
        return [s.split()[0].split('::', 1)[1] for s in result.stdout.splitlines() if s.startswith('test_now.py::')]
    assert run() == ['TestTwo::test_same[1]', 'TestTwo::test_same[2]', 'test_new', 'test_old', 'TestOne::test_same']
    assert run('-x') == ['TestTwo::test_same[1]']
    # A newly added passing test must not mask the unchanged failure.
    (tmp_path / 'before.txt').write_text(prior.replace('n > 0', 'n > 1'))
    assert run('-x') == ['test_new', 'test_old', 'TestOne::test_same', 'TestTwo::test_same[1]']
    (tmp_path / 'before.txt').write_text('bad syntax !!!')
    assert run() == ['test_old', 'TestOne::test_same', 'TestTwo::test_same[1]', 'TestTwo::test_same[2]', 'test_new']
