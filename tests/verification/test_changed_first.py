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


def test_rank_puts_named_and_mapped_tests_first_and_drops_nothing():
    from evolution.verification.changed_first import rank
    nodes = ['tests/a/test_z.py::t', 'tests/a/test_mod.py::t[x::y]', 'tests/b/test_mod.py::t',
             'tests/a/test_mod.py::hit', 'tests/a/test_z.py::hit', 'tests/a/test_z.py::t']
    lines = {'tests/a/test_z.py::hit': [['pkg/a/mod.py', 9], ['pkg/a/mod.py', 4]],
             'tests/a/test_mod.py::hit': [['pkg/a/mod.py', 5]],
             'tests/a/test_z.py::t': [['pkg/a/mod.py', 6], ['pkg/b/mod.py', 4]],
             'tests/gone.py::t': [['pkg/a/mod.py', 4]]}
    changed = [('pkg/a/mod.py', 4, 5)]
    assert rank(iter(nodes), changed, lines) == rank(nodes, changed, lines)
    assert rank(nodes, changed, lines) == [nodes[i] for i in (3, 4, 1, 0, 2, 5)]
    assert rank(nodes, changed) == [nodes[i] for i in (1, 3, 0, 2, 4, 5)]
    # Without a sibling folder, every file with the right name leads.
    assert rank(nodes, [('src/mod.py', 1, 1)]) == [nodes[i] for i in (1, 2, 3, 0, 4, 5)]
    assert rank(nodes, [('pkg/other.py', 1, 9)], lines) == rank(nodes, [], lines) == nodes
    # Two edits: each contributes its own named file and lines.
    assert rank(nodes, [*changed, ('pkg/b/mod.py', 4, 4)], lines) == [nodes[i] for i in (3, 0, 4, 5, 1, 2)]


def test_changed_source_orders_a_real_run_and_falls_back_without_a_map(tmp_path):
    root = Path(__file__).resolve().parents[2]
    (tmp_path / 'test_a.py').write_text(
        'import pytest\ndef test_other(): pass\n@pytest.mark.parametrize("v", ["x::y"])\ndef test_far(v): assert 0\n')
    (tmp_path / 'test_mod.py').write_text('def test_near(): pass\n')
    (tmp_path / 'map.json').write_text('{"test_a.py::test_far[x::y]": [["mod.py", 3]]}')

    def run(*extra, code=1, cwd=tmp_path):
        result = subprocess.run([sys.executable, '-m', 'pytest', '-p', 'evolution.verification.changed_first',
                                 '-p', 'no:cacheprovider', '-v', *extra],
                                cwd=cwd, capture_output=True, text=True,
                                env=dict(os.environ, PYTHONPATH=str(root), PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'))
        assert result.returncode == code, result.stdout + result.stderr
        return [s.split()[0] for s in result.stdout.splitlines() if s.startswith('test_') and '::' in s], result.stdout

    other, far, near = 'test_a.py::test_other', 'test_a.py::test_far[x::y]', 'test_mod.py::test_near'
    edit = ('--changed-line', './mod.py:2-4')
    assert run()[0] == [other, far, near]
    order, text = run(*edit, '--changed-line-map', 'map.json')
    assert order == [far, near, other]
    assert 'changed-first: 1 mapped, 1 named, 1 other' in text
    assert run(*edit, '--changed-line-map', 'map.json', '-x')[0] == [far]
    (tmp_path / 'bad.json').write_text('{"test_a.py::test_other": [["mod.py"]]}')
    for args in ((), ('--changed-line-map', 'missing.json'), ('--changed-line-map', 'bad.json')):
        order, text = run(*edit, *args)
        assert order == [near, other, far]
        assert 'no usable line map' in text
    # A map outside the project needs "=": pytest reads a separate path as a test location and moves its root.
    project = tmp_path / 'project'
    project.mkdir()
    for name in ('test_a.py', 'test_mod.py'):
        (tmp_path / name).rename(project / name)
    (project / 'pytest.ini').write_text('[pytest]')
    outside = tmp_path / 'map.json'
    order, text = run(*edit, f'--changed-line-map={outside}', cwd=project)
    assert order == [far, near, other] and '1 mapped' in text
    order, text = run(*edit, '--changed-line-map', str(outside), cwd=project)
    assert order == [near, other, far] and 'no usable line map' in text
    # The same test requested twice still runs twice.
    order, _ = run(*edit, f'--changed-line-map={outside}', '--keep-duplicates', 'test_a.py', 'test_mod.py', 'test_a.py', cwd=project)
    assert order == [far, far, near, other, other]
    # A deselected sibling must not suppress the remaining filename match.
    sibling = project / 'pkg'
    sibling.mkdir()
    (sibling / '__init__.py').touch()
    (sibling / 'test_mod.py').write_text('def test_unselected(): pass\n')
    for selection in (('-k', 'not unselected'), ('--deselect=pkg/test_mod.py',), ('test_a.py', 'test_mod.py')):
        order, text = run('--changed-line', 'pkg/mod.py:3', *selection, cwd=project)
        assert order == [near, other, far]
        assert 'changed-first: 0 mapped, 1 named, 2 other' in text
    for bad in ('mod.py', 'mod.py:0', 'mod.py:4-2', ':3'):
        assert run('--changed-line', bad, code=4, cwd=project)[0] == []
