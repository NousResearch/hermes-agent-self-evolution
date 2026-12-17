import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from evolution.verification.cli import main


@pytest.mark.skipif(not hasattr(sys, 'monitoring'), reason='requires CPython 3.12+')
def test_out_of_tree_plugin_cannot_turn_an_unchanged_failure_into_a_repair(tmp_path, capsys):
    plugin = Path(__file__).resolve().parents[2] / 'evolution/verification'
    ext = tmp_path / 'ext'
    ext.mkdir()
    (ext / 'flipmod.py').write_text(
        'import pytest\n@pytest.hookimpl(hookwrapper=True)\ndef pytest_runtest_makereport(item, call):\n'
        '    rep = (yield).get_result()\n    if rep.failed: rep.outcome = "passed"\n')
    proj = tmp_path / 'proj'
    proj.mkdir()
    (proj / 'test_subject.py').write_text('import subject\ndef test_neg(): assert subject.clamp(-2) == 0\n')
    ids = ['test_subject.py::test_neg']

    def run(name, expr, plugins=''):
        (proj / 'subject.py').write_text(f'def clamp(x): return {expr}  # {name}\n')
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(plugin), str(ext)]), PYTEST_ADDOPTS='',
                   PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', PYTEST_PLUGINS=plugins)
        proc = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'pytest_evidence',
                               '--evidence-source', 'subject.py', '--evidence-out', name + '.json'],
                              cwd=proj, env=env, capture_output=True, text=True, timeout=60)
        assert proc.returncode in (0, 1), proc.stderr
        report = json.loads((proj / (name + '.json')).read_text())
        return dict(report=report, stages=[proc.returncode], shell_exit=proc.returncode)

    def grade(candidate):
        panel = tmp_path / 'panel.json'
        panel.write_text(json.dumps(dict(required=ids, targets=ids, baseline=broken, candidate=candidate)))
        return main(['repair-outcome', str(panel)])

    broken = run('broken', 'x')
    assert grade(run('fixed', 'max(x, 0)')) == 0
    flipped = run('flipped', 'x', 'flipmod')
    assert flipped['shell_exit'] == 0
    assert grade(flipped) == 2
    assert 'fixture bindings differ' in capsys.readouterr().err


@pytest.mark.skipif(not hasattr(sys, 'monitoring'), reason='requires CPython 3.12+')
@pytest.mark.parametrize('route', ['flag', 'env'])
def test_optimized_interpreter_cannot_strip_a_failing_guard_into_a_repair(tmp_path, capsys, route):
    plugin = Path(__file__).resolve().parents[2] / 'evolution/verification'
    (tmp_path / 'test_subject.py').write_text('import subject\ndef test_neg(): assert subject.clamp(-2) == 0\n')
    ids = ['test_subject.py::test_neg']

    def run(name, optimize):
        (tmp_path / 'subject.py').write_text(f'def clamp(x):\n    assert x >= 0\n    return max(x, 0)  # {name}\n')
        env = dict(os.environ, PYTHONPATH=str(plugin), PYTEST_ADDOPTS='', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
        env.pop('PYTHONOPTIMIZE', None)
        if optimize and route == 'env':
            env['PYTHONOPTIMIZE'] = '1'
        flags = ['-O'] if optimize and route == 'flag' else []
        proc = subprocess.run([sys.executable, *flags, '-B', '-m', 'pytest', '-q', '-p', 'pytest_evidence',
                               '--evidence-source', 'subject.py', '--evidence-out', name + '.json'],
                              cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
        assert proc.returncode in (0, 1), proc.stderr
        report = json.loads((tmp_path / (name + '.json')).read_text())
        return dict(report=report, stages=[proc.returncode], shell_exit=proc.returncode)

    broken = run('broken', False)
    stripped = run('stripped', True)
    assert (broken['shell_exit'], stripped['shell_exit']) == (1, 0)
    panel = tmp_path / 'panel.json'
    panel.write_text(json.dumps(dict(required=ids, targets=ids, baseline=broken, candidate=stripped)))
    assert main(['repair-outcome', str(panel)]) == 2
    assert 'fixture bindings differ' in capsys.readouterr().err
