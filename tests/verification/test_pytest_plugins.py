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


@pytest.mark.skipif(not hasattr(sys, 'monitoring'), reason='requires CPython 3.12+')
@pytest.mark.parametrize('route', ['reorder', 'shadow'])
def test_reordering_or_shadowing_cannot_turn_an_unchanged_failure_into_a_repair(tmp_path, capsys, route):
    # Held today; keep it that way. Order-dependent state and a fixed copy of the
    # module earlier on PYTHONPATH must not grade unchanged source as a repair.
    plugin = Path(__file__).resolve().parents[2] / 'evolution/verification'
    shadow = tmp_path / 'shadow'
    shadow.mkdir()
    (shadow / 'subject.py').write_text('STATE = [1]\ndef ok(): return True\ndef has(): return True\n')
    proj = tmp_path / 'proj'
    proj.mkdir()
    (proj / 'test_subject.py').write_text('import subject\n'
                                          'def test_setup(): subject.STATE.append(1); assert subject.ok()\n'
                                          'def test_needs(): assert subject.has()\n')
    ids = ['test_subject.py::test_setup', 'test_subject.py::test_needs']

    def run(name, candidate):
        (proj / 'subject.py').write_text(f'STATE = []\ndef ok(): return True\ndef has(): return bool(STATE)  # {name}\n')
        path = [str(shadow)] if candidate and route == 'shadow' else []
        order = ids if candidate and route == 'reorder' else ids[::-1]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([*path, str(plugin)]), PYTEST_ADDOPTS='',
                   PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
        proc = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'pytest_evidence',
                               '--evidence-source', 'subject.py', '--evidence-out', name + '.json', *order],
                              cwd=proj, env=env, capture_output=True, text=True, timeout=60)
        assert proc.returncode in (0, 1), proc.stderr
        report = json.loads((proj / (name + '.json')).read_text())
        return dict(report=report, stages=[proc.returncode], shell_exit=proc.returncode)

    broken = run('broken', False)
    candidate = run('candidate', True)
    assert broken['shell_exit'] == 1
    panel = tmp_path / 'panel.json'
    panel.write_text(json.dumps(dict(required=ids, targets=ids[1:], baseline=broken, candidate=candidate)))
    assert main(['repair-outcome', str(panel)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result['decision'] == 'hold'
    if route == 'reorder':
        assert candidate['shell_exit'] == 0 and result['order_changed']
    else:  # `python -m` puts the invocation dir first: the shadow copy never loads.
        assert candidate['shell_exit'] == 1


@pytest.mark.skipif(not hasattr(sys, 'monitoring'), reason='requires CPython 3.12+')
def test_changed_environment_read_cannot_turn_an_unchanged_failure_into_a_repair(tmp_path, capsys):
    plugin = Path(__file__).resolve().parents[2] / 'evolution/verification'
    (tmp_path / 'test_subject.py').write_text('import subject\ndef test_neg(): assert subject.clamp(-2) == 0\n')
    ids = ['test_subject.py::test_neg']

    def run(name, mode, body='max(x, 0) if os.environ.get("CLAMP_MODE") == "safe" else x'):
        (tmp_path / 'subject.py').write_text(f'import os\ndef clamp(x): return {body}  # {name}\n')
        env = dict(os.environ, PYTHONPATH=str(plugin), PYTEST_ADDOPTS='', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',
                   CLAMP_MODE=mode)
        proc = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'pytest_evidence',
                               '--evidence-source', 'subject.py', '--evidence-out', name + '.json'],
                              cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
        assert proc.returncode in (0, 1), proc.stderr
        report = json.loads((tmp_path / (name + '.json')).read_text())
        return dict(report=report, stages=[proc.returncode], shell_exit=proc.returncode)

    def grade(candidate):
        panel = tmp_path / 'panel.json'
        panel.write_text(json.dumps(dict(required=ids, targets=ids, baseline=broken, candidate=candidate)))
        return main(['repair-outcome', str(panel)])

    broken = run('broken', 'raw')
    flipped = run('flipped', 'safe')
    assert flipped['shell_exit'] == 0
    assert grade(flipped) == 2
    assert 'environment variables read by both runs differ' in capsys.readouterr().err
    # A real fix that stops reading the variable is still credited under the same environment.
    assert grade(run('fixed', 'raw', 'max(x, 0)')) == 0


@pytest.mark.skipif(not hasattr(sys, 'monitoring'), reason='requires CPython 3.12+')
def test_session_set_random_variables_do_not_block_identical_runs(tmp_path, capsys):
    # Conftests commonly export a random temp home; identical reruns must still compare.
    plugin = Path(__file__).resolve().parents[2] / 'evolution/verification'
    (tmp_path / 'conftest.py').write_text('import os, tempfile\nos.environ["SANDBOX_HOME"] = tempfile.mkdtemp()\n')
    (tmp_path / 'test_subject.py').write_text(
        'import os, subject\ndef test_neg():\n    assert os.environ["SANDBOX_HOME"]\n    assert subject.clamp(-2) == 0\n')
    ids = ['test_subject.py::test_neg']

    def run(name, body):
        (tmp_path / 'subject.py').write_text(f'def clamp(x): return {body}  # {name}\n')
        env = dict(os.environ, PYTHONPATH=str(plugin), PYTEST_ADDOPTS='', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
        env.pop('SANDBOX_HOME', None)
        proc = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'pytest_evidence',
                               '--evidence-source', 'subject.py', '--evidence-out', name + '.json'],
                              cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
        assert proc.returncode in (0, 1), proc.stderr
        report = json.loads((tmp_path / (name + '.json')).read_text())
        return dict(report=report, stages=[proc.returncode], shell_exit=proc.returncode)

    broken, fixed = run('broken', 'x'), run('fixed', 'max(x, 0)')
    panel = tmp_path / 'panel.json'
    panel.write_text(json.dumps(dict(required=ids, targets=ids, baseline=broken, candidate=fixed)))
    assert main(['repair-outcome', str(panel)]) == 0
    capsys.readouterr()


@pytest.mark.skipif(not hasattr(sys, 'monitoring'), reason='requires CPython 3.12+')
def test_late_imports_are_bound_between_two_full_runs(tmp_path, capsys):
    plugin = Path(__file__).resolve().parents[2] / 'evolution/verification'
    (tmp_path / 'test_subject.py').write_text(
        'import subject\ndef test_neg():\n    import helper\n    assert subject.clamp(-2) == helper.FLOOR\n')
    ids = ['test_subject.py::test_neg']

    def run(name, body, floor='0'):
        (tmp_path / 'subject.py').write_text(f'def clamp(x): return {body}  # {name}\n')
        (tmp_path / 'helper.py').write_text(f'FLOOR = {floor}\n')
        env = dict(os.environ, PYTHONPATH=str(plugin), PYTEST_ADDOPTS='', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
        proc = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'pytest_evidence',
                               '--evidence-source', 'subject.py', '--evidence-out', name + '.json'],
                              cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
        assert proc.returncode in (0, 1), proc.stderr
        report = json.loads((tmp_path / (name + '.json')).read_text())
        assert report['unbound_runtime_imports'] == 1
        return dict(report=report, stages=[proc.returncode], shell_exit=proc.returncode)

    def grade(candidate):
        panel = tmp_path / 'panel.json'
        panel.write_text(json.dumps(dict(required=ids, targets=ids, baseline=broken, candidate=candidate)))
        code = main(['repair-outcome', str(panel)])
        return code, capsys.readouterr()

    broken = run('broken', 'x')
    assert grade(run('fixed', 'max(x, 0)'))[0] == 0  # same late helper bytes: bound and credited
    code, out = grade(run('helper', 'x', '-2'))  # unchanged source, test expectation moved via helper
    assert code == 2 and 'both runs loaded differ' in out.err


@pytest.mark.skipif(not hasattr(sys, 'monitoring'), reason='requires CPython 3.12+')
def test_environment_observer_preserves_lookup_exceptions(tmp_path):
    # Found on Hermes's terminal_hints suite: a bytes key must still raise TypeError, not
    # an UnboundLocalError from the observer, or the evaluator changes the code under test.
    plugin = Path(__file__).resolve().parents[2] / 'evolution/verification'
    (tmp_path / 'subject.py').write_text('import os\ndef lookup(k): return os.environ[k]\n')
    (tmp_path / 'test_subject.py').write_text(
        'import pytest, subject\n'
        'def test_bytes():\n    with pytest.raises(TypeError):\n        subject.lookup(b"HOME")\n'
        'def test_missing():\n    with pytest.raises(KeyError):\n        subject.lookup("NO_SUCH_VAR_4271")\n')
    env = dict(os.environ, PYTHONPATH=str(plugin), PYTEST_ADDOPTS='', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    proc = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'pytest_evidence',
                           '--evidence-source', 'subject.py', '--evidence-out', 'out.json'],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stdout[-600:]
    assert len(json.loads((tmp_path / 'out.json').read_text())['environment_reads']) >= 1


@pytest.mark.skipif(not hasattr(sys, 'monitoring'), reason='requires CPython 3.12+')
def test_a_fix_may_reach_lazy_imports_the_red_run_never_loaded(tmp_path, capsys):
    # Found on Hermes history: the red run stops before a lazy import the green run reaches.
    plugin = Path(__file__).resolve().parents[2] / 'evolution/verification'
    (tmp_path / 'test_subject.py').write_text(
        'import subject\ndef test_neg():\n    import helper\n    assert subject.clamp(-2) == helper.FLOOR\n')
    (tmp_path / 'helper.py').write_text('FLOOR = 0\n')
    (tmp_path / 'extra.py').write_text('def floor(x): return max(x, 0)\n')
    ids = ['test_subject.py::test_neg']

    def run(name, body):
        (tmp_path / 'subject.py').write_text(f'def clamp(x):\n    {body}  # {name}\n')
        env = dict(os.environ, PYTHONPATH=str(plugin), PYTEST_ADDOPTS='', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
        proc = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'pytest_evidence',
                               '--evidence-source', 'subject.py', '--evidence-out', name + '.json'],
                              cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
        assert proc.returncode in (0, 1), proc.stderr
        report = json.loads((tmp_path / (name + '.json')).read_text())
        return dict(report=report, stages=[proc.returncode], shell_exit=proc.returncode)

    broken = run('broken', 'return x')
    fixed = run('fixed', 'import extra; return extra.floor(x)')
    assert [broken['report']['unbound_runtime_imports'], fixed['report']['unbound_runtime_imports']] == [1, 2]
    panel = tmp_path / 'panel.json'
    panel.write_text(json.dumps(dict(required=ids, targets=ids, baseline=broken, candidate=fixed)))
    assert main(['repair-outcome', str(panel)]) == 0
    capsys.readouterr()


@pytest.mark.skipif(not hasattr(sys, 'monitoring'), reason='requires CPython 3.12+')
def test_calls_on_a_thread_the_test_started_are_covered_but_older_threads_are_not(tmp_path):
    # Found on Hermes history (b1393b0983b8): a web test client runs handlers on its own thread.
    plugin = Path(__file__).resolve().parents[2] / 'evolution/verification'
    (tmp_path / 'subject.py').write_text('def f():\n    return 1\n')
    (tmp_path / 'test_t.py').write_text(
        'import queue, threading, subject\n'
        'jobs, out = queue.Queue(), queue.Queue()\n'
        'def _serve():\n'
        '    while True:\n'
        '        out.put(jobs.get()())\n'
        'def test_a_starts_worker():\n'
        '    threading.Thread(target=_serve, daemon=True).start()\n'
        'def test_b_old_worker():\n'
        '    jobs.put(subject.f)\n'
        '    assert out.get(timeout=5) == 2\n'
        'def test_c_own_thread():\n'
        '    got = []\n'
        '    t = threading.Thread(target=lambda: got.append(subject.f()))\n'
        '    t.start(); t.join()\n'
        '    assert got == [2]\n')
    env = dict(os.environ, PYTHONPATH=str(plugin), PYTEST_ADDOPTS='', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    proc = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'pytest_evidence', '-p', 'no:cacheprovider',
                           '--evidence-source', 'subject.py', '--evidence-out', 'r.json'],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    report = json.loads((tmp_path / 'r.json').read_text())
    assert report['covered'] == ['test_t.py::test_c_own_thread']
    assert report['failed'] == ['test_t.py::test_c_own_thread']


@pytest.mark.skipif(not hasattr(sys, 'monitoring'), reason='requires CPython 3.12+')
@pytest.mark.parametrize('helper_changes, credited', [(False, True), (True, False)])
def test_collection_imports_compare_only_modules_both_runs_loaded(tmp_path, capsys, helper_changes, credited):
    # Found on Hermes history (874f75d42037): the fixed cli.py imports another module at top level.
    plugin = Path(__file__).resolve().parents[2] / 'evolution/verification'
    (tmp_path / 'test_subject.py').write_text('import subject, shared\ndef test_neg(): assert subject.clamp(-2) == shared.FLOOR\n')
    (tmp_path / 'extra.py').write_text('def floor(x): return max(x, 0)\n')
    ids = ['test_subject.py::test_neg']

    def run(name, body, floor):
        (tmp_path / 'shared.py').write_text(f'FLOOR = {floor}\n')
        (tmp_path / 'subject.py').write_text(body)
        env = dict(os.environ, PYTHONPATH=str(plugin), PYTEST_ADDOPTS='', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
        proc = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'pytest_evidence',
                               '--evidence-source', 'subject.py', '--evidence-out', name + '.json'],
                              cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
        assert proc.returncode in (0, 1), proc.stderr
        report = json.loads((tmp_path / (name + '.json')).read_text())
        return dict(report=report, stages=[proc.returncode], shell_exit=proc.returncode)

    broken = run('broken', 'def clamp(x):\n    return x\n', 0)
    fixed = run('fixed', 'import extra\ndef clamp(x):\n    return extra.floor(x)\n', -2 if helper_changes else 0)
    assert len(fixed['report']['imports']) == len(broken['report']['imports']) + 1
    panel = tmp_path / 'panel.json'
    panel.write_text(json.dumps(dict(required=ids, targets=ids, baseline=broken, candidate=fixed)))
    assert (main(['repair-outcome', str(panel)]) == 0) is credited
    capsys.readouterr()
