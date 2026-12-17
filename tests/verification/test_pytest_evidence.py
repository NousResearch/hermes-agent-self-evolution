import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.skipif(not hasattr(sys, 'monitoring'), reason='requires CPython 3.12+')
def test_real_pytest_call_not_fixture_or_printed_output(tmp_path):
    plugin = Path(__file__).resolve().parents[2] / 'evolution/verification'
    source = tmp_path / 'subject.py'
    source.write_text('def value(): return 1\n')
    (tmp_path / 'test_sample.py').write_text('''import pytest, subject
@pytest.fixture
def setup_only(): return subject.value()
def test_fixture(setup_only): assert setup_only == 2
def test_direct(): assert subject.value() == 2
def test_again(): assert subject.value() == 1
def test_noise(): print('FAILED fake.py::secret')
@pytest.mark.xfail
def test_expected(): assert subject.value() == 3
@pytest.mark.xfail(strict=True)
def test_unexpected_pass(): assert subject.value() == 1
''')
    run = subprocess.run([sys.executable, '-m', 'pytest', '-p', 'pytest_evidence', '-q',
                          '--evidence-source', 'subject.py', '--evidence-out', 'report.json'],
                         env=dict(os.environ, PYTHONPATH=str(plugin), PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'),
                         cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == 1, run.stderr
    report = json.loads((tmp_path / 'report.json').read_text())
    assert report['covered'] == ['test_sample.py::test_again', 'test_sample.py::test_direct',
                                 'test_sample.py::test_expected', 'test_sample.py::test_unexpected_pass']
    assert [n.split('::')[-1] for n in report['execution_order']] == [
        'test_fixture', 'test_direct', 'test_again', 'test_noise', 'test_expected', 'test_unexpected_pass']
    assert report['failed'] == ['test_sample.py::test_direct']
    assert report['exit'] == 1 and report['source_unchanged']
    assert 'secret' not in str(report)


@pytest.mark.skipif(not hasattr(sys, 'monitoring'), reason='requires CPython 3.12+')
def test_probe_binding_counts_only_executed_target_calls(tmp_path):
    from evolution.verification.evidence_stop import pytest_probes

    plugin = Path(__file__).resolve().parents[2] / 'evolution/verification'
    (tmp_path / 'subject.py').write_text('def value(): return 1\n')
    (tmp_path / 'test_support.py').write_text('EXPECTED = 1\ndef test_smoke(): assert EXPECTED\n')
    (tmp_path / 'test_sample.py').write_text('''import pytest, subject, test_support
@pytest.mark.parametrize('expected', [test_support.EXPECTED, 2], ids=['private-a', 'private-b'])
def test_value(expected): assert subject.value() == expected
def test_noise(): print('PASS')
''')
    run = subprocess.run([sys.executable, '-m', 'pytest', '-p', 'pytest_evidence', '-q',
                          '--evidence-source', 'subject.py', '--evidence-out', 'report.json',
                          '--evidence-input', 'test_sample.py'],
                         env=dict(os.environ, PYTHONPATH=str(plugin), PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'),
                         cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == 1, run.stderr
    report = json.loads((tmp_path / 'report.json').read_text())
    bind = dict(request='r', state=report['source_sha256'])
    probes = pytest_probes(report, **bind)
    assert sorted(p['passed'] for p in probes) == [False, True]
    assert len({p['fixture'] for p in probes}) == 2 and 'private' not in str(probes)
    changed = pytest_probes(dict(report, inputs_sha256='a' * 64), **bind)
    assert changed[0]['contract'] != probes[0]['contract']
    for field in ('conftest_sha256', 'imports_sha256'):
        drift = pytest_probes(dict(report, **{field: 'a' * 64}), **bind)
        assert drift[0]['contract'] != probes[0]['contract']
    with pytest.raises(ValueError, match='runtime import'):
        pytest_probes(dict(report, unbound_runtime_imports=1), **bind)
    legacy = {k: v for k, v in report.items()
              if k not in ('imports_sha256', 'unbound_runtime_imports', 'conftest_sha256')}
    assert pytest_probes(legacy, **bind)[0]['check'] == 'pytest-call-v1'
    files = dict(report['test_files'])
    files['test_support.py::test_smoke'] = 'f' * 64
    sibling = pytest_probes(dict(report, test_files=files), **bind)
    assert sibling[0]['contract'] != probes[0]['contract']
    assert pytest_probes(dict(report, test_files=dict(reversed(report['test_files'].items()))), **bind) == probes
    assert probes[0]['check'] == 'pytest-call-v3'
    with pytest.raises(ValueError):
        pytest_probes(report, request='r', state='b' * 64)
    for field in ('inputs_sha256', 'test_files', 'runtime'):
        with pytest.raises(ValueError):
            pytest_probes(dict(report, **{field: None}), **bind)
