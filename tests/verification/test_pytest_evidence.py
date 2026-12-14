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
