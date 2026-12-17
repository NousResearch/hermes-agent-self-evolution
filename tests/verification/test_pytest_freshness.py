import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from evolution.verification.cli import main


@pytest.mark.skipif(not hasattr(sys, 'monitoring'), reason='requires CPython 3.12+')
def test_refresh_collection_without_running_test(tmp_path, capsys):
    plugin = Path(__file__).resolve().parents[2] / 'evolution/verification'
    (tmp_path / 'subject.py').write_text('def value(): return 1\n')
    (tmp_path / 'test_sample.py').write_text(
        'import subject, pathlib\ndef test_one():\n'
        '    pathlib.Path("ran").touch()\n    assert subject.value() == 1\n')
    dep = tmp_path / 'fixture.txt'
    dep.write_text('before')

    def record(name, *args):
        subprocess.run([sys.executable, '-B', '-m', 'pytest', '-p', 'pytest_evidence', '-q',
                        '--evidence-source', 'subject.py', '--evidence-input', 'fixture.txt',
                        '--evidence-out', name, *args], cwd=tmp_path, check=True, capture_output=True,
                       env=dict(os.environ, PYTHONPATH=str(plugin), PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'))
        return str(tmp_path / name)

    original = record('full.json')
    (tmp_path / 'ran').unlink()
    (tmp_path / 'README.md').write_text('unrelated')
    snapshot = record('now.json', '--collect-only')
    assert main(['pytest-freshness', original, snapshot]) == 0
    assert json.loads(capsys.readouterr().out)['decision'] == 'declared_match_only'
    dep.write_text('after')
    assert main(['pytest-freshness', original, record('changed.json', '--collect-only')]) == 1
    assert json.loads(capsys.readouterr().out)['changed'] == ['inputs_sha256']
    assert not (tmp_path / 'ran').exists()
    dep.write_text('before')
    (tmp_path / 'conftest.py').write_text('import pytest\n@pytest.fixture(autouse=True)\ndef fail(): assert False\n')
    assert main(['pytest-freshness', original, record('fixture.json', '--collect-only')]) == 1
    assert json.loads(capsys.readouterr().out)['changed'] == ['conftest_sha256']
    current = json.loads(Path(snapshot).read_text())
    current.pop('invocation_sha256', None)
    Path(snapshot).write_text(json.dumps(current))
    assert main(['pytest-freshness', original, snapshot]) == 2
