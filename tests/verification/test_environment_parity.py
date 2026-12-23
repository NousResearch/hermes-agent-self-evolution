import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from evolution.verification.cli import main


@pytest.mark.skipif(os.name == "nt", reason="probe shells out to /bin/sh and mktemp, which are POSIX-only")
def test_preflight_checks_actual_shell_scratch_not_just_python(tmp_path, capsys):
    probe = Path(__file__).resolve().parents[2] / 'evolution/verification/environment_parity.py'
    def measure(directory):
        return json.loads(subprocess.check_output(
            [sys.executable, '-I', '-S', str(probe)], cwd=tmp_path,
            env={**os.environ, 'TMPDIR': str(directory)}))

    good = measure(tmp_path)
    bad = measure(tmp_path / 'absent')
    assert good == {'cwd': True, 'python_temp': True, 'mktemp': True}
    assert bad == {**good, 'mktemp': False}
    assert not list(tmp_path.iterdir())
    path = tmp_path / 'panel.json'
    path.write_text(json.dumps(dict(reference=good, trial=bad)))
    assert main(['environment-parity', str(path)]) == 1
    assert json.loads(capsys.readouterr().out)['missing'] == ['mktemp']


def test_replay_binds_action_fixture_and_grader_and_holds_reverse_flip(tmp_path, capsys):
    good = dict(cwd=True, python_temp=True, mktemp=True)
    row = dict(action='a'*64, fixture='b'*64, grader='c'*64, passed=True)
    pair: dict = dict(reference=row, trial=dict(row, passed=False))
    panel: dict = dict(reference=good, trial=good, pairs=[pair])
    path = tmp_path / 'panel.json'

    def check(status):
        path.write_text(json.dumps(panel))
        assert main(['environment-parity', str(path)]) == status
        if status != 2:
            return json.loads(capsys.readouterr().out)

    assert check(1)['reference_only'] == 1
    pair['reference'], pair['trial'] = pair['trial'], pair['reference']
    assert check(1)['trial_only'] == 1
    pair['trial'] = pair['reference'].copy()
    assert check(0)['both_failed'] == 1
    for key in ('action', 'fixture', 'grader', 'passed'):
        pair['trial'] = dict(pair['reference'], **{key: 1 if key == 'passed' else 'd'*64})
        check(2)
    for pairs in (None, [], [dict(reference=row, trial=row)] * 2):
        panel['pairs'] = pairs
        check(2)
    del panel['pairs']
    assert check(0)['decision'] == 'preflight_only'
    panel['trial'] = dict(good, cwd=1)
    check(2)
