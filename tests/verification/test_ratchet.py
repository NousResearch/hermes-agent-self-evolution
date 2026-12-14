import hashlib
import json
import subprocess
import sys


def test_behavior_ratchet(tmp_path):
    plan, evidence = tmp_path / 'plan', tmp_path / 'evidence'
    spec = {'suite': 'sdk-v1', 'baseline': 'main', 'required': ['bug'],
            'checks': {'bug': False, 'wrapped': False, 'compat': True}}
    plan.write_text(json.dumps(spec))
    pin = hashlib.sha256(plan.read_bytes()).hexdigest()

    def run(checks, **overrides):
        row = dict(commitment=pin, candidate='patch', checks=checks)
        evidence.write_text(json.dumps({**row, **overrides}))
        return subprocess.run([sys.executable, '-m', 'evolution.verification.ratchet',
                               plan, evidence, '--commitment', pin], text=True, capture_output=True)

    good = dict(bug=True, wrapped=False, compat=True)
    result = run(good)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['gained'] == ['bug']
    loss = run(dict(good, wrapped=True, compat=False))
    assert loss.returncode == 1 and json.loads(loss.stdout)['lost'] == ['compat']
    assert run(dict(good, bug=False, wrapped=True)).returncode == 1
    assert run(spec['checks']).returncode == 1
    for invalid in [dict(good, bug=1), dict(good, extra=True), {'bug': True}, None]:
        assert run(invalid).returncode == 2
    assert run(good, commitment='wrong').returncode == 2
    plan.write_text(json.dumps(spec).replace('"compat": true', '"compat": false'))
    assert run(good).returncode == 2
