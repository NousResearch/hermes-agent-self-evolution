import json
import subprocess
import sys

import pytest

from evolution.core.pair_gate import decide, plan


def test_cli_rejects_duplicate_nested_key(tmp_path):
    spec = plan([(str(i), str(i)) for i in range(6)], baseline='a', candidate='b',
                environment='local', metric='ms', minimum=1, family=1, looks=[6], checks=['x'])
    rows = [dict(case=c, cluster=g, baseline=10, candidate=5, equivalent=True,
                 commitment=spec['commitment'], checks={arm: {'x': True} for arm in ('baseline', 'candidate')})
            for c, g in spec['cases']]
    p, e = tmp_path / 'plan.json', tmp_path / 'rows.json'
    p.write_text(json.dumps(spec))
    e.write_text(json.dumps(rows).replace('"x": true', '"x": false, "x": true', 1))
    run = subprocess.run([sys.executable, '-m', 'evolution.core.pair_gate', p, e,
                          '--commitment', spec['commitment']], capture_output=True, text=True)
    assert run.returncode != 0 and 'duplicate' in run.stderr



def test_pinned_checks_cannot_be_replaced_by_an_equivalence_flag():
    cases = [(str(i), str(i)) for i in range(6)]
    args = dict(cases=cases, baseline='before',
                candidate='after', environment='offline', metric='ms', minimum=1.1,
                family=1, looks=[6])
    legacy = plan(**args)
    checks = ['reported', 'compatibility', 'nested']
    spec = plan(**args, checks=checks)
    assert legacy['commitment'] != spec['commitment']
    checks.pop()
    assert spec['checks'][-1] == 'nested'
    passed = dict.fromkeys(spec['checks'], True)
    evidence = dict(baseline=passed, candidate=passed)
    rows = [dict(case=c, cluster=g, baseline=10, candidate=5, equivalent=True,
                 commitment=spec['commitment'], checks=evidence) for c, g in cases]
    assert decide(spec, rows)['status'] == 'pass'
    for arm in evidence:
        for bad in (False, 1, None, 'skipped'):
            wrong = {**evidence, arm: {**passed, 'nested': bad}}
            with pytest.raises(ValueError, match=f'0: {arm}.*nested'):
                decide(spec, [dict(rows[0], checks=wrong), *rows[1:]])
    for wrong in (None, {}, dict(candidate=passed), dict(evidence, candidate={}),
                  dict(evidence, candidate=dict(passed, extra=True))):
        with pytest.raises(ValueError):
            decide(spec, [dict(rows[0], checks=wrong), *rows[1:]])
    with pytest.raises(ValueError, match='plan changed'):
        decide(dict(spec, checks=checks), rows)
    for invalid in (None, [], 'sdk', ['a', 'a'], [' '], [None]):
        with pytest.raises(ValueError):
            plan(**args, checks=invalid)
