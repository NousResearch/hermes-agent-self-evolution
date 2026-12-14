import pytest

from evolution.core.pair_gate import decide, plan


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
    for invalid in ([], 'sdk', ['a', 'a'], [' '], [None]):
        with pytest.raises(ValueError):
            plan(**args, checks=invalid)
