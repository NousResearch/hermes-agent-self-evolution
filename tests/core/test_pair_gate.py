from itertools import product

import pytest

from evolution.core.pair_gate import decide, plan, tail


def fixture(n=12):
    rows = [dict(case=str(i), cluster=str(i//2), baseline=20, candidate=8, equivalent=True)
            for i in range(2*n)]
    spec = plan([(r['case'], r['cluster']) for r in rows], baseline='A', candidate='B',
                environment='same host', metric='latency_ms', minimum=1.5, family=4, looks=[6, n])
    return spec, [dict(r, commitment=spec['commitment']) for r in rows]


def test_exact_false_positive_budget():
    spec, rows = fixture()
    assert decide(spec, rows[:12])['status'] == 'continue'
    assert decide(spec, rows)['status'] == 'pass'
    assert decide(spec, [{**r, 'candidate': 20} for r in rows])['status'] == 'inconclusive'
    for n in range(1, 11):
        totals = [sum(x) for x in product([0, 1], repeat=n)]
        for k in range(n + 1):
            assert tail(n, k) == sum(x >= k for x in totals)/len(totals)


def test_exact_spending_and_bound():
    cases = [(str(i), str(i)) for i in range(30)]
    kwargs = dict(baseline="A", candidate="B", environment="host", metric="ms",
                  minimum=1.5, family=4, looks=[10, 20, 30])
    old = plan(cases, **kwargs)
    spec = plan(cases, **kwargs, spending="exact")
    assert spec["commitment"] != old["commitment"]
    rows = [dict(case=c, cluster=g, baseline=2 if i % 5 else 1, candidate=1,
                 equivalent=True, commitment=spec["commitment"]) for i, (c, g) in enumerate(cases)]
    assert decide(spec, rows[:10])["status"] == "continue"
    result = decide(spec, rows[:20])
    assert result["status"] == "pass" and result["lower"] == 2
    assert result["required_wins"] == 16
    assert decide(old, [dict(r, commitment=old["commitment"]) for r in rows[:20]])["status"] == "continue"
    with pytest.raises(ValueError):
        decide(old, rows[:20])


def test_refuse_bad_or_partial_evidence():
    spec, rows = fixture()
    for change in [dict(candidate=float('nan')), dict(baseline=0), dict(cluster='other'),
                   dict(equivalent=False), dict(case='1'), dict(candidate=True)]:
        with pytest.raises(ValueError):
            decide(spec, [{**rows[0], **change}, *rows[1:]])
    with pytest.raises(ValueError):
        decide(spec, rows[:-1])
    with pytest.raises(ValueError):
        decide(spec, rows[:4])
    spec['minimum'] = 1.01
    with pytest.raises(ValueError):
        decide(spec, rows)
