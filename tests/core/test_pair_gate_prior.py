import json
import subprocess
import sys

import pytest

from evolution.core.pair_gate import decide, plan, receipts


def cases(name, n=6):
    return [[f'{name}{i}', f'{name}-cluster{i}'] for i in range(n)]


def freeze(items, candidate='B', **extra):
    return plan(items, baseline='A', candidate=candidate, environment='host', metric='ms',
                minimum=1.1, family=1, looks=sorted({3, len(items)}), **extra)


def acquire(spec, value=5):
    return [dict(case=c, cluster=g, baseline=10, candidate=value, equivalent=True,
                 commitment=spec['commitment']) for c, g in spec['cases']]


def test_seen_cases_cannot_confirm_a_changed_plan():
    old = freeze(cases('a'))
    history = [(old, acquire(old, 10))]
    receipt = receipts(cases('b'), history)
    assert receipt == [{'commitment': old['commitment'],
                        'evidence': decide(*history[0])['evidence']}]
    with pytest.raises(ValueError, match='already seen.*a0'):
        receipts(cases('a'), history)
    # A new case in a seen cluster is not an independent unit.
    with pytest.raises(ValueError, match='already seen.*fresh'):
        receipts([['fresh', 'a-cluster0']], history)
    # The same case moved to a new cluster is still the same case.
    with pytest.raises(ValueError, match='already seen.*a0'):
        receipts([['a0', 'fresh']], history)
    # Skipping the freeze-time check does not avoid the scoring check.
    spec = freeze(cases('a'), 'B2', prior=receipt)
    with pytest.raises(ValueError, match='already seen'):
        decide(spec, acquire(spec), history)


def test_scoring_replays_exactly_the_declared_evidence():
    old = freeze(cases('a'))
    rows = acquire(old, 10)
    spec = freeze(cases('b'), 'B2', prior=receipts(cases('b'), [(old, rows)]))
    assert decide(spec, acquire(spec), [(old, rows)])['status'] == 'pass'
    changed = [dict(rows[0], candidate=9), *rows[1:]]
    for history in ([], [(old, rows[:3])], [(old, changed)], [(old, rows)] * 2):
        with pytest.raises(ValueError):
            decide(spec, acquire(spec), history)
    legacy = freeze(cases('b'), 'B2')
    assert 'prior' not in legacy
    with pytest.raises(ValueError, match='prior evidence differs'):
        decide(legacy, acquire(legacy), [(old, rows)])


def test_replay_cannot_replace_a_missing_run_with_another_declared_run():
    a, b = freeze(cases('a')), freeze(cases('b'))
    first, second = (a, acquire(a)), (b, acquire(b))
    spec = freeze(cases('c'), prior=receipts(cases('c'), [first, second]))
    assert decide(spec, acquire(spec), [second, first])['status'] == 'pass'
    with pytest.raises(ValueError, match='prior evidence differs'):
        decide(spec, acquire(spec), [first, first])


def test_failed_and_partial_evidence_spends_only_opened_cases():
    old = freeze(cases('a'))
    rows = acquire(old)[:2]
    rows[1] = dict(rows[1], candidate=None, error='timeout', equivalent=False)
    with pytest.raises(ValueError):
        decide(old, rows)
    assert receipts(cases('a')[2:], [(old, rows)])
    with pytest.raises(ValueError, match='already seen.*a1'):
        receipts(cases('a')[1:], [(old, rows)])


def test_prior_evidence_must_match_its_plan():
    old = freeze(cases('a'))
    rows = acquire(old)
    for bad in ([], [*rows, rows[0]], rows[1:], [None], [dict(rows[0], cluster='x')],
                [dict(rows[0], commitment='x')]):
        with pytest.raises(ValueError):
            receipts(cases('b'), [(old, bad)])
    for bad in (dict(old, minimum=1.2), {}, None):
        with pytest.raises(ValueError):
            receipts(cases('b'), [(bad, rows)])


def test_history_of_a_prior_plan_must_also_be_declared():
    first = freeze(cases('a'))
    one = (first, acquire(first, 10))
    second = freeze(cases('b'), 'B2', prior=receipts(cases('b'), [one]))
    two = (second, acquire(second, 10))
    with pytest.raises(ValueError, match='omits'):
        receipts(cases('a'), [two])
    with pytest.raises(ValueError, match='already seen'):
        receipts(cases('a'), [two, one])
    third = freeze(cases('c'), 'B3', prior=receipts(cases('c'), [two, one]))
    assert decide(third, acquire(third), [one, two])['status'] == 'pass'


@pytest.mark.parametrize('bad', [None, [], 'x', [None], [{}], [{'commitment': 'x', 'evidence': 'y'}],
                                 [{'commitment': '0' * 64, 'evidence': '0' * 64}] * 2])
def test_malformed_receipts_are_refused(bad):
    with pytest.raises(ValueError, match='prior'):
        freeze(cases('a'), prior=bad)


def test_legacy_commitment_is_unchanged():
    # Computed with the module at 6f0937ff, before the prior field existed.
    assert freeze(cases('a'))['commitment'] == LEGACY


LEGACY = '8e5067faf34c8822fd59234888292dc967aa0304194a151a1bb9849d3e4633c9'


def cli(*args):
    return subprocess.run([sys.executable, '-m', 'evolution.core.pair_gate', *map(str, args)],
                          capture_output=True, text=True)


def test_cli_declares_and_replays_prior_evidence(tmp_path):
    def save(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        return path

    def request(name):
        return dict(cases=cases(name), baseline='A', candidate='B2', environment='host',
                    metric='ms', minimum=1.1, family=1, looks=[6])

    old = freeze(cases('a'))
    prior = ['--prior', save('old.json', old), save('old-rows.json', acquire(old, 10))]
    reused = cli(save('reused.json', request('a')), *prior)
    assert reused.returncode == 2 and 'already seen' in reused.stderr and not reused.stdout
    frozen = cli(save('fresh.json', request('b')), *prior)
    assert frozen.returncode == 0
    spec = json.loads(frozen.stdout)
    score = [save('plan.json', spec), save('rows.json', acquire(spec)), '--commitment', spec['commitment']]
    assert cli(*score, *prior).returncode == 0
    missing = cli(*score)
    assert missing.returncode == 1 and 'prior evidence differs' in missing.stderr
    # Receipts typed into a request were never checked against evidence.
    typed = cli(save('typed.json', dict(request('b'), prior=spec['prior'])))
    assert typed.returncode == 2 and '--prior' in typed.stderr
