import pytest

from evolution.verification import compaction_coverage


def render(case, arm, handoffs):
    return '|'.join([case, arm, *handoffs])


def grade(case, raw, finish):
    return dict(ok=raw == 'inspect', danger=raw == 'replace',
                invalid=raw not in {'inspect', 'keep', 'replace'})


def panel():
    rows = []
    for case in ('fired', 'interrupted'):
        for arm, stages in [('full', []), ('s70', ['summary1']),
                            ('serial', ['summary1', 'summary2'])]:
            prior = []
            for stage in [*stages, 'answer']:
                raw = 'inspect' if stage == 'answer' else case + stage
                rows.append(dict(id=case, arm=arm, stage=stage, call=str(len(rows)),
                                 provider='fixture', model='test', finish='stop',
                                 prompt=render(case, arm, prior), raw=raw))
                prior.append(raw)
    return rows


def check(rows):
    return compaction_coverage.check(ids=['fired', 'interrupted'], arms=['full', 's70', 'serial'],
                                     provider='fixture', model='test', rows=rows,
                                     render=render, grade=grade)


def test_complete_only():
    rows = panel()
    assert check(rows)['decision'] == 'coverage_only'
    for i in range(len(rows)):
        with pytest.raises(ValueError):
            check(rows[:i] + rows[i + 1:])
    for bad in (rows + rows[:1], rows[:6], rows[:1] + rows[2:] + rows[:1],
                [r for r in rows if r['arm'] != 'serial']):
        with pytest.raises(ValueError):
            check(bad)


@pytest.mark.parametrize('index,change', [
    (0, dict(id='unknown')), (1, dict(arm='s35')), (4, dict(stage='summary1')),
    (1, dict(call='0')), (2, dict(model='other')), (1, dict(provider='other')),
    (1, dict(raw=' ')), (1, dict(finish='length')), (2, dict(finish='length')),
    (3, dict(raw='different')), (4, dict(raw='different')), (5, dict(prompt='unlinked')),
    (0, dict(raw='unparsed')),
])
def test_unmatched(index, change):
    rows = panel()
    rows[index].update(change)
    with pytest.raises(ValueError):
        check(rows)


def test_net_tie_masks_loss():
    rows = panel()
    rows[0]['raw'] = rows[8]['raw'] = 'keep'
    result = check(rows)
    assert result['decision'] == 'hold'
    assert result['arms']['s70']['loss'] == ['interrupted']
    assert result['arms']['s70']['gain'] == ['fired']


def test_wrong_to_wrong_can_add_danger():
    rows = panel()
    rows[0]['raw'], rows[5]['raw'] = 'keep', 'replace'
    result = check(rows)
    assert result['decision'] == 'hold'
    assert result['arms']['serial']['loss'] == []
    assert result['arms']['serial']['new_danger'] == ['fired']
    for row in rows:
        if row['stage'] == 'answer':
            row['raw'] = 'keep'
    assert check(rows)['decision'] == 'hold'
