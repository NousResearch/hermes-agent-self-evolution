import pytest

from evolution.routing import Decision, regression_gate

from evolution.routing import RoutingDataset, RoutingExample, SkillCatalog, SkillEntry
from evolution.routing import order


def test_order_replay_keeps_repeated_trials_paired_and_refuses_missing_cells():
    cat = SkillCatalog((SkillEntry('one', 'first'), SkillEntry('two', 'second')))
    ds = RoutingDataset([RoutingExample('a', 'q', 'one'), RoutingExample('b', 'z', None, kind='no_skill')])
    rows = [dict(id=e.id, arm=arm, output=('NONE' if e.id == 'b' else c.entries[0].name),
                 catalog=c.digest(), dataset=ds.digest()) for e, arm, c in order.plan(ds, cat)]
    result = order.replay(ds, cat, rows)
    tagged = [dict(r, model='model-a') for r in rows]
    for bad_row in (rows[0], dict(tagged[0], model='model-b'), dict(tagged[0], requested='model-b'),
                    dict(tagged[0], model=' '), dict(tagged[0], model=None), dict(tagged[0], output='')):
        with pytest.raises(ValueError):
            order.replay(ds, cat, iter([bad_row, *tagged[1:]]))
    assert order.replay(ds, cat, iter(tagged))['model'] == 'model-a'
    assert result['model'] is None
    assert result['requests'] == 2
    assert result['stable_order_flips'] == 1
    assert result['repeat_disagreements'] == 0
    for bad in [rows[:-1], rows + rows[:1], [dict(rows[0], catalog='wrong'), *rows[1:]]]:
        with pytest.raises(ValueError):
            order.replay(ds, cat, bad)


def test_reverse_control_catches_loss_hidden_in_original_order():
    cat = SkillCatalog((SkillEntry('one', 'alpha'), SkillEntry('two', 'beta')))
    candidate = cat.with_descriptions({'one': 'x'})
    ds = RoutingDataset([RoutingExample('a', 'first task', 'one')])

    def select(query, pool):
        if pool.entries[0].name == 'two' and pool.get('one').description == 'x':
            return Decision(None, abstained=True)
        return Decision('one')

    assert regression_gate(ds, cat, candidate, select).accepted
    result = regression_gate(ds, cat, candidate, select, check_reverse=True)
    assert not result.accepted and result.checks['reverse']['losses'] == 1
    assert result.checks['n'] == 1
