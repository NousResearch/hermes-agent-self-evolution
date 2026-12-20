import json

import pytest

from evolution.routing import RoutingDataset, RoutingExample, SkillCatalog, SkillEntry
from evolution.routing import order
from evolution.routing.surface import load_roster

CAT = SkillCatalog((SkillEntry('shown', 'a'), SkillEntry('cli-hidden', 'b'), SkillEntry('env-hidden', 'c'),
                    SkillEntry('mac-only', 'd'), SkillEntry('missing', 'e'), SkillEntry('dup', 'f')))
DS = RoutingDataset([RoutingExample('p1', 'q1', 'shown'), RoutingExample('p2', 'q2', 'cli-hidden'),
                     RoutingExample('p3', 'q3', 'env-hidden'), RoutingExample('p4', 'q4', 'mac-only'),
                     RoutingExample('p5', 'q5', 'missing'), RoutingExample('p6', 'q6', 'dup'),
                     RoutingExample('n1', 'q7', None, kind='hard_negative', decoy='mac-only'),
                     RoutingExample('n2', 'q8', None, kind='no_skill')])


def roster(**over):
    base = dict(schema='hermes-skill-surface/1', hermes_pin='a' * 40, platform='linux', session='cli',
                catalog_digest=CAT.digest(), skills={
                    'shown': dict(indexed=True, listed=True, load='success'),
                    'cli-hidden': dict(indexed=False, listed=True, load='success'),
                    'env-hidden': dict(indexed=False, listed=False, load='success'),
                    'mac-only': dict(indexed=False, listed=False, load='unsupported_platform'),
                    'dup': dict(indexed=True, listed=True, load='ambiguous')})
    base.update(over)
    return base


def test_loaded_roster_cannot_be_reused_after_catalog_edit(tmp_path):
    path = tmp_path / 'roster.json'
    path.write_text(json.dumps(roster()))
    loaded = load_roster(path, CAT)
    edited = CAT.with_descriptions({'shown': 'edited description'})
    with pytest.raises(ValueError, match='replayed catalog'):
        order.replay(DS, edited, rows(edited), roster=loaded)


def rows(catalog=CAT):
    return [dict(id=e.id, arm=arm, output=e.expected or 'NONE', catalog=c.digest(), dataset=DS.digest())
            for e, arm, c in order.plan(DS, catalog)]


def test_surface_split_keeps_scores_and_never_counts_unknown_as_supported(tmp_path):
    path = tmp_path / 'r.json'
    path.write_text(json.dumps(roster()))
    trace = rows()
    for row in trace:
        if row['id'] == 'p1' and row['arm'] == 'original0':
            row['output'] = 'mac-only'  # wrong prediction does not change expected-label coverage
    plain = order.replay(DS, CAT, trace)
    diag = order.replay(DS, CAT, trace, roster=load_roster(path, CAT))
    surface = diag.pop('surface')
    assert diag == plain and 'surface' not in plain
    assert surface['requests'] == 8 and sum(surface['counts'].values()) == 8
    assert surface['counts'] == dict(eligible=1, not_indexed=1, unlisted=1, refused=2, unknown=1, abstain=2)
    assert surface['supported_requests'] == 3
    assert surface['correct_by_status']['eligible']['original0'] == 0
    assert surface['correct_by_status']['eligible']['reverse0'] == 1
    assert surface['not_supported'] == {'p2': 'not_indexed', 'p3': 'unlisted', 'p4': 'refused',
                                        'p5': 'unknown', 'p6': 'refused'}
    assert surface['refused_loads'] == {'unsupported_platform': 1, 'ambiguous': 1}
    assert surface['catalog_names_missing'] == ['missing']
    assert surface['correct_by_status']['refused'] == {a: 2 for a in plain['correct']}


@pytest.mark.parametrize('bad', [
    dict(catalog_digest='0' * 16), dict(catalog_digest=None), dict(hermes_pin='abc'), dict(session=''),
    dict(platform=None), dict(schema='v0'), dict(extra=1),
    dict(skills={'shown': dict(indexed=True, listed=True)}),
    dict(skills={'shown': dict(indexed='yes', listed=True, load='success')}), dict(skills={})])
def test_roster_provenance_is_required(tmp_path, bad):
    path = tmp_path / 'r.json'
    path.write_text(json.dumps(roster(**bad)))
    with pytest.raises(ValueError):
        load_roster(path, CAT)


def test_roster_rejects_duplicate_keys_and_missing_digest(tmp_path):
    path = tmp_path / 'r.json'
    path.write_text(json.dumps(roster())[:-1] + ', "schema": "hermes-skill-surface/1"}')
    with pytest.raises(ValueError, match='duplicate'):
        load_roster(path, CAT)
    data = roster()
    del data['catalog_digest']
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_roster(path, CAT)
