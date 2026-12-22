"""Joint catalog search benchmark (evolution.factory.catalog).

evolution.routing lives in a sibling checkout; it is attached through
``evolution.__path__`` (set CATALOG_ROUTING_ROOT to override). Real public
skills are read from CATALOG_SKILLS_DIR (default ../hermes/skills). HOME is
isolated for every test.
"""

import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ROUTING = Path(os.environ.get('CATALOG_ROUTING_ROOT', ROOT))
SKILLS = Path(os.environ.get('CATALOG_SKILLS_DIR', ROOT.parent / 'hermes' / 'skills'))

if not (ROUTING / 'evolution' / 'routing').is_dir():
    pytest.skip('evolution.routing checkout not available', allow_module_level=True)

from evolution.factory import catalog as cs  # noqa: E402

cs.attach_routing(ROUTING)
from evolution.routing import RoutingDataset, RoutingExample, SkillCatalog, SkillEntry  # noqa: E402
from evolution.routing.selectors import LexicalSelector  # noqa: E402

DATA = ROUTING / 'evolution' / 'routing' / 'data' / 'hermes_public_v1.jsonl'
real = pytest.mark.skipif(not SKILLS.is_dir(), reason='public hermes skills not present')


@pytest.fixture(autouse=True)
def fake_home(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.delenv('HERMES_HOME', raising=False)
    return home


def toy():
    cat = SkillCatalog((
        SkillEntry('notes', 'Manage notes app: create, search, edit.'),
        SkillEntry('maps', 'Geocode places and plan routes offline.'),
        SkillEntry('mail', 'Send email messages and search inbox.'),
    ))
    ex = [
        RoutingExample('t1', 'jot groceries into my notes', 'notes', 'train'),
        RoutingExample('t2', 'how long is the drive to berlin', 'maps', 'train'),
        RoutingExample('t3', 'search my inbox for the invoice', 'mail', 'train'),
        RoutingExample('d1', 'driving time between two cities', 'maps', 'dev'),
        RoutingExample('d2', 'write down a reminder note', 'notes', 'dev'),
        RoutingExample('x1', 'drive duration from paris to lyon', 'maps', 'test'),
    ]
    return cat, RoutingDataset(ex)


def test_apply_edit_and_conflicts():
    assert cs.apply_edit('Geocode places, plan routes.', ('m', 'places', 'drive')) == 'Geocode drive, plan routes.'
    assert cs.apply_edit('Geocode places, plan routes.', ('m', 'places', '')) == 'Geocode, plan routes.'
    assert cs.apply_edit('Geocode places.', ('m', 'absent', 'x')) is None
    cat, _ = toy()
    slots = [dict(options=[('maps', 'places', 'drive')]), dict(options=[('maps', 'places', '')])]
    assert cs.build(cat, slots, (1, 0)).get('maps').description.startswith('Geocode drive')
    assert cs.build(cat, slots, (1, 1)) is None  # second edit's word is gone: witnessed violation


def test_discovery_uses_train_only_and_edits_are_token_neutral():
    cat, ds = toy()
    sel = LexicalSelector()
    slots = cs.discover(cat, ds.split('train'), sel)
    assert slots and all(s['source'].startswith('t') for s in slots)
    poisoned = RoutingDataset(ds.split('train').examples + [RoutingExample('d9', 'zzz qqq', 'mail', 'dev')])
    assert cs.discover(cat, poisoned.split('train'), sel) == slots
    for s in slots:
        for skill, old, new in s['options']:
            assert len(new) <= len(old)
    for i, s in enumerate(slots):
        for g in range(1, len(s['options']) + 1):
            pol = tuple(g if j == i else 0 for j in range(len(slots)))
            cand = cs.build(cat, slots, pol)
            assert cand is None or cand.token_cost <= cat.token_cost


def test_sparsity_contract_and_equal_budgets():
    cat, ds = toy()
    slots = [dict(options=[('notes', 'create', '')])] * (cs.MAX_EDITS + 1)
    assert cs.build(cat, slots, (1,) * (cs.MAX_EDITS + 1)) is None
    sel = LexicalSelector()
    train = ds.split('train')
    slots = cs.discover(cat, train, sel)
    radices = tuple(1 + len(s['options']) for s in slots)
    tasks = tuple(e.id for e in train.examples)
    for method in cs.METHODS:
        for seed in range(3):
            cfg = dict(radices=radices, baseline=(0,) * len(slots), tasks=tasks, budget=5 * len(tasks),
                       seed=seed, method=method)
            res = cs.search(cs.make_grader(cat, slots, train, sel), **cfg)
            assert res['calls'] <= cfg['budget']
            cs.replay(res, cs.make_grader(cat, slots, train, sel), **cfg)


def test_search_rejects_holdout_in_train_and_duplicate_dev_votes():
    cat, ds = toy()
    train, dev = ds.split('train'), ds.split('dev')
    mixed = RoutingDataset(train.examples + ds.split('test').examples)
    for data in (mixed, ds.split('dev')):
        with pytest.raises(ValueError, match='train'):
            cs.discover(cat, data, LexicalSelector())
        with pytest.raises(ValueError, match='train'):
            cs.make_grader(cat, [], data, LexicalSelector())
    from dataclasses import replace
    for row in (train.examples[0], dev.examples[0]):
        extra = replace(row, id='duplicate', split='dev', query=row.query.upper() + '!')
        with pytest.raises(ValueError, match='duplicate'):
            cs.develop(cat, train, RoutingDataset(dev.examples + [extra]),
                       seeds=[0], policies=2, handwritten={})


def test_crossover_audit_distinguishes_net_gains_from_preservation():
    def row(genes, losses, parents=()):
        return dict(genes=[genes], parents=[[p] for p in parents], losses=losses,
                    status='refuted' if None in losses else 'scored', op='cross' if parents else 'sample')

    rows = [row(0, [1, 1, 1, 1, 0]), row(1, [0, 1, 1, 1, 0]), row(2, [1, 0, 1, 1, 0]),
            row(3, [0, 0, 1, 1, 0], (1, 2)),  # preserves every parental pass
            row(4, [1, 0, 0, 1, 0], (1, 2)),  # net gain, drops parent 1's first pass
            row(5, [0, 0, 0, 0, 1], (1, 3)),  # even a nested pair can win, losing a shared pass
            row(6, [None] * 5, (1, 2))]
    assert cs._crossover_audit(rows) == dict(scored=3, refuted=1, nested=1, nested_wins=1,
                                           count_wins=3, preserving_wins=1, shared_pass_losses=1)


def test_develop_never_sees_test_and_ties_keep_original():
    cat, ds = toy()
    rep, frozen, _ = cs.develop(cat, ds.split('train'), ds.split('dev'), seeds=[0, 1], policies=4,
                                 handwritten={'maps': 'Drive routes and travel time.'})
    assert all(r['crossover']['scored'] == 0 for r in rep['runs']['hill'])
    assert rep['frozen'] in rep['arms']
    best = max(a['dev'] for a in rep['arms'].values())
    assert rep['arms'][rep['frozen']]['dev'] == best
    if rep['arms']['original']['dev'] == best:
        assert rep['frozen'] == 'original' and frozen == cat


@real
def test_handwritten_baseline_is_valid_on_public_catalog():
    from evolution.routing import validate_candidate
    cat = SkillCatalog.from_skills_dir(SKILLS)
    hand = cat.with_descriptions(cs.HANDWRITTEN)
    assert not validate_candidate(cat, hand)
    assert hand.token_cost <= cat.token_cost


@real
def test_cli_end_to_end_reproducible(tmp_path, fake_home, capsys):
    outs = []
    for i in range(2):
        out = tmp_path / f'r{i}.json'
        code = cs.main(['--skills-dir', str(SKILLS), '--routing-root', str(ROUTING), '--dataset', str(DATA),
                        '--seeds', '2', '--policies', '3', '--output', str(out)])
        assert code == 0
        outs.append(json.loads(out.read_text()))
    assert outs[0] == outs[1]
    dev = outs[0]['development']
    assert all(len(dev['runs'][m]) == 2 for m in cs.METHODS)
    assert dev['budget_per_run'] == 3 * sum(1 for l in DATA.read_text().splitlines() if '"train"' in l)
    assert 'test' not in outs[0]
    assert dev['methods']['random']['scored'] > 2 and 'walk' in dev['methods']
    assert list(fake_home.iterdir()) == []  # nothing written into HOME


def test_cli_usage_errors(tmp_path):
    assert cs.main(['--skills-dir', str(tmp_path), '--routing-root', str(ROUTING), '--dataset',
                    str(tmp_path / 'missing.jsonl'), '--seeds', '1']) == 2
    with pytest.raises(SystemExit):
        cs.main(['--skills-dir', str(tmp_path), '--seeds', '0'])