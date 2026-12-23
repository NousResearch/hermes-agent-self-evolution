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

# ---- opt-in query cache (evolution.factory.query_cache) ----

from dataclasses import replace as _replace  # noqa: E402

from evolution.factory import query_cache as qcm  # noqa: E402


def _toy_slots():
    cat, ds = toy()
    train = ds.split('train')
    sel = LexicalSelector()
    return cat, train, sel, cs.discover(cat, train, sel)


def _all_policies(slots):
    pols = [()]
    for s in slots:
        pols = [p + (g,) for p in pols for g in range(1 + len(s['options']))]
    return pols


def test_query_cache_develop_matches_public_grader_and_is_call_local(monkeypatch):
    cat, ds = toy()
    made, calls = [], []
    real_mg, real_qc = cs.make_grader, qcm.QueryCache

    class Spy(real_qc):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)

    def mg(*a, query_cache=None):
        calls.append(query_cache)
        return real_mg(*a, query_cache=query_cache)

    hand = {'maps': 'Drive routes and travel time.'}
    base = cs.develop(cat, ds.split('train'), ds.split('dev'), seeds=[0, 1, 2], policies=6, handwritten=hand)[0]
    monkeypatch.setattr(cs, 'make_grader', mg)
    monkeypatch.setattr(qcm, 'QueryCache', Spy)
    for _ in range(2):
        got = cs.develop(cat, ds.split('train'), ds.split('dev'), seeds=[0, 1, 2], policies=6,
                         handwritten=hand, query_cache=True)[0]
        assert got == base
    assert len(made) == 2 and made[0] is not made[1]  # one cache per develop call
    assert all(not c.memo and not c.qtok for c in made)  # released when develop returns
    assert made[0].hits > 0
    # 4 methods x 3 seeds search graders share the cache; the 4 replay graders never get one
    assert [c is None for c in calls[:16]].count(True) == 4
    assert {id(c) for c in calls[:16] if c is not None} == {id(made[0])}


def test_full_replay_checks_each_seed_without_search_cache(monkeypatch):
    cat, ds = toy()
    seeds = [7, 4, 29]
    calls = []
    real = cs.make_grader

    def spy(*args, query_cache=None):
        calls.append(query_cache is not None)
        return real(*args, query_cache=query_cache)

    def run(**flags):
        return cs.develop(cat, ds.split('train'), ds.split('dev'), seeds=seeds, policies=6,
                          handwritten={'maps': 'Drive routes and travel time.'}, query_cache=True, **flags)[0]

    default = run()
    monkeypatch.setattr(cs, 'make_grader', spy)
    report = run(replay_all=True)
    assert calls == [True, False] * (len(seeds) * len(cs.METHODS))
    assert report.pop('replayed_seeds') == seeds
    assert report == default


@real
def test_full_replay_cli_rejects_late_seed_loss(tmp_path, monkeypatch):
    search = cs.search
    flipped = []

    def faulty(grade, **cfg):
        if cfg['method'] != cs.METHODS[-1] or cfg['seed'] != 12:
            return search(grade, **cfg)
        def once(policy, task):
            loss = grade(policy, task)
            if not flipped:
                flipped.append(task)
                return 1 - loss
            return loss
        return search(once, **cfg)

    monkeypatch.setattr(cs, 'search', faulty)
    args = ['--skills-dir', str(SKILLS), '--routing-root', str(ROUTING), '--dataset', str(DATA),
            '--seeds', '3', '--first-seed', '10', '--policies', '6', '--query-cache']
    assert cs.main(args) == 0 and len(flipped) == 1
    flipped.clear()
    out = tmp_path / 'rejected.json'
    assert cs.main([*args, '--replay-all', '--output', str(out)]) == 2
    assert len(flipped) == 1 and not out.exists()
    monkeypatch.setattr(cs, 'search', search)
    assert cs.main([*args, '--replay-all', '--output', str(out)]) == 0
    assert json.loads(out.read_text())['development']['replayed_seeds'] == [10, 11, 12]


def test_query_cache_never_carries_labels_across_examples():
    cat, train, sel, slots = _toy_slots()
    names = sorted(cat.names)
    # Same tokens, different text and changed labels (including abstention).
    clones = [_replace(e, id=e.id + '-rq', query=e.query + ' please',
                       expected=None if i % 2 else next(n for n in names if n != e.expected),
                       kind='no_skill' if i % 2 else 'positive', decoy=None)
              for i, e in enumerate(train.examples)]
    data = RoutingDataset([*train.examples, *clones])
    qc = qcm.QueryCache(cat, sel)
    pub, hit = cs.make_grader(cat, slots, data, sel), cs.make_grader(cat, slots, data, sel, query_cache=qc)
    ids = [e.id for e in data.examples]
    pols = _all_policies(slots)
    want = [pub(p, t) for p in pols for t in ids]
    assert [hit(p, t) for p in pols for t in ids] == want
    assert [hit(p, t) for p in pols for t in ids] == want  # warm cache, still equal
    # The same cache shared with a grader whose labels all changed still scores against the new labels.
    flipped = RoutingDataset([_replace(e, expected=None if e.expected else names[0],
                                       kind='no_skill' if e.expected else 'positive', decoy=None)
                              for e in data.examples])
    hits0 = qc.hits
    pub2, hit2 = cs.make_grader(cat, slots, flipped, sel), cs.make_grader(cat, slots, flipped, sel, query_cache=qc)
    want2 = [pub2(p, t) for p in pols for t in ids]
    assert want2 != want and [hit2(p, t) for p in pols for t in ids] == want2
    assert qc.hits - hits0 == len(want2) - sum(x is None for x in want2)  # every decision reused, no label reused


def test_query_cache_selector_guards_and_fallback():
    cat, train, sel, slots = _toy_slots()
    qc = qcm.QueryCache(cat, sel)
    g = cs.make_grader(cat, slots, train, sel, query_cache=qc)
    g((0,) * len(slots), train.examples[0].id)
    sel.threshold = 99.0  # a changed selector must not reuse decisions made under the old one
    with pytest.raises(ValueError, match='selector changed'):
        g((0,) * len(slots), train.examples[0].id)
    with pytest.raises(ValueError, match='another catalog or selector'):
        cs.make_grader(cat, slots, train, LexicalSelector(), query_cache=qc)
    for other in (LexicalSelector(fields=('name', 'description', 'body')), LexicalSelector(k1=1.5)):
        assert not qcm.supports(other)
        with pytest.raises(ValueError, match='default LexicalSelector'):
            qcm.QueryCache(cat, other)


def test_query_cache_threshold_shift_parity(monkeypatch):
    from evolution import routing
    cat, ds = toy()
    real = routing.calibrate_lexical

    def shifted(dev, catalog, *a, **k):
        s = real(dev, catalog, *a, **k)
        s.threshold, s.margin = s.threshold * 1.5 + 0.5, 0.1
        return s

    monkeypatch.setattr(routing, 'calibrate_lexical', shifted)
    kw = dict(seeds=[0, 1], policies=6, handwritten={'maps': 'Drive routes and travel time.'})
    off = cs.develop(cat, ds.split('train'), ds.split('dev'), **kw)[0]
    on = cs.develop(cat, ds.split('train'), ds.split('dev'), query_cache=True, **kw)[0]
    assert off['selector']['margin'] == 0.1 and on == off


@real
def test_query_cache_real_benchmark_parity_and_cli(tmp_path):
    a = cs.run_benchmark(SKILLS, DATA, seeds=[0, 1, 2], policies=6)
    b = cs.run_benchmark(SKILLS, DATA, seeds=[0, 1, 2], policies=6, query_cache=True)
    assert a == b
    out = tmp_path / 'r.json'
    assert cs.main(['--skills-dir', str(SKILLS), '--routing-root', str(ROUTING), '--dataset', str(DATA),
                    '--seeds', '3', '--policies', '6', '--query-cache', '--output', str(out)]) == 0
    assert json.loads(out.read_text()) == json.loads(json.dumps(a, ensure_ascii=False))


# ---- opt-in grade reuse across seeds and methods (evolution.factory.grade_reuse) ----

from evolution.factory import grade_reuse as grm  # noqa: E402

HAND = {'maps': 'Drive routes and travel time.'}


@pytest.mark.parametrize('query_cache', [False, True])
def test_grade_reuse_same_ordered_losses_with_less_work(monkeypatch, query_cache):
    cat, ds = toy()
    real_mg, real_search, real_gr, real_replay = cs.make_grader, cs.search, grm.GradeReuse, cs.replay
    computed, logs, made = [], [], []

    replaying = []

    def replay(*a, **k):
        replaying.append(1)
        try:
            return real_replay(*a, **k)
        finally:
            replaying.pop()

    def mg(*a, query_cache=None):
        g = real_mg(*a, query_cache=query_cache)
        return lambda p, t: (None if replaying else computed.append((p, t))) or g(p, t)

    def logged(grade, **cfg):
        log = []
        logs.append(log)

        def g(p, t):
            loss = grade(p, t)
            log.append((p, t, loss))
            return loss
        return real_search(g, **cfg)

    class Spy(real_gr):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)

    monkeypatch.setattr(cs, 'make_grader', mg)
    monkeypatch.setattr(cs, 'search', logged)
    monkeypatch.setattr(cs, 'replay', replay)
    monkeypatch.setattr(grm, 'GradeReuse', Spy)

    def run(**flags):
        computed.clear()
        logs.clear()
        out = cs.develop(cat, ds.split('train'), ds.split('dev'), seeds=[0, 1, 2], policies=6, handwritten=HAND,
                         query_cache=query_cache, **flags)[0]
        return out, list(logs), list(computed)

    base, want, work = run()
    assert not made and len(work) > len(set(work))  # the duplicate work is real, and off by default
    for _ in range(2):
        got, seen, reduced = run(reuse_grades=True)
        assert got == base and seen == want
        assert len(reduced) == len(set(reduced)) and set(reduced) == set(work)
    assert len(made) == 2 and made[0] is not made[1]  # nothing crosses develop calls
    assert all(not m._rows for m in made)


def test_grade_reuse_replay_never_reads_reused_losses(monkeypatch):
    """A poisoned stored loss must be caught by the independent replay grader."""
    cat, ds = toy()
    real_wrap = grm.GradeReuse.wrap

    def poisoned(self, grade):
        g = real_wrap(self, grade)
        return lambda p, t: 1 - g(p, t) if g(p, t) is not None and any(p) else g(p, t)

    kw = dict(seeds=[0], policies=6, handwritten=HAND, reuse_grades=True)
    cs.develop(cat, ds.split('train'), ds.split('dev'), **kw)
    monkeypatch.setattr(grm.GradeReuse, 'wrap', poisoned)
    with pytest.raises(ValueError, match='replay mismatch'):
        cs.develop(cat, ds.split('train'), ds.split('dev'), **kw)


@pytest.mark.parametrize('change', ['label', 'query', 'order', 'slot', 'catalog', 'threshold', 'margin', 'decide'])
def test_grade_reuse_refuses_any_changed_context(change):
    cat, train, sel, slots = _toy_slots()
    reuse = grm.GradeReuse(cat, slots, train, sel)
    grade = reuse.wrap(cs.make_grader(cat, slots, train, sel))
    grade((0,) * len(slots), train.examples[0].id)
    reuse.check()
    if change == 'label':
        train.examples[0].expected = 'mail'
    elif change == 'query':
        train.examples[0].query += ' now'
    elif change == 'order':
        train.examples.reverse()
    elif change == 'slot':
        slots[0]['options'].reverse()
    elif change == 'catalog':
        object.__setattr__(cat, 'entries', cat.with_descriptions(HAND).entries)
    elif change == 'decide':
        sel.decide = lambda ranked: None
    else:
        setattr(sel, change, 0.5)
    with pytest.raises(ValueError, match='context changed'):
        reuse.check()
    with pytest.raises(ValueError, match='context changed'):
        reuse.wrap(grade)


def test_grade_reuse_aborts_develop_when_the_last_search_changes_state(monkeypatch):
    cat, ds = toy()
    real = cs.search

    def mutate(grade, **cfg):
        out = real(grade, **cfg)
        if cfg['method'] == cs.METHODS[-1] and cfg['seed'] == 1:
            ds_train.examples[0].expected = 'mail'
        return out

    ds_train = ds.split('train')
    monkeypatch.setattr(cs, 'search', mutate)
    with pytest.raises(ValueError, match='context changed'):
        cs.develop(cat, ds_train, ds.split('dev'), seeds=[0, 1], policies=4, handwritten=HAND, reuse_grades=True)


def test_grade_reuse_refuses_nondeterministic_selectors():
    cat, train, sel, slots = _toy_slots()

    class Custom(LexicalSelector):
        pass

    patched = LexicalSelector()
    patched.decide = lambda ranked: None
    for other in (Custom(), patched, LexicalSelector(k1=1.5), lambda q, c: None):
        assert not grm.supports(other)
        with pytest.raises(ValueError, match='default LexicalSelector'):
            grm.GradeReuse(cat, slots, train, other)


def test_grade_reuse_stores_violations_but_not_exceptions_and_is_bounded():
    cat, train, sel, slots = _toy_slots()
    reuse = grm.GradeReuse(cat, slots, train, sel, max_candidates=1)
    calls = []

    def grade(policy, task):
        calls.append((policy, task))
        if len(calls) == 1:
            raise TimeoutError
        return None

    g = reuse.wrap(grade)
    with pytest.raises(TimeoutError):
        g((0,), 't1')
    assert g((0,), 't1') is None and g((0,), 't1') is None  # retried after the error, then reused
    assert g((1,), 't1') is None and g((1,), 't1') is None  # full: still graded each time
    assert calls == [((0,), 't1')] * 2 + [((1,), 't1')] * 2
    assert len(reuse._rows) == 1 and reuse.hits == 1
    for bad in (0, True, 1.5):
        with pytest.raises(ValueError, match='positive integer'):
            grm.GradeReuse(cat, slots, train, sel, max_candidates=bad)


@real
def test_grade_reuse_cli_report_is_byte_identical(tmp_path):
    outs = []
    for flags in ([], ['--reuse-grades'], ['--reuse-grades', '--query-cache']):
        out = tmp_path / f'{len(outs)}.json'
        assert cs.main(['--skills-dir', str(SKILLS), '--routing-root', str(ROUTING), '--dataset', str(DATA),
                        '--seeds', '3', '--policies', '6', '--output', str(out), *flags]) == 0
        outs.append(out.read_bytes())
    assert outs[0] == outs[1] == outs[2]
