"""Joint skill-catalog optimization benchmark on top of ``evolution.factory.search``.

    python -m evolution.factory.catalog --skills-dir ../hermes/skills \
        --routing-root ../r-routing --seeds 24 --policies 40 --output report.json

Protocol (fixed in code, see docs/catalog-search.md):
  1. Freeze a lexical router (abstention calibrated on dev, baseline catalog).
  2. Discover edit slots from *train* confusion pairs only. Every edit is a
     sparse, token-neutral word swap/deletion in one description.
  3. Run archive / random / hill / walk on the same paired seeds with the same grade
     budget (graded on train only).
  4. Dev picks the method, then a seed-free consensus candidate, then the frozen
     winner among {original, handwritten, search}. Test is not visible here.
  5. Export for independent evaluation; never score test here.

Requires ``evolution.routing`` (r-routing). If it is not importable, pass
``--routing-root`` (or call ``attach_routing``) to append it to
``evolution.__path__``. Offline, deterministic, no model or network calls.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import re
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import fmean

import evolution
from evolution.factory import digest, replay, search

METHODS = ('archive', 'random', 'hill', 'walk')
_WORD = re.compile(r'[A-Za-z0-9]+')
MAX_OPTIONS = 6
MAX_EDITS = 8  # sparsity contract: more active slots is a witnessed violation

# Exploratory handwritten comparator; author saw some dev/test examples. The
# whole catalog stays within the original token budget (checked at runtime).
HANDWRITTEN = {
    'apple-notes': 'Mac Notes app (memo CLI): create, search, edit notes.',
    'imessage': 'Text people: send/read iMessage/SMS on Mac via imsg.',
    'computer-use': 'Click, type and operate desktop GUI apps on screen.',
    'ascii-video': 'Video clip to text-character ASCII art animation/GIF.',
    'baoyu-infographic': 'Infographics: visual one-pager, data poster (信息图).',
    'humanizer': 'Rewrite text that sounds like AI: strip AI-isms, add voice.',
    'manim-video': 'Manim math animations: 3Blue1Brown proofs, algorithms.',
    'songwriting-and-ai-music': 'Write song lyrics, chorus; Suno AI music prompts.',
    'maps': 'Routes, drive time, distance, POIs, geocode via OSM/OSRM.',
    'meeting-action-items': 'Meeting notes/minutes to decisions, owners, tickets.',
    'microsoft-office': 'Word, Excel spreadsheet, PowerPoint files: create, edit.',
    'product-price-monitor': 'Watch product/flight prices; alert when price drops.',
    'weekly-review-planning': 'Weekly review: reset, stalled work, plan coming week.',
    'arxiv': 'Search arXiv papers/preprints by topic, author, or ID.',
    'competitor-news-monitor': 'Keep tabs on named companies\' news; cited digests.',
    'grounded-citations': 'Back up claims with cited, verifiable source links.',
    'codebase-inspection': 'Count lines of code by language in a repo (pygount).',
    'systematic-debugging': 'Root-cause debugging of failing/flaky bugs before fixes.',
    'spike': 'Quick throwaway prototype testing whether an idea works.',
}


def attach_routing(routing_root=None):
    """Make ``evolution.routing`` importable by extending ``evolution.__path__``."""
    try:
        importlib.import_module('evolution.routing')
        return
    except ImportError:
        if routing_root is None:
            raise
    pkg = str(Path(routing_root).resolve() / 'evolution')
    if pkg not in evolution.__path__:
        evolution.__path__.append(pkg)
    importlib.import_module('evolution.routing')


def _r():
    routing = importlib.import_module('evolution.routing')
    from evolution.routing.selectors import _STOP, tokenize
    return routing, _STOP, tokenize


def _spans(text):
    return [(m.group(0), m.start(), m.end()) for m in _WORD.finditer(text)]


def apply_edit(desc, edit):
    """Apply one (skill, old, new) edit; None if ``old`` is no longer present."""
    _, old, new = edit
    for word, a, b in _spans(desc):
        if word.lower() == old:
            if new:
                return desc[:a] + new + desc[b:]
            out = desc[:a] + desc[b:]
            return re.sub(r'\s{2,}', ' ', re.sub(r'\s+([,.;:)])', r'\1', out)).strip()
    return None


def _check_examples(dataset, split):
    seen = set()
    ids = set()
    for ex in dataset.examples:
        if ex.split != split:
            raise ValueError(f'expected only {split} examples')
        key = tuple(re.findall(r'\w+', ex.query.casefold()))
        if not key or key in seen or ex.id in ids:
            raise ValueError(f'empty or duplicate {split} request or ID: {ex.id}')
        seen.add(key)
        ids.add(ex.id)


def discover(catalog, train, selector):
    """Edit slots from train confusion pairs (expected E, routed P).

    Boost slot: swap a generic word of E for a rarer query word (len(new) <= len(old)).
    Suppress slot: delete the word of P that matched the query. Option 0 is no-op.
    """
    _check_examples(train, 'train')
    routing, stop, tokenize = _r()
    df = Counter()
    for e in catalog.entries:
        df.update({w.lower() for w, *_ in _spans(e.description)})
    slots = []
    for ex, d in zip(train.examples, importlib.import_module('evolution.routing.evaluate').run(train, catalog, selector)):
        if routing.is_correct(ex, d):
            continue
        qwords = [w for w in dict.fromkeys(w.lower() for w, *_ in _spans(ex.query))
                  if w not in stop and len(w) >= 3]
        qstems = {tokenize(w)[0] for w in qwords if tokenize(w)}
        if ex.expected:
            e = catalog.get(ex.expected)
            have = set(tokenize(e.description + ' ' + e.name.replace('-', ' ')))
            new = sorted((w for w in qwords if tokenize(w) and tokenize(w)[0] not in have),
                         key=lambda w: (df[w], -len(w), w))[:3]
            name = set(tokenize(e.name.replace('-', ' ')))
            olds = sorted({w.lower() for w, *_ in _spans(e.description)
                           if not (set(tokenize(w)) & (name | qstems))},
                          key=lambda w: (-df[w], -len(w), w))
            opts = []
            for n in new:
                opts += [(e.name, o, n) for o in olds if len(o) >= len(n)][:2]
            if opts:
                slots.append(dict(source=ex.id, kind='boost', skill=e.name, options=opts[:MAX_OPTIONS]))
        if d.selected and d.selected != ex.expected:
            p = catalog.get(d.selected)
            hits = [w.lower() for w, *_ in _spans(p.description) if set(tokenize(w)) & qstems]
            opts = [(p.name, w, '') for w in dict.fromkeys(hits)][:MAX_OPTIONS]
            if opts:
                slots.append(dict(source=ex.id, kind='suppress', skill=p.name, options=opts))
    return slots


def build(catalog, slots, policy):
    """Policy genes -> candidate catalog, or None on a contract violation."""
    if sum(g != 0 for g in policy) > MAX_EDITS:
        return None
    descs = {}
    for slot, gene in zip(slots, policy):
        if gene:
            edit = slot['options'][gene - 1]
            cur = descs.get(edit[0], catalog.get(edit[0]).description)
            nxt = apply_edit(cur, edit)
            if nxt is None or not nxt.strip():
                return None
            descs[edit[0]] = nxt
    cand = catalog.with_descriptions(descs)
    routing, *_ = _r()
    if routing.validate_candidate(catalog, cand) or cand.token_cost > catalog.token_cost:
        return None
    return cand


def make_grader(catalog, slots, dataset, selector, *, query_cache=None):
    """grade(policy, example_id) -> 0/1 loss; None = contract violation.

    ``query_cache`` (a ``QueryCache`` over ``catalog`` and ``selector``) only
    replaces how the routing decision is computed; the loss is always scored
    against this example's own label.
    """
    routing, *_ = _r()
    _check_examples(dataset, 'train')
    by_id = {e.id: e for e in dataset.examples}
    memo = {}
    if query_cache is not None and (query_cache.catalog is not catalog or query_cache.selector is not selector):
        raise ValueError('query cache belongs to another catalog or selector')
    views = {}

    def grade(policy, task):
        if policy not in memo:
            memo[policy] = build(catalog, slots, policy)
        cand = memo[policy]
        if cand is None:
            return None
        ex = by_id[task]
        if query_cache is None:
            d = selector(ex.query, cand)
        else:
            if policy not in views:
                views[policy] = query_cache.view(cand)
            d = query_cache.decide(views[policy], ex.query)
        return 0 if routing.is_correct(ex, d) else 1
    return grade


def _crossover_audit(history):
    """Describe binary train outcomes after search; never use refutations as task scores."""
    counts = dict(scored=0, refuted=0, nested=0, nested_wins=0, count_wins=0,
                  preserving_wins=0, shared_pass_losses=0)
    failures = {}
    for row in history:
        cross = row['op'] == 'cross'
        if row['status'] != 'scored':
            counts['refuted'] += int(cross)
            continue
        child = {i for i, loss in enumerate(row['losses']) if loss}
        failures[tuple(row['genes'])] = child
        if not cross:
            continue
        a, b = (failures[tuple(parent)] for parent in row['parents'])
        baseline = failures[tuple(history[0]['genes'])]
        left, right = baseline - a, baseline - b
        nested = left <= right or right <= left
        wins = len(child) < min(len(a), len(b))
        counts['scored'] += 1
        counts['nested'] += int(nested)
        counts['nested_wins'] += int(nested and wins)
        counts['count_wins'] += int(wins)
        counts['preserving_wins'] += int(child < a and child < b)
        counts['shared_pass_losses'] += int(bool(child - (a | b)))
    return counts


def _sign_p(wins, losses):
    n = wins + losses
    if not n:
        return 1.0
    k = min(wins, losses)
    return round(min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n), 6)


def _paired(a, b, n):
    diff = [x - y for x, y in zip(a, b)]
    w, l = sum(d > 0 for d in diff), sum(d < 0 for d in diff)
    return dict(mean_diff=round(sum(diff) / (n * len(diff)), 4), wins=w, losses=l,
                ties=len(diff) - w - l, sign_p=_sign_p(w, l))


def _hits(dataset, catalog, selector):
    routing, *_ = _r()
    return sum(routing.is_correct(e, selector(e.query, catalog)) for e in dataset.examples)


def _select_method(dev_by):
    # Identical denominators: integer totals preserve ties across seeds.
    return max(('random', 'walk', 'hill', 'archive'), key=lambda m: sum(dev_by[m]))


def _descs(base, cand):
    return {e.name: f.description for e, f in zip(base.entries, cand.entries)
            if e.description != f.description}


def develop(catalog, train, dev, *, seeds, policies, handwritten=None, query_cache=False, replay_all=False,
            reuse_grades=False):
    """Everything up to the frozen winner. Never receives the test split.

    ``query_cache=True`` shares one incremental decision cache across the
    search graders of this call only (see ``evolution.factory.query_cache``).
    ``reuse_grades=True`` also lets later seeds and methods read losses already
    computed for the same candidate (see ``evolution.factory.grade_reuse``).
    Replay always uses a fresh public grader. The report is unchanged.
    """
    seeds = tuple(seeds)
    # random.Random seeds integer streams by absolute value. Distinct signed
    # labels are not distinct trials, even though their commitments differ.
    if (not seeds or any(type(s) is not int for s in seeds)
            or len({abs(s) for s in seeds}) != len(seeds)):
        raise ValueError('need nonempty integer seeds with distinct absolute values')
    routing, *_ = _r()
    nt, nd = len(train.examples), len(dev.examples)
    if not nt or not nd:
        raise ValueError('train and dev must both be nonempty')
    _check_examples(train, 'train')
    _check_examples(dev, 'dev')
    combined = routing.RoutingDataset([*train.examples, *dev.examples])
    integrity = routing.check_integrity(combined, catalog, blind=False)
    if not integrity.ok:
        raise ValueError('duplicate or invalid development data: ' + '; '.join(integrity.errors[:5]))
    selector = routing.calibrate_lexical(dev, catalog)
    slots = discover(catalog, train, selector)
    if not slots:
        raise ValueError('no train confusions to search over')
    radices = tuple(1 + len(s['options']) for s in slots)
    baseline = (0,) * len(slots)
    tasks = tuple(e.id for e in train.examples)
    budget = policies * len(tasks)
    runs = {}
    qc = None
    if query_cache:
        from evolution.factory import query_cache as qcm
        if qcm.supports(selector):
            qc = qcm.QueryCache(catalog, selector)
    reuse = None
    if reuse_grades:
        from evolution.factory import grade_reuse as gr
        if gr.supports(selector):
            reuse = gr.GradeReuse(catalog, slots, train, selector)
    try:
        for method in METHODS:
            rows = []
            for seed in seeds:
                # Search graders may share call-local work; replay never does.
                grade = make_grader(catalog, slots, train, selector, query_cache=qc)
                if reuse is not None:
                    grade = reuse.wrap(grade)
                cfg = dict(radices=radices, baseline=baseline, tasks=tasks, budget=budget, seed=seed, method=method, radius=MAX_EDITS)
                res = search(grade, **cfg)
                if reuse is not None:
                    reuse.check()
                if replay_all or seed == seeds[0]:
                    replay(res, make_grader(catalog, slots, train, selector), **cfg)
                win = tuple(res['winner'])
                cand = build(catalog, slots, win)
                t, d = _hits(train, cand, selector), _hits(dev, cand, selector)
                rows.append(dict(seed=seed, winner=list(win), calls=res['calls'], stop=res['stop'],
                                 scored=sum(h['status'] == 'scored' for h in res['history']),
                                 attempts=len(res['history']), niches=res['niches'], edits=sum(g != 0 for g in win),
                                 train_hits=t, dev_hits=d, train=round(t / nt, 4), dev=round(d / nd, 4),
                                 commitment=res['commitment'], crossover=_crossover_audit(res['history'])))
            runs[method] = rows
    finally:
        if qc is not None:
            qc.close()
        if reuse is not None:
            reuse.close()
    dev_by = {m: [r['dev_hits'] for r in runs[m]] for m in METHODS}
    summary = {m: dict(train_mean=round(sum(r['train_hits'] for r in runs[m]) / (nt * len(runs[m])), 4),
                       dev_mean=round(sum(dev_by[m]) / (nd * len(dev_by[m])), 4),
                       dev_min=round(min(dev_by[m]) / nd, 4), dev_max=round(max(dev_by[m]) / nd, 4),
                       scored=sum(r['scored'] for r in runs[m]),
                       refuted=sum(r['attempts']-r['scored'] for r in runs[m]),
                       calls_mean=fmean(r['calls'] for r in runs[m]),
                       edits_mean=fmean(r['edits'] for r in runs[m])) for m in METHODS}
    paired = {'archive_vs_random': _paired(dev_by['archive'], dev_by['random'], nd),
              'archive_vs_walk': _paired(dev_by['archive'], dev_by['walk'], nd),
              'archive_vs_hill': _paired(dev_by['archive'], dev_by['hill'], nd),
              'hill_vs_random': _paired(dev_by['hill'], dev_by['random'], nd)}
    # Method by dev mean; ties go to the simplest search (order: random, walk, hill, archive).
    method = _select_method(dev_by)
    # Seed-free candidate: gene-wise majority over the method's seed winners.
    winners = [tuple(r['winner']) for r in runs[method]]
    consensus = tuple(Counter(g).most_common(1)[0][0] if Counter(g).most_common(1)[0][1] * 2 > len(g) else 0
                      for g in zip(*winners))
    search_cat, how = build(catalog, slots, consensus), 'majority'
    if search_cat is None:
        search_cat, how = build(catalog, slots, winners[0]), 'first-seed fallback'
    hand = catalog.with_descriptions(HANDWRITTEN if handwritten is None else handwritten)
    if routing.validate_candidate(catalog, hand) or hand.token_cost > catalog.token_cost:
        raise ValueError('handwritten baseline violates the token-neutral contract')
    arms = {'original': catalog, 'handwritten': hand, f'search:{method}': search_cat}
    arm_scores = {}
    for k, c in arms.items():
        t, d = _hits(train, c, selector), _hits(dev, c, selector)
        arm_scores[k] = dict(train_hits=t, dev_hits=d, train=round(t / nt, 4), dev=round(d / nd, 4),
                             tokens=c.token_cost, changed=len(_descs(catalog, c)))
    frozen = max(arms, key=lambda k: arm_scores[k]['dev_hits'])  # original on ties
    report = dict(
        train_n=nt, dev_n=nd,
        selector=dict(threshold=selector.threshold, margin=selector.margin),
        slots=[dict(s, options=[list(o) for o in s['options']]) for s in slots],
        radices=list(radices), budget_per_run=budget, seeds=list(seeds), runs=runs,
        methods=summary, paired_dev=paired, selected_method=method, consensus=how,
        arms=arm_scores, frozen=frozen, frozen_descriptions=_descs(catalog, arms[frozen]),
        frozen_digest=digest(_descs(catalog, arms[frozen])),
    )
    if replay_all:
        report['replayed_seeds'] = list(seeds)
    return report, arms[frozen], selector


def run_benchmark(skills_dir, dataset_path, *, seeds, policies, query_cache=False, replay_all=False,
                  reuse_grades=False):
    routing, *_ = _r()
    catalog = routing.SkillCatalog.from_skills_dir(Path(skills_dir))
    catalog = routing.SkillCatalog(tuple(replace(e, body='') for e in catalog.entries))
    dataset = routing.RoutingDataset.load(Path(dataset_path))
    rep = routing.check_integrity(dataset, catalog)
    if not rep.ok:
        raise ValueError('dataset integrity failed: ' + '; '.join(rep.errors[:5]))
    dev_report, _, _ = develop(catalog, dataset.split('train'), dataset.split('dev'),
                               seeds=seeds, policies=policies, query_cache=query_cache, replay_all=replay_all,
                               reuse_grades=reuse_grades)
    out = dict(catalog=dict(skills=len(catalog.entries), digest=catalog.digest(), tokens=catalog.token_cost),
               dataset_digest=dataset.digest(), protocol='development only', development=dev_report)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m evolution.factory.catalog', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--skills-dir', type=Path, required=True)
    ap.add_argument('--dataset', type=Path, help='default: r-routing hermes_public_v1.jsonl')
    ap.add_argument('--routing-root', type=Path, help='checkout that provides evolution/routing')
    ap.add_argument('--seeds', type=int, default=24)
    ap.add_argument('--first-seed', type=int, default=0)
    ap.add_argument('--policies', type=int, default=60, help='grade budget = policies x |train|')
    ap.add_argument('--output', type=Path)
    ap.add_argument('--replay-all', action='store_true',
                    help='verify every search seed with a fresh uncached grader (default: first seed per method)')
    ap.add_argument('--query-cache', action='store_true',
                    help='share an incremental decision cache across search graders (same report, faster)')
    ap.add_argument('--reuse-grades', action='store_true',
                    help='reuse losses of candidates repeated across seeds and methods (same report, faster)')
    args = ap.parse_args(argv)
    if args.seeds < 1 or args.policies < 1:
        ap.error('--seeds and --policies must be >= 1')
    try:
        attach_routing(args.routing_root)
        routing, *_ = _r()
        data = args.dataset or Path(routing.__file__).with_name('data') / 'hermes_public_v1.jsonl'
        report = run_benchmark(args.skills_dir, data, seeds=list(range(args.first_seed, args.first_seed + args.seeds)),
                               policies=args.policies, query_cache=args.query_cache, replay_all=args.replay_all,
                               reuse_grades=args.reuse_grades)
    except (ImportError, OSError, ValueError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    text = json.dumps(report, indent=1, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + '\n')
    d = report['development']
    brief = dict(methods=d['methods'], paired_dev=d['paired_dev'], arms=d['arms'], frozen=d['frozen'])
    print(json.dumps(brief, indent=1, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())