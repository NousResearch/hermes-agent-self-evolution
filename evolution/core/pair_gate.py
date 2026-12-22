"""Confirm a frozen performance candidate on independent workload clusters.

Lower is better. This tests a typical-cluster speedup, not a fleet mean.
See docs/pair-gate.md for assumptions, protocol and limitations.
"""
import json
import math
import re
from collections import defaultdict
from fractions import Fraction
from statistics import median

from evolution.code.search import digest


_OMITTED = object()


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate JSON key')
    return obj


def _positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def _is_receipt(x):
    return (isinstance(x, dict) and x.keys() == {'commitment', 'evidence'}
            and all(isinstance(v, str) and re.fullmatch('[0-9a-f]{64}', v) for v in x.values()))


def _validated(spec):
    if not isinstance(spec, dict):
        raise ValueError('plan must be an object')
    try:
        validated = plan(**{k: v for k, v in spec.items() if k != 'commitment'})
    except TypeError as exc:
        raise ValueError(f'invalid plan: {exc}') from exc
    if validated != spec:
        raise ValueError('plan changed')
    return validated


def receipts(cases, history):
    """Bind earlier (plan, rows) pairs and refuse cases or clusters they opened.

    Failed and partial runs count: any recorded row spends its case and cluster.
    """
    entries, inherited = [], []
    seen_cases, seen_clusters = set(), set()
    for spec, rows in history:
        _validated(spec)
        if not isinstance(rows, list) or not 0 < len(rows) <= len(spec['cases']):
            raise ValueError('invalid prior sample size')
        for (case, cluster), row in zip(spec['cases'], rows):
            if (not isinstance(row, dict) or row.get('commitment') != spec['commitment']
                    or row.get('case') != case or row.get('cluster') != cluster):
                raise ValueError(f'prior evidence does not match its plan: {case}')
            seen_cases.add(case)
            seen_clusters.add(cluster)
        entries.append(dict(commitment=spec['commitment'], evidence=digest(rows)))
        inherited += spec.get('prior', [])
    if any(entry not in entries for entry in inherited):
        raise ValueError('prior evidence omits runs declared by an earlier plan')
    reused = [case for case, cluster in cases if case in seen_cases or cluster in seen_clusters]
    if reused:
        raise ValueError(f"cases or clusters already seen: {', '.join(reused)}")
    return entries


def plan(cases, *, baseline, candidate, environment, metric, minimum, family, looks,
         spending="bonferroni", checks=_OMITTED, prior=_OMITTED):
    """List (case ID, independent cluster ID) in scheduled acquisition order."""
    cases = [[case, group] for case, group in cases]
    labels = [baseline, candidate, environment, metric, *(x for pair in cases for x in pair)]
    if not all(isinstance(x, str) and x.strip() for x in labels) or baseline == candidate:
        raise ValueError('missing labels or identical revisions')
    if len(dict(cases)) != len(cases):
        raise ValueError('duplicate case')
    groups = []
    for _, group in cases:
        if not groups or groups[-1] != group:
            groups.append(group)
    if len(set(groups)) != len(groups):
        raise ValueError('clusters must be contiguous')
    looks = list(looks)
    if (not looks or any(type(x) is not int or x < 1 for x in looks)
            or sorted(set(looks)) != looks or looks[-1] != len(groups)):
        raise ValueError('invalid look schedule')
    if type(family) is not int or family < 1 or not _positive(minimum) or minimum < 1:
        raise ValueError('specify number of comparisons and minimum speedup >= 1')
    spec = dict(cases=cases, baseline=baseline, candidate=candidate, environment=environment,
                metric=metric, minimum=minimum, family=family, looks=looks)
    if checks is not _OMITTED:
        if (not isinstance(checks, list) or not checks
                or not all(isinstance(x, str) and x and x == x.strip() for x in checks)
                or len(set(checks)) != len(checks)):
            raise ValueError('checks must be a nonempty list of unique names')
        spec['checks'] = list(checks)
    if prior is not _OMITTED:
        if (not isinstance(prior, list) or not prior or not all(map(_is_receipt, prior))
                or any(entry in prior[:i] for i, entry in enumerate(prior))):
            raise ValueError('prior must be a nonempty list of unique evidence receipts')
        spec['prior'] = [dict(entry) for entry in prior]
    if spending == "exact":
        if looks[-1] > 1024:
            raise ValueError("exact spending supports at most 1024 clusters")
        spec["spending"] = spending
    elif spending != "bonferroni":
        raise ValueError("unknown spending rule")
    return dict(spec, commitment=digest(spec))


def boundaries(looks, family):
    """Yield (required wins, cumulative fair-coin crossing probability) per look."""
    surviving = [1]
    crossed = previous = 0
    denominator = 20 * family * len(looks)
    for j, n in enumerate(looks, 1):
        for _ in range(previous, n):
            surviving = [a + b for a, b in zip([0] + surviving, surviving + [0])]
        crossed <<= n - previous
        previous = n
        # Count first crossings only. A cutoff of n+1 disables this look.
        k = n + 1
        while k and (crossed + surviving[k - 1]) * denominator <= j << n:
            k -= 1
            crossed += surviving[k]
            surviving[k] = 0
        yield k, crossed / (1 << n)


def tail(n, k):
    """P(Binomial(n, 1/2) >= k), accumulating integers before division."""
    if not 0 <= k <= n:
        raise ValueError('invalid count')
    term = total = 1
    for i in range(n - k):
        term = term * (n - i) // (i + 1)
        total += term
    return total / (1 << n)


def _require_checks(case, names, evidence):
    if not isinstance(evidence, dict) or evidence.keys() != {'baseline', 'candidate'}:
        raise ValueError(f'{case}: expected check results for both arms')
    for arm, results in evidence.items():
        if not isinstance(results, dict) or results.keys() != set(names):
            raise ValueError(f'{case}: {arm} checks differ from plan')
        failed = [name for name in names if results[name] is not True]
        if failed:
            raise ValueError(f"{case}: {arm} failed checks: {', '.join(failed)}")


def decide(spec, rows, history=()):
    """Fail closed on missing, unmatched or inequivalent evidence.

    history holds the (plan, rows) pairs declared by the plan's prior receipts.
    """
    _validated(spec)
    declared = spec.get('prior', [])
    replayed = receipts(spec['cases'], history)
    # Declarations are unique. Require every one, even when replay repeats a receipt.
    if len(replayed) != len(declared) or any(entry not in replayed for entry in declared):
        raise ValueError('prior evidence differs from plan')
    rows = list(rows)
    cases = spec['cases']
    if not rows or len(rows) > len(cases):
        raise ValueError('invalid sample size')
    paired = defaultdict(list)
    for (case, cluster), row in zip(cases, rows):
        if (row.get('commitment') != spec['commitment'] or row.get('case') != case or row.get('cluster') != cluster
                or row.get('equivalent') is not True or row.get('error')
                or not all(_positive(row.get(key)) for key in ('baseline', 'candidate'))):
            raise ValueError(f'invalid pair: {case}')
        if 'checks' in spec:
            _require_checks(case, spec['checks'], row.get('checks'))
        ratio = row['baseline'] / row['candidate']
        if not _positive(ratio):
            raise ValueError('invalid ratio')
        # Compare decimal measurements before rounding ratios for display.
        paired[cluster].append(Fraction(str(row['baseline'])) / Fraction(str(row['candidate'])))
    n = len(paired)
    if n not in spec['looks'] or (len(rows) < len(cases) and cases[len(rows)][1] in paired):
        raise ValueError('unscheduled look or partial cluster')
    ratios = sorted(median(values) for values in paired.values())
    minimum = Fraction(str(spec['minimum']))
    wins = sum(x > minimum for x in ratios)
    p = tail(n, wins)
    result = dict(clusters=n, pairs=len(rows), wins=wins, p=p,
                  median_ratio=float(median(ratios)), slowdowns=sum(x < 1 for x in ratios),
                  worst_ratio=float(ratios[0]), below_minimum=sum(x < minimum for x in ratios),
                  commitment=spec['commitment'], evidence=digest(rows))
    fallback = 'continue' if n < spec['looks'][-1] else 'inconclusive'
    if spec.get('spending') == 'exact':
        schedule = boundaries(spec['looks'], spec['family'])
        required, spent = next(entry for look, entry in zip(spec['looks'], schedule) if look == n)
        return dict(result, status='pass' if wins >= required else fallback,
                    required_wins=required, cumulative_null_crossing=spent,
                    lower=float(ratios[n - required]) if required <= n else 0)
    alpha = 0.05 / (spec['family'] * len(spec['looks']))
    # Invert the sign test to get a simultaneous one-sided lower bound.
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if tail(n, n - mid + 1) <= alpha:
            lo = mid
        else:
            hi = mid - 1
    return dict(result, status='pass' if p <= alpha else fallback, alpha=alpha,
                lower=float(ratios[lo - 1]) if lo else 0)


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('evidence', type=Path, nargs='?')
    parser.add_argument('--commitment', help='required for scoring; pin before acquisition')
    parser.add_argument('--prior', type=Path, nargs=2, action='append', default=[],
                        metavar=('PLAN', 'EVIDENCE'),
                        help='earlier run whose cases are spent; repeat for each run, when freezing and scoring')
    args = parser.parse_args()
    def load(path):
        try:
            return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=_unique_object)
        except ValueError as exc:
            parser.error(str(exc))

    document = load(args.plan)
    history = [(load(old), load(rows)) for old, rows in args.prior]
    if args.evidence is None:
        if 'prior' in document:
            parser.error('declare earlier runs with --prior, not in the request')
        if history:
            try:
                document['prior'] = receipts(document['cases'], history)
            except ValueError as exc:
                parser.error(str(exc))
        print(json.dumps(plan(**document), indent=2))
    else:
        if not args.commitment or document.get('commitment') != args.commitment:
            parser.error('wrong or missing external commitment')
        result = decide(document, load(args.evidence), history)
        print(json.dumps(result, indent=2, allow_nan=False))
        raise SystemExit(0 if result['status'] == 'pass' else 3)
