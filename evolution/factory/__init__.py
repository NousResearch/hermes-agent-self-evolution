"""Bounded search over trusted, finite policy grammars. No generated code execution."""
import hashlib
import json
from itertools import combinations, product
import math
import random
from collections import Counter
from fractions import Fraction


def digest(value):
    raw = json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))
    return hashlib.sha256(raw.encode()).hexdigest()


METHODS = ('random', 'walk', 'hill', 'archive', 'no_cross', 'flat', 'static')


def search(grade, *, radices, baseline, tasks, budget, seed, method='archive', radius=None):
    """Minimize mean loss; None means a witnessed contract violation, exceptions abort.

    Optional radius bounds Hamming distance from baseline for every operator.
    Task IDs identify immutable development cases. Holdout access belongs to a
    separate evaluator. Count every attempted (program, case), including failures.
    """
    if (not radices or len(radices) != len(baseline) or not tasks or
            any(type(r) is not int or r < 1 for r in radices) or
            any(type(x) is not int or not 0 <= x < r for x, r in zip(baseline, radices)) or
            len(set(tasks)) != len(tasks) or type(budget) is not int or budget < len(tasks)
            or method not in METHODS or type(seed) is not int):
        raise ValueError('invalid search contract')
    if radius is not None and (type(radius) is not int or radius < 1):
        raise ValueError('invalid radius')
    rng = random.Random(seed)
    baseline = tuple(baseline)
    archive, history, seen = {}, [], set()
    failures = Counter()
    space = math.prod(radices)
    calls = cursor = 0
    winner = last = baseline
    best = None
    config = [radices, baseline, tasks, budget, seed, method]
    mutable = [i for i, r in enumerate(radices) if r > 1]
    if radius is not None:
        config.append(radius)
        radius = min(radius, len(mutable))
        # Coefficients of product(1 + (radix - 1) z), truncated at radius.
        counts = [1] + [0] * radius
        for i in mutable:
            for k in range(radius, 0, -1):
                counts[k] += counts[k-1] * (radices[i] - 1)
        space = sum(counts)
    chain = digest(config)

    def neighbor(indices, offsets):
        genes = list(baseline)
        for i, step in zip(indices, offsets):
            genes[i] = (genes[i] + step) % radices[i]
        return tuple(genes)

    def neighbors():
        for k in range(1, radius + 1):
            for indices in combinations(mutable, k):
                for offsets in product(*(range(1, radices[i]) for i in indices)):
                    yield neighbor(indices, offsets)

    fallback = neighbors()

    def decode(index):
        genes = []
        for radix in radices:
            index, value = divmod(index, radix)
            genes.append(value)
        return tuple(genes)

    def propose():
        nonlocal cursor
        if not history:
            return baseline, [], 'control'
        for _ in range(32):
            if method == 'random' or rng.random() < .2:
                if radius is None:
                    child = decode(rng.randrange(space))
                else:
                    indices = rng.sample(mutable, rng.randint(1, radius))
                    child = neighbor(indices, (rng.randrange(1, radices[i]) for i in indices))
                parents, op = [], 'sample'
            else:
                if method == 'walk':
                    parent = last
                elif method == 'hill':
                    parent = winner
                else:
                    parent = rng.choice(list(archive.values()))[1]
                parents = [parent]
                if method in ('archive', 'flat', 'static') and len(archive) > 1 and rng.random() < .4:
                    parents.append(rng.choice(list(archive.values()))[1])
                    child = tuple(rng.choice(pair) for pair in zip(*parents))
                    op = 'cross'
                else:
                    i = rng.randrange(len(radices))
                    child = parent[:i] + (rng.randrange(radices[i]),) + parent[i+1:]
                    op = 'mutate'
            if radius is not None and sum(a != b for a, b in zip(child, baseline)) > radius:
                continue
            if child not in seen:
                return child, list(map(list, parents)), op
        if radius is not None:
            return next(x for x in fallback if x not in seen), [], 'enumerate'
        while decode(cursor) in seen:
            cursor += 1
        return decode(cursor), [], 'enumerate'

    while len(seen) < space and budget - calls >= len(tasks):
        policy, parents, operator = propose()
        seen.add(policy)
        losses = [None] * len(tasks)
        checked = []
        for i in sorted(range(len(tasks)), key=lambda k: -failures[k]):
            calls += 1
            checked.append(i)
            loss = grade(policy, tasks[i])
            if loss is None:
                if policy == baseline:
                    raise ValueError('invalid baseline')
                if method != 'static':
                    failures[i] += 1
                break
            if type(loss) not in (int, float) or (type(loss) is float and not math.isfinite(loss)) or loss < 0:
                raise ValueError('invalid grade')
            losses[i] = loss
        else:
            losses = [v for v in losses if v is not None]
            if policy == baseline:
                reference = losses
            # A niche describes which tasks improved, not just edit distance.
            niche = tuple(i for i, v in enumerate(losses) if v < reference[i])
            last = policy
            if method == 'flat':
                niche = policy
            # Every survivor has the same denominator. Rank by exact total so a
            # rounded mean cannot turn a real improvement into an edit-distance tie.
            total = sum(v if type(v) is int else Fraction(v) for v in losses)
            rank = (total, max(losses), sum(x != y for x, y in zip(policy, baseline)))
            if best is None or rank < best:
                best, winner = rank, policy
            if niche not in archive or rank < archive[niche][0]:
                archive[niche] = rank, policy
        row = dict(genes=list(policy), parents=parents, op=operator, order=checked,
                   losses=losses, status='refuted' if None in losses else 'scored')
        chain = digest([chain, row])
        row['chain'] = chain
        history.append(row)
    return dict(winner=list(winner), calls=calls, history=history, niches=len(archive),
                stop='exhaustive' if len(seen) == space else 'budget', commitment=chain)


def replay(record, grade, **config):
    """Recompute from trusted inputs; hashes are not signatures."""
    if digest(search(grade, **config)) != digest(record):
        raise ValueError('replay mismatch')