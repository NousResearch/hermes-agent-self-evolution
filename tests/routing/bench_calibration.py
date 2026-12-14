"""Run from repository root with a trusted old routing checkout and Hermes skills."""
import importlib.util
import math
import random
import statistics
import sys
import time
from fractions import Fraction
from pathlib import Path

from evolution.routing import (LexicalSelector, RoutingDataset, RoutingExample, SkillCatalog,
                               SkillEntry, calibrate_lexical, is_correct)


def brute(dev, cat, grid, margins):
    router = LexicalSelector()
    rows = [(e, router.scores(e.query, cat)) for e in dev.examples]
    if grid is None:
        grid = {0.0, *(r[0][1] for _, r in rows if r)}
        if max(grid):
            grid.add(math.nextafter(max(grid), math.inf))

    def value(pair):
        router.threshold, router.margin = pair
        groups = [[], []]
        for e, row in rows:
            groups[int(e.expected is None)].append(is_correct(e, router.decide(row)))
        return (sum(Fraction(sum(g), len(g)) for g in groups if g),
                sum(map(sum, groups)), -pair[0], -pair[1])

    return max(((t, m) for t in grid for m in margins), key=value)


def main(base, skills):
    spec = importlib.util.spec_from_file_location('prior', base / 'evolution/routing/evaluate.py')
    if spec is None or spec.loader is None:
        raise ImportError(base)
    prior = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = prior
    spec.loader.exec_module(prior)
    rng = random.Random(137)
    words = ['alpha', 'beta', 'delta', 'trees', '']

    def text():
        return ' '.join(rng.choices(words, k=rng.randrange(6)))

    for i in range(1000):
        names = words[:rng.randrange(5)]
        cat = SkillCatalog(tuple(SkillEntry(n, text()) for n in names))
        dev = RoutingDataset([RoutingExample(str(j), text(), rng.choice([None, *names]), 'dev')
                              for j in range(rng.randrange(1, 18))])
        grid = [0, .2, .45, 1, 2] if i % 2 else None
        margins = [0, .1, .5, 1]
        sel = calibrate_lexical(dev, cat, thresholds=grid, margins=iter(margins))
        if (sel.threshold, sel.margin) != brute(dev, cat, grid, margins):
            raise AssertionError(i)
    print('1000 exact oracle matches')
    cat = SkillCatalog.from_skills_dir(skills)
    dev = RoutingDataset.load(Path('evolution/routing/data/hermes_public_v1.jsonl')).split('dev')
    for fields in [('name', 'description'), ('name',), ('body',)]:
        times = [[], []]
        funcs = [prior.calibrate_lexical, calibrate_lexical]
        for fn in funcs:
            sel = fn(dev, cat, fields)
            print(fields, sel.threshold, sel.margin,
                  sum(is_correct(e, sel(e.query, cat)) for e in dev.examples))
        for _ in range(21):
            for j in rng.sample([0, 1], 2):
                start = time.perf_counter_ns()
                funcs[j](dev, cat, fields)
                times[j].append((time.perf_counter_ns() - start) / 1e6)
        ratios = [a / b for a, b in zip(*times)]
        print('median ms', *map(statistics.median, times), 'paired min/median/max',
              min(ratios), statistics.median(ratios), max(ratios))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
