"""Differential check and time full integrity reports against a trusted checkout."""
import importlib.util
import math
import random
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

from evolution.routing import RoutingDataset, RoutingExample, SkillCatalog, check_integrity


def main(base, skills):
    spec = importlib.util.spec_from_file_location('prior', base / 'evolution/routing/dataset.py')
    if spec is None or spec.loader is None:
        raise ImportError(base)
    prior = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = prior
    spec.loader.exec_module(prior)
    rng = random.Random(320)
    funcs = prior.check_integrity, check_integrity
    splits = ['train', 'dev', 'test']
    for trial in range(1000):
        ds = RoutingDataset([RoutingExample(str(i), ' '.join(rng.choices('abcdefgh!', k=rng.randrange(14))),
                                            None, rng.choice(splits), 'no_skill')
                             for i in range(rng.randrange(26))])
        threshold = rng.choice([0, .14, .5, .8, 1, 1 / 3, math.nextafter(.8, 1), rng.random()])
        a, b = [fn(ds, near_dup_jaccard=threshold).as_dict() for fn in funcs]
        if a != b:
            raise AssertionError(trial)
    print('1000 randomized reports identical')
    cat = SkillCatalog.from_skills_dir(skills)
    public = RoutingDataset.load(Path('evolution/routing/data/hermes_public_v1.jsonl'))
    # Sparse and deliberately dense cases: dense qualifying output is quadratic.
    for label, ds in [('public', public), ('sparse', RoutingDataset([
        RoutingExample(str(i), f'please review item {i} version v{i} batch {i // 6}',
                       None, splits[i % 3], 'no_skill') for i in range(1500)])),
        ('dense', RoutingDataset([RoutingExample(str(i), f'please check data in the last report for case {i}',
                                                None, splits[i % 3], 'no_skill') for i in range(180)]))]:
        times = [[], []]
        peaks = []
        reports = []
        for fn in funcs:
            tracemalloc.start()
            reports.append(fn(ds, cat).as_dict())
            peaks.append(tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()
        if reports[0] != reports[1]:
            raise AssertionError(label)
        for _ in range(7):
            for i in rng.sample([0, 1], 2):
                start = time.perf_counter_ns()
                funcs[i](ds, cat)
                times[i].append((time.perf_counter_ns() - start) / 1e6)
        ratios = [a / b for a, b in zip(*times)]
        print(label, len(reports[0]['errors']), 'peak bytes', peaks, 'median ms', *map(statistics.median, times),
              'paired min/median/max', min(ratios), statistics.median(ratios), max(ratios))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
