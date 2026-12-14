"""Compare a trusted previous selectors.py with this checkout, train/dev only."""

import gc
import importlib.util
import json
import random
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

from evolution.routing.catalog import SkillCatalog, SkillEntry
from evolution.routing.selectors import LexicalSelector


def compare(routers, query, catalog):
    left, right = (r.scores(query, catalog) for r in routers)
    if left != right or vars(routers[0].decide(left)) != vars(routers[1](query, catalog)):
        raise AssertionError((query, left, right))


def main(base, skills):
    spec = importlib.util.spec_from_file_location('old_router', base / 'evolution/routing/selectors.py')
    if spec is None or spec.loader is None:
        raise ImportError(base)
    old = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = old
    spec.loader.exec_module(old)
    classes = old.LexicalSelector, LexicalSelector
    rng = random.Random(42)
    routers = [cls() for cls in classes]

    def text():
        return ' '.join(rng.choices('alpha beta alpha notes trees 📁 the'.split(), k=rng.randrange(10)))

    for _ in range(250):
        cat = SkillCatalog(tuple(SkillEntry(f'id-{i}', text(), text(), body=text())
                                 for i in range(rng.randrange(40))))
        for case in range(8):
            fields = rng.choice([(), ('description',), ('category', 'name'), ('body',)])
            k1, b = (1.2, 0.75) if case % 2 else (rng.random() * 3, rng.random())
            for router in routers:
                router.fields, router.k1, router.b = fields, k1, b
            compare(routers, text(), cat)

    cat = SkillCatalog.from_skills_dir(skills)
    data = Path('evolution/routing/data/hermes_public_v1.jsonl')
    queries = [r['query'] for r in map(json.loads, data.read_text().splitlines())
               if r['split'] in ('train', 'dev')]
    print('2000 randomized comparisons passed;', len(cat.entries), 'skills;', len(queries), 'queries')
    for fields in [('name', 'description'), ('body',)]:
        routers = [cls(fields) for cls in classes]
        for q in queries:
            compare(routers, q, cat)
        for cls in classes:
            gc.collect()
            tracemalloc.start()
            router = cls(fields)
            router.scores(queries[0], cat)
            print(fields, cls.__module__, 'retained/peak bytes', tracemalloc.get_traced_memory())
            tracemalloc.stop()
        for cold in (True, False):
            pairs = []
            for _ in range(21):
                ms = [0, 0]
                for i in rng.sample(range(2), 2):
                    start = time.perf_counter_ns()
                    if cold:
                        classes[i](fields).scores(queries[0], cat)
                    else:
                        for q in queries:
                            routers[i].scores(q, cat)
                    ms[i] = (time.perf_counter_ns() - start) / 1e6
                pairs.append(ms)
            ratios = [a / b for a, b in pairs]
            print('cold' if cold else 'warm batch', 'median ms', *map(statistics.median, zip(*pairs)),
                  'paired x min/median/max', min(ratios), statistics.median(ratios), max(ratios))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
