"""Run from checkout: python -m tests.core.bench_join PATH_TO_HERMES"""
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

from evolution.core.dataset_builder import _near_pairs, _similarity, _tokens


def exhaustive(rows):
    for i, row in enumerate(rows):
        for j in range(i):
            score = _similarity(rows[j], row)
            if score >= 0.9:
                yield j, i, score


def main():
    path = Path(sys.argv[1])
    files = subprocess.check_output(['git', 'ls-files', '*SKILL.md'], cwd=path, text=True).splitlines()
    pool = [_tokens(p) for f in files for p in (path / f).read_text(encoding='utf-8').split('\n\n')]
    pool = [r for r in pool if len(r) >= 5]
    rng = random.Random(77)
    rng.shuffle(pool)
    print(len(files), len(pool))
    rows = pool[:1200]
    runners = {'scan': exhaustive, 'prefix': lambda data: _near_pairs(data, 0.9)}
    times = {key: [] for key in runners}
    for _ in range(9):
        results = {}
        for key in rng.sample(list(runners), 2):
            start = time.perf_counter()
            results[key] = list(runners[key](rows))
            times[key].append(time.perf_counter() - start)
        assert results['scan'] == results['prefix']
    print(len(rows), len(results['scan']), {key: statistics.median(t) for key,t in times.items()})
    ratios = [a/b for a,b in zip(times['scan'], times['prefix'])]
    print(min(ratios), statistics.median(ratios), max(ratios))
    start = time.perf_counter()
    print('all', sum(1 for _ in _near_pairs(pool, 0.9)), time.perf_counter() - start)


if __name__ == '__main__':
    main()
