"""Run from routing checkout: python -m tests.routing.bench_search BASE FACTORY SKILLS."""
import hashlib
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def main(base, factory, skills):
    roots = [base.resolve(), Path.cwd()]
    rng = random.Random(694)
    times = [[], []]
    expected = None
    with tempfile.TemporaryDirectory() as tmp:
        for trial in range(7):
            for i in rng.sample([0, 1], 2):
                out = Path(tmp) / f'{trial}-{i}.json'
                cmd = [sys.executable, '-m', 'evolution.factory.catalog', '--routing-root', str(roots[i]),
                       '--skills-dir', str(skills.resolve()), '--seeds', '24', '--policies', '60', '--output', str(out)]
                if (factory / 'evolution/routing').exists():
                    raise ValueError('use a standalone factory checkout, not the integration tree')
                start = time.perf_counter()
                subprocess.run(cmd, cwd=factory, check=True, stdout=subprocess.DEVNULL)
                times[i].append(time.perf_counter() - start)
                report = out.read_bytes()
                if expected is None:
                    expected = report
                if report != expected:
                    raise AssertionError('search report drift')
                print(trial, i, times[i][-1], flush=True)
    ratios = [a/b for a, b in zip(*times)]
    assert expected is not None
    print('report sha256', hashlib.sha256(expected).hexdigest())
    print('median s', *map(statistics.median, times), 'paired x', min(ratios), statistics.median(ratios), max(ratios))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
