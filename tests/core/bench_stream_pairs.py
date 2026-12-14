"""Run python -m tests.core.bench_stream_pairs /trusted/previous/external_importers.py.

Optional --db reads a local store in one read-only transaction, prints only
aggregates and never calls a model. Compare only with a trusted prior checkout.
"""
import argparse
import importlib.util
import random
import sqlite3
import statistics
import time
import tracemalloc
from pathlib import Path

from evolution.core import external_importers as current


def compare(label, funcs, reps):
    ref = funcs[0]()
    if not ref or funcs[1]() != ref:
        raise AssertionError('empty or mismatched fixture')
    durations = [[], []]
    for i in range(reps):
        for j in (i % 2, 1 - i % 2):
            start = time.perf_counter()
            result = funcs[j]()
            durations[j].append(time.perf_counter() - start)
            if result != ref:
                raise AssertionError('pairing changed')
            del result
    a, b = map(statistics.median, durations)
    print(label, 'pairs', len(ref), 'median ms', round(a*1000, 3), round(b*1000, 3),
          'ratio', round(a/b, 3), 'faster', sum(x > y for x, y in zip(*durations)), '/', reps, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('--db', type=Path)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('previous', args.base)
    if spec is None or spec.loader is None:
        raise ValueError("Expected a trusted Python source file")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    rng = random.Random(704)
    options = (None, '', ' ', 'ok', 'Read the release notes.', 'sk-' + 'x'*48,
               [{'type': 'text', 'text': 'A multipart response.'}], '[{"text":"A valid request"}]')
    for _ in range(2000):
        rows = [(rng.choice(('user', 'assistant', 'tool')), rng.choice(options))
                for _ in range(rng.randrange(60))]
        limit = rng.choice((0, 1, 2, 8))
        if old._pair_turns(rows, 's', limit) != current._pair_turns(iter(rows), 's', limit):
            raise AssertionError('randomized mismatch')
    print('2000 randomized comparisons matched')
    for n in (250, 1000, 4000):
        rows = [('user', 'Read the release notes.'), ('assistant', 'Ready.')] * n
        compare(n, [lambda m=m: m._pair_turns(rows, 's', 0) for m in (old, current)], 8)
    if args.db:
        db = sqlite3.connect(args.db.resolve().as_uri() + '?mode=ro', uri=True)
        try:
            db.execute('BEGIN')
            # One fixed sample, shared by all timings even while the live store grows.
            ids = db.execute("SELECT id FROM sessions WHERE COALESCE(source,'') NOT IN ('cron','subagent') "
                             "ORDER BY started_at DESC LIMIT 100").fetchall()
            sql = "SELECT role, content FROM messages WHERE session_id=? AND active=1 AND role IN ('user','assistant') ORDER BY id"

            def replay(module, limit, global_cap=False):
                out = []
                for (sid,) in ids:
                    rows = db.execute(sql, (sid,))
                    if module is old:
                        rows = [(role, text or '') for role, text in rows]
                    remaining = limit - len(out) if global_cap else limit
                    out.extend(module._pair_turns(rows, sid, remaining))
                    if global_cap and len(out) >= limit:
                        break
                return out

            for cap in (1, 10, 100):
                compare(f'local global limit={cap}',
                        [lambda m=m: replay(m, cap, True) for m in (old, current)], 8)
            for limit in (1, 0):
                funcs = [lambda m=m: replay(m, limit) for m in (old, current)]
                compare(f'local per-session limit={limit}', funcs, 8)
                for fn in funcs:
                    tracemalloc.start()
                    fn()
                    print('peak Python bytes', tracemalloc.get_traced_memory()[1])
                    tracemalloc.stop()
        finally:
            db.close()


if __name__ == '__main__':
    main()
