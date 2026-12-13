"""Search completion checks for Hermes Desktop's single-member gzip protocol.

No Hermes import or arbitrary code execution. Run: python -m evolution.factory.envelope
"""
import gzip
import json
import random
import zlib
from statistics import mean

from . import METHODS, replay, search


def fixture(payload, cap):
    inflater = zlib.decompressobj(31)
    try:
        raw = inflater.decompress(payload, cap)
        valid = isinstance(json.loads(raw), dict)
    except (ValueError, zlib.error):
        valid = False
    return valid, (not inflater.eof, bool(inflater.unconsumed_tail), bool(inflater.unused_data))


def cases(raw, level, exhaustive=False):
    packed = gzip.compress(raw, compresslevel=level, mtime=0)
    cap = len(raw) + 1
    yield fixture(packed, cap), True
    yield fixture(packed, len(raw)), True
    yield fixture(packed, len(raw) - 1), False
    yield fixture(packed + b'junk', cap), False
    yield fixture(packed + packed, cap), False
    for i in range(1, len(packed) + 1) if exhaustive else (1, 8):
        yield fixture(packed[:-i], cap), False
    for i in range(1, 9):
        yield fixture(packed[:-i] + bytes([packed[-i] ^ 1]) + packed[len(packed)-i+1:], cap), False


def grade(policy, task):
    (valid, faults), expected = task
    accepted = valid and not any(on and fault for on, fault in zip(policy, faults))
    if expected and not accepted:
        return None
    return int(accepted != expected)


def benchmark():
    train = list(cases(b'{"ok":true}', 6))
    config = dict(radices=(2, 2, 2), baseline=(0, 1, 0), tasks=list(range(len(train))))

    def loss(genes, index):
        return grade(genes, train[index])

    # Count cases, not unique observable flag combinations, against the budget.
    rates = {}
    for method in METHODS:
        wins = []
        for seed in range(100):
            out = search(loss, **config, method=method, seed=seed, budget=4 * len(train))
            wins.append(all(grade(out['winner'], t) == 0 for t in train))
        rates[method] = mean(wins)
    cfg = dict(config, method='archive', seed=0, budget=8 * len(train))
    record = search(loss, **cfg)
    replay(record, loss, **cfg)
    assert record['stop'] == 'exhaustive'
    rng = random.Random(412)
    counts = {'cases': 0, 'baseline_errors': 0, 'winner_errors': 0, 'regressions': 0}
    for level in (0, 1, 6, 9):
        for n in (0, 1, 7, 63, 255, 1024):
            raw = json.dumps({'paths': ['é/資料', rng.randbytes(n).hex()]}, ensure_ascii=False).encode()
            for task in cases(raw, level, True):
                before = grade(config['baseline'], task) != 0
                after = grade(record['winner'], task) != 0
                counts['cases'] += 1
                counts['baseline_errors'] += before
                counts['winner_errors'] += after
                counts['regressions'] += after and not before
    return {'four_policy_success_rate': rates, 'exhaustive': record, 'stress': counts}


if __name__ == '__main__':
    print(json.dumps(benchmark(), indent=2))
